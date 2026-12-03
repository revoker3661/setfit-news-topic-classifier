"""SetFit training core shared by Phase 5 (single run), Phase 6 (tuning) and Phase 7 (final model).

Stage A  contrastive fine-tuning of the embedding body (CosineSimilarityLoss on sentence pairs)
Stage B  logistic-regression head fit on the fine-tuned embeddings
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from src.data import to_hf_dataset
from src.utils import get_device, set_seed

TUNABLE = ("body_learning_rate", "max_steps", "batch_size", "head_C")


def resolve_amp(setting) -> bool:
    """'auto' = mixed precision on NVIDIA GPUs (big speed-up on a T4), off elsewhere."""
    if setting == "auto":
        import torch
        return torch.cuda.is_available()
    return bool(setting)


def _request_mixed_precision(use_amp: bool) -> None:
    """Make fp16 actually take effect.

    SetFit 1.2 creates its inner transformers Trainer with default arguments and only sets fp16=True afterwards,
    when the accelerator (which does the autocast + gradient scaling) already exists in fp32 - so use_amp was
    silently ignored. accelerate reads the precision from this environment variable when it is created, so it is
    set before the Trainer is built. The process-wide accelerate state is reset so every run in one process
    (e.g. all Phase 6 trials) gets the requested precision.
    """
    os.environ["ACCELERATE_MIXED_PRECISION"] = "fp16" if use_amp else "no"
    try:
        from accelerate.state import AcceleratorState
        AcceleratorState._reset_state()
    except Exception:   # older/newer accelerate without this helper: env var alone still applies to the first run
        pass


def _checkpoint_dir(work_dir) -> Path:
    """Checkpoints go to fast local disk (on Colab: /tmp, not Google Drive). They are temporary: the best one is
    loaded back at the end and the folder is deleted. Override with env SETFIT_CKPT_DIR."""
    root = Path(os.environ.get("SETFIT_CKPT_DIR") or tempfile.gettempdir()) / "setfit_checkpoints"
    return root / f"{Path(work_dir).name}_{os.getpid()}_{int(time.time() * 1000)}"


def effective_eval_steps(s: dict) -> int:
    """Evaluate at least ~4 times per run, even for short runs (e.g. 500 steps -> every 125)."""
    return max(1, min(int(s["eval_steps"]), int(s["max_steps"]) // 4))


def train_setfit(cfg: dict, train_df, eval_df, seed: int, work_dir, overrides: dict | None = None, log=None):
    """Train one SetFit model. With eval_df, the checkpoint with the lowest validation
    contrastive loss is kept; without it (final model) training runs exactly max_steps."""
    from setfit import SetFitModel, Trainer, TrainingArguments

    s = {**cfg["setfit"], **(overrides or {})}
    set_seed(seed)
    model = SetFitModel.from_pretrained(
        cfg["model"]["name"], labels=cfg["data"]["labels"], device=get_device(),
        head_params={"C": float(s["head_C"]), "max_iter": int(s["head_max_iter"]), "random_state": seed},
    )
    model.model_body.max_seq_length = cfg["model"]["max_seq_length"]
    use_amp = resolve_amp(s.get("use_amp", False))

    ckpt_dir = _checkpoint_dir(work_dir)
    kwargs = dict(
        output_dir=str(ckpt_dir),
        batch_size=int(s["batch_size"]),
        num_epochs=int(s["num_epochs"]),
        max_steps=int(s["max_steps"]),
        body_learning_rate=float(s["body_learning_rate"]),
        warmup_proportion=float(s["warmup_proportion"]),
        sampling_strategy=s["sampling_strategy"],
        max_length=cfg["model"]["max_seq_length"],
        logging_steps=int(s["logging_steps"]),
        use_amp=use_amp,
        seed=seed,
        report_to="none",
    )
    eval_steps = None
    if eval_df is not None:
        eval_steps = effective_eval_steps(s)
        kwargs.update(eval_strategy="steps", eval_steps=eval_steps, eval_max_steps=int(s["eval_max_steps"]),
                      save_strategy="steps", save_steps=eval_steps, save_total_limit=1,
                      load_best_model_at_end=True)   # best = lowest validation contrastive loss
    else:
        kwargs.update(eval_strategy="no", save_strategy="no")

    _request_mixed_precision(use_amp)
    trainer = Trainer(model=model, args=TrainingArguments(**kwargs),
                      train_dataset=to_hf_dataset(train_df),
                      eval_dataset=to_hf_dataset(eval_df) if eval_df is not None else None)
    st = getattr(trainer, "st_trainer", None)
    precision = str(getattr(getattr(st, "accelerator", None), "mixed_precision", "unknown"))
    if eval_df is not None and st is not None:
        st.args.save_only_model = True   # checkpoints only need the weights (no ~0.9 GB optimizer state)

    if log:
        log.info(f"  train={len(train_df)} | steps={s['max_steps']} x bs={s['batch_size']} | "
                 f"lr={s['body_learning_rate']} | head_C={s['head_C']} | precision={precision} | seed={seed} | "
                 f"eval_every={eval_steps or '-'} | device={get_device()}")
        if use_amp and precision != "fp16":
            log.warning(f"  mixed precision was requested but the trainer runs in '{precision}' (slower, results still valid)")

    t0 = time.perf_counter()
    try:
        trainer.train()
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True)   # best weights are already loaded into `model`
    secs = time.perf_counter() - t0

    st_state = getattr(st, "state", None)
    history = list(getattr(st_state, "log_history", None) or [])
    evals = [h for h in history if "eval_embedding_loss" in h]
    best_step = int(min(evals, key=lambda h: h["eval_embedding_loss"])["step"]) if evals else None

    info = {"train_seconds": round(secs, 1), "best_step": best_step, "eval_steps": eval_steps,
            "use_amp": use_amp, "precision": precision, "seed": seed,
            "params": {k: s[k] for k in TUNABLE}, "history": history}
    return model, info


def predict_proba(model, texts, batch_size: int = 64) -> np.ndarray:
    return np.asarray(model.predict_proba(list(texts), batch_size=batch_size, as_numpy=True))
