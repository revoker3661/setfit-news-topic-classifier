"""
Phase 5 - SetFit contrastive training (scored on the VALIDATION split).

SetFit trains in two stages (implemented in src/train.py, shared with Phases 6 and 7):
  Stage A  Contrastive fine-tuning of the embedding model (config.model.name).
           Pairs of training texts are built: same label = positive pair (target cosine 1),
           different label = negative pair (target 0). CosineSimilarityLoss pulls same-topic
           news together and pushes different topics apart in embedding space.
           Periodically the same loss is computed on validation pairs; the checkpoint with the
           LOWEST validation loss is kept (early-stopping style model selection).
  Stage B  A logistic-regression head is fit on the fine-tuned embeddings of the training texts.

Then, on validation: accuracy, macro-F1 (95% bootstrap CI), per-class report, confusion
matrix, misclassified texts, and the gain over the SAME model frozen (Phase 4) with a
McNemar significance test. The test set is never loaded.

Usage (project root, venv active):
    python scripts/phase5_train_setfit.py
    python scripts/phase5_train_setfit.py --max-steps 50 --no-save-model --tag dryrun   # quick check
    python scripts/phase5_train_setfit.py --seed 7 --tag seed7                          # overrides
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from src.data import load_split  # noqa: E402
from src.evaluation import (  # noqa: E402
    append_result, bootstrap_ci, compute_metrics, fmt_ci, mcnemar, plot_confusion_matrix, save_errors,
)
from src.train import predict_proba, train_setfit  # noqa: E402
from src.utils import get_device, get_logger, load_config, make_run_dir, resolve_path, save_json  # noqa: E402


def frozen_reference(cfg: dict, train, val, model_name: str, seed: int, log):
    """Predictions of the same model WITHOUT fine-tuning (cached embeddings + LogReg, C from Phase 4)."""
    from sklearn.linear_model import LogisticRegression

    from src.embeddings import encode, unload_model

    sel_path = resolve_path(cfg["paths"]["output_dir"]) / "model_selection.json"
    best_c = 1.0
    if sel_path.exists():
        ranking = json.loads(sel_path.read_text(encoding="utf-8"))["ranking"]
        best_c = next((r["best_C"] for r in ranking if r["model"] == model_name), 1.0)
    bs = cfg["baselines"]["embedding_probe"]["encode_batch_size"]
    x_tr = encode(cfg, model_name, train["text"].tolist(), "train", log, bs)
    x_va = encode(cfg, model_name, val["text"].tolist(), "val", log, bs)
    unload_model(model_name)
    clf = LogisticRegression(C=best_c, max_iter=5000, random_state=seed).fit(x_tr, train["label"])
    return clf.predict(x_va)


def plot_training_curve(log_history: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(h["step"], h["loss"]) for h in log_history if "loss" in h and "step" in h]
    ev = [(h["step"], h["eval_embedding_loss"]) for h in log_history if "eval_embedding_loss" in h]
    if not tr and not ev:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    if tr:
        ax.plot(*zip(*tr), label="train contrastive loss")
    if ev:
        ax.plot(*zip(*ev), marker="o", label="validation contrastive loss")
        best = min(ev, key=lambda p: p[1])
        ax.axvline(best[0], color="grey", linestyle="--", linewidth=1, label=f"best checkpoint (step {best[0]})")
    ax.set_xlabel("step")
    ax.set_ylabel("CosineSimilarityLoss")
    ax.set_title("SetFit Stage A - contrastive fine-tuning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: SetFit training, scored on validation")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--body-lr", type=float, default=None)
    parser.add_argument("--tag", default="", help="label added to the run folder / leaderboard")
    parser.add_argument("--no-save-model", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    s = cfg["setfit"]
    # CLI overrides are written back into cfg so the saved config.yaml shows what actually ran.
    if args.seed is not None:
        cfg["project"]["seed"] = args.seed
    for key, val in (("max_steps", args.max_steps), ("batch_size", args.batch_size), ("body_learning_rate", args.body_lr)):
        if val is not None:
            s[key] = val
    seed, labels, model_name = cfg["project"]["seed"], cfg["data"]["labels"], cfg["model"]["name"]

    run_dir = make_run_dir("phase5_setfit" + (f"_{args.tag}" if args.tag else ""), cfg)
    log = get_logger("phase5", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    log.info(f"train={len(train)} val={len(val)} | model={model_name} | device={get_device()} | seed={seed}")
    log.info(f"Stage A: up to {s['max_steps'] * s['batch_size']} pairs, validation loss on "
             f"{s['eval_max_steps'] * s['batch_size']} val pairs per evaluation")

    model, info = train_setfit(cfg, train, val, seed, run_dir, log=log)
    history, best_step, train_secs = info["history"], info["best_step"], info["train_seconds"]
    save_json(history, run_dir / "training_log_history.json")
    plot_training_curve(history, run_dir / "training_curve.png")
    log.info(f"Training finished in {train_secs / 60:.1f} min | best checkpoint by val loss: step {best_step}")
    for h in history:
        if "eval_embedding_loss" in h:
            log.info(f"    step {h['step']:5d}: val contrastive loss = {h['eval_embedding_loss']:.4f}")

    # Validation evaluation ---------------------------------------------------------------
    probs = predict_proba(model, val["text"])
    y_pred = probs.argmax(axis=1)
    y_val = val["label"].to_numpy()
    m = compute_metrics(y_val, y_pred, labels)
    m["ci95"] = bootstrap_ci(y_val, y_pred, cfg["eval"]["bootstrap_samples"], seed)
    m.update({"train_seconds": train_secs, "best_step": best_step, "seed": seed, "use_amp": info["use_amp"]})
    np.save(run_dir / "val_probs.npy", probs)
    plot_confusion_matrix(m["confusion_matrix"], labels, run_dir / "cm_setfit_val.png",
                          f"SetFit {model_name.split('/')[-1]} (validation)")
    n_err = save_errors(val, y_pred, labels, run_dir / "errors_setfit_val.csv")

    # Gain over the same model without fine-tuning ----------------------------------------
    try:
        frozen_pred = frozen_reference(cfg, train, val, model_name, seed, log)
        frozen_acc = float((frozen_pred == y_val).mean())
        m["frozen_reference"] = {"val_accuracy": frozen_acc,
                                 "gain_pp": round((m["accuracy"] - frozen_acc) * 100, 2),
                                 "mcnemar": mcnemar(y_val, y_pred, frozen_pred)}
    except Exception as e:
        log.warning(f"Could not compute frozen reference: {type(e).__name__}: {e}")
    save_json(m, run_dir / "metrics_val.json")

    if not args.no_save_model:
        model.save_pretrained(str(run_dir / "model"))
        log.info(f"Model saved to {run_dir / 'model'}")

    append_result(cfg, {
        "phase": 5, "experiment": "SetFit" + (f" [{args.tag}]" if args.tag else ""), "model": model_name,
        "split": "val", "accuracy": round(m["accuracy"], 4), "accuracy_ci95": fmt_ci(m["ci95"]["accuracy"]),
        "f1_macro": round(m["f1_macro"], 4), "f1_macro_ci95": fmt_ci(m["ci95"]["f1_macro"]),
        "train_seconds": train_secs,
        "notes": f"seed={seed}; steps={s['max_steps']}; bs={s['batch_size']}; lr={s['body_learning_rate']}; best_step={best_step}",
        "run_dir": str(run_dir),
    })

    log.info("=" * 70)
    log.info(f"SetFit val accuracy = {m['accuracy']:.4f} {fmt_ci(m['ci95']['accuracy'])} | "
             f"macro-F1 = {m['f1_macro']:.4f} {fmt_ci(m['ci95']['f1_macro'])} | errors = {n_err}/{len(val)}")
    log.info("per-class F1: " + ", ".join(f"{k}={v['f1-score']:.3f}" for k, v in m["per_class"].items()))
    if "frozen_reference" in m:
        fr = m["frozen_reference"]
        verdict = "significant" if fr["mcnemar"]["p_value"] < 0.05 else "not significant"
        log.info(f"vs same model frozen: {fr['val_accuracy']:.4f} -> gain {fr['gain_pp']:+.2f} pp "
                 f"(McNemar p={fr['mcnemar']['p_value']:.3f}, {verdict})")
    log.info(f"PHASE 5 DONE. Curve, confusion matrix, errors, metrics in {run_dir}")


if __name__ == "__main__":
    main()
