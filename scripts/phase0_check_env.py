"""
Phase 0 - Environment & reproducibility check.

Confirms the machine is ready before any real training:
  1. Python version
  2. Required libraries import (versions are recorded)
  3. Compute device (GPU / CPU)
  4. Config loads and both data files match the expected schema and label mapping
  5. Seeding makes random number generation repeatable
  6. Smoke test: a tiny SetFit run (contrastive body + head), done twice with the same seed,
     must finish and give identical predictions

Usage (from the project root, with the virtual environment active):
    python scripts/phase0_check_env.py
    python scripts/phase0_check_env.py --skip-smoke     # skip the model download + tiny training
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (  # noqa: E402
    get_device, get_logger, load_config, make_run_dir, resolve_path, save_json, set_seed,
)

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
RESULTS: list[dict] = []

REQUIRED_MODULES = {  # import name -> pip package name
    "torch": "torch",
    "transformers": "transformers",
    "sentence_transformers": "sentence-transformers",
    "setfit": "setfit",
    "datasets": "datasets",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "numpy",
    "yaml": "pyyaml",
}
OPTIONAL_MODULES = {"optuna": "optuna", "matplotlib": "matplotlib"}


def record(log, check: str, status: str, detail: str) -> None:
    RESULTS.append({"check": check, "status": status, "detail": detail})
    {PASS: log.info, WARN: log.warning, FAIL: log.error}[status](f"[{status}] {check}: {detail}")


# --------------------------------------------------------------------------- 1. python
def check_python(log) -> None:
    v = sys.version_info[:2]
    version = f"{v[0]}.{v[1]}"
    if v < (3, 10):
        record(log, "python", FAIL, f"Python {version} is too old; use 3.10-3.12")
    elif v <= (3, 12):
        record(log, "python", PASS, f"Python {version}")
    else:
        record(log, "python", WARN, f"Python {version} is newer than the ML stack is widely tested on; 3.12 recommended")


# --------------------------------------------------------------------------- 2. imports
def check_imports(log) -> bool:
    ok = True
    for module, pkg in REQUIRED_MODULES.items():
        try:
            m = importlib.import_module(module)
            record(log, f"import {module}", PASS, getattr(m, "__version__", "installed"))
        except Exception as e:  # ImportError, or a broken dependency inside the package
            record(log, f"import {module}", FAIL, f"{type(e).__name__}: {e}  (pip install {pkg})")
            ok = False
    for module, pkg in OPTIONAL_MODULES.items():
        try:
            m = importlib.import_module(module)
            record(log, f"import {module}", PASS, getattr(m, "__version__", "installed"))
        except Exception:
            record(log, f"import {module}", WARN, f"not installed, needed in later phases (pip install {pkg})")
    return ok


# --------------------------------------------------------------------------- 3. device
def check_device(log) -> None:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        record(log, "device", PASS, f"CUDA GPU: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        x = torch.randn(256, 256, device="xpu")
        _ = (x @ x).sum().item()  # proves the Intel GPU can actually compute, not just be detected
        record(log, "device", PASS, f"Intel GPU (XPU): {torch.xpu.get_device_name(0)}")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        record(log, "device", PASS, "Apple MPS GPU")
    else:
        record(log, "device", WARN,
               f"no GPU - training runs on CPU ({os.cpu_count()} logical cores, "
               f"torch threads={torch.get_num_threads()}). Works for this dataset size, just slower.")


# --------------------------------------------------------------------------- 4. config + data
def check_data(cfg: dict, log) -> bool:
    import pandas as pd

    d, p = cfg["data"], cfg["paths"]
    data_dir = resolve_path(p["data_dir"])
    text_col, label_col, name_col = d["text_column"], d["label_column"], d["label_name_column"]
    expected_map = {i + d["label_offset"]: name for i, name in enumerate(d["labels"])}
    ok = True

    for key in ("train_file", "test_file"):
        path = data_dir / p[key]
        if not path.exists():
            record(log, f"data {key}", FAIL, f"not found: {path}")
            ok = False
            continue
        df = pd.read_csv(path)
        missing = {text_col, label_col, name_col} - set(df.columns)
        if missing:
            record(log, f"data {key}", FAIL, f"missing columns {sorted(missing)} in {path.name}")
            ok = False
            continue
        names_per_label = df.groupby(label_col)[name_col].agg(lambda s: sorted(set(s)))
        found_map = {int(k): v[0] if len(v) == 1 else v for k, v in names_per_label.items()}
        if found_map != expected_map:
            record(log, f"data {key}", FAIL, f"label mapping {found_map} does not match config {expected_map}")
            ok = False
            continue
        record(log, f"data {key}", PASS,
               f"{path.name}: {len(df)} rows, {len(found_map)} classes, columns and label mapping match config")
    return ok


# --------------------------------------------------------------------------- 5. seeding
def check_seeding(cfg: dict, log) -> None:
    import random

    import numpy as np
    import torch

    def draw():
        set_seed(cfg["project"]["seed"])
        return random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist()

    if draw() == draw():
        record(log, "seeding", PASS, "Python / NumPy / PyTorch random numbers repeat with the same seed")
    else:
        record(log, "seeding", FAIL, "random numbers differ after re-seeding")


# --------------------------------------------------------------------------- 6. smoke test
def smoke_test(cfg: dict, log, run_dir: Path) -> None:
    import numpy as np
    import pandas as pd
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    d, s, seed = cfg["data"], cfg["smoke_test"], cfg["project"]["seed"]
    raw = pd.read_csv(resolve_path(cfg["paths"]["data_dir"]) / cfg["paths"]["train_file"])
    df = pd.DataFrame({"text": raw[d["text_column"]], "label": raw[d["label_column"]] - d["label_offset"]})

    # Few examples per class to train on, plus a few *other* training texts to compare predictions on.
    train = df.groupby("label", group_keys=False).sample(n=s["examples_per_class"], random_state=seed)
    probe_texts = df.drop(train.index).groupby("label").head(2)["text"].tolist()
    train_ds = Dataset.from_pandas(train, preserve_index=False)

    def run_once(i: int):
        set_seed(seed)
        t0 = time.perf_counter()
        model = SetFitModel.from_pretrained(s["model"], labels=d["labels"], device=get_device())
        args = TrainingArguments(
            output_dir=str(run_dir / "smoke_checkpoints"),
            batch_size=s["batch_size"],
            num_epochs=1,
            max_steps=s["max_steps"],
            seed=seed,
            report_to="none",
        )
        Trainer(model=model, args=args, train_dataset=train_ds).train()
        probs = np.asarray(model.predict_proba(probe_texts, as_numpy=True))
        log.info(f"smoke run {i} finished in {time.perf_counter() - t0:.1f}s")
        return probs

    log.info(f"Smoke test on device={get_device()}: {s['model']}, {len(train)} examples, {s['max_steps']} steps (downloads ~70 MB once)")
    try:
        p1 = run_once(1)
        p2 = run_once(2)
    except Exception as e:
        log.exception("Smoke test crashed")
        record(log, "smoke test", FAIL, f"{type(e).__name__}: {e}")
        return

    record(log, "smoke test", PASS, "tiny SetFit training (contrastive body + classifier head) ran end to end")
    max_diff = float(np.abs(p1 - p2).max())
    if max_diff < 1e-6:
        record(log, "reproducibility", PASS, "two identical-seed runs gave identical predictions")
    else:
        record(log, "reproducibility", WARN, f"identical-seed runs differ by up to {max_diff:.2e} in probability")


# --------------------------------------------------------------------------- main
def finish(run_dir: Path, log) -> None:
    save_json({"results": RESULTS}, run_dir / "phase0_report.json")
    n_fail = sum(r["status"] == FAIL for r in RESULTS)
    n_warn = sum(r["status"] == WARN for r in RESULTS)
    log.info("=" * 70)
    if n_fail:
        log.error(f"PHASE 0 FAILED: {n_fail} check(s) failed, {n_warn} warning(s). Details: {run_dir}")
        sys.exit(1)
    log.info(f"PHASE 0 PASSED with {n_warn} warning(s). Report and environment saved in: {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0: environment and reproducibility check")
    parser.add_argument("--config", default=None, help="path to config YAML (default: configs/config.yaml)")
    parser.add_argument("--skip-smoke", action="store_true", help="skip the tiny SetFit training run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = make_run_dir("phase0_env_check", cfg)
    log = get_logger("phase0", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    check_python(log)
    if not check_imports(log):
        log.error("Required libraries are missing or broken; fix them and re-run.")
        finish(run_dir, log)
    check_device(log)
    data_ok = check_data(cfg, log)
    check_seeding(cfg, log)

    if args.skip_smoke:
        record(log, "smoke test", WARN, "skipped (--skip-smoke)")
    elif not data_ok:
        record(log, "smoke test", FAIL, "skipped because the data check failed")
    else:
        smoke_test(cfg, log, run_dir)

    finish(run_dir, log)


if __name__ == "__main__":
    main()
