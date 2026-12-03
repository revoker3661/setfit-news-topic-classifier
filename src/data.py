"""Single entry point for loading the fixed data splits in every later phase.

    train : data/splits/train.csv   (Phase 2)  - model learns from it
    val   : data/splits/val.csv     (Phase 2)  - all tuning / model-selection decisions
    test  : data/processed/test.csv (Phase 1)  - final evaluation ONLY (Phase 8)

The test set is guarded: loading it requires allow_test=True, so it cannot be used
by accident while tuning.
"""
from __future__ import annotations

import pandas as pd

from src.utils import resolve_path

SPLITS = ("train", "val", "test")


def split_path(cfg: dict, split: str):
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    if split == "test":
        return resolve_path(cfg["paths"]["processed_dir"]) / "test.csv"
    return resolve_path(cfg["paths"]["splits_dir"]) / f"{split}.csv"


def load_split(cfg: dict, split: str, allow_test: bool = False) -> pd.DataFrame:
    if split == "test" and not allow_test:
        raise PermissionError(
            "The test set is locked until the final evaluation (Phase 8). "
            "Use the 'val' split for any tuning or model selection."
        )
    path = split_path(cfg, split)
    if not path.exists():
        hint = "run scripts/phase2_split.py" if split != "test" else "run scripts/phase1_prepare_data.py"
        raise FileNotFoundError(f"{path} not found - {hint} first")
    return pd.read_csv(path)


def to_hf_dataset(df: pd.DataFrame):
    """Convert to the Hugging Face Dataset format SetFit expects (columns: text, label)."""
    from datasets import Dataset
    return Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True), preserve_index=False)
