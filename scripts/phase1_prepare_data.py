"""
Phase 1 - Data preparation & audit.

What it does:
  1. Loads the raw train/test CSVs and records their SHA-256 hashes (data versioning)
  2. Validates schema and label mapping, shifts labels 1-4 -> 0-3
  3. Cleans text with src/preprocessing.clean_text (encoding artifacts only, no lowercasing etc.)
  4. Quality checks on the cleaned text:
       - too-short texts, exact/normalised duplicates, same text with conflicting labels
       - train/test leakage (same text in both splits)
     Problems are REMOVED from train only. The test set is never modified, only reported,
     so the final evaluation stays comparable and honest.
  5. Token-length analysis with the chosen model's tokenizer (how much gets truncated)
  6. Writes data/processed/{train,test}.csv, labels.json, data_report.json
     and a token-length plot into the run folder.

The test set is read here only to apply the same fixed cleaning and to check for leakage.
No decision about the model is made from it.

Usage (project root, venv active):
    python scripts/phase1_prepare_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.preprocessing import ARTIFACT_PATTERNS, clean_text, dedup_key  # noqa: E402
from src.utils import get_logger, load_config, make_run_dir, resolve_path, save_json, set_seed  # noqa: E402

OUTPUT_COLUMNS = ["id", "text", "label", "label_name", "text_raw"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(cfg: dict, split: str, log) -> tuple[pd.DataFrame, dict]:
    d, p = cfg["data"], cfg["paths"]
    path = resolve_path(p["data_dir"]) / p[f"{split}_file"]
    raw = pd.read_csv(path)

    missing = {d["text_column"], d["label_column"], d["label_name_column"]} - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    n_null = int(raw[[d["text_column"], d["label_column"]]].isna().any(axis=1).sum())
    raw = raw.dropna(subset=[d["text_column"], d["label_column"]])

    df = pd.DataFrame({
        "id": [f"{split}_{i:05d}" for i in range(len(raw))],
        "text_raw": raw[d["text_column"]].astype(str).values,
        "label": raw[d["label_column"]].astype(int).values - d["label_offset"],
        "label_name": raw[d["label_name_column"]].values,
    })

    n_classes = len(d["labels"])
    bad = ~df["label"].between(0, n_classes - 1)
    if bad.any():
        raise ValueError(f"{path.name}: {int(bad.sum())} rows have labels outside 0..{n_classes - 1} after shift")
    expected = {i: name for i, name in enumerate(d["labels"])}
    if (df["label"].map(expected) != df["label_name"]).any():
        raise ValueError(f"{path.name}: label ids and label_name disagree with config labels {expected}")

    info = {"path": str(path), "sha256": sha256(path), "rows_raw": len(raw) + n_null, "rows_with_nulls": n_null}
    log.info(f"[{split}] loaded {path.name}: {info['rows_raw']} rows, {n_null} with nulls, sha256={info['sha256'][:12]}...")
    return df, info


def artifact_counts(texts: pd.Series) -> dict:
    return {k: int(texts.str.contains(p, regex=True).sum()) for k, p in ARTIFACT_PATTERNS.items()}


def find_issues(df: pd.DataFrame, min_words: int) -> dict[str, pd.Series]:
    """Boolean masks of problem rows (on cleaned text)."""
    short = df["text"].str.split().str.len() < min_words
    labels_per_key = df.groupby("key")["label"].nunique()
    conflict = df["key"].isin(labels_per_key[labels_per_key > 1].index)
    duplicate = df["key"].duplicated(keep="first") & ~conflict
    return {"too_short": short, "label_conflict": conflict, "duplicate": duplicate}


def length_stats(df: pd.DataFrame, tokenizer, max_len: int) -> tuple[dict, np.ndarray]:
    tok_lens = np.array([len(ids) for ids in tokenizer(df["text"].tolist(), add_special_tokens=True)["input_ids"]])
    words = df["text"].str.split().str.len().to_numpy()
    stats = {
        "words_mean": round(float(words.mean()), 1),
        "tokens_mean": round(float(tok_lens.mean()), 1),
        "tokens_p50": int(np.percentile(tok_lens, 50)),
        "tokens_p95": int(np.percentile(tok_lens, 95)),
        "tokens_p99": int(np.percentile(tok_lens, 99)),
        "tokens_max": int(tok_lens.max()),
        "pct_truncated_at_max_seq_length": round(float((tok_lens > max_len).mean() * 100), 2),
    }
    return stats, tok_lens


def save_length_plot(tok_lens: dict[str, np.ndarray], max_len: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0, max(v.max() for v in tok_lens.values()) + 10, 5)
    for split, lens in tok_lens.items():
        ax.hist(lens, bins=bins, alpha=0.6, label=f"{split} (n={len(lens)})")
    ax.axvline(max_len, color="black", linestyle="--", linewidth=1, label=f"max_seq_length={max_len}")
    ax.set_xlabel("tokens per text (incl. special tokens)")
    ax.set_ylabel("texts")
    ax.set_title("Token length distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: data preparation and audit")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    run_dir = make_run_dir("phase1_prepare_data", cfg)
    log = get_logger("phase1", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    pp = cfg["preprocessing"]
    max_len = cfg["model"]["max_seq_length"]
    out_dir = resolve_path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"config": {"preprocessing": pp, "model": cfg["model"]["name"], "max_seq_length": max_len}}

    # 1-3. load, validate, clean ------------------------------------------------------------
    frames: dict[str, pd.DataFrame] = {}
    for split in ("train", "test"):
        df, info = load_split(cfg, split, log)
        df["text"] = df["text_raw"].map(lambda t: clean_text(t, strip_source_tags=pp["strip_source_tags"]))
        df["key"] = df["text"].map(dedup_key)
        info["artifacts_before"] = artifact_counts(df["text_raw"])
        info["artifacts_after"] = artifact_counts(df["text"])
        info["rows_changed_by_cleaning"] = int((df["text"] != df["text_raw"]).sum())
        log.info(f"[{split}] cleaning changed {info['rows_changed_by_cleaning']} rows | "
                 f"artifacts before {info['artifacts_before']} -> after {info['artifacts_after']}")
        frames[split] = df
        report[split] = info

    examples = frames["train"][frames["train"]["text"] != frames["train"]["text_raw"]].head(5)
    report["cleaning_examples"] = [{"before": r.text_raw, "after": r.text} for r in examples.itertuples()]

    # 4. quality checks -------------------------------------------------------------------
    for split, df in frames.items():
        issues = find_issues(df, pp["min_words"])
        counts = {k: int(m.sum()) for k, m in issues.items()}
        report[split]["issues"] = counts
        if split == "train":
            drop = issues["too_short"] | issues["label_conflict"] | issues["duplicate"]
            frames[split] = df[~drop].copy()
            log.info(f"[train] issues {counts} -> removed {int(drop.sum())} rows")
        else:
            level = log.warning if any(counts.values()) else log.info
            level(f"[test] issues {counts} (reported only, test set is never modified)")

    leaked = frames["train"]["key"].isin(set(frames["test"]["key"]))
    report["train_test_leakage_removed_from_train"] = int(leaked.sum())
    frames["train"] = frames["train"][~leaked].copy()
    (log.warning if leaked.any() else log.info)(
        f"[leakage] {int(leaked.sum())} train texts also appear in test -> removed from train")

    # 5. class balance + token lengths ----------------------------------------------------
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    tok_lens = {}
    for split, df in frames.items():
        counts = df["label_name"].value_counts().reindex(cfg["data"]["labels"]).fillna(0).astype(int).to_dict()
        stats, tok_lens[split] = length_stats(df, tokenizer, max_len)
        report[split].update({"rows_final": len(df), "class_counts": counts, "length": stats})
        log.info(f"[{split}] final rows={len(df)} | classes={counts}")
        log.info(f"[{split}] tokens mean={stats['tokens_mean']} p95={stats['tokens_p95']} max={stats['tokens_max']} | "
                 f"{stats['pct_truncated_at_max_seq_length']}% truncated at max_seq_length={max_len}")
    save_length_plot(tok_lens, max_len, run_dir / "token_lengths.png")

    # 6. save -----------------------------------------------------------------------------
    for split, df in frames.items():
        path = out_dir / f"{split}.csv"
        df[OUTPUT_COLUMNS].to_csv(path, index=False, encoding="utf-8")
        report[split]["processed_path"] = str(path)
        report[split]["processed_sha256"] = sha256(path)
        log.info(f"[{split}] saved {path}")
    save_json({i: name for i, name in enumerate(cfg["data"]["labels"])}, out_dir / "labels.json")
    save_json(report, out_dir / "data_report.json")
    save_json(report, run_dir / "data_report.json")

    log.info("=" * 70)
    log.info(f"PHASE 1 DONE. Processed data: {out_dir} | report + plot: {run_dir}")


if __name__ == "__main__":
    main()
