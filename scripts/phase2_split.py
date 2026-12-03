"""
Phase 2 - Stratified train / validation split.

Splits data/processed/train.csv into data/splits/train.csv and data/splits/val.csv:
  - stratified, so every class keeps the same share in both parts
  - fixed seed, so the split is identical on every run and every machine
  - frozen: if split files already exist and a re-run would produce different files,
    the script stops instead of silently changing the data (use --force deliberately)

The test set is not touched; it stays in data/processed/test.csv for Phase 8.

Checks performed: no row in two splits (by id and by normalised text), all classes present,
class proportions preserved, row counts add up.

Usage (project root, venv active):
    python scripts/phase2_split.py
    python scripts/phase2_split.py --force     # only if you intentionally changed val_size/seed
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.preprocessing import dedup_key  # noqa: E402
from src.utils import get_logger, load_config, make_run_dir, resolve_path, save_json, set_seed  # noqa: E402


def csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: stratified train/validation split")
    parser.add_argument("--config", default=None)
    parser.add_argument("--force", action="store_true", help="overwrite existing split files that differ")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed, sp, labels = cfg["project"]["seed"], cfg["split"], cfg["data"]["labels"]
    set_seed(seed)
    run_dir = make_run_dir("phase2_split", cfg)
    log = get_logger("phase2", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    processed = resolve_path(cfg["paths"]["processed_dir"])
    full = pd.read_csv(processed / "train.csv")
    test = pd.read_csv(processed / "test.csv")   # only for the overlap check below
    log.info(f"Loaded {len(full)} processed training rows")

    # Split -------------------------------------------------------------------------------
    train, val = train_test_split(
        full,
        test_size=sp["val_size"],
        stratify=full["label"] if sp["stratify"] else None,
        random_state=seed,
        shuffle=True,
    )
    train = train.sort_values("id").reset_index(drop=True)   # stable order, easy diffs
    val = val.sort_values("id").reset_index(drop=True)

    # Sanity checks -----------------------------------------------------------------------
    problems = []
    if len(train) + len(val) != len(full):
        problems.append("row counts do not add up")
    if set(train["id"]) & set(val["id"]):
        problems.append("same id in train and val")
    keys = {name: set(df["text"].map(dedup_key)) for name, df in (("train", train), ("val", val), ("test", test))}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if keys[a] & keys[b]:
            problems.append(f"{len(keys[a] & keys[b])} texts shared between {a} and {b}")
    for name, df in (("train", train), ("val", val)):
        if df["label"].nunique() != len(labels):
            problems.append(f"{name} is missing classes")
    if problems:
        for p in problems:
            log.error(f"[FAIL] {p}")
        sys.exit(1)

    dist = {}
    for name, df in (("full", full), ("train", train), ("val", val)):
        counts = df["label_name"].value_counts().reindex(labels).fillna(0).astype(int)
        dist[name] = {"rows": len(df), "counts": counts.to_dict(),
                      "share_pct": (counts / len(df) * 100).round(2).to_dict()}
        log.info(f"[{name:5s}] rows={len(df):5d} | " +
                 ", ".join(f"{k}={v} ({dist[name]['share_pct'][k]}%)" for k, v in counts.items()))
    max_drift = max(abs(dist["train"]["share_pct"][k] - dist["val"]["share_pct"][k]) for k in labels)
    log.info(f"[PASS] no overlap between train / val / test; max class-share difference train vs val = {max_drift:.2f} pp")

    # Save (frozen) -----------------------------------------------------------------------
    out_dir = resolve_path(cfg["paths"]["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "val_size": sp["val_size"], "stratify": sp["stratify"],
                "source": str(processed / "train.csv"), "distribution": dist, "files": {}}
    for name, df in (("train", train), ("val", val)):
        path = out_dir / f"{name}.csv"
        new = csv_bytes(df)
        if path.exists() and path.read_bytes() != new and not args.force:
            log.error(f"{path} already exists with DIFFERENT content. The split is frozen so all experiments "
                      f"stay comparable. Re-run with --force only if you changed the split on purpose.")
            sys.exit(1)
        status = "unchanged (reproducible)" if path.exists() and path.read_bytes() == new else "written"
        path.write_bytes(new)
        manifest["files"][name] = {"path": str(path), "rows": len(df), "sha256": hashlib.sha256(new).hexdigest()}
        log.info(f"[{name}] {path} {status}, sha256={manifest['files'][name]['sha256'][:12]}...")

    save_json(manifest, out_dir / "split_manifest.json")
    save_json(manifest, run_dir / "split_manifest.json")
    log.info("=" * 70)
    log.info(f"PHASE 2 DONE. Splits in {out_dir}. From now on: tune on 'val', test stays locked until Phase 8.")


if __name__ == "__main__":
    main()
