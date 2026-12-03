"""
Phase 3 - Baselines (evaluated on the VALIDATION split).

A SetFit score only means something next to simpler alternatives. Three baselines:

  0. Majority class        - sanity floor (should be ~25% on balanced 4-class data)
  1. TF-IDF + LogReg       - classic lexical baseline, no neural network
  2. Frozen embeddings     - the chosen embedding model WITHOUT fine-tuning + LogReg.
     + LogReg                SetFit minus this baseline = what contrastive fine-tuning adds.

Professional details:
  - Hyperparameters (C, n-grams) are picked by stratified k-fold cross-validation on TRAIN only,
    then the model is refit on all of train and scored ONCE on validation.
  - Validation results get a 95% bootstrap confidence interval (600 rows -> roughly +/-2.5 points).
  - Per-class report, confusion matrix and the misclassified validation texts are saved.
  - Each result is appended to outputs/results.csv (the leaderboard used in later phases).
  - The test set is never loaded.

Usage (project root, venv active):
    python scripts/phase3_baselines.py
    python scripts/phase3_baselines.py --skip-embeddings     # only majority + TF-IDF
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.data import load_split  # noqa: E402
from src.embeddings import encode  # noqa: E402
from src.evaluation import (  # noqa: E402
    append_result, bootstrap_ci, compute_metrics, fmt_ci, plot_confusion_matrix, save_errors,
)
from src.utils import get_logger, load_config, make_run_dir, save_json, set_seed  # noqa: E402


def evaluate(name: str, y_pred, val, cfg, run_dir: Path, log, train_seconds: float, model_name: str,
             notes: str, extra: dict | None = None) -> dict:
    labels = cfg["data"]["labels"]
    m = compute_metrics(val["label"], y_pred, labels)
    m["ci95"] = bootstrap_ci(val["label"], y_pred, cfg["eval"]["bootstrap_samples"], cfg["project"]["seed"])
    m["train_seconds"] = round(train_seconds, 1)
    if extra:
        m.update(extra)

    slug = name.lower().replace(" ", "_").replace("+", "").replace("__", "_")
    plot_confusion_matrix(m["confusion_matrix"], labels, run_dir / f"cm_{slug}.png", f"{name} (validation)")
    n_err = save_errors(val, y_pred, labels, run_dir / f"errors_{slug}.csv")
    save_json(m, run_dir / f"metrics_{slug}.json")

    log.info(f"[{name}] val accuracy={m['accuracy']:.4f} {fmt_ci(m['ci95']['accuracy'])} | "
             f"macro-F1={m['f1_macro']:.4f} {fmt_ci(m['ci95']['f1_macro'])} | errors={n_err} | {train_seconds:.1f}s")
    log.info("    per-class F1: " + ", ".join(f"{k}={v['f1-score']:.3f}" for k, v in m["per_class"].items()))
    append_result(cfg, {
        "phase": 3, "experiment": name, "model": model_name, "split": "val",
        "accuracy": round(m["accuracy"], 4), "accuracy_ci95": fmt_ci(m["ci95"]["accuracy"]),
        "f1_macro": round(m["f1_macro"], 4), "f1_macro_ci95": fmt_ci(m["ci95"]["f1_macro"]),
        "train_seconds": round(train_seconds, 1), "notes": notes, "run_dir": str(run_dir),
    })
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: baselines on the validation split")
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed, b = cfg["project"]["seed"], cfg["baselines"]
    set_seed(seed)
    run_dir = make_run_dir("phase3_baselines", cfg)
    log = get_logger("phase3", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    log.info(f"train={len(train)} rows, val={len(val)} rows (test set stays locked)")
    cv = StratifiedKFold(n_splits=b["cv_folds"], shuffle=True, random_state=seed)
    summary = {}

    # 0. Majority class -------------------------------------------------------------------
    t0 = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    summary["majority"] = evaluate("Majority class", dummy.predict(val["text"]), val, cfg, run_dir, log,
                                   time.perf_counter() - t0, "-", "sanity floor")

    # 1. TF-IDF + Logistic Regression ------------------------------------------------------
    log.info(f"[TF-IDF + LogReg] {b['cv_folds']}-fold CV on train over n-grams {b['tfidf']['ngram_range']} "
             f"and C {b['tfidf']['C']}")
    t0 = time.perf_counter()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(min_df=b["tfidf"]["min_df"], sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=5000, random_state=seed)),
    ])
    grid = GridSearchCV(pipe, {"tfidf__ngram_range": [tuple(r) for r in b["tfidf"]["ngram_range"]],
                               "clf__C": b["tfidf"]["C"]},
                        cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
    grid.fit(train["text"], train["label"])
    secs = time.perf_counter() - t0
    log.info(f"    best params {grid.best_params_} | CV accuracy on train={grid.best_score_:.4f}")
    summary["tfidf"] = evaluate("TF-IDF + LogReg", grid.predict(val["text"]), val, cfg, run_dir, log, secs,
                                "tfidf", f"best={grid.best_params_}",
                                {"best_params": {k: str(v) for k, v in grid.best_params_.items()},
                                 "cv_accuracy": grid.best_score_})

    # 2. Frozen embeddings + Logistic Regression ------------------------------------------
    if not args.skip_embeddings:
        model_name = cfg["model"]["name"]
        ep = b["embedding_probe"]
        log.info(f"[Frozen embeddings + LogReg] model={model_name} (no fine-tuning)")
        t0 = time.perf_counter()
        x_train = encode(cfg, model_name, train["text"].tolist(), "train", log, ep["encode_batch_size"])
        x_val = encode(cfg, model_name, val["text"].tolist(), "val", log, ep["encode_batch_size"])
        enc_secs = time.perf_counter() - t0
        grid = GridSearchCV(LogisticRegression(max_iter=5000, random_state=seed), {"C": ep["C"]},
                            cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
        grid.fit(x_train, train["label"])
        secs = time.perf_counter() - t0
        log.info(f"    encoding {enc_secs:.1f}s | best C={grid.best_params_['C']} | CV accuracy on train={grid.best_score_:.4f}")
        summary["frozen_embeddings"] = evaluate(
            "Frozen embeddings + LogReg", grid.predict(x_val), val, cfg, run_dir, log, secs, model_name,
            f"best C={grid.best_params_['C']}",
            {"best_params": grid.best_params_, "cv_accuracy": grid.best_score_, "encode_seconds": enc_secs})

    # Summary ----------------------------------------------------------------------------
    save_json(summary, run_dir / "baselines_summary.json")
    log.info("=" * 70)
    log.info(f"{'baseline':32s} {'val acc':>8s}  {'95% CI':18s} {'macro-F1':>8s}")
    for key, m in summary.items():
        log.info(f"{key:32s} {m['accuracy']:8.4f}  {fmt_ci(m['ci95']['accuracy']):18s} {m['f1_macro']:8.4f}")
    log.info(f"PHASE 3 DONE. Plots, errors and metrics in {run_dir}; leaderboard: outputs/results.csv")


if __name__ == "__main__":
    main()
