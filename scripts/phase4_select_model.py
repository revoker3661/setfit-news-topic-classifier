"""
Phase 4 - Choose the ONE embedding model to fine-tune with SetFit.

Method (cheap, fair and decided without the test set):
  For every candidate in config.model.candidates:
    - encode train + val with the FROZEN model (no fine-tuning), on the GPU, cached to disk
    - logistic-regression probe, C chosen by 5-fold stratified CV on train
    - record: 5-fold CV accuracy on train (mean +/- std), val accuracy + macro-F1 with 95% CI,
      size (params), embedding dim, encoding speed

Selection rule (fixed BEFORE looking at results, so it can't be bent afterwards):
  1. rank by mean 5-fold CV accuracy on train (3,400 rows -> lower variance than 600 val rows)
  2. if a smaller/faster model is within `selection_tie_margin` of the best, prefer it
     (fine-tuning cost on the Intel GPU scales with model size)
  3. val accuracy is reported alongside as an independent confirmation
  A McNemar test on val checks whether the winner is significantly different from the runner-up.

Caveat for the report: the frozen probe is a proxy. It measures how well the model separates
the topics BEFORE fine-tuning; contrastive fine-tuning can narrow gaps between models.

Output: comparison table + chart in the run folder, rows in outputs/results.csv and
outputs/model_selection.json. It does NOT edit the config: you set model.name yourself,
so the decision is explicit.

Usage (project root, venv active):
    python scripts/phase4_select_model.py
    python scripts/phase4_select_model.py --models BAAI/bge-base-en-v1.5 thenlper/gte-base
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402

from src import embeddings as emb  # noqa: E402
from src.data import load_split  # noqa: E402
from src.evaluation import (  # noqa: E402
    append_result, bootstrap_ci, compute_metrics, fmt_ci, mcnemar, plot_confusion_matrix,
)
from src.utils import get_logger, load_config, make_run_dir, resolve_path, save_json, set_seed  # noqa: E402


def save_chart(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"].split("/")[-1] for r in rows]
    x = np.arange(len(rows))
    cv = np.array([r["cv_accuracy_mean"] for r in rows])
    cv_err = np.array([r["cv_accuracy_std"] for r in rows])
    val = np.array([r["val_accuracy"] for r in rows])
    val_err = np.array([[r["val_accuracy"] - r["val_accuracy_ci95"][0] for r in rows],
                        [r["val_accuracy_ci95"][1] - r["val_accuracy"] for r in rows]])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, cv, 0.4, yerr=cv_err, capsize=3, label="5-fold CV on train (mean +/- std)")
    ax.bar(x + 0.2, val, 0.4, yerr=val_err, capsize=3, label="validation (95% CI)")
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylim(max(0.0, min(cv.min(), val.min()) - 0.05), 1.0)
    ax.set_ylabel("accuracy (frozen embeddings + LogReg)")
    ax.set_title("Phase 4 - embedding model comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: select the embedding model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", nargs="+", default=None, help="override config.model.candidates")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed, labels = cfg["project"]["seed"], cfg["data"]["labels"]
    ep = cfg["baselines"]["embedding_probe"]
    candidates = args.models or cfg["model"]["candidates"]
    set_seed(seed)
    run_dir = make_run_dir("phase4_select_model", cfg)
    log = get_logger("phase4", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")
    log.info(f"Candidates ({len(candidates)}): {candidates}")

    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    y_train, y_val = train["label"].to_numpy(), val["label"].to_numpy()
    cv = StratifiedKFold(n_splits=cfg["baselines"]["cv_folds"], shuffle=True, random_state=seed)

    rows, preds = [], {}
    for i, name in enumerate(candidates, 1):
        log.info("-" * 70)
        log.info(f"[{i}/{len(candidates)}] {name}")
        try:
            t0 = time.perf_counter()
            emb.LAST_ENCODE_STATS.clear()
            x_train = emb.encode(cfg, name, train["text"].tolist(), "train", log, ep["encode_batch_size"])
            x_val = emb.encode(cfg, name, val["text"].tolist(), "val", log, ep["encode_batch_size"])
            info = emb.model_info(cfg, name)
            enc = emb.LAST_ENCODE_STATS.get("train")
            texts_per_sec = round(enc["texts"] / enc["seconds"], 1) if enc else None

            grid = GridSearchCV(LogisticRegression(max_iter=5000, random_state=seed), {"C": ep["C"]},
                                cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
            grid.fit(x_train, y_train)
            best = grid.best_index_
            cv_mean = float(grid.cv_results_["mean_test_score"][best])
            cv_std = float(grid.cv_results_["std_test_score"][best])
            y_pred = grid.predict(x_val)
        except Exception as e:  # one broken download must not kill the whole comparison
            log.exception(f"{name} failed: {type(e).__name__}: {e}")
            emb.unload_model(name)
            continue
        finally:
            emb.unload_model(name)

        m = compute_metrics(y_val, y_pred, labels)
        ci = bootstrap_ci(y_val, y_pred, cfg["eval"]["bootstrap_samples"], seed)
        slug = name.split("/")[-1]
        plot_confusion_matrix(m["confusion_matrix"], labels, run_dir / f"cm_{slug}.png", f"{slug} frozen (validation)")
        row = {
            "model": name, **info, "encode_texts_per_sec": texts_per_sec, "best_C": grid.best_params_["C"],
            "cv_accuracy_mean": cv_mean, "cv_accuracy_std": cv_std,
            "val_accuracy": m["accuracy"], "val_accuracy_ci95": ci["accuracy"],
            "val_f1_macro": m["f1_macro"], "val_f1_macro_ci95": ci["f1_macro"],
            "val_per_class_f1": {k: v["f1-score"] for k, v in m["per_class"].items()},
            "seconds": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        preds[name] = y_pred
        log.info(f"    {info['params_millions']}M params, dim={info['embedding_dim']}, "
                 f"{texts_per_sec or 'cached'} texts/s | best C={row['best_C']}")
        log.info(f"    CV acc={cv_mean:.4f} +/- {cv_std:.4f} | val acc={m['accuracy']:.4f} {fmt_ci(ci['accuracy'])} "
                 f"| val macro-F1={m['f1_macro']:.4f}")
        append_result(cfg, {
            "phase": 4, "experiment": "Frozen embeddings + LogReg (model selection)", "model": name, "split": "val",
            "accuracy": round(m["accuracy"], 4), "accuracy_ci95": fmt_ci(ci["accuracy"]),
            "f1_macro": round(m["f1_macro"], 4), "f1_macro_ci95": fmt_ci(ci["f1_macro"]),
            "train_seconds": row["seconds"], "notes": f"cv_acc={cv_mean:.4f}+/-{cv_std:.4f}; C={row['best_C']}",
            "run_dir": str(run_dir),
        })

    if not rows:
        log.error("No candidate finished - check the errors above.")
        sys.exit(1)

    # Selection ---------------------------------------------------------------------------
    rows.sort(key=lambda r: r["cv_accuracy_mean"], reverse=True)
    best = rows[0]
    margin = cfg["model"]["selection_tie_margin"]
    within = [r for r in rows if best["cv_accuracy_mean"] - r["cv_accuracy_mean"] <= margin]
    chosen = min(within, key=lambda r: r["params_millions"])
    reason = ("highest mean CV accuracy" if chosen is best else
              f"within {margin * 100:.1f} pp of the best ({best['model']}) but smaller -> cheaper to fine-tune")

    significance = None
    if len(rows) > 1:
        runner_up = rows[1] if chosen is rows[0] else rows[0]
        significance = {"compared_with": runner_up["model"],
                        **mcnemar(y_val, preds[chosen["model"]], preds[runner_up["model"]])}

    save_chart(rows, run_dir / "model_comparison.png")
    selection = {"chosen_model": chosen["model"], "reason": reason, "rule": "max CV accuracy, tie-margin -> smaller",
                 "tie_margin": margin, "mcnemar_vs_runner_up_on_val": significance, "ranking": rows}
    save_json(selection, run_dir / "model_selection.json")
    save_json(selection, resolve_path(cfg["paths"]["output_dir"]) / "model_selection.json")

    log.info("=" * 70)
    log.info(f"{'model':42s} {'params':>7s} {'CV acc':>14s} {'val acc':>8s} {'val 95% CI':18s} {'val F1':>7s}")
    for r in rows:
        mark = " <== chosen" if r is chosen else ""
        log.info(f"{r['model']:42s} {r['params_millions']:6.0f}M {r['cv_accuracy_mean']:.4f}+/-{r['cv_accuracy_std']:.3f} "
                 f"{r['val_accuracy']:8.4f} {fmt_ci(r['val_accuracy_ci95']):18s} {r['val_f1_macro']:7.4f}{mark}")
    log.info(f"CHOSEN: {chosen['model']} - {reason}")
    if significance:
        verdict = "significant" if significance["p_value"] < 0.05 else "NOT significant (within noise)"
        log.info(f"McNemar vs {significance['compared_with']} on val: p={significance['p_value']:.3f} -> {verdict}")
    log.info(f"Next: set model.name: {chosen['model']} in configs/config.yaml, then run Phase 5.")
    log.info(f"PHASE 4 DONE. Table, chart and confusion matrices in {run_dir}")


if __name__ == "__main__":
    main()
