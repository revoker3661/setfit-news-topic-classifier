"""Metrics, confidence intervals, plots and the experiment results table (shared by all phases)."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.utils import resolve_path

RESULTS_FIELDS = ["timestamp", "phase", "experiment", "model", "split", "accuracy", "accuracy_ci95",
                  "f1_macro", "f1_macro_ci95", "train_seconds", "notes", "run_dir"]


def compute_metrics(y_true, y_pred, label_names: list[str]) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ids = list(range(len(label_names)))
    report = classification_report(y_true, y_pred, labels=ids, target_names=label_names,
                                   output_dict=True, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=ids, zero_division=0)),
        "per_class": {name: {k: round(float(v), 4) for k, v in report[name].items()} for name in label_names},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def bootstrap_ci(y_true, y_pred, n_samples: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """95% bootstrap confidence intervals for accuracy and macro-F1 (resampling evaluation rows)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s = np.empty(n_samples), np.empty(n_samples)
    for i in range(n_samples):
        idx = rng.integers(0, n, n)
        accs[i] = (y_true[idx] == y_pred[idx]).mean()
        f1s[i] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"accuracy": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
            "f1_macro": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))]}


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test: do two models make significantly different errors on the same rows?"""
    y, pred_a, pred_b = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b)
    a_ok, b_ok = pred_a == y, pred_b == y
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b, 0.5).pvalue
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": float(p)}


def expected_calibration_error(probs, y, n_bins: int = 10) -> float:
    """ECE: average gap between confidence and actual accuracy (0 = perfectly calibrated)."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def plot_confusion_matrix(cm, label_names: list[str], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(label_names)), label_names, rotation=30, ha="right")
    ax.set_yticks(range(len(label_names)), label_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_errors(df, y_pred, label_names: list[str], path: Path) -> int:
    """Write misclassified rows (for error analysis) and return how many there were."""
    out = df[["id", "text", "label_name"]].copy()
    out["predicted"] = [label_names[i] for i in y_pred]
    out = out[out["label_name"] != out["predicted"]]
    out.to_csv(path, index=False, encoding="utf-8")
    return len(out)


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def append_result(cfg: dict, row: dict) -> None:
    """Append one line to outputs/results.csv - the running leaderboard across all phases."""
    path = resolve_path(cfg["paths"]["output_dir"]) / "results.csv"
    new_file = not path.exists()
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **row}
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)
