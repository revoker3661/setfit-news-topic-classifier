"""
Phase 8 - Final evaluation on the TEST set. Run this ONCE.

The first and only time the test set is unlocked (allow_test=True). Every model was trained
on the same train+val data in Phase 7 and nothing is tuned afterwards, so these numbers are
an unbiased estimate of performance on unseen news.

Reports, for SetFit and all baselines:
  - accuracy and macro-F1 with 95% bootstrap CI (1,000 test rows -> roughly +/-1.9 pp)
  - McNemar test: is SetFit significantly different from each baseline?
  - per-class precision / recall / F1, confusion matrices
  - SetFit calibration (ECE): are its confidence scores trustworthy?
  - error analysis: most frequent confusions, and the most CONFIDENT mistakes first
    (these are often label noise or genuinely ambiguous articles)

After a successful run a lock file is written; re-running only prints the stored results,
unless --rerun is given (which you should then disclose in the report).

Usage:
    python scripts/phase8_test_eval.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import load_split  # noqa: E402
from src.evaluation import (  # noqa: E402
    append_result, bootstrap_ci, compute_metrics, expected_calibration_error, fmt_ci, mcnemar,
    plot_confusion_matrix,
)
from src.train import predict_proba  # noqa: E402
from src.utils import get_device, get_logger, load_config, make_run_dir, resolve_path, save_json  # noqa: E402


def write_markdown(report: dict, path: Path) -> None:
    labels = report["labels"]
    lines = [f"# Test-set evaluation ({report['n_test']} examples, evaluated once on {report['evaluated_at']})", "",
             f"Final model: SetFit on `{report['model']}`, trained on {report['n_train']} examples (train + val).", "",
             "| Model | Accuracy [95% CI] | Macro-F1 [95% CI] | McNemar p vs SetFit |",
             "|---|---|---|---|"]
    for name, m in report["models"].items():
        p = report["mcnemar_vs_setfit"].get(name, {}).get("p_value")
        lines.append(f"| {name} | {m['accuracy']:.4f} {fmt_ci(m['ci95']['accuracy'])} | "
                     f"{m['f1_macro']:.4f} {fmt_ci(m['ci95']['f1_macro'])} | {'-' if p is None else f'{p:.4f}'} |")
    sm = report["models"]["SetFit"]
    lines += ["", "## SetFit per class", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for c in labels:
        pc = sm["per_class"][c]
        lines.append(f"| {c} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1-score']:.3f} | {int(pc['support'])} |")
    lines += ["", f"Calibration (ECE, 10 bins): {report['setfit_ece']:.4f}  ",
              f"Mean confidence: correct {report['confidence']['correct_mean']:.3f}, "
              f"wrong {report['confidence']['wrong_mean']:.3f}", "", "## Most frequent confusions (true -> predicted)", ""]
    lines += [f"- {c['true']} -> {c['predicted']}: {c['count']}" for c in report["top_confusions"]]
    lines += ["", "Misclassified examples: `errors_setfit_test.csv` (sorted by confidence, most confident first)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8: final test-set evaluation (run once)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--rerun", action="store_true", help="evaluate again even though it was already done")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed, labels = cfg["project"]["seed"], cfg["data"]["labels"]
    final_dir = resolve_path(cfg["paths"]["final_dir"])
    lock = final_dir / "TEST_EVALUATED.json"
    if lock.exists() and not args.rerun:
        prev = json.loads(lock.read_text(encoding="utf-8"))
        print(f"The test set was already evaluated on {prev['evaluated_at']} (report: {prev['report']}).")
        for name, acc in prev["accuracy"].items():
            print(f"  {name:28s} test accuracy {acc:.4f}")
        print("Not re-running: repeated test evaluation turns the test set into a tuning set. Use --rerun to override.")
        return
    if not (final_dir / "setfit_model").exists():
        sys.exit(f"No final model in {final_dir} - run Phase 7 first.")

    run_dir = make_run_dir("phase8_test_eval", cfg)
    log = get_logger("phase8", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")
    info = json.loads((final_dir / "final_info.json").read_text(encoding="utf-8"))

    test = load_split(cfg, "test", allow_test=True)          # <- the only place this is allowed
    y = test["label"].to_numpy()
    log.info(f"TEST SET UNLOCKED: {len(test)} rows | {test['label_name'].value_counts().to_dict()}")

    # Predictions -------------------------------------------------------------------------
    from setfit import SetFitModel
    setfit_model = SetFitModel.from_pretrained(str(final_dir / "setfit_model"), device=get_device())
    probs = predict_proba(setfit_model, test["text"])
    preds = {"SetFit": probs.argmax(axis=1)}

    from src.embeddings import encode, unload_model
    probe = joblib.load(final_dir / "frozen_probe.joblib")
    x_test = encode(cfg, probe["model_name"], test["text"].tolist(), "test", log,
                    cfg["baselines"]["embedding_probe"]["encode_batch_size"])
    unload_model(probe["model_name"])
    preds["Frozen embeddings + LogReg"] = probe["clf"].predict(x_test)
    preds["TF-IDF + LogReg"] = joblib.load(final_dir / "tfidf.joblib").predict(test["text"])
    preds["Majority class"] = np.full(len(test), info["majority_label"])

    # Metrics -----------------------------------------------------------------------------
    models = {}
    for name, p in preds.items():
        m = compute_metrics(y, p, labels)
        m["ci95"] = bootstrap_ci(y, p, cfg["eval"]["bootstrap_samples"], seed)
        models[name] = m
        slug = name.lower().replace(" + ", "_").replace(" ", "_").replace("-", "")
        plot_confusion_matrix(m["confusion_matrix"], labels, run_dir / f"cm_test_{slug}.png", f"{name} (TEST)")
        append_result(cfg, {
            "phase": 8, "experiment": f"FINAL {name}", "model": info["model"] if "mbedding" in name or name == "SetFit" else "-",
            "split": "test", "accuracy": round(m["accuracy"], 4), "accuracy_ci95": fmt_ci(m["ci95"]["accuracy"]),
            "f1_macro": round(m["f1_macro"], 4), "f1_macro_ci95": fmt_ci(m["ci95"]["f1_macro"]),
            "notes": "trained on train+val, evaluated once", "run_dir": str(run_dir)})
        log.info(f"[{name:28s}] test acc={m['accuracy']:.4f} {fmt_ci(m['ci95']['accuracy'])} | "
                 f"macro-F1={m['f1_macro']:.4f} {fmt_ci(m['ci95']['f1_macro'])}")

    sig = {name: mcnemar(y, preds["SetFit"], p) for name, p in preds.items() if name != "SetFit"}
    for name, s in sig.items():
        log.info(f"McNemar SetFit vs {name}: SetFit-only-correct={s['only_first_correct']}, "
                 f"other-only-correct={s['only_second_correct']}, p={s['p_value']:.4f}")

    # SetFit calibration + error analysis --------------------------------------------------
    conf = probs.max(axis=1)
    correct = preds["SetFit"] == y
    ece = expected_calibration_error(probs, y)
    cm = np.array(models["SetFit"]["confusion_matrix"])
    confusions = sorted(({"true": labels[i], "predicted": labels[j], "count": int(cm[i, j])}
                         for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j] > 0),
                        key=lambda c: c["count"], reverse=True)[:6]
    order = np.argsort(-probs, axis=1)
    pred_df = pd.DataFrame({
        "id": test["id"], "text": test["text"], "true": test["label_name"],
        "predicted": [labels[i] for i in preds["SetFit"]], "confidence": conf.round(4),
        "second_choice": [labels[i] for i in order[:, 1]],
        **{f"p_{lab}": probs[:, k].round(4) for k, lab in enumerate(labels)},
    })
    pred_df.to_csv(run_dir / "test_predictions_setfit.csv", index=False, encoding="utf-8")
    pred_df[~correct].sort_values("confidence", ascending=False).to_csv(
        run_dir / "errors_setfit_test.csv", index=False, encoding="utf-8")

    report = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"), "n_test": len(test),
        "n_train": info["n_train"], "model": info["model"], "labels": labels, "models": models,
        "mcnemar_vs_setfit": sig, "setfit_ece": ece,
        "confidence": {"correct_mean": float(conf[correct].mean()),
                       "wrong_mean": float(conf[~correct].mean()) if (~correct).any() else None},
        "top_confusions": confusions, "final_info": info,
    }
    save_json(report, run_dir / "test_report.json")
    save_json(report, final_dir / "test_report.json")
    write_markdown(report, run_dir / "test_report.md")
    write_markdown(report, final_dir / "test_report.md")
    pred_df.to_csv(final_dir / "test_predictions_setfit.csv", index=False, encoding="utf-8")
    save_json({"evaluated_at": report["evaluated_at"], "report": str(final_dir / "test_report.md"),
               "accuracy": {n: m["accuracy"] for n, m in models.items()}}, lock)

    log.info(f"SetFit calibration ECE={ece:.4f} | mean confidence correct={report['confidence']['correct_mean']:.3f} "
             f"wrong={report['confidence']['wrong_mean']}")
    log.info("Top confusions: " + "; ".join(f"{c['true']}->{c['predicted']}={c['count']}" for c in confusions))
    log.info("=" * 70)
    log.info(f"PHASE 8 DONE. Report: {final_dir / 'test_report.md'} | test set is now marked as evaluated.")


if __name__ == "__main__":
    main()
