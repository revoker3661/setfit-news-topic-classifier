"""
Phase 7 - Train the FINAL models on train + validation (all 4,000 labelled examples).

All decisions are already fixed (model in Phase 4, hyperparameters in Phase 6), so the 600
validation rows are now only extra training data - nothing is tuned here.

  SetFit       best config from outputs/best_params.json. With no validation set left to pick a
               checkpoint, it trains exactly `final_max_steps` (= median best-checkpoint step
               found across seeds in Phase 6).
  Baselines    TF-IDF + LogReg and frozen embeddings + LogReg are ALSO refit on train + val
               (their C / n-grams chosen by 5-fold CV inside that data), so the test comparison
               in Phase 8 is fair: every model sees exactly the same training data.

Output: outputs/final/ (setfit_model/, tfidf.joblib, frozen_probe.joblib, final_info.json).
Refuses to overwrite a final model that was already evaluated on test (Phase 8 lock).

Usage:
    python scripts/phase7_final_model.py
    python scripts/phase7_final_model.py --use-config-defaults    # if Phase 6 was skipped
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.data import load_split  # noqa: E402
from src.train import TUNABLE, train_setfit  # noqa: E402
from src.utils import get_logger, load_config, make_run_dir, resolve_path, save_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: final models on train + val")
    parser.add_argument("--config", default=None)
    parser.add_argument("--use-config-defaults", action="store_true", help="ignore best_params.json")
    parser.add_argument("--force", action="store_true", help="overwrite an existing final model")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed, b = cfg["project"]["seed"], cfg["baselines"]
    out, final_dir = resolve_path(cfg["paths"]["output_dir"]), resolve_path(cfg["paths"]["final_dir"])
    if (final_dir / "TEST_EVALUATED.json").exists() and not args.force:
        sys.exit(f"{final_dir} was already evaluated on the test set. Retraining after seeing test results "
                 "would make the test score biased. Use --force only if you accept that.")

    run_dir = make_run_dir("phase7_final_model", cfg)
    log = get_logger("phase7", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    best_path = out / "best_params.json"
    if best_path.exists() and not args.use_config_defaults:
        best = json.loads(best_path.read_text(encoding="utf-8"))
        if best.get("model") not in (None, cfg["model"]["name"]):
            sys.exit(f"best_params.json was tuned for {best['model']}, config uses {cfg['model']['name']}")
        params, steps, source = best["setfit_params"], int(best["final_max_steps"]), "Phase 6 best_params.json"
    elif args.use_config_defaults:
        params = {k: cfg["setfit"][k] for k in TUNABLE}
        steps, source = int(params["max_steps"]), "config defaults (Phase 6 skipped)"
    else:
        sys.exit("outputs/best_params.json not found - run Phase 6, or pass --use-config-defaults")

    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    full = pd.concat([train, val], ignore_index=True)
    log.info(f"Final training data = train {len(train)} + val {len(val)} = {len(full)} rows | "
             f"classes {full['label_name'].value_counts().to_dict()}")
    log.info(f"SetFit params from {source}: {params} | training exactly {steps} steps (no validation left)")

    final_dir.mkdir(parents=True, exist_ok=True)

    # SetFit ------------------------------------------------------------------------------
    model, info = train_setfit(cfg, full, None, seed, run_dir, {**params, "max_steps": steps}, log)
    model_dir = final_dir / "setfit_model"
    shutil.rmtree(model_dir, ignore_errors=True)
    model.save_pretrained(str(model_dir))
    log.info(f"[SetFit] trained in {info['train_seconds'] / 60:.1f} min -> {model_dir}")
    del model

    # Baselines refit on the same data ----------------------------------------------------
    cv = StratifiedKFold(n_splits=b["cv_folds"], shuffle=True, random_state=seed)
    tfidf = GridSearchCV(
        Pipeline([("tfidf", TfidfVectorizer(min_df=b["tfidf"]["min_df"], sublinear_tf=True)),
                  ("clf", LogisticRegression(max_iter=5000, random_state=seed))]),
        {"tfidf__ngram_range": [tuple(r) for r in b["tfidf"]["ngram_range"]], "clf__C": b["tfidf"]["C"]},
        cv=cv, scoring="accuracy", n_jobs=-1).fit(full["text"], full["label"])
    joblib.dump(tfidf.best_estimator_, final_dir / "tfidf.joblib")
    log.info(f"[TF-IDF] best {tfidf.best_params_} (CV acc {tfidf.best_score_:.4f}) -> tfidf.joblib")

    from src.embeddings import encode, unload_model
    ep = b["embedding_probe"]
    x_full = encode(cfg, cfg["model"]["name"], full["text"].tolist(), "trainval", log, ep["encode_batch_size"])
    unload_model(cfg["model"]["name"])
    probe = GridSearchCV(LogisticRegression(max_iter=5000, random_state=seed), {"C": ep["C"]},
                         cv=cv, scoring="accuracy", n_jobs=-1).fit(x_full, full["label"])
    joblib.dump({"model_name": cfg["model"]["name"], "clf": probe.best_estimator_}, final_dir / "frozen_probe.joblib")
    log.info(f"[Frozen probe] best C={probe.best_params_['C']} (CV acc {probe.best_score_:.4f}) -> frozen_probe.joblib")

    split_manifest = resolve_path(cfg["paths"]["splits_dir"]) / "split_manifest.json"
    final_info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": cfg["model"]["name"], "seed": seed, "params_source": source,
        "setfit_params": params, "max_steps_trained": steps, "use_amp": info["use_amp"],
        "train_seconds": info["train_seconds"], "n_train": len(full),
        "class_counts": full["label_name"].value_counts().to_dict(),
        "majority_label": int(full["label"].mode().iloc[0]),
        "tfidf_best_params": {k: str(v) for k, v in tfidf.best_params_.items()},
        "frozen_probe_best_C": probe.best_params_["C"],
        "splits": json.loads(split_manifest.read_text(encoding="utf-8"))["files"] if split_manifest.exists() else None,
        "labels": cfg["data"]["labels"], "max_seq_length": cfg["model"]["max_seq_length"],
        "strip_source_tags": cfg["preprocessing"]["strip_source_tags"],
    }
    save_json(final_info, final_dir / "final_info.json")
    shutil.copy(run_dir / "config.yaml", final_dir / "config.yaml")

    log.info("=" * 70)
    log.info(f"PHASE 7 DONE. Final models in {final_dir}. Next: Phase 8 evaluates them on the test set ONCE.")


if __name__ == "__main__":
    main()
