"""
Phase 9 - Package the final model for use and for the Hugging Face demo.

Creates deploy/ (config.paths.deploy_dir):
    model/              the final SetFit model (copied from outputs/final/setfit_model)
    preprocessing.py    the exact cleaning code used in training (demo input is cleaned the same way)
    app.py              Gradio demo  ->  cd deploy && python app.py
    requirements.txt    for a Hugging Face Space
    README.md           model card: data, method, test results with CIs, limitations

Then runs two checks:
  1. Consistency: the packaged model + raw (uncleaned) test text through NewsClassifier must
     reproduce the Phase 8 predictions -> proves the deployed pipeline is the evaluated one.
  2. Smoke predictions + latency on a few hand-written headlines.

Optional: --push-to-hub <user/repo> uploads the model (needs `huggingface-cli login` first).

Usage:
    python scripts/phase9_package.py
    python scripts/phase9_package.py --push-to-hub your-name/agnews-setfit-gte-base
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data import load_split  # noqa: E402
from src.utils import get_logger, load_config, make_run_dir, resolve_path, save_json  # noqa: E402

APP_PY = '''"""Gradio demo: AG News topic classifier (SetFit). Run: python app.py"""
import gradio as gr
from setfit import SetFitModel

from preprocessing import clean_text

STRIP_SOURCE_TAGS = {strip}
model = SetFitModel.from_pretrained("model")
LABELS = list(model.labels)


def classify(text: str) -> dict:
    cleaned = clean_text(text or "", strip_source_tags=STRIP_SOURCE_TAGS)
    if not cleaned:
        return {{}}
    probs = model.predict_proba([cleaned], as_numpy=True)[0]
    return {{label: float(p) for label, p in zip(LABELS, probs)}}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=4, label="News headline + short description"),
    outputs=gr.Label(num_top_classes=len(LABELS), label="Predicted topic"),
    examples=[
        ["Fed raises interest rates again. The central bank lifted its benchmark rate by a quarter point to curb inflation."],
        ["Striker scores twice as United beat Chelsea. A late double secured a 2-1 win in the Premier League on Sunday."],
        ["New chip doubles battery life of smartphones. The processor uses a 3nm process and an AI accelerator."],
        ["Peace talks resume in Geneva. Delegations from both countries met under UN mediation to discuss a ceasefire."],
    ],
    title="News topic classifier - SetFit ({model_short})",
    description="Classifies news into World, Sports, Business or Sci/Tech. "
                "Contrastively fine-tuned sentence embeddings (SetFit) + logistic regression head. "
                "Test accuracy: {acc:.1%} on 1,000 held-out AG News articles.",
)

if __name__ == "__main__":
    demo.launch()
'''


def model_card(cfg: dict, report: dict, info: dict, best: dict | None) -> str:
    m = report["models"]
    sf = m["SetFit"]
    rows = "\n".join(
        f"| {name} | {v['accuracy']:.4f} [{v['ci95']['accuracy'][0]:.4f}, {v['ci95']['accuracy'][1]:.4f}] | "
        f"{v['f1_macro']:.4f} | {report['mcnemar_vs_setfit'].get(name, {}).get('p_value', float('nan')):.4f} |"
        if name != "SetFit" else
        f"| **SetFit (this model)** | **{v['accuracy']:.4f}** [{v['ci95']['accuracy'][0]:.4f}, {v['ci95']['accuracy'][1]:.4f}] | "
        f"**{v['f1_macro']:.4f}** | - |"
        for name, v in m.items())
    per_class = "\n".join(f"| {c} | {sf['per_class'][c]['precision']:.3f} | {sf['per_class'][c]['recall']:.3f} | "
                          f"{sf['per_class'][c]['f1-score']:.3f} |" for c in report["labels"])
    p = info["setfit_params"]
    tuned = (f"Tuned with Optuna on the validation split; mean validation accuracy "
             f"{best['val_accuracy_mean']:.4f} over {len(best.get('per_seed', [])) or 1} seed(s)." if best else
             "Default hyperparameters (no tuning run).")
    return f"""---
library_name: setfit
pipeline_tag: text-classification
base_model: {info['model']}
tags: [setfit, sentence-transformers, text-classification, contrastive-learning, ag-news]
metrics: [accuracy, f1]
---

# News topic classifier - SetFit on `{info['model']}`

Classifies a news headline + description into **{', '.join(report['labels'])}**.

## Method
SetFit, two stages:
1. **Contrastive fine-tuning** of the sentence-embedding model `{info['model']}`: pairs of
   training texts with the same topic are pulled together, different topics pushed apart
   (CosineSimilarityLoss).
2. **Logistic-regression head** trained on the fine-tuned embeddings.

The embedding model was selected among 5 candidates by 5-fold cross-validation of a frozen-embedding
probe (Phase 4). {tuned}

| Hyperparameter | Value |
|---|---|
| body learning rate | {p['body_learning_rate']} |
| batch size (pairs) | {p['batch_size']} |
| training steps | {info['max_steps_trained']} |
| head C | {p['head_C']} |
| max sequence length | {info['max_seq_length']} tokens |
| seed | {info['seed']} |

## Data
Balanced 4-class subset of AG News: {info['n_train']} training examples (train + validation),
1,000 held-out test examples (250 per class). Text = title + description, with HTML-entity / encoding
artifacts repaired (`preprocessing.py`); no lowercasing or stopword removal.

## Test results (1,000 examples, evaluated once)
| Model | Accuracy [95% CI] | Macro-F1 | McNemar p vs SetFit |
|---|---|---|---|
{rows}

Per class (SetFit):

| Class | Precision | Recall | F1 |
|---|---|---|---|
{per_class}

Calibration: expected calibration error {report['setfit_ece']:.4f}. Most frequent confusion:
{report['top_confusions'][0]['true']} -> {report['top_confusions'][0]['predicted']} ({report['top_confusions'][0]['count']} cases).

## Usage
```python
from setfit import SetFitModel
from preprocessing import clean_text

model = SetFitModel.from_pretrained("model")          # or the Hub repo id
print(model.predict([clean_text("Apple unveils new iPhone with faster chip.")]))
```

## Limitations
- Trained on 2004-era English news (AG News); topics, names and writing style of current news differ.
- Only four coarse topics; articles spanning two (e.g. tech companies' earnings: Business vs Sci/Tech)
  are the main error source.
- Confidence intervals are wide-ish (1,000 test rows): differences under ~2 points are not meaningful.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9: package model, model card, demo")
    parser.add_argument("--config", default=None)
    parser.add_argument("--push-to-hub", default=None, metavar="USER/REPO")
    args = parser.parse_args()

    cfg = load_config(args.config)
    final_dir, deploy = resolve_path(cfg["paths"]["final_dir"]), resolve_path(cfg["paths"]["deploy_dir"])
    out = resolve_path(cfg["paths"]["output_dir"])
    if not (final_dir / "test_report.json").exists():
        sys.exit("No test report - run Phase 8 first (the model card needs the final test numbers).")
    run_dir = make_run_dir("phase9_package", cfg)
    log = get_logger("phase9", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")

    report = json.loads((final_dir / "test_report.json").read_text(encoding="utf-8"))
    info = json.loads((final_dir / "final_info.json").read_text(encoding="utf-8"))
    best = json.loads((out / "best_params.json").read_text(encoding="utf-8")) if (out / "best_params.json").exists() else None

    # Build deploy/ -----------------------------------------------------------------------
    deploy.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(deploy / "model", ignore_errors=True)
    shutil.copytree(final_dir / "setfit_model", deploy / "model")
    shutil.copy(PROJECT_ROOT / "src" / "preprocessing.py", deploy / "preprocessing.py")
    (deploy / "app.py").write_text(APP_PY.format(
        strip=info["strip_source_tags"], model_short=info["model"].split("/")[-1],
        acc=report["models"]["SetFit"]["accuracy"]), encoding="utf-8")
    (deploy / "requirements.txt").write_text(
        "setfit>=1.1\nsentence-transformers>=3.0\ntransformers>=4.41,<5\ngradio>=4.0\n", encoding="utf-8")
    (deploy / "README.md").write_text(model_card(cfg, report, info, best), encoding="utf-8")
    log.info(f"deploy package written to {deploy}: model/, preprocessing.py, app.py, requirements.txt, README.md")

    # 1. Consistency check: raw text through the deployed pipeline == Phase 8 predictions --
    from src.inference import NewsClassifier
    clf = NewsClassifier(deploy / "model", strip_source_tags=info["strip_source_tags"])
    test = load_split(cfg, "test", allow_test=True)   # already evaluated in Phase 8; used only for this check
    phase8 = pd.read_csv(final_dir / "test_predictions_setfit.csv")
    sample = test.merge(phase8[["id", "predicted"]], on="id").head(200)
    deployed = [r["label"] for r in clf.predict(sample["text_raw"].tolist())]
    agree = float((pd.Series(deployed) == sample["predicted"].reset_index(drop=True)).mean())
    (log.info if agree == 1.0 else log.warning)(
        f"[check] deployed pipeline on RAW test text reproduces Phase 8 predictions: {agree:.1%} of {len(sample)}")

    # 2. Smoke predictions + latency ------------------------------------------------------
    examples = [
        "Oil prices jump as OPEC cuts output. Crude rose 4% after producers agreed to reduce supply.",
        "Federer wins fifth title at Wimbledon. The Swiss beat Roddick in straight sets on Sunday.",
        "Scientists unveil faster quantum processor. The new chip performs calculations in seconds.",
        "UN Security Council meets over border clashes. Diplomats called for an immediate ceasefire.",
    ]
    clf.predict(examples[:1])   # warm-up
    t0 = time.perf_counter()
    results = clf.predict(examples)
    ms = (time.perf_counter() - t0) / len(examples) * 1000
    for text, r in zip(examples, results):
        log.info(f"[demo] {r['label']:9s} ({r['confidence']:.2f})  {text[:70]}")
    log.info(f"[demo] latency ~{ms:.1f} ms per text (batch of {len(examples)})")
    save_json({"consistency_agreement": agree, "latency_ms_per_text": ms, "examples": results}, run_dir / "package_checks.json")

    if args.push_to_hub:
        clf.model.push_to_hub(args.push_to_hub)
        log.info(f"Model pushed to https://huggingface.co/{args.push_to_hub}")

    log.info("=" * 70)
    log.info(f"PHASE 9 DONE. Demo: cd {deploy} && python app.py   (needs: pip install gradio)")


if __name__ == "__main__":
    main()
