# SetFit News Topic Classifier (AG News)

Contrastive fine-tuning of sentence embeddings with **SetFit** to classify news articles into
**World, Sports, Business and Sci/Tech** - built as a complete, professional ML pipeline:
data audit, validation split, baselines, model selection, training, compute-aware hyperparameter
tuning, a one-time test evaluation, packaging and a Streamlit UI.

## Results (1,000 held-out test articles, evaluated once)

| Model | Test accuracy [95% CI] | Macro-F1 | McNemar p vs SetFit |
|---|---|---|---|
| **SetFit (thenlper/gte-base)** | **0.909** [0.891, 0.927] | 0.909 | - |
| Frozen gte-base + LogReg | 0.901 [0.883, 0.921] | 0.901 | 0.36 |
| TF-IDF + LogReg | 0.884 [0.864, 0.904] | 0.884 | 0.009 |
| Majority class | 0.250 | 0.100 | - |

Trained on 4,000 articles (train + validation). SetFit is significantly better than TF-IDF; most
remaining errors are Business vs Sci/Tech articles.

## Repository

| Path | What |
|---|---|
| `setfit_finetuning_guide.ipynb` | Step-by-step guide notebook (Colab T4): every step explained, code inline, all results saved |
| `setfit_agnews_colab.ipynb` | Colab notebook that runs the script pipeline (Phases 0-9), resumable from Google Drive |
| `scripts/phase0..phase9_*.py` | The pipeline, one script per phase |
| `src/` | Shared code: cleaning, data loading, training, evaluation, inference |
| `configs/config.yaml` | All settings in one place |
| `streamlit_app.py` | Web UI: classify one article or a CSV batch, view test results and plots |
| `news_today_2026-12-03.csv` | 10 recent headlines to try the batch feature |

## Pipeline

| Phase | Step |
|---|---|
| 0 | Environment and reproducibility check |
| 1 | Data cleaning and audit (encoding repair, duplicates, label conflicts, leakage) |
| 2 | Stratified train / validation split (3,400 / 600), test set locked |
| 3 | Baselines: majority class, TF-IDF + LogReg, frozen embeddings + LogReg |
| 4 | Embedding model selection by 5-fold CV (5 candidates -> gte-base) |
| 5 | SetFit training: contrastive fine-tuning + logistic-regression head |
| 6 | Optuna tuning on a time budget, multi-seed check, learning curve |
| 7 | Final model on train + validation |
| 8 | Test evaluation (once): CIs, McNemar tests, calibration, error analysis |
| 9 | Packaging, model card, consistency check |

## Run

**Training:** open `setfit_finetuning_guide.ipynb` (or `setfit_agnews_colab.ipynb`) in Google Colab
with a T4 GPU and run all cells.

**Locally:**
```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
python scripts/phase0_check_env.py                  # then phase1 ... phase9
```

**UI** (needs a trained model in `deploy/model`, `outputs/final/setfit_model` or `results/models/setfit_final`):
```bash
pip install streamlit
streamlit run streamlit_app.py
```

Trained models are not stored in this repository (GitHub file-size limit); the notebooks recreate them.
