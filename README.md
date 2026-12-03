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

### Option 1 - Google Colab (recommended)
Use the new guide notebook **`setfit_finetuning_guide.ipynb`**: open it in Google Colab, select
`Runtime -> Change runtime type -> T4 GPU` and run all cells (about 40-50 min). Every step is explained,
and all results, plots and trained models are saved to Google Drive.

### Option 2 - your own laptop / PC with a GPU
If your machine has a GPU, you can train locally instead. **No code changes are needed** to switch between
GPUs: `get_device()` in `src/utils.py` picks the device automatically, in this order:

| Device | Hardware | Notes |
|---|---|---|
| `cuda` | NVIDIA GPU (Windows / Linux) | fastest; fp16 mixed precision is switched on automatically (`setfit.use_amp: auto`) |
| `xpu` | Intel GPU - Arc, Core Ultra (Windows / Linux) | full precision; works, slower than NVIDIA |
| `mps` | Apple Silicon - M1/M2/M3/M4 (macOS) | full precision |
| `cpu` | anything else | works, but training is very slow - use Colab instead |

The only thing that differs per machine is **which PyTorch build you install** (step 2 below).
Python 3.10-3.12 recommended.

**Step 1 - get the code and the data**

Open a terminal (Windows: PowerShell, macOS: Terminal) in the folder where you keep your projects, e.g. `Downloads`:
```bash
# 1. download the code - creates the project folder "setfit-news-topic-classifier"
git clone https://github.com/revoker3661/setfit-news-topic-classifier.git

# 2. go INTO the project folder. Every later command (data, venv, phases) is run from here.
cd setfit-news-topic-classifier

# 3. download the dataset - run it from the project folder, NOT from somewhere else.
#    It creates the sub-folder "ag-news-topic-classification-processed" right inside the project,
#    which is exactly where the code looks for it (configs/config.yaml -> paths.data_dir).
git clone https://huggingface.co/datasets/Thisisruiii/ag-news-topic-classification-processed
```
You do **not** need to `cd` into the data folder - `git clone` creates it for you and you stay in the project folder.
Afterwards the project must look like this:
```
setfit-news-topic-classifier/          <- you are here (the "project folder")
  ag-news-topic-classification-processed/
    train_small.csv                    <- 4,000 training articles
    test_small.csv                     <- 1,000 test articles
  configs/  scripts/  src/  ...
  README.md
```
Check it (should list both CSV files):
```bash
ls ag-news-topic-classification-processed        # Windows PowerShell and macOS/Linux
```
If you ever end up in the wrong folder, `cd ..` goes one level up; run `pwd` to see where you are.
The project folder is the one that contains `README.md` and the `scripts` folder.

*If `git clone` of the dataset fails* (no git, or the CSV files are only a few lines of text - an unfinished
Git LFS download), download it with Python instead. Run this **after Step 2** (it needs the installed
libraries), from the project folder:
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Thisisruiii/ag-news-topic-classification-processed', repo_type='dataset', local_dir='ag-news-topic-classification-processed')"
```

**Step 2 - create the environment and install PyTorch for your hardware**

Still in the **project folder** (the same terminal as Step 1). The virtual environment `.venv` is created inside
the project folder and keeps this project's libraries separate from the rest of your computer. After activating it,
your prompt starts with `(.venv)` - every later command must be run in a terminal where `(.venv)` is shown.
When you open a new terminal later, `cd` into the project folder and activate it again (only the activate line).

*Windows (PowerShell)*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# pick ONE PyTorch build:
pip install torch --index-url https://download.pytorch.org/whl/cu124   # NVIDIA GPU (CUDA)
pip install torch --index-url https://download.pytorch.org/whl/xpu     # Intel GPU (XPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu     # no GPU
pip install -r requirements.txt
```
If PowerShell blocks `Activate.ps1`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

*macOS (Terminal)*
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch                     # Apple Silicon: includes MPS GPU support; Intel Mac: CPU only
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1  # lets the few operations MPS does not support run on the CPU
```
On an Intel Mac there is no usable GPU for PyTorch - use Colab for training.

*Linux*: same as macOS, but install the CUDA build for an NVIDIA GPU
(`pip install torch --index-url https://download.pytorch.org/whl/cu124`).

**Step 3 - check which device will be used**
```bash
python scripts/phase0_check_env.py
```
The report shows the device. It must say `cuda`, `xpu` or `mps` if you want GPU training. If it says `cpu`
although you have a GPU, the CPU-only PyTorch build is installed - reinstall the right one from step 2.

**Step 4 - run the phases in order**, one command each (see the next section).

#### Forcing a device (optional)
- **Use the CPU even though a GPU is present** - hide the GPU before running a phase:
  ```powershell
  # Windows PowerShell
  $env:CUDA_VISIBLE_DEVICES = ""                 # hides an NVIDIA GPU
  $env:ONEAPI_DEVICE_SELECTOR = "!level_zero:*"  # hides an Intel GPU
  ```
  ```bash
  # macOS / Linux
  export CUDA_VISIBLE_DEVICES=""
  ```
  (On a Mac the MPS GPU cannot be hidden this way; just use it - it is the faster option anyway.)
- **Turn mixed precision off on NVIDIA** (e.g. if you see NaN losses): set `use_amp: false` under `setfit:`
  in `configs/config.yaml`.
- **Memory errors on a small GPU**: lower `setfit.batch_size` (e.g. 8) in `configs/config.yaml`.
- To undo a forced device, close the terminal (or remove the variables) and open a new one.

## Phase by phase: what to run and what to expect

Every run writes a folder `outputs/<timestamp>_<phase>/` with its log, plots and metrics, and adds its scores to
`outputs/results.csv` (the leaderboard). Times are for a Colab T4 GPU; the numbers are from the reference run
(yours will be very close, not identical).

| Phase | Command | What you should see |
|---|---|---|
| 0 | `python scripts/phase0_check_env.py` | `PHASE 0 PASSED` with the device (`cuda` / `xpu` / `mps`), library versions, data schema check and a tiny training run done twice with the same result. Use `--skip-smoke` to skip the mini training. ~1 min |
| 1 | `python scripts/phase1_prepare_data.py` | ~2,100 train texts repaired (`#39;` -> `'`, `quot;` -> `"` ...), 0 duplicates / label conflicts / train-test leakage, ~0.2% of texts longer than 128 tokens. Writes `data/processed/` + `token_lengths.png`. < 1 min |
| 2 | `python scripts/phase2_split.py` | `train=3400, val=600` (850 / 150 per class), `[PASS] no overlap between train / val / test`. Writes `data/splits/`. The split is frozen: running it again says `unchanged (reproducible)`. Seconds |
| 3 | `python scripts/phase3_baselines.py` | Validation accuracy: majority class **0.25**, TF-IDF + LogReg **~0.89**, frozen embeddings + LogReg **~0.90**, plus confusion matrices. ~2 min |
| 4 | `python scripts/phase4_select_model.py` | 5 embedding models ranked by 5-fold CV, `CHOSEN: thenlper/gte-base` (CV ~0.903), McNemar test vs the runner-up (top models are statistically tied), `model_comparison.png`. ~5 min (models are downloaded once) |
| 5 | `python scripts/phase5_train_setfit.py` | Contrastive training log (`precision=fp16` on NVIDIA), validation loss every 250 steps, best checkpoint step, then SetFit **validation accuracy ~0.91** and the gain over the same model frozen. `training_curve.png`, model saved in the run folder. ~4 min |
| 6 | `python scripts/phase6_tune.py` | Optuna trials with validation accuracy each, then a seed check: `WINNER {...} val acc ~0.91 +/- 0.02 | Phase 7 will train N steps`, learning curve (8 / 16 / 64 / all examples per class). Writes `outputs/best_params.json`. ~15-25 min (time-budgeted, resumable) |
| 7 | `python scripts/phase7_final_model.py` | Final SetFit model trained on train + val (4,000 articles) with the best settings, TF-IDF and frozen baselines refit on the same data. Writes `outputs/final/`. ~5 min |
| 8 | `python scripts/phase8_test_eval.py` | **The one-time test evaluation**: SetFit **~0.909** test accuracy [95% CI ~0.89-0.93], frozen ~0.90, TF-IDF ~0.88, McNemar p-values, calibration (ECE ~0.05), top confusions (Business <-> Sci/Tech). Writes `outputs/final/test_report.md` and locks the test set (re-running only shows the stored result). ~1 min |
| 9 | `python scripts/phase9_package.py` | Builds `deploy/` (model, model card `README.md`, demo app), `reproduces Phase 8 predictions: 100.0%` (packaged model reproduces the Phase 8 predictions), example predictions and latency. ~1 min |

After Phase 9, start the UI (next section). If a phase stops with an error, the message says what is missing
(usually: an earlier phase was not run yet).

**UI** (needs a trained model in `deploy/model`, `outputs/final/setfit_model` or `results/models/setfit_final`):
```bash
pip install streamlit
streamlit run streamlit_app.py
```

Trained models are not stored in this repository (GitHub file-size limit); the notebooks recreate them.
