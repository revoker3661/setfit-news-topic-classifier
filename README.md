# SetFit News Topic Classifier (AG News)

Classifies news articles into **World, Sports, Business, Sci/Tech** using **SetFit**
(contrastive fine-tuning of sentence embeddings + a logistic-regression head).

## Results (1,000 test articles)

| Model | Test accuracy [95% CI] | Macro-F1 |
|---|---|---|
| **SetFit (thenlper/gte-base)** | **0.909** [0.891, 0.927] | 0.909 |
| Frozen gte-base + LogReg | 0.901 [0.883, 0.921] | 0.901 |
| TF-IDF + LogReg | 0.884 [0.864, 0.904] | 0.884 |
| Majority class | 0.250 | 0.100 |

## What is in this repo

| File / folder | What |
|---|---|
| `setfit_finetuning_guide.ipynb` | **Main notebook** - the whole project step by step (for Google Colab) |
| `setfit_agnews_colab.ipynb` | Same pipeline, runs the scripts |
| `scripts/` | One script per phase (phase0 ... phase9) |
| `src/` | Shared code |
| `configs/config.yaml` | All settings |
| `streamlit_app.py` | Web app to try the model |

---

## Option 1 - Google Colab (easiest)

1. Open `setfit_finetuning_guide.ipynb` in Google Colab.
2. `Runtime -> Change runtime type -> T4 GPU`.
3. **Run:** `Runtime -> Run all` (about 45 min).

Results and models are saved to your Google Drive.

---

## Option 2 - On your own computer

### 1. Download the code and data

**Run** (in a terminal, from any folder, e.g. Downloads):
```bash
git clone https://github.com/revoker3661/setfit-news-topic-classifier.git
cd setfit-news-topic-classifier
git clone https://huggingface.co/datasets/Thisisruiii/ag-news-topic-classification-processed
```
The data folder is created inside the project folder - that is where it must be. Stay in the project folder
for all next steps.

### 2. Create the environment

**Windows - Run:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
**macOS / Linux - Run:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```
Your terminal now shows `(.venv)`. In a new terminal, run only the second line again.

### 3. Install PyTorch for your computer (run only ONE line)

| Your computer | **Run** |
|---|---|
| NVIDIA GPU (Windows / Linux) | `pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| Intel GPU - Arc / Core Ultra (Windows) | `pip install torch --index-url https://download.pytorch.org/whl/xpu` |
| Mac (M1/M2/M3/M4) | `pip install torch` |
| No GPU | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |

### 4. Install the rest

**Run:**
```bash
pip install -r requirements.txt
```

### 5. Run the phases, one by one, in this order

| Phase | **Run** | You should see |
|---|---|---|
| 0 | `python scripts/phase0_check_env.py` | `PHASE 0 PASSED` and your device: `cuda`, `xpu` or `mps` (= GPU) or `cpu` |
| 1 | `python scripts/phase1_prepare_data.py` | data cleaned, no duplicates or leakage |
| 2 | `python scripts/phase2_split.py` | `train=3400 val=600` |
| 3 | `python scripts/phase3_baselines.py` | baseline accuracy: TF-IDF ~0.89, frozen embeddings ~0.90 |
| 4 | `python scripts/phase4_select_model.py` | `CHOSEN: thenlper/gte-base` |
| 5 | `python scripts/phase5_train_setfit.py` | training log, then SetFit accuracy ~0.91 |
| 6 | `python scripts/phase6_tune.py` | tuning trials, then `WINNER {...}` (~15-25 min) |
| 7 | `python scripts/phase7_final_model.py` | final model saved to `outputs/final/` |
| 8 | `python scripts/phase8_test_eval.py` | test accuracy ~0.91 (runs only once) |
| 9 | `python scripts/phase9_package.py` | `deploy/` folder created, `100.0%` consistency |

Each phase saves its log, plots and metrics in `outputs/`. If a phase fails, run the phase before it first.

### 6. Try the model in the web app

**Run:**
```bash
pip install streamlit
streamlit run streamlit_app.py
```
Opens in your browser at `http://localhost:8501`.

---

## Notes

- **The device is chosen automatically** (NVIDIA > Intel GPU > Mac GPU > CPU) - no code changes needed.
- **Training on CPU is very slow** - use Colab instead.
- **Mac:** if you get an "MPS not supported" error, **run** `export PYTORCH_ENABLE_MPS_FALLBACK=1` and try again.
- **Windows:** if `Activate.ps1` is blocked, **run** `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- **Out of memory on a small GPU:** lower `batch_size` under `setfit:` in `configs/config.yaml` (e.g. 8).
- **Force CPU on a GPU machine** (Windows): **run** `$env:CUDA_VISIBLE_DEVICES=""` (NVIDIA) or
  `$env:ONEAPI_DEVICE_SELECTOR="!level_zero:*"` (Intel) before the phase command.
- Trained models are not in this repo (too large for GitHub); the phases recreate them.
