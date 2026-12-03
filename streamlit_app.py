"""
Streamlit UI for the SetFit news-topic classifier.

Run from the project folder (venv active):
    pip install streamlit
    streamlit run streamlit_app.py

The app finds the trained model and the results inside this project folder:
    model   : deploy/model  ->  outputs/final/setfit_model  ->  results/models/setfit_final
    results : outputs/final/test_report.json + outputs/<run>/*.png          (setfit_agnews_colab.ipynb)
              results/08_test_evaluation/test_report.json + results/*/*.png  (setfit_finetuning_guide.ipynb)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Results may sit in the project folder itself or in a "streamlit_bundle" folder created when unzipping.
BASES = [b for b in (ROOT / "streamlit_bundle", ROOT) if b.exists()]


def candidates(*rel_paths):
    return [base / rel for base in BASES for rel in rel_paths]


MODEL_CANDIDATES = candidates("deploy/model", "outputs/final/setfit_model", "results/models/setfit_final")
REPORT_CANDIDATES = candidates("outputs/final/test_report.json", "results/08_test_evaluation/test_report.json")
FINAL_INFO_CANDIDATES = candidates("outputs/final/final_info.json", "results/07_final_model/final_info.json")
LEADERBOARD_CANDIDATES = candidates("outputs/results.csv", "results/leaderboard.csv")
EXAMPLES = {
    "Business": "Oil prices jump as OPEC cuts output. Crude rose 4% after producers agreed to reduce supply.",
    "Sports": "Federer wins fifth title at Wimbledon. The Swiss beat Roddick in straight sets on Sunday.",
    "Sci/Tech": "Scientists unveil faster quantum processor. The new chip performs calculations in seconds.",
    "World": "UN Security Council meets over border clashes. Diplomats called for an immediate ceasefire.",
    "Ambiguous (Business or Sci/Tech?)": "Apple shares climb after record iPhone sales. The company beat analyst "
                                         "forecasts for the quarter thanks to strong demand for its new phones.",
    "Raw text with encoding damage": "Intel lt;b gt;unveilslt;/b gt; a new chip. The company #39;s R amp;D push "
                                     "continues with a \\$2bn investment.",
}

# The SAME cleaning as in training (keeps predictions consistent with the evaluated model)
try:
    from src.preprocessing import clean_text
except ImportError:                                    # deploy/ folder used on its own
    sys.path.insert(0, str(ROOT / "deploy"))
    from preprocessing import clean_text

st.set_page_config(page_title="News topic classifier - SetFit", page_icon=":newspaper:", layout="wide")


# --------------------------------------------------------------------------- loading
def first_existing(paths):
    return next((p for p in paths if p.exists()), None)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def auto_device() -> str:
    try:
        from src.utils import get_device                # cuda > xpu (Intel GPU) > mps > cpu
        return get_device()
    except Exception:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Loading the SetFit model ...")
def load_model(model_dir: str, device: str):
    from setfit import SetFitModel
    return SetFitModel.from_pretrained(model_dir, device=device)


def predict(model, texts, strip_source_tags, batch_size=32):
    cleaned = [clean_text(t, strip_source_tags=strip_source_tags) for t in texts]
    probs = np.asarray(model.predict_proba(cleaned, batch_size=batch_size, as_numpy=True))
    return cleaned, probs


def plot_groups():
    """PNG plots per phase: latest run folder of each phase in outputs/, numbered folders in results/."""
    groups = []
    latest = {}
    for out in (base / "outputs" for base in BASES):
        if not out.exists():
            continue
        runs = [p for p in out.iterdir() if p.is_dir() and "_phase" in p.name and "dryrun" not in p.name]
        for d in sorted(runs, key=lambda p: p.name):   # timestamp prefix -> newest run of each phase wins
            phase = d.name.split("_", 1)[1]             # "20261202-101527_phase6_tune" -> "phase6_tune"
            if phase not in latest or d.name > latest[phase].name:
                latest[phase] = d
    for phase, d in sorted(latest.items()):
        pngs = sorted(d.glob("*.png"))
        if pngs:
            groups.append((phase.replace("_", " ").capitalize(), pngs))
    res = next((base / "results" for base in BASES if (base / "results").exists()), None)
    if res is not None:
        for d in sorted(p for p in res.iterdir() if p.is_dir()):
            pngs = sorted(d.glob("*.png"))
            if pngs:
                groups.append((d.name.replace("_", " "), pngs))
        top = sorted(res.glob("*.png"))
        if top:
            groups.append(("Project summary", top))
    return groups


# --------------------------------------------------------------------------- sidebar
st.sidebar.title(":newspaper: News topic classifier")
st.sidebar.caption("SetFit: contrastively fine-tuned sentence embeddings + logistic-regression head")

found = [p for p in MODEL_CANDIDATES if (p / "config.json").exists()]
choice = st.sidebar.selectbox("Model folder", [str(p.relative_to(ROOT)) for p in found] + ["other folder ..."])
model_dir = ROOT / choice if choice != "other folder ..." else Path(st.sidebar.text_input("Path to a saved SetFit model", ""))
device_choice = st.sidebar.selectbox("Device", ["auto", "cpu"], help="auto = CUDA / Intel GPU (XPU) / Apple MPS if available")
device = auto_device() if device_choice == "auto" else "cpu"
threshold = st.sidebar.slider("Flag predictions below this confidence", 0.0, 1.0, 0.6, 0.05,
                              help="Low-confidence articles are marked as 'uncertain' - e.g. to send them to a human.")

if not model_dir or not (Path(model_dir) / "config.json").exists():
    st.title("No trained model found yet")
    st.markdown(f"""
Download the results from Google Drive and unzip them into this project folder (`{ROOT}`) or into
`{ROOT / 'streamlit_bundle'}`, so that one of these folders exists:

- `deploy/model` - after Phase 9 of `setfit_agnews_colab.ipynb`
- `outputs/final/setfit_model` - after Phase 7 of `setfit_agnews_colab.ipynb`
- `results/models/setfit_final` - after Part 7 of `setfit_finetuning_guide.ipynb`

Then reload this page.
""")
    st.stop()

final_info = read_json(first_existing(FINAL_INFO_CANDIDATES)) or {}
strip = bool(final_info.get("strip_source_tags", False))
model = load_model(str(model_dir), device)
labels = list(model.labels)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model folder:** `{Path(model_dir).relative_to(ROOT) if Path(model_dir).is_relative_to(ROOT) else model_dir}`")
st.sidebar.markdown(f"**Base model:** `{final_info.get('model', 'unknown')}`")
st.sidebar.markdown(f"**Topics:** {', '.join(labels)}")
st.sidebar.markdown(f"**Device:** `{device}`")
if final_info:
    st.sidebar.markdown(f"**Trained on:** {final_info.get('n_train', '?')} articles, "
                        f"{final_info.get('max_steps_trained', '?')} contrastive steps")

tab_one, tab_batch, tab_results = st.tabs(["Classify an article", "Batch (CSV file)", "Model & results"])

# --------------------------------------------------------------------------- tab 1: single article
with tab_one:
    if "text" not in st.session_state:
        st.session_state.text = EXAMPLES["Business"]

    def use_example():
        st.session_state.text = EXAMPLES[st.session_state.example]

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.selectbox("Start from an example", list(EXAMPLES), key="example", on_change=use_example)
        st.text_area("News headline + short description", key="text", height=160)
        text = st.session_state.text.strip()
        run = st.button("▶ Run", type="primary", disabled=not text, help="Classify the text above")
        if run and text:
            t0 = time.perf_counter()
            cleaned, probs = predict(model, [text], strip)
            st.session_state.result = {"text": text, "cleaned": cleaned[0], "probs": probs[0],
                                       "ms": (time.perf_counter() - t0) * 1000}

    result = st.session_state.get("result")
    with right:
        if not text:
            st.info("Type or paste an article on the left, then press **Run**.")
        elif result is None:
            st.info("Press **Run** to classify the article.")
        elif result["text"] != text:
            st.info("The text has changed - press **Run** to classify the new version.")
        else:
            ms, p = result["ms"], result["probs"]
            order = np.argsort(-p)
            top, second = int(order[0]), int(order[1])
            st.markdown("##### Predicted topic")
            st.markdown(f"## {labels[top]}")
            st.progress(float(p[top]), text=f"confidence {p[top]:.1%}")
            if p[top] < threshold:
                st.warning(f"Uncertain (below {threshold:.0%}). Second choice: **{labels[second]}** ({p[second]:.1%}).")

            import altair as alt
            chart_df = pd.DataFrame({"topic": labels, "probability": p})
            chart = (alt.Chart(chart_df).mark_bar()
                     .encode(x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
                             y=alt.Y("topic:N", sort="-x", title=None),
                             color=alt.condition(alt.datum.topic == labels[top], alt.value("#2f6db5"), alt.value("#b8cbe6")),
                             tooltip=["topic", alt.Tooltip("probability:Q", format=".1%")])
                     .properties(height=170))
            st.altair_chart(chart)
            st.caption(f"{ms:.0f} ms on {device}")

    if result is not None and result["text"] == text:
        with st.expander("What the model actually saw (after the training-time cleaning)"):
            st.code(result["cleaned"], language=None)
            if result["cleaned"] != text:
                st.caption("The input was repaired by `clean_text` (HTML entities, `\\$`, tags, quotes) - "
                           "exactly as the training data was.")
            else:
                st.caption("No cleaning was needed for this text.")

# --------------------------------------------------------------------------- tab 2: batch
with tab_batch:
    st.markdown("Upload a CSV with one article per row. You get a prediction, confidence and all topic scores per row, "
                "and can download the result.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        cols = list(df.columns)
        col = st.selectbox("Column with the article text", cols, index=cols.index("text") if "text" in cols else 0)
        st.caption(f"{len(df)} rows")
        if st.button("Classify all rows", type="primary"):
            texts = df[col].fillna("").astype(str).tolist()
            bar = st.progress(0.0, text="classifying ...")
            chunks = []
            for i in range(0, len(texts), 64):
                chunks.append(predict(model, texts[i:i + 64], strip)[1])
                done = min(len(texts), i + 64)
                bar.progress(done / len(texts), text=f"classified {done} / {len(texts)}")
            probs = np.vstack(chunks) if chunks else np.zeros((0, len(labels)))
            out = df.copy()
            out["predicted"] = [labels[i] for i in probs.argmax(axis=1)]
            out["confidence"] = probs.max(axis=1).round(4)
            out["uncertain"] = out["confidence"] < threshold
            for k, lab in enumerate(labels):
                out[f"p_{lab}"] = probs[:, k].round(4)
            st.session_state.batch = (up.name, out)

        if st.session_state.get("batch") and st.session_state.batch[0] == up.name:
            out = st.session_state.batch[1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Articles", len(out))
            c2.metric("Uncertain", int(out["uncertain"].sum()))
            if "label_name" in out.columns:                 # labelled file -> show accuracy too
                c3.metric("Accuracy vs label_name", f"{(out['label_name'] == out['predicted']).mean():.1%}")
            st.bar_chart(out["predicted"].value_counts().reindex(labels).fillna(0))
            st.dataframe(out)
            st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name=f"predictions_{Path(up.name).stem}.csv", mime="text/csv")

# --------------------------------------------------------------------------- tab 3: results
with tab_results:
    report = read_json(first_existing(REPORT_CANDIDATES))
    if report is None:
        st.info("No test report found. Copy `outputs/final/test_report.json` (or the guide's "
                "`results/08_test_evaluation/`) from Google Drive into this project folder to see the evaluation here.")
    else:
        sf = report["models"]["SetFit"]
        st.markdown(f"#### Test set: {report['n_test']} articles, evaluated once ({report['evaluated_at'][:10]})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("SetFit test accuracy", f"{sf['accuracy']:.2%}")
        c2.metric("95% CI", f"{sf['ci95']['accuracy'][0]:.1%} - {sf['ci95']['accuracy'][1]:.1%}")
        c3.metric("Macro-F1", f"{sf['f1_macro']:.4f}")
        c4.metric("Calibration error (ECE)", f"{report['setfit_ece']:.4f}")

        st.markdown("##### All models on the same test set")
        rows = []
        for name, m in report["models"].items():
            sig = report.get("mcnemar_vs_setfit", {}).get(name)
            rows.append({"model": name, "accuracy": round(m["accuracy"], 4),
                         "accuracy 95% CI": f"[{m['ci95']['accuracy'][0]:.4f}, {m['ci95']['accuracy'][1]:.4f}]",
                         "macro-F1": round(m["f1_macro"], 4),
                         "McNemar p vs SetFit": "-" if sig is None else round(sig["p_value"], 4)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("##### SetFit per class")
            per_class = pd.DataFrame(sf["per_class"]).T[["precision", "recall", "f1-score", "support"]]
            st.dataframe(per_class.round(3))
        with right:
            st.markdown("##### SetFit confusion matrix (rows = true, columns = predicted)")
            cm = pd.DataFrame(sf["confusion_matrix"], index=report["labels"], columns=report["labels"])
            st.dataframe(cm.style.background_gradient(cmap="Blues"))
        if report.get("top_confusions"):
            st.caption("Most frequent mistakes: " + "; ".join(f"{c['true']} -> {c['predicted']} ({c['count']})"
                                                              for c in report["top_confusions"]))

    if final_info:
        with st.expander("Final model settings"):
            st.json({k: v for k, v in final_info.items() if k not in ("splits", "class_counts")})

    groups = plot_groups()
    if groups:
        st.markdown("#### Plots from every phase")
        for title, pngs in groups:
            with st.expander(f"{title} ({len(pngs)} plot{'s' if len(pngs) > 1 else ''})"):
                cols = st.columns(2)
                for i, png in enumerate(pngs):
                    cols[i % 2].image(str(png), caption=png.name)

    lb_path = first_existing(LEADERBOARD_CANDIDATES)
    if lb_path:
        with st.expander("Leaderboard - every experiment of the project"):
            st.dataframe(pd.read_csv(lb_path), hide_index=True)

    card = next((p for p in (Path(model_dir).parent / "README.md", Path(model_dir) / "README.md")
                 if p.exists() and p != ROOT / "README.md"), None)
    if card:
        with st.expander("Model card"):
            st.markdown(card.read_text(encoding="utf-8"))
