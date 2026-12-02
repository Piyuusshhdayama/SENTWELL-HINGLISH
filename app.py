from pathlib import Path
import logging
import sys
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.sentiment import (load_real_annotations, load_synthetic, evaluate_original_data,
                           cross_validate_original, cross_validate_demo,
                           train_demo_model, predict_with_confidence)
from src.emotion import NearestEmotionHint
from src.support_messages import supportive_message
from src.safety import detect_crisis, crisis_message

log = logging.getLogger("sentwell")

DATA = ROOT / "data"
REAL_FILE = DATA / "dataannotation.xlsx"
SYN_FILE = DATA / "synthetic_data.xlsx"

st.set_page_config(page_title="SENTWELL-HINGLISH", page_icon="💬", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1150px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#172554,#164e63); color: white; margin-bottom: 1.2rem;}
.hero h1 {font-size: 2.35rem; margin: 0 0 .35rem 0; color: white;}
.hero p {font-size: 1.05rem; margin: 0; color: #dbeafe;}
.result {padding: 1.1rem; border-radius: 14px; background: #f1f5f9; border: 1px solid #dbeafe; color: #0f172a;}
.result h2, .result b {color: #0f172a;}
.smallnote {font-size: .88rem; color: #475569;}
[data-testid="stMetric"] {background: #f8fafc; padding: 12px; border-radius: 12px;}
[data-testid="stMetric"] * {color: #0f172a !important;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>💬 SENTWELL-HINGLISH</h1><p>Hinglish Sentiment and Emotion Analysis for Student Wellbeing</p></div>', unsafe_allow_html=True)
st.caption("An educational NLP prototype for exploring text-level sentiment and emotion cues.")


def _mtime(path):
    """File modification time: part of the cache key, so replacing an Excel file retrains the model."""
    return path.stat().st_mtime_ns


@st.cache_data
def get_data(real_path, syn_path, real_mtime, syn_mtime):
    real = load_real_annotations(real_path)
    synthetic = load_synthetic(syn_path)
    return real, synthetic


@st.cache_resource
def get_models(real_path, syn_path, real_mtime, syn_mtime):
    real, synthetic = get_data(real_path, syn_path, real_mtime, syn_mtime)
    evaluation = evaluate_original_data(real)
    cv_original = cross_validate_original(real)
    cv_demo = cross_validate_demo(real, synthetic)
    model, combined = train_demo_model(real, synthetic)
    emotion_model = NearestEmotionHint(real)
    return model, emotion_model, evaluation, cv_original, cv_demo, combined


@st.cache_data
def get_phrase_count(real_path, real_mtime):
    try:
        return len(pd.read_excel(real_path, sheet_name="Sheet2"))
    except Exception:  # optional information only
        return None


missing = [str(p.relative_to(ROOT)) for p in [REAL_FILE, SYN_FILE] if not p.exists()]
if missing:
    st.error("Required data file(s) are missing: " + ", ".join(missing))
    st.info("Keep both Excel files inside the project's data folder. Do not rename the worksheets or columns.")
    st.stop()

try:
    keys = (str(REAL_FILE), str(SYN_FILE), _mtime(REAL_FILE), _mtime(SYN_FILE))
    real_df, synthetic_df = get_data(*keys)
    model, emotion_model, evaluation, cv_original, cv_demo, combined = get_models(*keys)
except Exception:
    log.exception("Startup failure while loading data or training the model")
    st.error("The app could not load its data or train the model.")
    st.info("If you are the developer: check that the Excel files are valid and the required sheets and columns "
            "exist, then see the app logs for the technical details.")
    st.stop()


def run_analysis(text):
    """Safety check first; the model only runs if no crisis language is found."""
    if detect_crisis(text):
        return {"text": text, "crisis": True}
    result = predict_with_confidence(model, text)
    emotion = emotion_model.predict(text)
    return {"text": text, "crisis": False, "result": result, "emotion": emotion}


left, right = st.columns([1.55, 1])
with left:
    st.subheader("Analyse a Hinglish text")
    with st.form("analyse_form"):
        user_text = st.text_area(
            "Enter a student-related sentence",
            placeholder="Yaar exams ka itna pressure hai, kuch samajh nahi aa raha...",
            height=140,
            max_chars=2000
        )
        analyse = st.form_submit_button("🔍 Analyse text", type="primary")

if analyse:
    if not user_text.strip():
        st.session_state.pop("analysis", None)
        with left:
            st.warning("Please enter some text before analysing.")
    else:
        try:
            st.session_state["analysis"] = run_analysis(user_text)
        except Exception:
            log.exception("Analysis failed")
            st.session_state.pop("analysis", None)
            with left:
                st.error("Sorry, this text could not be analysed. Please try rephrasing it.")

analysis = st.session_state.get("analysis")
if analysis:
    with left:
        if analysis["crisis"]:
            st.markdown("### You are not alone")
            st.error(crisis_message())
            st.caption("Because your message contains wording about self-harm, this prototype is not showing a "
                       "sentiment label. A keyword check cannot judge how serious things are, but support is available.")
        else:
            result, emotion = analysis["result"], analysis["emotion"]
            shown = result["display_label"]
            st.markdown("### Analysis result")
            st.markdown(f'<div class="result"><h2>{shown}</h2><b>Predicted sentiment</b></div>', unsafe_allow_html=True)
            if result["no_known_words"]:
                st.warning("None of these words appeared in the training data, so the model cannot say anything meaningful.")
            elif result["low_confidence"]:
                st.warning(f"The model is not confident enough to give a label. Its weak best guess was "
                           f"{result['label']} ({result['confidence']*100:.0f}%).")
            st.caption("Model confidence: " + " | ".join(
                f"{k} {v*100:.0f}%" for k, v in sorted(result["probabilities"].items(), key=lambda kv: -kv[1])))
            st.markdown("**Approximate emotion hint**")
            st.info(f"{emotion['emotion']}  ·  Similarity: {emotion['similarity']:.2f}")
            st.markdown("**Supportive note**")
            st.success(supportive_message(shown, emotion["emotion"]))
            with st.expander("How was the emotion hint selected?"):
                if emotion["matched_text"]:
                    st.write("Closest real annotated comment:", emotion["matched_text"])
                else:
                    st.write("No meaningful text similarity was found.")
                st.caption("This is a nearest-text similarity hint, not a separately trained emotion classifier.")

with right:
    st.subheader("About this prototype")
    st.write("**Sentiment:** TF-IDF word unigrams/bigrams + Logistic Regression.")
    st.write("**Emotion:** nearest-text similarity against genuine comment-level annotations.")
    st.write("**Safety:** a keyword check for self-harm wording runs before the model.")
    st.write("**Execution:** hosted Streamlit demo.")

st.divider()
st.subheader("Dataset overview")
syn_counts = synthetic_df["sentiment"].value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Human-labelled comments", len(real_df))
c2.metric("Positive", int((real_df["sentiment"] == "Positive").sum()))
c3.metric("Neutral", int((real_df["sentiment"] == "Neutral").sum()))
c4.metric("Genuine Negative", int((real_df["sentiment"] == "Negative").sum()),
          help="The human-labelled data contains no Negative comments, so 0 is expected.")
st.caption(f"Separate generated examples used only for the interactive demonstration: {len(synthetic_df)} "
           f"({int(syn_counts.get('Negative', 0))} Negative, {int(syn_counts.get('Neutral', 0))} Neutral, "
           f"{int(syn_counts.get('Positive', 0))} Positive). They are not genuine student comments and are "
           "excluded from the held-out evaluation.")

order = ["Positive", "Neutral", "Negative"]
dist = real_df["sentiment"].value_counts().reindex(order, fill_value=0)
try:
    import altair as alt
    chart_df = pd.DataFrame({"Sentiment": order, "Comments": [int(v) for v in dist.values]})
    st.altair_chart(
        alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Sentiment:N", sort=order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Comments:Q"),
            tooltip=["Sentiment", "Comments"],
        ),
    )
except Exception:
    st.bar_chart(dist)

with st.expander("Model evaluation on original human-labelled data"):
    st.markdown("**1. Single stratified split**")
    st.write(f"Stratified 75:25 split, random_state=42 — {evaluation['train_count']} training and "
             f"{evaluation['test_count']} test records.")
    st.metric("Held-out accuracy", f"{evaluation['accuracy']*100:.1f}%")
    st.write("Class-wise metrics:")
    st.dataframe(pd.DataFrame(evaluation["per_class"]).T)
    st.write("Confusion matrix (rows = actual; columns = predicted; order Positive, Neutral):")
    st.dataframe(pd.DataFrame(evaluation["confusion_matrix"], index=evaluation["labels"], columns=evaluation["labels"]))
    predicted = set(evaluation["predictions"])
    if len(predicted) == 1:
        st.warning(f"In this run the model predicted every held-out comment as {next(iter(predicted))}, so the accuracy "
                   "mostly reflects the majority class and is not evidence of reliable classification.")
    else:
        st.caption("Check the per-class recall above: accuracy alone is misleading with imbalanced classes.")

    st.markdown(f"**2. Repeated cross-validation** ({cv_original['n_splits']}-fold × {cv_original['n_repeats']} repeats "
                f"= {cv_original['n_folds']} folds; more stable than one 15-record split)")
    a, b, c = st.columns(3)
    a.metric("Mean accuracy", f"{cv_original['accuracy_mean']*100:.1f}%", f"± {cv_original['accuracy_std']*100:.1f}", delta_color="off")
    b.metric("Mean macro-F1", f"{cv_original['macro_f1_mean']:.2f}", f"± {cv_original['macro_f1_std']:.2f}", delta_color="off")
    c.metric("Recall: Positive / Neutral",
             f"{cv_original['recall']['Positive']*100:.0f}% / {cv_original['recall']['Neutral']*100:.0f}%")
    if cv_original["recall"]["Neutral"] < 0.3:
        st.warning("The model can barely tell genuine Neutral comments from Positive ones. The labels in this small "
                   "dataset overlap a lot, so macro-F1 is the number to watch, not accuracy.")

    st.markdown("**3. Does adding the generated examples hurt genuine comments?**")
    st.write("Same cross-validation, but the demo model also trains on all generated examples. Only genuine "
             "held-out comments are tested.")
    d1, d2 = st.columns(2)
    d1.metric("Mean macro-F1 (genuine comments)", f"{cv_demo['macro_f1_mean']:.2f}", f"± {cv_demo['macro_f1_std']:.2f}", delta_color="off")
    d2.metric("Genuine comments wrongly called Negative", f"{cv_demo['predicted_negative_rate']*100:.0f}%")
    st.warning("There are no genuine Negative comments, so the Negative class cannot be evaluated honestly. "
               "Treat Negative predictions as an exploratory demonstration.")

with st.expander("Dataset and model details"):
    n_phrases = get_phrase_count(str(REAL_FILE), _mtime(REAL_FILE))
    st.write("**Original source:** dataannotation.xlsx → `Data Annotation` sheet.")
    phrase_note = f" ({n_phrases} records)" if n_phrases is not None else ""
    st.write(f"**Emotion phrase annotations:** dataannotation.xlsx → `Sheet2`{phrase_note}; these are not used as "
             "comment-level sentiment training labels.")
    st.write("**Synthetic examples:** synthetic_data.xlsx; generated and explicitly marked. They cover Negative, "
             "Neutral and Positive in several writing styles so the model cannot treat writing style as a signal for Negative.")
    st.write("**Preprocessing:** lowercasing, URL/mention removal and whitespace cleanup. Meaningful words and negation are preserved.")
    st.write("**Interactive model:** trained on the genuine comments plus the separate synthetic examples. "
             "When its confidence is below 50% the app shows \"Uncertain\" instead of a label.")
    st.write("**Safety check:** a transparent keyword list (English, Hinglish, Devanagari) for self-harm wording. "
             "It over-triggers on purpose and cannot catch indirect wording.")

st.divider()
st.subheader("Important disclaimer")
st.warning(
    "SENTWELL-HINGLISH is an educational prototype, not a medical or mental-health diagnostic tool. "
    "It does not diagnose a person or reliably measure wellbeing. Predictions are approximate, the dataset is small "
    "and imbalanced, and the Negative class is supported only by generated examples—not genuine negative-labelled comments."
)
st.caption("Privacy note: this is a public demo. Do not enter private, identifying or highly sensitive personal information. "
           "If you are struggling, India's Tele-MANAS helpline (14416, free, 24x7) can help.")
