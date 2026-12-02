from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.sentiment import (load_real_annotations, load_synthetic, evaluate_original_data,
                           train_demo_model, predict_with_confidence)
from src.emotion import NearestEmotionHint
from src.support_messages import supportive_message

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

@st.cache_data
def get_data(real_path, syn_path):
    real = load_real_annotations(real_path)
    synthetic = load_synthetic(syn_path)
    return real, synthetic

@st.cache_resource
def get_models(real_path, syn_path):
    real, synthetic = get_data(real_path, syn_path)
    evaluation = evaluate_original_data(real)
    model, combined = train_demo_model(real, synthetic)
    emotion_model = NearestEmotionHint(real)
    return model, emotion_model, evaluation, combined

missing = [str(p.relative_to(ROOT)) for p in [REAL_FILE, SYN_FILE] if not p.exists()]
if missing:
    st.error("Required data file(s) are missing: " + ", ".join(missing))
    st.info("Keep both Excel files inside the project's data folder. Do not rename the worksheets or columns.")
    st.stop()

try:
    real_df, synthetic_df = get_data(str(REAL_FILE), str(SYN_FILE))
    model, emotion_model, evaluation, combined = get_models(str(REAL_FILE), str(SYN_FILE))
except Exception as exc:
    st.error(f"Could not load the data or train the model: {exc}")
    st.info("Check that the Excel files are valid and that the required sheets and columns are present.")
    st.stop()

left, right = st.columns([1.55, 1])
with left:
    st.subheader("Analyse a Hinglish text")
    user_text = st.text_area(
        "Enter a student-related sentence",
        placeholder="Yaar exams ka itna pressure hai, kuch samajh nahi aa raha...",
        height=140,
        max_chars=2000
    )
    analyse = st.button("🔍 Analyse text", type="primary")

if analyse:
    if not user_text.strip():
        st.warning("Please enter some text before analysing.")
    else:
        try:
            result = predict_with_confidence(model, user_text)
            prediction = result["label"]
            emotion = emotion_model.predict(user_text)
            with left:
                st.markdown("### Analysis result")
                st.markdown(f'<div class="result"><h2>{prediction}</h2><b>Predicted sentiment</b></div>', unsafe_allow_html=True)
                if result["no_known_words"]:
                    st.warning("None of these words appeared in the training data, so this label is only the model's default guess.")
                elif result["low_confidence"]:
                    st.warning(f"Low confidence ({result['confidence']*100:.0f}%). Treat this label as very uncertain.")
                st.caption("Model confidence: " + " | ".join(
                    f"{k} {v*100:.0f}%" for k, v in sorted(result["probabilities"].items(), key=lambda kv: -kv[1])))
                st.markdown("**Approximate emotion hint**")
                st.info(f"{emotion['emotion']}  ·  Similarity: {emotion['similarity']:.2f}")
                st.markdown("**Supportive note**")
                st.success(supportive_message(prediction, emotion["emotion"]))
                with st.expander("How was the emotion hint selected?"):
                    if emotion["matched_text"]:
                        st.write("Closest real annotated comment:", emotion["matched_text"])
                    else:
                        st.write("No meaningful text similarity was found.")
                    st.caption("This is a nearest-text similarity hint, not a separately trained emotion classifier.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

with right:
    st.subheader("About this prototype")
    st.write("**Sentiment:** TF-IDF word unigrams/bigrams + Logistic Regression.")
    st.write("**Emotion:** nearest-text similarity against genuine comment-level annotations.")
    st.write("**Execution:** local Streamlit application.")

st.divider()
st.subheader("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Human-labelled comments", len(real_df))
c2.metric("Positive", int((real_df.sentiment == "Positive").sum()))
c3.metric("Neutral", int((real_df.sentiment == "Neutral").sum()))
c4.metric("Genuine Negative", int((real_df.sentiment == "Negative").sum()))
st.caption(f"Separate generated examples used only for interactive demonstration: {len(synthetic_df)}. They are not genuine student comments and are excluded from held-out evaluation.")

dist = real_df["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
st.bar_chart(dist)

with st.expander("Model evaluation on original human-labelled data"):
    st.write(f"Stratified 75:25 split, random_state=42 — {evaluation['train_count']} training and {evaluation['test_count']} test records.")
    st.metric("Held-out accuracy", f"{evaluation['accuracy']*100:.1f}%")
    st.warning("This evaluation uses only original human-labelled records. The small dataset has no genuine Negative class.")
    st.write("Class-wise metrics:")
    metric_df = pd.DataFrame(evaluation["per_class"]).T
    st.dataframe(metric_df)
    st.write("Confusion matrix (rows = actual; columns = predicted; order Positive, Neutral):")
    st.dataframe(pd.DataFrame(evaluation["confusion_matrix"], index=evaluation["labels"], columns=evaluation["labels"]))
    st.caption("Accuracy alone is misleading here. The report's baseline predicted every held-out item as Positive and had zero Neutral recall; verify the current run's metrics rather than assuming they are identical.")

with st.expander("Dataset and model details"):
    st.write("**Original source:** dataannotation.xlsx → `Data Annotation` sheet.")
    st.write("**Emotion phrase annotations:** dataannotation.xlsx → `Sheet2` (20 records); these are not used as comment-level sentiment training labels.")
    st.write("**Synthetic examples:** synthetic_data.xlsx; generated and explicitly marked.")
    st.write("**Preprocessing:** lowercasing, URL/mention removal and whitespace cleanup. Meaningful words and negation are preserved.")
    st.write("**Interactive model:** trained on original Positive/Neutral comments plus separate synthetic Negative examples.")

st.divider()
st.subheader("Important disclaimer")
st.warning(
    "SENTWELL-HINGLISH is an educational prototype, not a medical or mental-health diagnostic tool. "
    "It does not diagnose a person or reliably measure wellbeing. Predictions are approximate, the dataset is small "
    "and imbalanced, and the Negative class is supported only by generated examples—not genuine negative-labelled comments."
)
st.caption("Privacy note: run locally for your demonstration. Do not enter private, identifying or highly sensitive personal information.")
