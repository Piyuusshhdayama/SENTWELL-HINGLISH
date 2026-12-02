from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from .preprocessing import clean_text

LABEL_ORDER = ["Positive", "Neutral", "Negative"]

def load_real_annotations(path):
    xls = pd.ExcelFile(path)
    if "Data Annotation" not in xls.sheet_names:
        raise ValueError("Required sheet 'Data Annotation' was not found in dataannotation.xlsx.")
    df = pd.read_excel(path, sheet_name="Data Annotation")
    required = {"Comment", "Sentiment", "Emotion"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in Data Annotation: {sorted(missing)}")
    df = df.dropna(subset=["Comment", "Sentiment"]).copy()
    df["text"] = df["Comment"].astype(str).str.strip()
    df["sentiment"] = df["Sentiment"].astype(str).str.strip().str.title()
    df["emotion"] = df["Emotion"].fillna("Unspecified").astype(str).str.strip()
    df = df[df["text"].ne("") & df["sentiment"].isin(["Positive", "Neutral", "Negative"])]
    return df.reset_index(drop=True)

def load_synthetic(path):
    df = pd.read_excel(path)
    required = {"text", "sentiment", "emotion", "data_origin"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Synthetic workbook is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()
    df = df[df["data_origin"].astype(str).str.contains("SYNTHETIC", case=False)]
    if not set(df["sentiment"]).issubset({"Negative"}):
        raise ValueError("Synthetic demonstration workbook should contain only the generated Negative class.")
    return df.reset_index(drop=True)

def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

def evaluate_original_data(real_df):
    """Strictly original human-labelled data only; synthetic rows never enter this split."""
    X = real_df["text"]
    y = real_df["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    model = make_pipeline()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    labels = ["Positive", "Neutral"]
    cm = confusion_matrix(y_test, pred, labels=labels)
    p, r, f, _ = precision_recall_fscore_support(
        y_test, pred, labels=labels, average=None, zero_division=0
    )
    report = classification_report(y_test, pred, labels=labels, zero_division=0, output_dict=True)
    return {
        "train_count": len(X_train), "test_count": len(X_test),
        "accuracy": accuracy_score(y_test, pred),
        "labels": labels, "confusion_matrix": cm.tolist(),
        "per_class": {
            label: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                    "support": int(report[label]["support"])}
            for i, label in enumerate(labels)
        },
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "predictions": pred.tolist(), "actual": y_test.tolist()
    }

def train_demo_model(real_df, synthetic_df):
    """Exploratory three-class model; Negative is supported by generated examples only."""
    real = real_df[["text", "sentiment"]].copy()
    generated = synthetic_df[["text", "sentiment"]].copy()
    combined = pd.concat([real, generated], ignore_index=True)
    model = make_pipeline()
    model.fit(combined["text"], combined["sentiment"])
    return model, combined


LOW_CONFIDENCE_THRESHOLD = 0.50


def predict_with_confidence(model, text):
    """Predict one text and also return class probabilities.

    Why this exists: with only 58 genuine comments, the model is often unsure.
    Showing the probabilities lets the user see that uncertainty instead of
    trusting a single label. This does NOT change the model or its accuracy.
    """
    cleaned = clean_text(text)
    vocabulary = model.named_steps["tfidf"].vocabulary_
    known_terms = [w for w in cleaned.split() if w in vocabulary]
    probabilities = model.predict_proba([text])[0]
    ranked = dict(zip(model.classes_, (float(p) for p in probabilities)))
    label = max(ranked, key=ranked.get)
    return {
        "label": str(label),
        "probabilities": ranked,
        "confidence": ranked[label],
        "low_confidence": ranked[label] < LOW_CONFIDENCE_THRESHOLD,
        # True when none of the words were seen in training: the label is then
        # just the model's default guess, not a reading of the text.
        "no_known_words": len(known_terms) == 0,
    }
