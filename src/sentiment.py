from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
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
    """Load the generated demonstration examples (every row must be marked SYNTHETIC)."""
    df = pd.read_excel(path)
    required = {"text", "sentiment", "emotion", "data_origin"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Synthetic workbook is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.title()
    df = df[df["data_origin"].astype(str).str.contains("SYNTHETIC", case=False)]
    if not set(df["sentiment"]).issubset(set(LABEL_ORDER)):
        raise ValueError("Synthetic workbook contains labels other than Positive, Neutral or Negative.")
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
            # C=10 (default is 1): with only ~150 short texts the default regularisation made every
            # probability flat (~0.4), so nothing could ever be called confidently. Cross-validation on
            # the genuine comments is unchanged by this setting (see reports/evaluation_results.txt).
            C=10.0,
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
    """Exploratory three-class model; Negative is supported by generated examples only.

    Generated Positive and Neutral examples are added too, in the same writing styles as the
    Negative ones, so the model cannot use writing style as a shortcut for 'Negative'."""
    real = real_df[["text", "sentiment"]].copy()
    generated = synthetic_df[["text", "sentiment"]].copy()
    combined = pd.concat([real, generated], ignore_index=True)
    model = make_pipeline()
    model.fit(combined["text"], combined["sentiment"])
    return model, combined


def _summarise_folds(accs, f1s, cm_total, neg_pred, n_test, n_splits, n_repeats, labels):
    recall = {}
    for i, label in enumerate(labels):
        support = cm_total[i].sum()
        recall[label] = float(cm_total[i, i] / support) if support else 0.0
    return {
        "n_splits": n_splits, "n_repeats": n_repeats, "n_folds": len(accs),
        "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
        "recall": recall,
        "predicted_negative_rate": float(neg_pred / n_test) if n_test else 0.0,
    }


def cross_validate_original(real_df, n_splits=5, n_repeats=5, random_state=42):
    """Repeated stratified k-fold on the genuine comments only (more stable than one 15-record split)."""
    X, y = real_df["text"].reset_index(drop=True), real_df["sentiment"].reset_index(drop=True)
    labels = ["Positive", "Neutral"]
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    accs, f1s, cm_total, n_test = [], [], np.zeros((2, 2), dtype=int), 0
    for tr, te in cv.split(X, y):
        model = make_pipeline().fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        _, _, f, _ = precision_recall_fscore_support(y.iloc[te], pred, labels=labels, average=None, zero_division=0)
        f1s.append(float(np.mean(f)))
        cm_total += confusion_matrix(y.iloc[te], pred, labels=labels)
        n_test += len(te)
    return _summarise_folds(accs, f1s, cm_total, 0, n_test, n_splits, n_repeats, labels)


def cross_validate_demo(real_df, synthetic_df, n_splits=5, n_repeats=5, random_state=42):
    """Does adding the synthetic examples hurt GENUINE comments?

    In each fold the demo model trains on genuine-train + ALL synthetic rows, and is tested on the
    held-out GENUINE comments only. 'predicted_negative_rate' is the share of genuine Positive/Neutral
    comments the demo model wrongly calls Negative (genuine data has no Negative labels).
    """
    X, y = real_df["text"].reset_index(drop=True), real_df["sentiment"].reset_index(drop=True)
    labels = ["Positive", "Neutral"]
    all_labels = ["Positive", "Neutral", "Negative"]
    syn = synthetic_df[["text", "sentiment"]]
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    accs, f1s, cm_total, neg_pred, n_test = [], [], np.zeros((2, 3), dtype=int), 0, 0
    for tr, te in cv.split(X, y):
        train_text = pd.concat([X.iloc[tr], syn["text"]], ignore_index=True)
        train_y = pd.concat([y.iloc[tr], syn["sentiment"]], ignore_index=True)
        model = make_pipeline().fit(train_text, train_y)
        pred = model.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        _, _, f, _ = precision_recall_fscore_support(y.iloc[te], pred, labels=labels, average=None, zero_division=0)
        f1s.append(float(np.mean(f)))
        cm_total += confusion_matrix(y.iloc[te], pred, labels=all_labels)[:2]
        neg_pred += int((pred == "Negative").sum())
        n_test += len(te)
    return _summarise_folds(accs, f1s, cm_total[:, :2], neg_pred, n_test,
                            n_splits, n_repeats, labels)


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
    low = ranked[label] < LOW_CONFIDENCE_THRESHOLD
    no_known = len(known_terms) == 0
    return {
        "label": str(label),
        # What the app should show as the headline: an honest "Uncertain" instead of a shaky label.
        "display_label": "Uncertain" if (low or no_known) else str(label),
        "probabilities": ranked,
        "confidence": ranked[label],
        "low_confidence": low,
        # True when none of the words were seen in training: the label is then
        # just the model's default guess, not a reading of the text.
        "no_known_words": no_known,
    }
