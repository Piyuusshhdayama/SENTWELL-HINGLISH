"""Re-create the evaluation report from scratch.

Run from the project root:   python scripts/evaluate_model.py

Part A - HONEST evaluation: genuine 58 comments only, stratified 75:25 split.
Part B - Demo-model behaviour on example sentences. This is NOT an accuracy
         measurement: the Negative class is made of synthetic sentences and no
         genuine Negative data exists to test it on.
Output is printed and saved to reports/evaluation_results.txt.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sentiment import (load_real_annotations, load_synthetic, evaluate_original_data,  # noqa: E402
                           train_demo_model, predict_with_confidence,
                           cross_validate_original, cross_validate_demo)
from src.safety import detect_crisis  # noqa: E402

SAMPLES = [
    "Aaj mera exam bahut achha gaya, I am feeling happy.",
    "Yaar exams ka bahut pressure hai, I am feeling stressed.",
    "Kal college mein practical examination hai.",
    "Bhai scene samajh nahi aa raha yaar.",
    "Mujhe assignment submit karna hai but I am not ready.",
    "Aaj lab mein naya experiment kiya, maza aaya.",
    "Library kal band rahegi.",
    "Mera result bahut kharab aaya, I feel very low.",
]


def main():
    real = load_real_annotations(ROOT / "data" / "dataannotation.xlsx")
    syn = load_synthetic(ROOT / "data" / "synthetic_data.xlsx")
    ev = evaluate_original_data(real)
    counts = real.sentiment.value_counts()

    L = ["SENTWELL-HINGLISH — LOCAL MODEL EVALUATION", "=" * 40, "",
         "Original human-labelled dataset",
         f"- Records: {len(real)}",
         f"- Positive: {int(counts.get('Positive', 0))}",
         f"- Neutral: {int(counts.get('Neutral', 0))}",
         f"- Negative: {int(counts.get('Negative', 0))}", "",
         "Split", "- Method: stratified train_test_split", "- Test size: 0.25", "- random_state: 42",
         f"- Training records: {ev['train_count']}", f"- Held-out records: {ev['test_count']}", "",
         "Held-out metrics (original data only)",
         f"- Accuracy: {ev['accuracy']:.4f} ({ev['accuracy'] * 100:.1f}%)",
         f"- Macro F1: {ev['macro_f1']:.4f}", f"- Weighted F1: {ev['weighted_f1']:.4f}", "",
         "Per-class metrics"]
    for label, m in ev["per_class"].items():
        L.append(f"- {label}: precision={m['precision']:.4f}, recall={m['recall']:.4f}, "
                 f"F1={m['f1']:.4f}, support={m['support']}")
    L += ["", "Confusion matrix (rows=actual, columns=predicted; order Positive, Neutral):",
          str(ev["confusion_matrix"]), ""]

    predicted_all_one = len(set(ev["predictions"])) == 1
    L.append("Interpretation")
    L.append(f"The held-out set contains only {ev['test_count']} records."
             + (" The model predicted every held-out record as one class, so accuracy mostly reflects the"
                " majority class and is NOT evidence of reliable classification." if predicted_all_one else
                " Check the per-class recall above before trusting the accuracy figure."))
    cv = cross_validate_original(real)
    L += ["", f"Repeated stratified cross-validation, genuine data only ({cv['n_splits']}-fold x {cv['n_repeats']} repeats = {cv['n_folds']} folds)",
          f"- Accuracy: {cv['accuracy_mean']:.4f} +/- {cv['accuracy_std']:.4f}",
          f"- Macro F1: {cv['macro_f1_mean']:.4f} +/- {cv['macro_f1_std']:.4f}",
          f"- Pooled recall: Positive={cv['recall']['Positive']:.4f}, Neutral={cv['recall']['Neutral']:.4f}", ""]
    syn_counts = syn.sentiment.value_counts().to_dict()
    L += ["Synthetic demonstration data", f"- Generated examples: {len(syn)}  {syn_counts}",
          "- Negative, Neutral and Positive examples in several writing styles (so style cannot signal 'Negative').",
          "- Used only by the interactive three-class demonstration; excluded from every genuine evaluation above.", ""]
    cvd = cross_validate_demo(real, syn)
    L += ["Does adding synthetic examples hurt genuine comments? (train = genuine-train + all synthetic; test = genuine held-out only)",
          f"- Accuracy on genuine comments: {cvd['accuracy_mean']:.4f} +/- {cvd['accuracy_std']:.4f}",
          f"- Macro F1 (Positive/Neutral): {cvd['macro_f1_mean']:.4f} +/- {cvd['macro_f1_std']:.4f}",
          f"- Genuine comments wrongly predicted Negative: {cvd['predicted_negative_rate'] * 100:.1f}%", ""]

    model, combined = train_demo_model(real, syn)
    L += ["Demo model behaviour on example sentences (illustration only, NOT accuracy)",
          f"- Demo training mix: {combined.sentiment.value_counts().to_dict()}"]
    for s in SAMPLES:
        r = predict_with_confidence(model, s)
        probs = ", ".join(f"{k}={v:.2f}" for k, v in sorted(r["probabilities"].items()))
        flag = "  [shown to the user as: Uncertain]" if r["display_label"] == "Uncertain" else ""
        L.append(f"- \"{s}\" -> {r['label']} ({probs}){flag}")
    L += ["", "These outputs are illustrations, not accuracy. No genuine Negative data exists to verify them."]
    L += ["", "Crisis-language check (runs before the model; keyword based)"]
    for t in ["mujhe lagta hai main mar jaunga", "I want to end my life", "Yaar exams ka bahut pressure hai"]:
        L.append(f"- \"{t}\" -> {'support message shown, model skipped' if detect_crisis(t) else 'no crisis wording found'}")

    text = "\n".join(L) + "\n"
    print(text)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "evaluation_results.txt").write_text(text, encoding="utf-8")
    print("Saved: reports/evaluation_results.txt")


if __name__ == "__main__":
    main()
