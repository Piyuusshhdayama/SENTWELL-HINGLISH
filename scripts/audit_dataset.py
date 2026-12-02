"""Dataset audit for SENTWELL-HINGLISH.

Run from the project root:   python scripts/audit_dataset.py

It only READS the Excel files (nothing is modified) and prints:
  * sheet names, row counts and columns of every workbook
  * genuine label distribution
  * data-quality checks (missing values, duplicates, unexpected labels)
  * a leakage check: no synthetic sentence may also appear in the genuine data
The summary is also saved to reports/dataset_audit.txt.
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sentiment import load_real_annotations, load_synthetic  # noqa: E402
from src.preprocessing import clean_text  # noqa: E402

DATA = ROOT / "data"
lines = []


def out(text=""):
    print(text)
    lines.append(text)


def main():
    out("SENTWELL-HINGLISH - DATASET AUDIT")
    out("=" * 40)

    out("\n1. Workbooks supplied")
    for path in sorted(DATA.glob("*.xlsx")):
        xls = pd.ExcelFile(path)
        out(f"- {path.name}")
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            cols = [str(c).strip() for c in df.columns]
            out(f"    sheet '{sheet}': {df.shape[0]} rows x {df.shape[1]} cols -> {cols}")

    raw = pd.read_excel(DATA / "dataannotation.xlsx", sheet_name="Data Annotation")
    real = load_real_annotations(DATA / "dataannotation.xlsx")
    syn = load_synthetic(DATA / "synthetic_data.xlsx")

    out("\n2. Genuine human-labelled comments (Data Annotation sheet)")
    out(f"- Rows in sheet: {len(raw)}   Rows usable after validation: {len(real)}")
    for label in ["Positive", "Neutral", "Negative"]:
        out(f"- {label}: {int((real.sentiment == label).sum())}")
    out("- Emotion counts: " + ", ".join(f"{k}={v}" for k, v in real.emotion.value_counts().items()))

    out("\n3. Data-quality checks")
    out(f"- Missing Comment values: {int(raw['Comment'].isna().sum())}")
    out(f"- Missing Sentiment values: {int(raw['Sentiment'].isna().sum())}")
    out(f"- Missing Emotion values: {int(raw['Emotion'].isna().sum())}")
    out(f"- Duplicate comments: {int(real['text'].duplicated().sum())}")
    odd = set(raw["Sentiment"].dropna().astype(str).str.strip().str.title()) - {"Positive", "Neutral", "Negative"}
    out(f"- Unexpected sentiment labels: {sorted(odd) if odd else 'none'}")
    lengths = real["text"].str.split().str.len()
    out(f"- Words per comment: min={lengths.min()}, median={lengths.median():.0f}, max={lengths.max()}")

    out("\n4. Synthetic demonstration data")
    out(f"- Rows: {len(syn)}  Labels: {sorted(set(syn.sentiment))}")
    out("- Origin marker present on every row: " + str(syn['data_origin'].str.contains('SYNTHETIC').all()))
    overlap = set(real["text"].map(clean_text)) & set(syn["text"].map(clean_text))
    out(f"- Sentences appearing in BOTH genuine and synthetic data: {len(overlap)}  (must be 0)")

    out("\n5. Findings")
    if (real.sentiment == "Negative").sum() == 0:
        out("- WARNING: there are no genuine Negative comments, so Negative can't be evaluated honestly.")
    ratio = real.sentiment.value_counts()
    out(f"- Class imbalance: Positive:Neutral = {ratio.get('Positive', 0)}:{ratio.get('Neutral', 0)}")
    out("- annotated.xlsx and Notes_Column_Completed.xlsx are kept as supplied; they are not used for training.")

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "dataset_audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved: reports/dataset_audit.txt")


if __name__ == "__main__":
    main()
