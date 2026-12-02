# SENTWELL-HINGLISH

Hinglish Sentiment and Emotion Analysis for Student Wellbeing — an educational Streamlit prototype
built with Python, pandas, scikit-learn (TF-IDF + Logistic Regression) and Streamlit.

> **Read this first (honest summary):** the project has only **58 genuine human-labelled comments**
> (47 Positive, 11 Neutral, **0 Negative**). The model reaches 80.0% held-out accuracy, but it predicts
> *every* held-out comment as Positive, so **Neutral recall is 0** and accuracy only reflects the majority class.
> The interactive demo's three-class model is trained on the genuine comments plus **64 synthetic (generated) sentences**
> (36 Negative, 14 Neutral, 14 Positive). The Negative class has never been tested on genuine data. When the model is not
> confident (below 50%) the app shows **"Uncertain"** instead of a label, and a keyword **safety check** for self-harm wording
> runs before the model and shows support information (Tele-MANAS 14416) instead of a label. See [Limitations](#limitations).

## Project structure

```text
sentwell_app/
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python packages needed
├── README.md                   # this file
├── CHANGELOG.md                # what was changed and why
├── DEPLOYMENT.md               # how to deploy and update on Streamlit Cloud
├── VIVA_PREPARATION.md         # 25 viva questions with simple answers
├── data/
│   ├── dataannotation.xlsx         # primary genuine data (3 sheets)
│   ├── synthetic_data.xlsx         # 64 generated examples, all 3 classes (demo only)
│   ├── annotated.xlsx              # supplied reference file (not used for training)
│   └── Notes_Column_Completed.xlsx # supplied reference file (not used for training)
├── src/
│   ├── preprocessing.py        # clean_text()
│   ├── sentiment.py            # loading data, model, evaluation, confidence
│   ├── emotion.py              # nearest-comment emotion hint
│   ├── safety.py               # crisis-language keyword check + helpline text
│   └── support_messages.py     # supportive text for each sentiment
├── scripts/
│   ├── audit_dataset.py        # prints/saves a dataset audit
│   └── evaluate_model.py       # re-creates the evaluation report
├── tests/
│   └── test_project.py         # 39 automated tests
└── reports/
    ├── dataset_audit.txt
    └── evaluation_results.txt
```

## Windows / VS Code setup

1. Install Python 3.10 or newer (tick **Add Python to PATH** in the installer).
2. Extract the ZIP and open the `sentwell_app` folder in VS Code.
3. Open **Terminal → New Terminal** and create a virtual environment:

   ```bat
   py -m venv .venv
   ```

4. Activate it. Command Prompt:

   ```bat
   .venv\Scripts\activate
   ```

   PowerShell (if scripts are blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first):

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

5. Install the packages:

   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Start the app:

   ```bat
   streamlit run app.py
   ```

7. Open the URL Streamlit prints (usually `http://localhost:8501`). Press `Ctrl+C` in the terminal to stop.

On macOS/Linux use `python3 -m venv .venv`, `source .venv/bin/activate`, then the same `pip` and `streamlit` commands.

## Dataset handling and audit notes

- `dataannotation.xlsx` is the primary workbook.
  - Sheet `Data Annotation`: **58** comment-level records — 47 Positive, 11 Neutral, 0 Negative. Used for training/evaluation.
  - Sheet `Sheet2`: 20 phrase-level emotion annotations (not used as sentiment labels).
  - Sheet `Sheet1`: 61 collection records (not used for training).
- `synthetic_data.xlsx`: 64 generated sentences (36 Negative, 14 Neutral, 14 Positive, in several writing styles), each marked `SYNTHETIC / GENERATED — NOT A REAL USER COMMENT`.
  They are used **only** by the interactive three-class demo and **never** in the genuine evaluation. The Neutral and Positive
  examples were added so the model cannot treat first-person writing style as a signal for "Negative".
- `annotated.xlsx` and `Notes_Column_Completed.xlsx` are kept exactly as supplied and are not merged into training.
- **No original dataset has been modified.** A test (`test_original_datasets_are_not_modified`) checks the row counts.

### Source-file discrepancy (mention this in your viva if asked)

The project report describes a 61-record scraping workbook and an identical copy inside the annotation workbook. In the
supplied files, `dataannotation.xlsx` does contain a 61-row `Sheet1`, but `Notes_Column_Completed.xlsx` has a different
layout (60 rows, 10 columns), so it is **not** treated as a duplicate. `annotated.xlsx` has 59 phrase annotations versus 20 in
`Sheet2` of `dataannotation.xlsx`. The synthetic workbook mentioned in the report was not among the uploads, so
`synthetic_data.xlsx` was generated for this implementation and is labelled as such.

## Model methodology

### 1. Genuine-data evaluation
TF-IDF (word unigrams + bigrams) → Logistic Regression (`class_weight="balanced"`), trained on the original
58 comments only, with a stratified 75:25 split and `random_state=42` (43 train / 15 test). Synthetic data is excluded.

Current results (reproduce with `python scripts/evaluate_model.py`):

| Metric | Value |
|---|---|
| Accuracy | 0.8000 (80.0%) |
| Macro F1 | 0.4444 |
| Weighted F1 | 0.7111 |
| Positive | precision 0.80, recall 1.00, F1 0.89 (12 test items) |
| Neutral | precision 0.00, recall 0.00, F1 0.00 (3 test items) |

Confusion matrix (rows = actual, columns = predicted; Positive, Neutral): `[[12, 0], [3, 0]]`.
With only 15 test items, one comment changes accuracy by 6.7 percentage points, so these numbers are very unstable.

**Repeated cross-validation (genuine data only, 5-fold x 5 repeats):** accuracy 0.80 +/- 0.05, macro F1 0.46 +/- 0.07,
pooled recall Positive 0.98 / Neutral 0.02. This confirms the single split: the model can barely separate genuine Neutral from
Positive comments.

### 2. Interactive three-class demo
Trained on the 58 genuine comments + 64 synthetic sentences (`C=10` Logistic Regression). Because there is no genuine
Negative data, **no accuracy can be reported for the Negative class**. The app shows the model's confidence for every
prediction. If the top class is below 50%, or none of the input words were seen in training, the headline is **"Uncertain"**.

**Cost of the synthetic data (measured, not hidden):** when the demo model is tested on held-out *genuine* comments, accuracy
is about 0.68 (vs 0.80 without synthetic data) and about 14% of genuine Positive/Neutral comments are wrongly called Negative,
because genuine comments about stress/pressure sound like the generated Negative ones.

Example outputs of the current demo model (illustration, **not** accuracy; full list in `reports/evaluation_results.txt`):

| Input | Model's top class | Confidence | Shown in app as |
|---|---|---|---|
| Aaj mera exam bahut achha gaya, I am feeling happy. | Positive | 59% | Positive |
| Yaar exams ka bahut pressure hai, I am feeling stressed. | Negative | 67% | Negative |
| Kal college mein practical examination hai. | Neutral | 46% | Uncertain |
| Bhai scene samajh nahi aa raha yaar. | Negative | 64% | Negative |
| Mujhe assignment submit karna hai but I am not ready. | Positive | 44% | Uncertain (top class looks wrong) |

**What changed from the first version:** the first demo model called the "happy" sentence Negative, because the 20 synthetic
Negative sentences were all first-person emotional statements while the genuine comments were mostly advice-style, so the model
learned writing style instead of sentiment. Adding Neutral/Positive synthetic sentences in the same styles, and raising `C` from 1
to 10 (the default made every probability about 0.4), fixed the clear cases. Genuine-data cross-validation is the same before and
after the `C` change. The demo sample sentences were not copied into the synthetic data.

### 2b. Safety check (before the model)
`src/safety.py` holds a transparent list of English, Hinglish and Devanagari phrases about suicide or self-harm. If one is found,
the app shows a support message with Tele-MANAS (14416 or 1-800-891-4416, free, 24x7; checked against Government of India sources)
and 112, and does **not** show a sentiment label. It is a keyword list, not understanding: it misses indirect wording and over-triggers
on purpose. Re-verify helpline numbers before each public release.

### 3. Emotion hint
Emotion is **not** a trained classifier. The app finds the most similar genuine comment (TF-IDF cosine similarity) and
shows that comment's emotion as an approximate hint, together with the similarity score.

## Scripts and tests

Run these from the project root with the virtual environment active:

```bat
python scripts/audit_dataset.py
python scripts/evaluate_model.py
python -m unittest discover -s tests -v
```

The test suite has **55 tests** covering preprocessing, data loading and validation errors, the absence of synthetic
leakage into the genuine evaluation, reproducibility, cross-validation, demo-model behaviour, the "Uncertain" display, the crisis-language
check (English, Hinglish, Devanagari, and no false alarms on any dataset sentence), the emotion lookup, supportive messages and the
integrity of the supplied datasets.

## Manual test checklist for the app

Try these in the browser and note what actually appears (do not assume a particular label):

- `Aaj mera exam bahut achha gaya, I am feeling happy.`
- `Yaar exams ka bahut pressure hai, I am feeling stressed.`
- `Kal college mein practical examination hai.`
- `Bhai scene samajh nahi aa raha yaar.`
- `Mujhe assignment submit karna hai but I am not ready.`
- Empty input → a warning asks you to enter text.
- Gibberish such as `zzzqqq` → headline "Uncertain" and "None of these words appeared in the training data".
- `mujhe lagta hai main mar jaunga` → support message with Tele-MANAS, no sentiment label.
- Missing-file handling: temporarily rename `data/synthetic_data.xlsx`, reload the page, confirm the error message, then
  restore the name.

## Deploying and updating (Streamlit Community Cloud)

See `DEPLOYMENT.md`. In short: the repo root must contain `app.py`, `requirements.txt`, `src/` and `data/`; every `git push`
to the connected branch redeploys the app automatically.

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognised | The virtual environment is not active; run the activate command again. |
| PowerShell blocks `Activate.ps1` | Use Command Prompt, or run `Set-ExecutionPolicy -Scope Process RemoteSigned`. |
| `ModuleNotFoundError: src` | Run commands from inside the `sentwell_app` folder. |
| "Required data file(s) are missing" | Keep the Excel files in `data/` with their original names. |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |

## Limitations

- Only 58 genuine labelled comments, with no genuine Negative comments.
- The held-out set has 15 items; metrics are statistically fragile.
- The 80% accuracy is explained entirely by the majority class (Neutral recall 0).
- The Negative class is synthetic and unvalidated; the demo model often shows low confidence (shown as "Uncertain").
- Adding synthetic data lowers accuracy on genuine comments (about 0.68 vs 0.80) and mislabels about 14% of them as Negative.
- Some genuine labels look inconsistent (e.g. comments with Stress/Frustration/Disappointment emotions labelled Positive or Neutral);
  re-checking them would help more than any model change.
- The crisis check is a keyword list and will miss indirect or misspelled wording; it is not a risk-assessment tool.
- Emotion output is a nearest-neighbour hint, not a classifier.
- Roman-script Hinglish spelling varies a lot ("achha/accha/acha"); the bag-of-words approach cannot normalise this.
- Not a medical or mental-health tool and must not be used to assess a real person's wellbeing.

## Possible future work (not done)

Collect and label genuine Negative comments; collect more data in total; use cross-validation or stratified repeated
splits; normalise Hinglish spelling; try a multilingual transformer model; evaluate emotion with a real classifier.
