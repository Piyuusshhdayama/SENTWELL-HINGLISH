# SENTWELL-HINGLISH

Hinglish Sentiment and Emotion Analysis for Student Wellbeing — an educational Streamlit prototype
built with Python, pandas, scikit-learn (TF-IDF + Logistic Regression) and Streamlit.

> **Read this first (honest summary):** the project has only **58 genuine human-labelled comments**
> (47 Positive, 11 Neutral, **0 Negative**). The model reaches 80.0% held-out accuracy, but it predicts
> *every* held-out comment as Positive, so **Neutral recall is 0** and accuracy only reflects the majority class.
> The Negative class in the interactive demo is learned from **20 synthetic (generated) sentences** and has never been
> tested on genuine data. See [Limitations](#limitations).

## Project structure

```text
sentwell_app/
├── app.py                      # Streamlit web interface
├── requirements.txt            # Python packages needed
├── README.md                   # this file
├── CHANGELOG.md                # what was changed and why
├── VIVA_PREPARATION.md         # 25 viva questions with simple answers
├── data/
│   ├── dataannotation.xlsx         # primary genuine data (3 sheets)
│   ├── synthetic_data.xlsx         # 20 generated Negative examples (demo only)
│   ├── annotated.xlsx              # supplied reference file (not used for training)
│   └── Notes_Column_Completed.xlsx # supplied reference file (not used for training)
├── src/
│   ├── preprocessing.py        # clean_text()
│   ├── sentiment.py            # loading data, model, evaluation, confidence
│   ├── emotion.py              # nearest-comment emotion hint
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
- `synthetic_data.xlsx`: 20 generated Negative sentences, each marked `SYNTHETIC / GENERATED — NOT A REAL USER COMMENT`.
  They are used **only** by the interactive three-class demo and **never** in the genuine evaluation.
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

### 2. Interactive three-class demo
Trained on 47 Positive + 11 Neutral genuine comments + 20 synthetic Negative sentences. Because there is no genuine
Negative data, **no accuracy can be reported for the Negative class**. The app therefore displays the model's confidence
for every prediction and warns when confidence is below 50% or when none of the input words were seen in training.

Example outputs of the current demo model (illustration of uncertainty, **not** accuracy):

| Input | Predicted | Confidence |
|---|---|---|
| Aaj mera exam bahut achha gaya, I am feeling happy. | Negative | 40% (Positive 37%) — low confidence; looks wrong |
| Yaar exams ka bahut pressure hai, I am feeling stressed. | Negative | 47% |
| Kal college mein practical examination hai. | Negative | 44% |
| Bhai scene samajh nahi aa raha yaar. | Negative | 47% |
| Mujhe assignment submit karna hai but I am not ready. | Positive | 39% |

These results were *not* tuned or cherry-picked. They show the real limitation: with so little data the demo model
often leans towards Negative. For example, "happy" appears in no training sentence, so it adds no evidence, while recognised words such as
"feeling" occur only in a synthetic Negative sentence.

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

The test suite has **39 tests** covering preprocessing, data loading and validation errors, the absence of synthetic
leakage into the genuine evaluation, reproducibility, demo-model behaviour, confidence output, the emotion lookup,
supportive messages and the integrity of the supplied datasets.

## Manual test checklist for the app

Try these in the browser and note what actually appears (do not assume a particular label):

- `Aaj mera exam bahut achha gaya, I am feeling happy.`
- `Yaar exams ka bahut pressure hai, I am feeling stressed.`
- `Kal college mein practical examination hai.`
- `Bhai scene samajh nahi aa raha yaar.`
- `Mujhe assignment submit karna hai but I am not ready.`
- Empty input → a warning asks you to enter text.
- Gibberish such as `zzzqqq` → "None of these words appeared in the training data".
- Missing-file handling: temporarily rename `data/synthetic_data.xlsx`, reload the page, confirm the error message, then
  restore the name.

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
- The Negative class is synthetic and unvalidated; the demo model often shows low confidence.
- Emotion output is a nearest-neighbour hint, not a classifier.
- Roman-script Hinglish spelling varies a lot ("achha/accha/acha"); the bag-of-words approach cannot normalise this.
- Not a medical or mental-health tool and must not be used to assess a real person's wellbeing.

## Possible future work (not done)

Collect and label genuine Negative comments; collect more data in total; use cross-validation or stratified repeated
splits; normalise Hinglish spelling; try a multilingual transformer model; evaluate emotion with a real classifier.
