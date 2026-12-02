# Changelog

Format: what changed, why, and what it did **not** change.

## Hosted-demo hardening session

### Added
- `src/safety.py` — transparent crisis-language keyword check (English, Hinglish, Devanagari). Runs **before** the model; on a
  match the app shows Tele-MANAS (14416 / 1-800-891-4416, verified against Government of India pages) and 112 instead of a label.
- "Uncertain" headline when top-class confidence is below 50% or no input word is known (`display_label` in `predict_with_confidence`).
- `cross_validate_original()` and `cross_validate_demo()` — repeated stratified 5-fold x 5; the second measures what the synthetic
  data does to **genuine** comments. Shown in the app and in `reports/evaluation_results.txt`.
- `DEPLOYMENT.md`; 16 new tests (39 -> 55).

### Changed
- **Synthetic data 20 -> 64 rows** (36 Negative, 14 Neutral, 14 Positive, mixed writing styles). Reason: the first demo model called
  "...I am feeling happy" Negative because every synthetic Negative sentence was first-person emotional text (style shortcut).
  The loader now accepts the three valid labels; every row must still be marked SYNTHETIC. The original 20 rows are kept.
- `LogisticRegression(C=10)` (was default 1). Reason: default regularisation made every probability about 0.4. Genuine-data
  cross-validation is identical before and after.
- `app.py`: hosted wording (no more "run locally"); input in `st.form`; result kept in `st.session_state`; cache key includes file
  modification time so replaced Excel files retrain; friendly error messages with details only in logs; fixed-order bar chart;
  evaluation caption computed from the run instead of hard-coded; Sheet2 record count read from the file.

### Measured side effects (reported, not hidden)
- Demo model on held-out genuine comments: accuracy ~0.68 (was 0.80 without synthetic data); ~14% of genuine Positive/Neutral
  comments are called Negative. Genuine-only model: unchanged (accuracy 0.80, Neutral recall ~0.02 in cross-validation).

### Deliberately NOT changed
- Original Excel files, genuine labels, evaluation split and `random_state`.
- Genuine labels look inconsistent (Stress/Frustration/Disappointment emotions labelled Positive or Neutral). Left as-is pending the
  author's decision.

### Known limitations of this session's testing
- Streamlit could not be installed in the build sandbox, so `app.py` was run against a stand-in `streamlit` module for empty, normal,
  happy, gibberish, Devanagari, English-crisis, Hindi-crisis and no-submit inputs (no exceptions). Please open the real app once after deploying.

## Final continuation session

### Added
- `scripts/audit_dataset.py` — read-only audit of all workbooks (row counts, label counts, missing/duplicate checks,
  synthetic-vs-genuine overlap check). Saves `reports/dataset_audit.txt`.
- `scripts/evaluate_model.py` — regenerates `reports/evaluation_results.txt` from the code. It reproduced the earlier
  numbers exactly (accuracy 0.8000, macro F1 0.4444, Neutral recall 0).
- `predict_with_confidence()` in `src/sentiment.py` — returns class probabilities, a low-confidence flag (< 50%) and a
  flag when no input word exists in the training vocabulary. **Why:** the demo model is often unsure; users should see that.
- Confidence line and warnings in the app's result panel.
- 32 new tests (7 → 39).
- `CHANGELOG.md`, `VIVA_PREPARATION.md` (25 questions).

### Fixed
- **Devanagari text bug** (`src/preprocessing.py`): Python's `\w` does not match Devanagari vowel signs, so
  "परीक्षा" became "प र क ष". The cleaning regex now keeps the Devanagari block. Found by a new test.
- **README:** the project-structure tree contained literal `\n` characters and was unreadable; rewritten. The README now
  also lists the real metrics, real sample outputs, troubleshooting and the correct test count.
- **app.py:** removed the deprecated `use_container_width` argument (Streamlit has been phasing it out), which is
  safe on both old and new Streamlit versions.

- **Dark-theme readability** (`app.py`): found from a real browser screenshot. The light result card and metric boxes
  inherited white text in Streamlit's dark theme (white on near-white). They now set explicit dark text. Regression test added.

### Deliberately NOT changed
- Original Excel files (verified by a test).
- Model type, TF-IDF settings, split, `random_state`. **No accuracy was improved or tuned.**
- No synthetic data was added to the genuine evaluation.

### Corrected claim from the previous session
- The earlier notes said "41 tests passing". The ZIP that was handed over contained **7** tests. The suite now has 39,
  all passing, and the README states that number.

### Known limitations of this session's testing
- Streamlit could not be installed in the build sandbox (no internet), so `app.py` was verified by compiling it and by
  running it against a stand-in `streamlit` module that records calls (no errors for empty, normal, gibberish and
  Devanagari input). The user later ran it in a real browser (dark theme) and confirmed it works; that screenshot revealed the dark-theme bug above. Please also follow the manual checklist in
  the README on your own computer.

## Earlier sessions (from the hand-over summary)
- Rebuilt preprocessing and sentiment modules; genuine-data evaluation; three-class demo with synthetic Negative data.
- Nearest-text emotion hint and supportive messages; Streamlit dashboard; original 7 unit tests.
