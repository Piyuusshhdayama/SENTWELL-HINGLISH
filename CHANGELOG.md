# Changelog

Format: what changed, why, and what it did **not** change.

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
