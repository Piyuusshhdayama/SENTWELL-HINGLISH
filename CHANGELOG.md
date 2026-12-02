# Changelog

All notable changes to this project are documented here.

## [1.1.0] - 2026-12-02

### Added
- Safety check (`src/safety.py`): keyword-based detection of self-harm wording in English, Hinglish and Devanagari.
  It runs before the model. When triggered, the app shows helpline information (Tele-MANAS 14416 / 1-800-891-4416 and
  emergency number 112) instead of a sentiment label.
- "Uncertain" result when the top-class probability is below 50% or the input contains no known words.
  Implemented as `display_label` in `predict_with_confidence()`.
- `cross_validate_original()` and `cross_validate_demo()`: repeated stratified 5-fold cross-validation (5 x 5).
  The demo variant measures the effect of the synthetic data on genuine comments.
- `scripts/audit_dataset.py`: read-only audit of all workbooks (row counts, label distribution, missing and duplicate
  values, synthetic-versus-genuine overlap). Writes `reports/dataset_audit.txt`.
- `scripts/evaluate_model.py`: regenerates `reports/evaluation_results.txt` from the code.
- `DEPLOYMENT.md`: deployment and update instructions for Streamlit Community Cloud.
- Unit tests, increased from 7 to 55.

### Changed
- Synthetic training data expanded from 20 to 64 rows (36 Negative, 14 Neutral, 14 Positive) with mixed writing
  styles. The loader accepts all three labels, and every synthetic row remains marked as synthetic. The original 20 rows
  are retained. The expansion removes a shortcut in which first-person emotional wording was learned as "Negative".
- Logistic Regression regularisation changed to `C=10` (previously the default of 1), so probabilities are no longer
  close to 0.4 for every class. Genuine-data cross-validation results are unchanged.
- Demo app text is written for a hosted environment; input is wrapped in `st.form`; results are kept in
  `st.session_state`; the model cache key includes the file modification time, so replaced Excel files trigger retraining.
- Error messages in the app are user-friendly; technical details are written to the logs only.
- The evaluation caption is computed from the run rather than hard-coded.
- Removed the deprecated `use_container_width` argument.

### Fixed
- Devanagari text tokenisation (`src/preprocessing.py`): the cleaning pattern now keeps the Devanagari Unicode block.
  Previously, `परीक्षा` was split into separate characters.
- Dark-theme readability: result cards and metric boxes now set explicit text colours.
- README project structure rendered incorrectly; rewritten with the correct metrics and test count.

### Not changed
- Original Excel files (verified by a test, `test_original_datasets_are_not_modified`).
- Model type, TF-IDF settings, train/test split and `random_state`. No accuracy tuning was performed.
- Genuine labels. Some labels appear inconsistent with their emotion annotations and are documented in the README.

### Known limitations
- The app was verified in a headless environment and in a browser on a dark-theme display. Run the manual checklist in
  `README.md` after each deployment.

## [1.0.0]

### Added
- Initial Streamlit prototype: TF-IDF and Logistic Regression sentiment model, nearest-text emotion hint, supportive
  messages and seven unit tests.
