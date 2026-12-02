# Deploying and updating on Streamlit Community Cloud

## Repository layout (important)
`app.py`, `requirements.txt`, `src/` (with `__init__.py`) and `data/` must be at the **root of the GitHub repo**
(or set "Main file path" to `sentwell_app/app.py` in the app settings if you keep the `sentwell_app/` folder).
File names are case-sensitive on the server: `dataannotation.xlsx`, `synthetic_data.xlsx`.

## Updating an app that is already deployed
1. Replace the changed files in your local copy of the repo (this zip replaces `app.py`, `src/`, `data/synthetic_data.xlsx`,
   `tests/`, `scripts/`, `reports/` and the docs).
2. Commit and push:
   ```
   git add -A
   git commit -m "Add crisis check, Uncertain display, balanced synthetic data"
   git push
   ```
   Or upload the files through the GitHub web page ("Add file" -> "Upload files") and commit.
3. Streamlit Cloud detects the push and redeploys automatically (usually 1-2 minutes). To force it:
   app menu (bottom right) -> **Manage app** -> **Reboot app**.
4. Watch **Manage app -> Logs** for errors. Then open the app and run the manual checklist in `README.md`.

## Free-tier behaviour
Apps with no traffic go to sleep; the next visitor sees a "wake up" button and waits a few seconds. The app trains its small
model on start-up (a few seconds).

## Before each public release
- Re-verify the helpline numbers in `src/safety.py` (Tele-MANAS 14416 / 1-800-891-4416, emergency 112).
- Run `python -m unittest discover -s tests -v` and `python scripts/evaluate_model.py`.
