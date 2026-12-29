# LifeLink experiment kit (items 10 + 11) – for Mohamed

Everything is ready. You only run the sessions on your laptop, with the integrated app. The analysis and write-up are generated automatically.

## 1. Setup (once, ~2 min, needs internet)
Double-click **`setup.bat`**. It creates its own `.venv` and installs pandas, scipy, statsmodels and matplotlib. It does not touch the app's environment.

## 2. Before the sessions
- If the dynamic skeleton gestures (item 3) work, open `config.py` and set `CONDITIONS = ["hand", "card", "dynamic"]`. Otherwise leave it as `["hand", "card"]`.
- Print `docs/Consent_Form.pdf` (5 copies) and keep `docs/Protocol.pdf` open.
- Start the integrated app (patient screen + nurse screen + vision + YOLO).

## 3. Each participant (10–15 min)
1. Get the consent form signed.
2. Double-click **`run_session.bat`** and type the participant number (1, 2, 3 …). It sets the technique order automatically.
3. Follow the prompts. Press Enter when you finish saying the request, and Enter again when it appears on the nurse screen. Then type y/n and the error count.
4. Every trial is saved immediately to `data/experiment_data.csv`. If something crashes, re-run and continue with the next participant.

## 4. After all 5
Double-click **`analyze.bat`**. It writes `results/Results_Report.html`, which opens in the browser (Ctrl+P → Save as PDF for the submission), plus charts and `Results_Report.md`.

**Send Mazen the whole `data` and `results` folders.** He checks the write-up.

Rules: never edit the CSV numbers by hand. If a trial went wrong, put it in the note, and tell Mazen.
