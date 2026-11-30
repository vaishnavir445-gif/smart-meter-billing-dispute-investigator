# Smart Meter Billing Dispute Investigation (Streamlit app)

Rebuilds every electricity bill from its inputs (meter readings, tariff in force, account record),
compares it with the bill that was issued, and flags the cases that need verification.
The data are synthetic: billing problems are planted on purpose and the labels are used only to
measure detection quality.

With the default settings (seed 42, tolerance the larger of Rs 5 or 1 %) the app reproduces the
project report: 1,350 bills, 93 flagged, Rs 59,524 overbilled, Rs 19,146 underbilled,
52 complaints, 18 / 18 tests passed.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface: Investigate a bill, Handle a complaint, Dashboard, Validation & method |
| `pipeline.py` | The notebook logic as a module: data generation, validation, recalculation, reason codes, case report, tests |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Server settings (upload size limit) |
| `.gitignore` | Files git should skip |

## What it does
- **Investigate a bill:** pick a bill (or type one in) and get a verdict, the reason, the amount to refund or rebill, the step-by-step reconstruction and a reply letter for the customer.
- **Handle a complaint:** open a complaint on file or log a new one and get the outcome.
- **Dashboard:** findings, money impact, and the case table with Excel download.
- **Validation & method:** detection quality, the 18 tests, the pipeline and tariff table.

## Using your own data
Choose **Upload my own data** in the sidebar, download the template workbook, edit it (or paste your own rows) and upload it.
Sheets: `accounts`, `meter_readings`, `tariffs` (optional), `estimated_bills`, `actual_bills`, `complaints` (optional).
Each bill period must start and end on two consecutive meter-reading dates.
The **Check one bill** tab lets you type in a single bill and recalculate it.
The online version accepts up to 10,000 bills and a 10 MB file. Do not upload real customer data to a public deployment.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Create a GitHub repository and upload `app.py`, `pipeline.py`, `requirements.txt`, `.gitignore`, `.streamlit/config.toml` and this README to its root.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick the repository and branch, set **Main file path** to `app.py`, choose a short app URL, click **Deploy**.
4. After a minute or two the app is live at `https://<your-app-name>.streamlit.app`.

## Deploy on Streamlit Community Cloud (free)
1. Create a GitHub repository and upload `app.py`, `pipeline.py`, `requirements.txt` and this README to its root.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick the repository and branch, set **Main file path** to `app.py`, choose a short app URL, click **Deploy**.
4. After a minute or two the app is live at `https://<your-app-name>.streamlit.app`.
