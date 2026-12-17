# Smart Meter Billing Dispute Investigator

[![CI](https://github.com/<your-username>/smart-meter-billing-dispute-investigator/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/smart-meter-billing-dispute-investigator/actions)

Rebuilds every electricity bill from its inputs (meter readings, tariff in force, account record), compares it
with the bill that was issued, and flags the cases that need verification. A **rule engine** explains billing-side
errors; an **Isolation Forest layer** catches meter-side faults that the rules cannot see.

## Why two layers
Recalculating a bill from the meter readings catches wrong tariffs, missing proration, duplicate charges, missing or
backwards readings, and account/meter mix-ups. It cannot catch a *faulty meter*: a stuck register, a wrong CT ratio,
drift or unexplained load all produce a bill that matches the readings. For those, `ml.py` scores each bill's
consumption against the account's own history and its peer cohort (season-adjusted).

## Results (held-out)
Threshold fixed on 3 validation simulations at a 3 % false-alert budget, then scored once on 5 unseen simulations
(6,750 bills, 815 planted faults, 344 of them meter-side). Reproduce with `python evaluation.py`.

| Detector | Recall: rule faults | Recall: meter-side faults | Rs of mis-billing caught | False-alert rate | Precision |
|---|---|---|---|---|---|
| Rules only | 100 % | 0 % | 44.3 % | 0.0 % | 100 % |
| Robust z-score only | 4.7 % | 29.1 % | 23.6 % | 3.4 % | 37.4 % |
| Isolation Forest only | 1.9 % | 32.8 % | 26.4 % | 2.7 % | 42.8 % |
| Rules + robust z-score | 100 % | 29.1 % | 65.9 % | 3.4 % | 73.7 % |
| **Rules + Isolation Forest** | **100 %** | **32.8 %** | **70.1 %** | **2.7 %** | **78.2 %** |

Meter-side recall by type: stuck meter 100 %, one-off consumption spike 50 %, CT-ratio error 24 %, slow drift 4 %.

**Read this honestly.** The hybrid recovers about 26 more points of mis-billed rupees than rules alone. Isolation
Forest beats a plain robust z-score by only ~4 recall points (within noise at this sample size), and slow meter drift
is largely missed at monthly resolution. Rule-engine recall of 100 % is a regression check, not a performance claim:
the planted rule faults and the rules share definitions.

## Data
- **Consumption:** real daily kWh of one household (UCI *Individual Household Electric Power Consumption*, 2006-2010,
  CC BY 4.0; see `data/README.md`). Each simulated account gets its own trajectory cut from that series (random year,
  +/- 45 day calendar shift, noise, rescaled to its monthly level), so real volatility and holiday dips are kept.
  Limitation: all trajectories derive from one household. Swap `realdata.load_daily()` for a multi-household set
  (e.g. London Smart Meters) to remove this.
- **Billing layer:** synthetic accounts, slab tariffs (with a 1 Apr 2026 change), estimated and actual bills,
  complaints. Faults are planted and labelled; labels are used only for evaluation, never for fitting.
- Do not upload real customer data to a public deployment.

## Files
| File | Purpose |
|---|---|
| `api.py` | FastAPI service: JSON API (`/api/...`, docs at `/docs`) and the web frontend |
| `static/index.html` | Custom single-page frontend (overview, investigate, ML anomalies, bill check, evaluation) |
| `Dockerfile`, `render.yaml` | Container + one-click deploy on Render |
| `app.py` | Streamlit analyst app: Investigate a bill, Handle a complaint, Dashboard (incl. ML anomalies), About & tests (incl. held-out evaluation) |
| `pipeline.py` | Data generation, meter validation, recalculation, reason codes, case report, Excel export, 18 in-app checks |
| `ml.py` | Season-adjusted features, Isolation Forest scoring, robust-z baseline, budget-based flagging |
| `realdata.py` | Real-consumption sampler |
| `evaluation.py` | Held-out evaluation: rules vs baseline vs ML vs hybrid, per fault type and in rupees |
| `tests/` | pytest suite (billing maths, data, pipeline, ML incl. label-leak and row-order checks, API endpoints) |
| `docs/` | Evaluation result tables (CSV) |

## Run locally
```
pip install -r requirements-dev.txt
streamlit run app.py
python -m pytest -q
python evaluation.py        # ~1 minute; refreshes docs/*.csv
```

## API + web app
```
pip install -r requirements-api.txt
uvicorn api:app --reload          # http://localhost:8000  (interactive API docs: /docs)
docker build -t billing-investigator . && docker run -p 8000:8000 billing-investigator
```
| Endpoint | Returns |
|---|---|
| `GET /api/summary` | Headline numbers, reason-code counts, money impact per cycle, top cases |
| `GET /api/bills?flagged=&code=&q=` | Filtered bill list |
| `GET /api/bills/{bill_id}` | Verdict, step-by-step reconstruction, ML score, account history |
| `GET /api/anomalies?budget=0.03` | Bills the rules missed but the Isolation Forest finds unusual |
| `GET /api/evaluation` | Held-out evaluation tables |
| `POST /api/check` | Recalculate a single bill from units and dates |

## Using your own data
Choose **Upload my own data** in the sidebar, download the template workbook, edit it and upload it. Sheets:
`accounts`, `meter_readings`, `tariffs` (optional), `estimated_bills`, `actual_bills`, `complaints` (optional).
Each bill period must start and end on two consecutive meter-reading dates. Limit: 10,000 bills, 10 MB.
ML flags work on uploaded data (no labels needed); detection-quality figures do not.

## Deploy
- **API + web app (Render, free tier):** New > Blueprint > pick this repo (it reads `render.yaml`). The free tier sleeps after
  15 minutes idle and takes about a minute to wake; the page shows a "waking the server" screen while it retries.
- **Streamlit analyst app:** https://share.streamlit.io, main file `app.py`.

## Roadmap
- Device-identity layer: validate that readings arrive from the registered communication module (IMEI/SIM binding)
  to catch cloned or swapped modems, with a streaming simulator for near-real-time checks.
- Multi-household real data; SHAP explanations per flag; sub-cycle (daily) data for drift detection.
