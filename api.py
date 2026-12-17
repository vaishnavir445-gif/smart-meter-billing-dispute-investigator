"""
FastAPI service for the Smart Meter Billing Dispute Investigator.

One process serves both the JSON API (/api/...) and the web frontend (static/index.html).
Data: the same simulation as the Streamlit app (seed 42), computed once at startup.

Run:  uvicorn api:app --reload        then open http://localhost:8000   (API docs: /docs)
"""
import json
import pathlib
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import ml
import pipeline as P

ROOT = pathlib.Path(__file__).parent
SEED = 42
STATE = {}


@asynccontextmanager
async def lifespan(app):
    res = P.run(seed=SEED)
    STATE["res"] = res
    STATE["scores"] = ml.score_table(res["bills"])           # Isolation Forest fitted once
    yield
    STATE.clear()


app = FastAPI(title="Smart Meter Billing Dispute Investigator", version="2.0", lifespan=lifespan)


def records(df):
    """DataFrame -> JSON-safe list of dicts (NaN becomes null, dates become ISO strings)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _bills():
    return STATE["res"]["bills"]


LIST_COLS = ["bill_id", "account_id", "customer_name", "category", "cycle", "period_start", "period_end",
             "estimated_bill", "recalc_bill", "actual_bill", "variance", "direction", "codes", "severity"]


# --------------------------------------------------------------------------- system
@app.get("/health")
def health():
    return {"status": "ok", "ready": "res" in STATE}


# --------------------------------------------------------------------------- overview
@app.get("/api/summary")
def summary():
    b = _bills()
    flagged = b[b.needs_verification]
    reasons = b[b.primary_code != "OK"].primary_code.value_counts()
    by_cycle = (b.assign(over=b.variance.clip(lower=0), under=-b.variance.clip(upper=0))
                .groupby("cycle")[["over", "under"]].sum().round(0).reset_index())
    cases = STATE["res"]["case_report"]
    return {
        "bills": len(b), "accounts": int(b.account_id.nunique()),
        "flagged": int(b.needs_verification.sum()),
        "overbilled_rs": round(float(b.variance.clip(lower=0).sum()), 2),
        "underbilled_rs": round(float(-b.variance.clip(upper=0).sum()), 2),
        "complaints": int(b.has_complaint.sum()),
        "substantiated": int((b.complaint_outcome == "SUBSTANTIATED").sum()),
        "cases": len(cases),
        "reason_codes": [{"code": k, "count": int(v)} for k, v in reasons.items()],
        "by_cycle": records(by_cycle),
        "top_cases": records(cases.head(12)[["case_id", "bill_id", "customer_name", "codes", "severity",
                                            "variance", "recommended_action"]]),
    }


# --------------------------------------------------------------------------- bills
@app.get("/api/bills")
def list_bills(flagged: bool | None = None, code: str | None = None, q: str | None = None,
               limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    b = _bills()
    if flagged is not None:
        b = b[b.needs_verification == flagged]
    if code:
        b = b[b.codes.str.contains(code, regex=False)]
    if q:
        ql = q.lower()
        b = b[b.bill_id.str.lower().str.contains(ql, regex=False) | b.account_id.str.lower().str.contains(ql, regex=False)
              | b.customer_name.str.lower().str.contains(ql, regex=False)]
    return {"total": len(b), "items": records(b.iloc[offset:offset + limit][LIST_COLS])}


@app.get("/api/bills/{bill_id}")
def bill_detail(bill_id: str):
    res, b = STATE["res"], _bills()
    row = b[b.bill_id == bill_id]
    if row.empty:
        raise HTTPException(404, f"Bill {bill_id} not found")
    r = row.iloc[0]
    mlb = ml.flag_by_budget(b, STATE["scores"], 0.03)
    m = mlb[mlb.bill_id == bill_id].iloc[0]
    if r.needs_verification:
        verdict = "NEEDS_VERIFICATION"
    elif m.ml_flag:
        verdict = "UNUSUAL_CONSUMPTION"
    else:
        verdict = "OK"
    hist = mlb[mlb.account_id == r.account_id].sort_values("cycle")
    hist = hist.assign(units=hist.recalc_units.fillna(hist.billed_units))
    return {
        "bill_id": bill_id, "verdict": verdict, "customer_name": r.customer_name, "account_id": r.account_id,
        "category": r.category, "cycle": int(r.cycle), "estimated_bill": r.estimated_bill,
        "recalc_bill": None if pd.isna(r.recalc_bill) else float(r.recalc_bill),
        "actual_bill": float(r.actual_bill), "variance": None if pd.isna(r.variance) else float(r.variance),
        "direction": r.direction, "codes": r.codes, "severity": r.severity,
        "recommended_action": r.recommended_action, "has_complaint": bool(r.has_complaint),
        "complaint_outcome": r.complaint_outcome or None,
        "ml_score": round(float(m.ml_score), 4), "ml_flag": bool(m.ml_flag), "ml_note": m.ml_note,
        "explanation": P.explain_bill(res, bill_id),
        "history": records(hist[["cycle", "units", "actual_bill", "needs_verification", "ml_flag"]]),
    }


# --------------------------------------------------------------------------- ML anomalies
@app.get("/api/anomalies")
def anomalies(budget: float = Query(0.03, ge=0.005, le=0.15), limit: int = Query(60, ge=1, le=300)):
    """Bills the rules did NOT flag but whose consumption pattern is unusual (Isolation Forest)."""
    out = ml.flag_by_budget(_bills(), STATE["scores"], budget)
    hits = out[out.ml_flag].sort_values("ml_score", ascending=False)
    cols = ["bill_id", "account_id", "customer_name", "cycle", "actual_bill", "ml_score", "usage_vs_usual", "ml_note"]
    return {"budget": budget, "rule_flagged": int(out.needs_verification.sum()), "ml_flagged": len(hits),
            "items": records(hits.head(limit)[cols].round(3))}


# --------------------------------------------------------------------------- evaluation (precomputed by evaluation.py)
@app.get("/api/evaluation")
def evaluation():
    d = ROOT / "docs"
    try:
        main = pd.read_csv(d / "evaluation_results.csv")
        by = pd.read_csv(d / "novel_fault_recall.csv")
    except FileNotFoundError:
        raise HTTPException(404, "Run `python evaluation.py` first")
    return {"detectors": records(main), "novel_by_type": records(by),
            "note": "5 unseen simulations, 6,750 bills; threshold fixed on 3 validation simulations at a 3% false-alert budget."}


# --------------------------------------------------------------------------- single-bill calculator
class CheckBill(BaseModel):
    category: str = Field(pattern="^(Residential|Commercial)$")
    units: float = Field(ge=0, le=100000)
    period_start: str
    period_end: str
    billed_amount: float = Field(ge=0)


@app.post("/api/check")
def check_bill(body: CheckBill):
    try:
        s, e = pd.Timestamp(body.period_start), pd.Timestamp(body.period_end)
    except Exception:
        raise HTTPException(422, "Dates must look like 2026-03-15")
    if not (0 < (e - s).days <= 62):
        raise HTTPException(422, "Billing period must be 1 to 62 days")
    with P.billing_state(None, None):
        total, parts = P.compute_bill(body.units, body.category, s, e)
    var = round(body.billed_amount - total, 2)
    tol = max(5.0, 0.01 * body.billed_amount)
    verdict = "OVERBILLED" if var > tol else ("UNDERBILLED" if var < -tol else "WITHIN_TOLERANCE")
    return {"recalculated": total, "variance": var, "tolerance": round(tol, 2), "verdict": verdict, "breakdown": parts}


# --------------------------------------------------------------------------- frontend
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")
