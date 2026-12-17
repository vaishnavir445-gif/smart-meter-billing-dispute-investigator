"""
Smart Meter Billing Dispute Investigation - pipeline.

Billing engine: data generation (real consumption dynamics + planted faults), meter validation,
bill recalculation, reason codes and case reports. The ML layer is in ml.py and the held-out
evaluation in evaluation.py. Defaults (seed 42): 1,350 bills, 94 flagged by rules.

Stages
  1. generate_data      synthetic tables with planted billing problems (hidden labels)
  2. validate readings  missing reads, rollbacks, duplicates, billing cycles, estimation rule
  3. analyse            tariff/account checks, recalculation, comparison, reason codes
  4. build_cases        severity, complaint outcome, recommended action, case report
  5. export / tests     Excel report and the 18 automated tests
"""
import io
import threading
from contextlib import contextmanager

import numpy as np
import pandas as pd
import openpyxl

# --------------------------------------------------------------------------- constants
N_ACCOUNTS = 150
READ_DATES = [pd.Timestamp(2026, m, 15) for m in range(1, 11)]   # 10 reads -> 9 billing cycles
N_CYCLES = len(READ_DATES) - 1
DATE_IDX = {d: k for k, d in enumerate(READ_DATES)}
DEFAULT_UNITS = {"Residential": 180, "Commercial": 480}

# --------------------------------------------------------------------------- tariffs
# Slabs: first X units, next Y units, rest.  The tariff changes on 1 Apr 2026.
tariffs = pd.DataFrame([
    ["R-2025", "Residential", "2025-04-01", "2026-03-31",  60, 100, 4.5, 300, 7.0, 10.0],
    ["R-2026", "Residential", "2026-04-01", None,          70, 100, 5.0, 300, 7.5, 11.0],
    ["C-2025", "Commercial",  "2025-04-01", "2026-03-31", 150, 200, 6.5, 500, 9.0, 12.0],
    ["C-2026", "Commercial",  "2026-04-01", None,         170, 200, 7.0, 500, 9.5, 12.5],
], columns=["tariff_id", "category", "effective_from", "effective_to", "fixed_charge",
            "slab1_limit", "slab1_rate", "slab2_limit", "slab2_rate", "slab3_rate"])
tariffs["effective_from"] = pd.to_datetime(tariffs["effective_from"])
tariffs["effective_to"] = pd.to_datetime(tariffs["effective_to"]).fillna(pd.Timestamp("2100-12-31"))
TARIFF = tariffs.set_index("tariff_id")

_DEFAULT_TARIFFS = tariffs.copy()
_DEFAULT_READ_DATES = list(READ_DATES)


def set_tariffs(df):
    """Make `df` the tariff table used by every billing function (defaults if None)."""
    global tariffs, TARIFF
    t = (_DEFAULT_TARIFFS if df is None else df).copy()
    t["effective_from"] = pd.to_datetime(t["effective_from"])
    t["effective_to"] = pd.to_datetime(t["effective_to"]).fillna(pd.Timestamp("2100-12-31"))
    tariffs = t.reset_index(drop=True)
    TARIFF = tariffs.set_index("tariff_id")


def set_calendar(dates):
    """Set the meter-reading dates that define the billing cycles."""
    global READ_DATES, N_CYCLES, DATE_IDX
    READ_DATES = [pd.Timestamp(d) for d in dates]
    N_CYCLES = len(READ_DATES) - 1
    DATE_IDX = {d: k for k, d in enumerate(READ_DATES)}


_LOCK = threading.RLock()


@contextmanager
def billing_state(tariff_df=None, dates=None):
    """
    Streamlit shares this module between all visitors, so the tariff table and reading calendar
    (module globals) must not be changed by two sessions at once. Everything that reads or sets them
    runs inside this block: it takes a lock, sets the tariffs/calendar (None = the defaults),
    and puts the previous values back on exit.
    """
    with _LOCK:
        old_t, old_d = tariffs.copy(), list(READ_DATES)
        try:
            set_tariffs(tariff_df)
            set_calendar(_DEFAULT_READ_DATES if dates is None else dates)
            yield
        finally:
            set_tariffs(old_t)
            set_calendar(old_d)


def tariff_for(category, d):
    """Tariff version in force for a category on date d."""
    m = tariffs[(tariffs.category == category) & (tariffs.effective_from <= d) & (tariffs.effective_to >= d)]
    return None if m.empty else TARIFF.loc[m.iloc[0].tariff_id]


def energy_charge(units, t, days):
    """Slab-based energy charge; slab limits scale with the number of days in the segment."""
    f = days / 30
    l1, l2 = t.slab1_limit * f, t.slab2_limit * f
    c = min(units, l1) * t.slab1_rate
    if units > l1:
        c += (min(units, l2) - l1) * t.slab2_rate
    if units > l2:
        c += (units - l2) * t.slab3_rate
    return c


def expected_tariff_ids(category, start, end):
    """Tariff versions that must appear in a billing period [start, end)."""
    ids, cur = [], start
    while cur < end:
        t = tariff_for(category, cur)
        ids.append(t.name)
        cur = min(end, t.effective_to + pd.Timedelta(days=1))
    return ids


def compute_bill(units, category, start, end, force_tariff=None):
    """
    Bill for consumption over [start, end). If a tariff change falls inside the period,
    units and fixed charge are split by days (proration).
    force_tariff = apply ONE tariff id to the whole period (simulates billing-system mistakes).
    Returns (total, breakdown list).
    """
    total_days = (end - start).days
    parts, cur = [], start
    while cur < end:
        t = TARIFF.loc[force_tariff] if force_tariff else tariff_for(category, cur)
        seg_end = end if force_tariff else min(end, t.effective_to + pd.Timedelta(days=1))
        d = (seg_end - cur).days
        u = units * d / total_days
        parts.append(dict(tariff_id=t.name, days=d, units=round(u, 2),
                          energy=round(energy_charge(u, t, d), 2),
                          fixed=round(t.fixed_charge * d / total_days, 2)))
        cur = seg_end
    return round(sum(p["energy"] + p["fixed"] for p in parts), 2), parts


# --------------------------------------------------------------------------- 1. data generation
RULE_FAULTS = {"READING_GAP", "METER_ROLLBACK", "ACCOUNT_MISMATCH", "PRORATION_MISSING", "STALE_TARIFF",
               "WRONG_CATEGORY_TARIFF", "CALC_ERROR", "DUPLICATE_FIXED_CHARGE"}
# "Novel" faults: the meter itself is wrong, so the bill agrees with the readings and the rule engine
# cannot see them. Only consumption-pattern analysis (ml.py) can.
NOVEL_FAULTS = {"METER_STUCK", "CT_MULTIPLIER", "METER_DRIFT", "CONSUMPTION_SPIKE"}


def generate_data(seed=42, consumption="real", novel_faults=True):
    """
    Synthetic tables. Problems are planted on purpose; labels stay in `injected_issue`.
    consumption = "real" (cycle usage cut from a real household's daily kWh) or "synthetic" (seasonal normal).
    novel_faults = also plant meter-side faults that the rule engine is blind to.
    """
    from realdata import sample_cycle_units
    rng = np.random.default_rng(seed)

    # ---- accounts ----
    first = ["Aarav", "Vivaan", "Aditya", "Ananya", "Diya", "Ishaan", "Kavya", "Meera", "Rohan", "Saanvi",
             "Tanvi", "Arjun", "Neha", "Pranav", "Riya", "Siddharth", "Sneha", "Varun", "Isha", "Karan"]
    last = ["Patil", "Deshmukh", "Kulkarni", "Joshi", "Shinde", "Pawar", "More", "Jadhav", "Gokhale",
            "Kale", "Naik", "Bhosale"]
    accounts = pd.DataFrame({
        "account_id": [f"ACC{1000+i}" for i in range(N_ACCOUNTS)],
        "customer_name": [f"{rng.choice(first)} {rng.choice(last)}" for _ in range(N_ACCOUNTS)],
        "category": rng.choice(["Residential", "Commercial"], N_ACCOUNTS, p=[0.8, 0.2]),
        "meter_id": [f"MTR{5000+i}" for i in range(N_ACCOUNTS)],
        "area": rng.choice(["Kothrud", "Baner", "Hadapsar", "Wakad", "Viman Nagar"], N_ACCOUNTS),
        "sanctioned_load_kw": rng.choice([3, 5, 7.5, 10], N_ACCOUNTS),
    })

    # ---- true consumption (kWh per cycle) and cumulative meter readings ----
    base = np.where(accounts.category == "Residential",
                    rng.normal(180, 50, N_ACCOUNTS), rng.normal(480, 110, N_ACCOUNTS)).clip(40)
    if consumption == "real":
        true_units = sample_cycle_units(rng, READ_DATES, base)
    else:
        season = np.array([1.0, 1.0, 1.1, 1.25, 1.3, 1.2, 1.0, 1.0, 1.0])          # summer bump
        true_units = (base[:, None] * season[None, :] * rng.normal(1, 0.06, (N_ACCOUNTS, N_CYCLES))).round(1)
    start_read = rng.integers(1000, 30000, N_ACCOUNTS)

    # ---- which accounts get which planted problem (disjoint groups) ----
    res_pool = [i for i in range(N_ACCOUNTS) if accounts.category[i] == "Residential"]
    cat_idx = list(rng.choice(res_pool, 5, replace=False))                    # residential on commercial tariff
    pool = [i for i in rng.permutation(N_ACCOUNTS) if i not in cat_idx]

    def take(n):
        return [pool.pop() for _ in range(n)]

    gap_idx, roll_idx, dup_idx = take(10), take(5), take(6)
    mism_idx, prorate_idx, stale_idx = take(6), take(18), take(8)
    calc_idx, dupfix_idx = take(6), take(5)
    stuck_idx, ct_idx, drift_idx, spike_idx = (take(6), take(6), take(6), take(10)) if novel_faults else ([], [], [], [])

    # ---- meter-side faults: what the meter registers differs from what the customer really used ----
    meter_units = true_units.copy()
    novel_label = {}                                                         # (account, cycle) -> label
    for i in stuck_idx:                                                      # register frozen for 2 cycles
        c0 = int(rng.integers(2, 7))
        for c in (c0, c0 + 1):
            meter_units[i, c] = 0.0
            novel_label[(i, c)] = "METER_STUCK"
    for i in ct_idx:                                                         # wrong CT ratio: x2 for 3 cycles
        c0 = int(rng.integers(2, 6))
        for c in range(c0, c0 + 3):
            meter_units[i, c] *= 2.0
            novel_label[(i, c)] = "CT_MULTIPLIER"
    for i in drift_idx:                                                      # over-registering that grows 8 % a cycle
        c0 = int(rng.integers(2, 5))
        for c in range(c0, N_CYCLES):
            meter_units[i, c] *= 1 + 0.08 * (c - c0 + 1)
            if c - c0 >= 1:
                novel_label[(i, c)] = "METER_DRIFT"
    for i in spike_idx:                                                      # one-off unexplained load
        c = int(rng.integers(1, N_CYCLES))
        meter_units[i, c] *= rng.uniform(1.6, 2.2)
        novel_label[(i, c)] = "CONSUMPTION_SPIKE"
    meter_units = meter_units.round(1)
    true_read = np.hstack([start_read[:, None], start_read[:, None] + np.cumsum(meter_units, axis=1)])

    def meter(i):
        return accounts.meter_id[i]

    gap_k = {meter(i): int(rng.integers(2, 9)) for i in gap_idx}              # read index that is missing
    roll_k = {meter(i): int(rng.integers(2, 9)) for i in roll_idx}            # read index that goes backwards
    dup_k = {meter(i): int(rng.integers(1, 9)) for i in dup_idx}              # read index entered twice

    # ---- raw meter readings table ----
    rows = [(accounts.meter_id[i], READ_DATES[k], float(true_read[i, k]), "ACTUAL")
            for i in range(N_ACCOUNTS) for k in range(len(READ_DATES))]
    readings = pd.DataFrame(rows, columns=["meter_id", "read_date", "reading_kwh", "read_type"])

    drop = [(m, READ_DATES[k]) for m, k in gap_k.items()]
    readings = readings[~readings.set_index(["meter_id", "read_date"]).index.isin(drop)].reset_index(drop=True)
    for m, k in roll_k.items():
        i = accounts.index[accounts.meter_id == m][0]
        mask = (readings.meter_id == m) & (readings.read_date == READ_DATES[k])
        readings.loc[mask, "reading_kwh"] = float(true_read[i, k - 1]) - int(rng.integers(20, 200))
    dups = [readings[(readings.meter_id == m) & (readings.read_date == READ_DATES[k])] for m, k in dup_k.items()]
    readings = pd.concat([readings] + dups, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)

    # ---- what the BILLING SYSTEM saw and did ----
    raw_map = {(r.meter_id, DATE_IDX[r.read_date]): r.reading_kwh
               for r in readings.drop_duplicates(["meter_id", "read_date"]).itertuples()}

    clean_idx = [i for i in range(N_ACCOUNTS) if i not in gap_idx + roll_idx + stuck_idx + ct_idx + drift_idx + spike_idx]  # donors
    mismatch_plan = {}
    for i in mism_idx:
        donor = meter(int(rng.choice([j for j in clean_idx if j != i])))
        c0 = int(rng.integers(1, 8))
        for c in range(c0, min(c0 + int(rng.integers(1, 3)), N_CYCLES)):
            mismatch_plan[(i, c)] = donor

    tariff_plan = {}                           # (account, cycle) -> (tariff forced by the system, label)
    for i in prorate_idx:                      # new tariff applied to the whole straddling cycle
        tariff_plan[(i, 2)] = (f"{accounts.category[i][0]}-2026", "PRORATION_MISSING")
    for i in stale_idx:                        # old tariff still applied after 1 Apr
        c0 = int(rng.integers(3, 7))
        for c in (c0, c0 + 1):
            tariff_plan[(i, c)] = (f"{accounts.category[i][0]}-2025", "STALE_TARIFF")
    for i in cat_idx:                          # residential customer on commercial tariff
        c0 = int(rng.integers(4, 8))
        for c in (c0, c0 + 1):
            tariff_plan[(i, c)] = ("C-2026", "WRONG_CATEGORY_TARIFF")
    calc_plan = {(i, int(rng.integers(0, N_CYCLES))): "CALC_ERROR" for i in calc_idx}
    dupfix_plan = {(i, int(rng.integers(0, N_CYCLES))): "DUPLICATE_FIXED_CHARGE" for i in dupfix_idx}

    complaint_text = ["Bill is much higher than usual", "Charged for units I did not use",
                      "Sudden jump in bill this month", "Meter reading looks wrong",
                      "Tariff seems incorrect on my bill"]
    est_rows, act_rows, comp_rows = [], [], []

    for i in range(N_ACCOUNTS):
        a = accounts.loc[i]
        cat = a.category
        for c in range(N_CYCLES):
            start, end = READ_DATES[c], READ_DATES[c + 1]
            bill_id = f"BILL-{a.account_id}-{c+1:02d}"
            hist = meter_units[i, max(0, c - 3):c]
            avg_hist = hist.mean() if len(hist) else DEFAULT_UNITS[cat]

            # provisional (estimated) bill, issued before the meter is read
            est_bill, _ = compute_bill(avg_hist * rng.uniform(0.95, 1.05), cat, start, end)
            est_rows.append(dict(bill_id=bill_id, account_id=a.account_id, cycle=c + 1,
                                 period_start=start, period_end=end, estimated_bill=est_bill))

            # actual bill: what the billing system really generated
            issue, billed_meter = "NONE", a.meter_id
            if (i, c) in mismatch_plan:
                billed_meter, issue = mismatch_plan[(i, c)], "ACCOUNT_MISMATCH"
            s, e = raw_map.get((billed_meter, c)), raw_map.get((billed_meter, c + 1))
            if s is None or e is None:                   # missing read -> system assumes high usage
                units, issue = avg_hist * 1.35, "READING_GAP"
            else:
                units = max(e - s, 0.0)
            if roll_k.get(a.meter_id) in (c, c + 1):
                issue = "METER_ROLLBACK"
            if (i, c) in novel_label:
                issue = novel_label[(i, c)]
            forced, label = tariff_plan.get((i, c), (None, None))
            if label:
                issue = label
            total, parts = compute_bill(units, cat, start, end, force_tariff=forced)
            if (i, c) in calc_plan:
                total, issue = round(total * rng.uniform(1.08, 1.20), 2), "CALC_ERROR"
            if (i, c) in dupfix_plan:
                total, issue = round(total + sum(p["fixed"] for p in parts), 2), "DUPLICATE_FIXED_CHARGE"
            correct, _ = compute_bill(true_units[i, c], cat, start, end)     # what the customer should have paid
            act_rows.append(dict(bill_id=bill_id, account_id=a.account_id, cycle=c + 1,
                                 period_start=start, period_end=end, billed_meter_id=billed_meter,
                                 billed_units=round(units, 1),
                                 applied_tariff_id="+".join(sorted({p["tariff_id"] for p in parts})),
                                 actual_bill=total, injected_issue=issue, correct_bill=correct))

            # complaints: more likely when the customer was really overcharged
            over = total - correct
            tol_ = max(5, 0.01 * correct)
            p = 0.55 if over > tol_ else (0.06 if over < -tol_ else 0.012)
            if rng.random() < p:
                comp_rows.append(dict(complaint_id=f"CMP-{len(comp_rows)+1:04d}", account_id=a.account_id,
                                      bill_id=bill_id,
                                      complaint_date=end + pd.Timedelta(days=int(rng.integers(1, 20))),
                                      complaint_text=rng.choice(complaint_text)))

    return dict(accounts=accounts, readings=readings, tariffs=tariffs,
                estimated_bills=pd.DataFrame(est_rows), actual_bills=pd.DataFrame(act_rows),
                complaints=pd.DataFrame(comp_rows),
                gap_k=gap_k, roll_k=roll_k, dup_k=dup_k)


# --------------------------------------------------------------------------- 2. meter validation
def validate_readings(readings, accounts):
    """Mark every meter x read date as OK / MISSING / ROLLBACK; remove duplicates; build cycles."""
    r = readings.copy()
    r["is_duplicate"] = r.duplicated(["meter_id", "read_date"], keep="first")
    dup_log = r[r.is_duplicate][["meter_id", "read_date", "reading_kwh"]]

    clean = r[~r.is_duplicate].sort_values(["meter_id", "read_date"]).copy()
    clean["prev_reading"] = clean.groupby("meter_id").reading_kwh.shift()
    clean["rollback"] = clean.reading_kwh < clean.prev_reading

    grid = pd.MultiIndex.from_product([accounts.meter_id, READ_DATES],
                                      names=["meter_id", "read_date"]).to_frame(index=False)
    grid = grid.merge(clean[["meter_id", "read_date", "reading_kwh", "prev_reading", "rollback"]],
                      on=["meter_id", "read_date"], how="left")
    grid["rollback"] = grid["rollback"].fillna(False).astype(bool)
    grid["status"] = np.where(grid.reading_kwh.isna(), "MISSING", np.where(grid.rollback, "ROLLBACK", "OK"))
    reading_issues = grid[grid.status != "OK"].copy()

    # billing cycles: units are only trustworthy if BOTH end readings are OK
    rd = grid.pivot(index="meter_id", columns="read_date", values="reading_kwh")
    st = grid.pivot(index="meter_id", columns="read_date", values="status")
    cyc_rows = []
    for m in accounts.meter_id:
        hist = []                                        # valid unit history for the estimation rule
        for c in range(N_CYCLES):
            s_d, e_d = READ_DATES[c], READ_DATES[c + 1]
            ok = (st.loc[m, s_d] == "OK") and (st.loc[m, e_d] == "OK")
            if ok:
                units = rd.loc[m, e_d] - rd.loc[m, s_d]
                hist.append(units)
                recalc_units, basis = units, "READINGS"
            elif hist:                                   # estimation rule: mean of last 3 valid cycles
                units, recalc_units, basis = np.nan, float(np.mean(hist[-3:])), "ESTIMATION_RULE"
            else:
                units, recalc_units, basis = np.nan, np.nan, "NONE"
            cyc_rows.append(dict(meter_id=m, cycle=c + 1, start_status=st.loc[m, s_d],
                                 end_status=st.loc[m, e_d], verifiable=ok, units=units,
                                 recalc_units=recalc_units, recalc_basis=basis))
    return dict(dup_log=dup_log, clean=clean, grid=grid, reading_issues=reading_issues,
                cycles=pd.DataFrame(cyc_rows))


# --------------------------------------------------------------------------- 3. recalculate and compare
PRIORITY = ["ACCOUNT_METER_MISMATCH", "READING_GAP", "METER_ROLLBACK", "TARIFF_CATEGORY_MISMATCH",
            "TARIFF_DATE_MISMATCH", "PRORATION_MISSING", "DUPLICATE_FIXED_CHARGE", "UNEXPLAINED_VARIANCE"]

ACTION = {
    "ACCOUNT_METER_MISMATCH": "Re-link account to the correct meter and rebill from its registered meter readings",
    "READING_GAP": "Take a field reading, replace assumed units with actual consumption and rebill",
    "METER_ROLLBACK": "Verify meter (typo / replacement / rollover), correct the reading and rebill both affected cycles",
    "TARIFF_CATEGORY_MISMATCH": "Move customer to the correct tariff category and refund the difference",
    "TARIFF_DATE_MISMATCH": "Apply the tariff version effective on the billed dates and rebill",
    "PRORATION_MISSING": "Split the cycle at the tariff change date, prorate units and fixed charge, rebill",
    "DUPLICATE_FIXED_CHARGE": "Reverse the duplicate fixed charge",
    "UNEXPLAINED_VARIANCE": "Audit the billing calculation; manual review needed",
    "OK": "No discrepancy found. Reply to customer with the bill reconstruction",
}


def analyse(data, val, tol_abs=5.0, tol_pct=0.01):
    """Tariff and account validation, recalculation, comparison and reason codes."""
    accounts, actual_bills, estimated_bills = data["accounts"], data["actual_bills"], data["estimated_bills"]
    bills = (actual_bills
             .merge(estimated_bills[["bill_id", "estimated_bill"]], on="bill_id")
             .merge(accounts[["account_id", "customer_name", "category", "meter_id", "area"]], on="account_id")
             .merge(val["cycles"], on=["meter_id", "cycle"], how="left"))

    rc_total, rc_parts, fixed_total, exp_ids = [], [], [], []
    for b in bills.itertuples():
        exp_ids.append(expected_tariff_ids(b.category, b.period_start, b.period_end))
        if pd.isna(b.recalc_units):
            rc_total.append(np.nan); rc_parts.append([]); fixed_total.append(np.nan)
        else:
            t, parts = compute_bill(b.recalc_units, b.category, b.period_start, b.period_end)
            rc_total.append(t); rc_parts.append(parts); fixed_total.append(sum(p["fixed"] for p in parts))
    bills["recalc_bill"] = rc_total
    bills["recalc_parts"] = rc_parts
    bills["fixed_total"] = fixed_total
    bills["expected_tariffs"] = ["+".join(sorted(set(x))) for x in exp_ids]

    bills["variance"] = (bills.actual_bill - bills.recalc_bill).round(2)           # actual - recalculated
    bills["est_vs_actual"] = (bills.actual_bill - bills.estimated_bill).round(2)
    bills["est_vs_actual_pct"] = (100 * bills.est_vs_actual / bills.estimated_bill).round(1)
    bills["tolerance"] = np.maximum(tol_abs, tol_pct * bills.actual_bill)

    def tariff_check(b):
        applied, expected = set(b.applied_tariff_id.split("+")), set(b.expected_tariffs.split("+"))
        if any(TARIFF.loc[t].category != b.category for t in applied):
            return "TARIFF_CATEGORY_MISMATCH"
        if applied != expected:
            return "PRORATION_MISSING" if (applied < expected) else "TARIFF_DATE_MISMATCH"
        return ""
    bills["tariff_issue"] = bills.apply(tariff_check, axis=1)

    def classify(b):
        codes = []
        if b.billed_meter_id != b.meter_id:
            codes.append("ACCOUNT_METER_MISMATCH")
        if not b.verifiable:
            codes.append("READING_GAP" if "MISSING" in (b.start_status, b.end_status) else "METER_ROLLBACK")
        if b.tariff_issue:
            codes.append(b.tariff_issue)
        if not codes and pd.notna(b.variance) and abs(b.variance) > b.tolerance:
            codes.append("DUPLICATE_FIXED_CHARGE" if abs(b.variance - b.fixed_total) <= 2
                         else "UNEXPLAINED_VARIANCE")
        return codes

    bills["codes_list"] = bills.apply(classify, axis=1)
    bills["codes"] = bills.codes_list.apply(lambda x: ", ".join(x))
    bills["primary_code"] = bills.codes_list.apply(lambda x: x[0] if x else "OK")
    bills["direction"] = np.where(bills.variance > bills.tolerance, "OVERBILLED",
                          np.where(bills.variance < -bills.tolerance, "UNDERBILLED",
                            np.where(bills.variance.isna(), "CANNOT_RECALCULATE", "WITHIN_TOLERANCE")))
    bills["needs_verification"] = bills.codes_list.apply(len) > 0
    return bills


# --------------------------------------------------------------------------- 4. case report
REPORT_COLS = ["case_id", "account_id", "customer_name", "area", "bill_id", "cycle", "period_start",
               "period_end", "meter_id", "billed_meter_id", "complaint_id", "complaint_outcome",
               "estimated_bill", "recalc_bill", "actual_bill", "variance", "direction", "recalc_basis",
               "codes", "severity", "recommended_action"]


def build_cases(bills, complaints):
    """Add complaints, severity and action; a case = flagged bill OR bill with a complaint."""
    bills = bills.merge(complaints[["bill_id", "complaint_id", "complaint_text"]], on="bill_id", how="left")
    bills["has_complaint"] = bills.complaint_id.notna()

    def severity(b):
        if pd.isna(b.variance):
            return "HIGH"
        pct = abs(b.variance) / max(b.recalc_bill, 1)
        return "HIGH" if (pct >= 0.25 or abs(b.variance) >= 1000) else \
               ("MEDIUM" if (pct >= 0.10 or abs(b.variance) >= 250) else "LOW")

    def complaint_outcome(b):
        if not b.has_complaint:
            return ""
        if b.direction == "OVERBILLED":
            return "SUBSTANTIATED"
        return "NEEDS_VERIFICATION" if b.needs_verification else "NOT_SUBSTANTIATED"

    bills["severity"] = bills.apply(severity, axis=1)
    bills["complaint_outcome"] = bills.apply(complaint_outcome, axis=1)
    bills["recommended_action"] = bills.primary_code.map(ACTION)

    cases = bills[bills.needs_verification | bills.has_complaint].copy()
    cases["sev_rank"] = cases.severity.map({"HIGH": 0, "MEDIUM": 1, "LOW": 2})
    cases = cases.assign(abs_var=cases.variance.abs().fillna(1e9)).sort_values(
        ["sev_rank", "abs_var"], ascending=[True, False])
    cases.insert(0, "case_id", [f"CASE-{n:04d}" for n in range(1, len(cases) + 1)])
    return bills, cases[REPORT_COLS].reset_index(drop=True)


def explain_case(res, case_id):
    """Step-by-step reconstruction of one case, as text."""
    c = res["case_report"][res["case_report"].case_id == case_id].iloc[0]
    return explain_bill(res, c.bill_id, label=c.case_id)


def explain_bill(res, bill_id, label=None):
    """Step-by-step reconstruction of any bill (flagged or not), as text."""
    b = res["bills"][res["bills"].bill_id == bill_id].iloc[0]
    units_rc = round(b.recalc_units, 1) if pd.notna(b.recalc_units) else "n/a"
    units_b = b.billed_units if pd.notna(b.billed_units) else "n/a"
    lines = [
        f"{label or b.bill_id} | {b.customer_name} ({b.account_id}, {b.category}) | cycle {b.cycle}: "
        f"{b.period_start:%d %b %Y} -> {b.period_end:%d %b %Y}",
        f"Registered meter : {b.meter_id}  | billed on meter: {b.billed_meter_id}",
        f"Reading status   : start={b.start_status}, end={b.end_status}  -> recalculation basis = {b.recalc_basis}",
        f"Units            : billed {units_b}  vs  recalculated {units_rc}",
        f"Tariff           : applied {b.applied_tariff_id}  vs  expected {b.expected_tariffs}",
        "Recalculation breakdown:",
    ]
    for p in b.recalc_parts:
        lines.append(f"   {p['tariff_id']}: {p['days']} days, {p['units']} units -> "
                     f"energy Rs {p['energy']}, fixed Rs {p['fixed']}")
    lines += [
        f"Estimated Rs {b.estimated_bill} | Recalculated Rs {b.recalc_bill} | "
        f"ACTUAL Rs {b.actual_bill} | variance Rs {b.variance}",
        f"Reason(s)        : {b.codes or 'none'}  | severity {b.severity}",
        f"Action           : {b.recommended_action}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- 5. detection quality
def detection_quality(bills):
    """
    Rule-engine quality on the faults it was DESIGNED for. This is a regression check, not a
    performance claim (the planted faults and the rules share the same definitions).
    Honest, held-out evaluation including faults the rules cannot see lives in evaluation.py.
    """
    b = bills[~bills.injected_issue.isin(NOVEL_FAULTS)]
    truth, pred = b.injected_issue != "NONE", b.needs_verification
    tp, fp, fn = int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())
    return dict(planted=int(truth.sum()), flagged=int(pred.sum()), tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else float("nan"),
                recall=tp / (tp + fn) if tp + fn else float("nan"))


# --------------------------------------------------------------------------- 6. Excel export
def _dates_as_text(df):
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype).startswith("datetime"):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
        elif df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].map(_safe_cell)
    return df


def _safe_cell(v):
    """Text that starts like a formula would be run by Excel; prefix it so it stays text."""
    if isinstance(v, str) and (v[:1] in ("=", "+", "@") or (v[:1] == "-" and len(v) > 1)):
        return "'" + v
    return v


def build_excel(res):
    """The five-sheet discrepancy report as bytes (for download)."""
    bills, case_report, reading_issues = res["bills"], res["case_report"], res["reading_issues"]
    summary = pd.DataFrame({
        "metric": ["Bills analysed", "Bills flagged for verification", "Cases in report", "Complaints received",
                   "Complaints substantiated", "Total overbilled (Rs)", "Total underbilled (Rs)"],
        "value": [len(bills), int(bills.needs_verification.sum()), len(case_report),
                  int(bills.has_complaint.sum()), int((bills.complaint_outcome == "SUBSTANTIATED").sum()),
                  round(bills.variance.clip(lower=0).sum(), 2), round(bills.variance.clip(upper=0).sum(), 2)]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        _dates_as_text(case_report).to_excel(xl, sheet_name="Case_Report", index=False)
        _dates_as_text(reading_issues[["meter_id", "read_date", "reading_kwh", "prev_reading", "status"]]
                       ).to_excel(xl, sheet_name="Reading_Validation", index=False)
        _dates_as_text(bills[bills.tariff_issue != ""][["bill_id", "category", "period_start", "period_end",
                       "applied_tariff_id", "expected_tariffs", "tariff_issue"]]
                       ).to_excel(xl, sheet_name="Tariff_Validation", index=False)
        _dates_as_text(bills[["bill_id", "account_id", "cycle", "period_start", "period_end", "estimated_bill",
                       "recalc_bill", "actual_bill", "variance", "recalc_basis", "codes"]]
                       ).to_excel(xl, sheet_name="All_Bills", index=False)
        for ws in xl.book.worksheets:                           # readable column widths
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    45, max(len(str(c.value or "")) for c in col[:50]) + 2)
    return buf.getvalue()


# --------------------------------------------------------------------------- 7. tests T-01 .. T-18
def run_tests(res):
    """The 18 automated checks, always run against the default tariffs and calendar."""
    with billing_state(None, None):
        return _run_tests(res)


def _run_tests(res):
    """The 18 automated checks of the report (billing maths, meter validation, consistency, output)."""
    bills, grid, clean = res["bills"], res["grid"], res["clean"]
    accounts, cycles, dup_log = res["accounts"], res["cycles"], res["dup_log"]
    gap_k, roll_k, dup_k = res["gap_k"], res["roll_k"], res["dup_k"]
    actual_bills = res["actual_bills"]
    tests = []

    def check(tid, desc, expected, actual, ok):
        tests.append(dict(ID=tid, Test=desc, Expected=str(expected), Actual=str(actual),
                          Result="PASS" if ok else "FAIL"))

    d = lambda y, m, dd: pd.Timestamp(y, m, dd)

    # ---- billing maths ----
    v, _ = compute_bill(50, "Residential", d(2026, 1, 15), d(2026, 2, 14))
    check("T-01", "Slab 1 only: 50 units, R-2025, 30 days", 285.00, v, abs(v - 285.00) < 0.01)
    v, _ = compute_bill(250, "Residential", d(2026, 1, 15), d(2026, 2, 14))
    check("T-02", "Slabs 1-2: 250 units, R-2025", 1560.00, v, abs(v - 1560.00) < 0.01)
    v, _ = compute_bill(400, "Residential", d(2026, 1, 15), d(2026, 2, 14))
    check("T-03", "All three slabs: 400 units, R-2025", 2910.00, v, abs(v - 2910.00) < 0.01)
    v, _ = compute_bill(0, "Commercial", d(2026, 1, 15), d(2026, 2, 14))
    check("T-04", "Zero units bills the fixed charge only (C-2025)", 150.00, v, abs(v - 150.00) < 0.01)
    v, parts = compute_bill(0, "Residential", d(2026, 3, 15), d(2026, 4, 15))
    check("T-05", "Fixed charge prorated across the 1 Apr tariff change", 64.51, v, abs(v - 64.51) < 0.01)
    _, parts = compute_bill(181.3, "Residential", d(2026, 3, 15), d(2026, 4, 15))
    su = round(sum(p["units"] for p in parts), 2)
    check("T-06", "Prorated units add back up to the input units", 181.3, su, abs(su - 181.3) < 0.05)
    a, b_ = tariff_for("Residential", d(2026, 3, 31)).name, tariff_for("Residential", d(2026, 4, 1)).name
    check("T-07", "Tariff boundary: 31 Mar -> R-2025, 1 Apr -> R-2026", "R-2025, R-2026", f"{a}, {b_}",
          (a, b_) == ("R-2025", "R-2026"))
    e1 = expected_tariff_ids("Residential", d(2026, 3, 15), d(2026, 4, 15))
    e2 = expected_tariff_ids("Residential", d(2026, 1, 15), d(2026, 2, 15))
    check("T-08", "Expected tariff ids: straddling cycle has 2, normal cycle has 1", "2 and 1",
          f"{len(e1)} and {len(e2)}", (len(e1), len(e2)) == (2, 1))

    # ---- meter validation ----
    inj_gap = {(m, READ_DATES[k]) for m, k in gap_k.items()}
    found_gap = set(map(tuple, grid.loc[grid.status == "MISSING", ["meter_id", "read_date"]].values))
    check("T-09", "Every injected missing reading is flagged MISSING (no extras)", len(inj_gap),
          len(found_gap), inj_gap == found_gap)
    inj_roll = {(m, READ_DATES[k]) for m, k in roll_k.items()}
    found_roll = set(map(tuple, grid.loc[grid.status == "ROLLBACK", ["meter_id", "read_date"]].values))
    check("T-10", "Every injected rollback is flagged ROLLBACK (no extras)", len(inj_roll),
          len(found_roll), inj_roll == found_roll)
    check("T-11", "Duplicate reading rows are removed", len(dup_k), len(dup_log), len(dup_log) == len(dup_k))
    ok_meters = set(accounts.meter_id) - set(roll_k)
    mono = all(g.reading_kwh.is_monotonic_increasing for m, g in clean.groupby("meter_id") if m in ok_meters)
    check("T-12", "Readings never decrease on meters without a rollback", True, mono, mono)

    # ---- recalculation and comparison ----
    bad = 0
    for m, g in cycles.sort_values(["meter_id", "cycle"]).groupby("meter_id"):
        hist = []
        for r in g.itertuples():
            if r.verifiable:
                hist.append(r.units)
            elif hist and abs(r.recalc_units - np.mean(hist[-3:])) > 1e-6:
                bad += 1
    check("T-13", "Estimation rule = mean of the last 3 valid cycles", 0, bad, bad == 0)
    okb = bills[bills.primary_code == "OK"]
    within = bool((okb.variance.abs() <= okb.tolerance).all())
    check("T-14", "Unflagged bills are within tolerance of the recalculation", True, within, within)
    q = detection_quality(bills)
    prec, rec = q["precision"], q["recall"]
    check("T-15", "Rule engine: precision and recall >= 95% on rule-detectable faults", ">= 0.95",
          f"P={prec:.2f}, R={rec:.2f}", prec >= 0.95 and rec >= 0.95)
    check("T-16", "One unique bill per account per cycle", N_ACCOUNTS * N_CYCLES, len(bills),
          bills.bill_id.is_unique and len(bills) == N_ACCOUNTS * N_CYCLES)
    check("T-17", "No negative billed units", 0, int((actual_bills.billed_units < 0).sum()),
          (actual_bills.billed_units >= 0).all())
    sheets = openpyxl.load_workbook(io.BytesIO(build_excel(res))).sheetnames
    check("T-18", "Excel report contains the 5 expected sheets", 5, len(sheets), len(sheets) == 5)
    return pd.DataFrame(tests)


# --------------------------------------------------------------------------- run everything
def run(seed=42, tol_abs=5.0, tol_pct=0.01):
    """Whole pipeline on the synthetic data. Returns a dict with every table the app needs."""
    with billing_state(None, None):
        data = generate_data(seed)
        val = validate_readings(data["readings"], data["accounts"])
        bills = analyse(data, val, tol_abs, tol_pct)
        bills, case_report = build_cases(bills, data["complaints"])
        res = {**data, **val, "bills": bills, "case_report": case_report,
               "source": "synthetic", "tariffs": tariffs.copy(), "n_cycles": N_CYCLES}
        res["quality"] = detection_quality(bills)
        return res


# --------------------------------------------------------------------------- 8. user-supplied data
MAX_BILLS = 10_000          # keeps a shared free server responsive

REQUIRED = {
    "accounts": ["account_id", "customer_name", "category", "meter_id"],
    "readings": ["meter_id", "read_date", "reading_kwh"],
    "tariffs": ["tariff_id", "category", "effective_from", "effective_to", "fixed_charge",
                "slab1_limit", "slab1_rate", "slab2_limit", "slab2_rate", "slab3_rate"],
    "estimated_bills": ["bill_id", "account_id", "period_start", "period_end", "estimated_bill"],
    "actual_bills": ["bill_id", "account_id", "period_start", "period_end", "applied_tariff_id", "actual_bill"],
    "complaints": ["complaint_id", "account_id", "bill_id"],
}
SHEET_ALIASES = {"meter_readings": "readings", "estimated": "estimated_bills", "actual": "actual_bills"}
TEMPLATE_SHEETS = ["accounts", "meter_readings", "tariffs", "estimated_bills", "actual_bills", "complaints"]


def make_template():
    """Workbook in the upload format, filled with the demo data (so users can edit it)."""
    with billing_state(None, None):
        d = generate_data(42)
    out = {"accounts": d["accounts"], "meter_readings": d["readings"], "tariffs": d["tariffs"],
           "estimated_bills": d["estimated_bills"], "actual_bills": d["actual_bills"].drop(columns=["injected_issue", "correct_bill"]),
           "complaints": d["complaints"]}
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        for name in TEMPLATE_SHEETS:
            _dates_as_text(out[name]).to_excel(xl, sheet_name=name, index=False)
    return buf.getvalue()


def load_workbook_data(file_bytes):
    """Read and check an uploaded workbook. Raises ValueError with a readable message."""
    try:
        raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
    except Exception as e:                                   # not a valid xlsx
        raise ValueError(f"The file could not be read as an Excel workbook ({e}).")
    sheets = {}
    for k, v in raw.items():
        key = k.strip().lower().replace(" ", "_")
        v = v.copy()
        v.columns = [str(c).strip().lower().replace(" ", "_") for c in v.columns]
        sheets[SHEET_ALIASES.get(key, key)] = v

    for name, cols in REQUIRED.items():
        if name in ("tariffs", "complaints"):
            continue                                         # optional sheets
        if name not in sheets:
            raise ValueError(f"Sheet '{'meter_readings' if name == 'readings' else name}' is missing. Sheets found: {', '.join(raw)}.")
    for name, cols in REQUIRED.items():
        if name in sheets:
            missing = [c for c in cols if c not in sheets[name].columns]
            if missing:
                raise ValueError(f"Sheet '{name}' is missing column(s): {', '.join(missing)}.")

    def dates(df, cols, name):
        for c in cols:
            try:
                df[c] = pd.to_datetime(df[c]).dt.normalize()
            except Exception:
                raise ValueError(f"Column '{c}' in sheet '{name}' contains values that are not dates.")

    accounts = sheets["accounts"].copy()
    if "area" not in accounts:
        accounts["area"] = "-"
    if "sanctioned_load_kw" not in accounts:
        accounts["sanctioned_load_kw"] = np.nan
    if accounts.account_id.duplicated().any() or accounts.meter_id.duplicated().any():
        raise ValueError("Sheet 'accounts': account_id and meter_id must each be unique.")

    tar = sheets.get("tariffs")
    tar = None if tar is None or tar.empty else tar
    if tar is not None:
        dates(tar, ["effective_from"], "tariffs")
        if tar.effective_to.notna().any():
            dates(tar, ["effective_to"], "tariffs")
    set_tariffs(tar)
    bad_cat = sorted(set(accounts.category) - set(tariffs.category))
    if bad_cat:
        raise ValueError(f"Account categories without a tariff: {', '.join(map(str, bad_cat))}.")

    readings = sheets["readings"].copy()
    dates(readings, ["read_date"], "meter_readings")
    if "read_type" not in readings:
        readings["read_type"] = "ACTUAL"
    readings = readings.dropna(subset=["reading_kwh"])
    read_dates = sorted(readings.read_date.unique())
    if len(read_dates) < 3:
        raise ValueError("Sheet 'meter_readings' needs at least 3 different read dates.")
    set_calendar(read_dates)

    est, act = sheets["estimated_bills"].copy(), sheets["actual_bills"].copy()
    dates(est, ["period_start", "period_end"], "estimated_bills")
    dates(act, ["period_start", "period_end"], "actual_bills")
    unknown = sorted(set(act.account_id) - set(accounts.account_id))
    if unknown:
        raise ValueError(f"actual_bills has account_id values not in accounts, e.g. {', '.join(map(str, unknown[:3]))}.")
    if len(act) > MAX_BILLS:
        raise ValueError(f"actual_bills has {len(act):,} rows; this online version is limited to {MAX_BILLS:,} bills.")
    if act.bill_id.duplicated().any():
        raise ValueError("Sheet 'actual_bills': bill_id must be unique.")
    k = act.period_start.map(DATE_IDX)
    off = act[k.isna() | (act.period_end != k.map(lambda i: READ_DATES[int(i) + 1] if pd.notna(i) and int(i) + 1 < len(READ_DATES) else pd.NaT))]
    if len(off):
        raise ValueError("Each bill period must start and end on two consecutive meter-reading dates. "
                         f"Check bills such as {', '.join(off.bill_id.astype(str).head(3))}.")
    act["cycle"] = k.astype(int) + 1
    est = est[["bill_id", "estimated_bill"]].merge(act[["bill_id", "account_id", "cycle", "period_start", "period_end"]],
                                                   on="bill_id")
    est = est[["bill_id", "account_id", "cycle", "period_start", "period_end", "estimated_bill"]]
    if "billed_meter_id" not in act:
        act["billed_meter_id"] = act.account_id.map(accounts.set_index("account_id").meter_id)
    if "billed_units" not in act:
        act["billed_units"] = np.nan
    ids = {t for x in act.applied_tariff_id.astype(str) for t in x.split("+")}
    if ids - set(TARIFF.index):
        raise ValueError(f"applied_tariff_id contains tariff ids not in the tariffs sheet: "
                         f"{', '.join(sorted(ids - set(TARIFF.index)))}.")

    comp = sheets.get("complaints")
    if comp is None or comp.empty:
        comp = pd.DataFrame(columns=["complaint_id", "account_id", "bill_id", "complaint_date", "complaint_text"])
    for c in ("complaint_date", "complaint_text"):
        if c not in comp:
            comp[c] = ""
    return dict(accounts=accounts, readings=readings, tariffs=tariffs.copy(), estimated_bills=est,
                actual_bills=act, complaints=comp)


def run_uploaded(file_bytes, tol_abs=5.0, tol_pct=0.01):
    """Whole pipeline on the user's workbook. No planted labels, so no detection-quality figures."""
    with billing_state(None, None):
        data = load_workbook_data(file_bytes)
        val = validate_readings(data["readings"], data["accounts"])
        bills = analyse(data, val, tol_abs, tol_pct)
        bills, case_report = build_cases(bills, data["complaints"])
        return {**data, **val, "bills": bills, "case_report": case_report, "source": "upload",
                "tariffs": tariffs.copy(), "n_cycles": N_CYCLES, "quality": None}
