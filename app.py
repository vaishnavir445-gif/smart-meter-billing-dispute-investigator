"""Smart Meter Billing Dispute Investigation - Streamlit app.

Run locally:   streamlit run app.py
"""
import datetime as dt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import ml as ML
import pipeline as P

st.set_page_config(page_title="Smart Meter Billing Dispute Investigation", page_icon="⚡", layout="wide")
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"   # bundled with matplotlib; has the rupee sign


# --------------------------------------------------------------------------- cached pipeline run
@st.cache_data(show_spinner="Running the pipeline...", max_entries=8)
def get_results(seed, tol_abs, tol_pct):
    return P.run(seed=seed, tol_abs=tol_abs, tol_pct=tol_pct)


@st.cache_data(show_spinner="Checking your workbook and running the pipeline...", max_entries=4, ttl=3600)
def get_uploaded_results(file_bytes, tol_abs, tol_pct):
    return P.run_uploaded(file_bytes, tol_abs=tol_abs, tol_pct=tol_pct)


@st.cache_data(show_spinner=False)
def get_template():
    return P.make_template()


@st.cache_data(show_spinner=False, max_entries=4, ttl=3600)
def get_excel(res_key, _res):
    return P.build_excel(_res)


@st.cache_data(show_spinner="Running the 18 tests...", max_entries=8)
def get_tests(seed, tol_abs, tol_pct):
    return P.run_tests(get_results(seed, tol_abs, tol_pct))


@st.cache_data(show_spinner="Scoring consumption patterns...", max_entries=4, ttl=3600)
def get_ml_scores(res_key, _res):
    return ML.score_table(_res["bills"])


@st.cache_data(show_spinner=False)
def get_eval_tables():
    import pathlib
    d = pathlib.Path(__file__).parent / "docs"
    try:
        return (pd.read_csv(d / "evaluation_results.csv", index_col=0),
                pd.read_csv(d / "novel_fault_recall.csv", index_col=0))
    except FileNotFoundError:
        return None, None


# --------------------------------------------------------------------------- check one bill (typed input)
def check_one_bill(tariffs_df, tol_abs, tol_pct):
    st.subheader("Check a single bill")
    st.caption("Type in one bill and the app recalculates it from the tariff table.")
    cats = sorted(tariffs_df.category.unique())
    c1, c2, c3 = st.columns(3)
    cat = c1.selectbox("Customer category", cats, key="ob_cat")
    start = c2.date_input("Billing period start", value=dt.date(2026, 3, 15), key="ob_start")
    end = c3.date_input("Billing period end", value=dt.date(2026, 4, 15), key="ob_end")
    d1, d2 = st.columns(2)
    units = d1.number_input("Units consumed in the period (kWh)", min_value=0.0, value=250.0, step=10.0, key="ob_units")
    billed = d2.number_input("Amount on the bill (₹), 0 to skip the comparison", min_value=0.0, value=0.0,
                             step=50.0, key="ob_billed")
    if end <= start:
        st.error("The period end must be after the period start.")
        return
    try:
        with P.billing_state(tariffs_df, None):
            total, parts = P.compute_bill(units, cat, pd.Timestamp(start), pd.Timestamp(end))
    except AttributeError:
        st.error("No tariff in the table covers these dates for this category.")
        return
    m = st.columns(3)
    m[0].metric("Recalculated bill", f"₹{total:,.2f}")
    if billed > 0:
        diff = billed - total
        tol = max(tol_abs, tol_pct * billed)
        m[1].metric("Bill on paper", f"₹{billed:,.2f}")
        m[2].metric("Difference", f"₹{diff:,.2f}", delta_color="off", delta_arrow="off")
        if diff > tol:
            st.error(f"OVERBILLED by ₹{diff:,.2f}. Flag this bill for verification.")
        elif diff < -tol:
            st.warning(f"UNDERBILLED by ₹{-diff:,.2f}. Flag this bill for verification.")
        else:
            st.success("The bill matches the recalculation within the tolerance.")
    if len(parts) > 1:
        st.info("A tariff change falls inside this period, so units and fixed charge are split by days (proration).")
    st.dataframe(pd.DataFrame(parts).rename(columns={"tariff_id": "tariff", "energy": "energy ₹", "fixed": "fixed ₹"}),
                 width="stretch", hide_index=True)


# --------------------------------------------------------------------------- sidebar
PAGES = ["🔍 Investigate a bill", "📨 Handle a complaint", "📊 Dashboard", "ℹ️ About & tests"]
page = st.sidebar.radio("Go to", PAGES, key="page")
st.sidebar.divider()
mode = st.sidebar.radio("Data source", ["Demo (synthetic data)", "Upload my own data"])
uploaded = None
seed = 42
if mode == "Upload my own data":
    uploaded = st.sidebar.file_uploader("Excel workbook (.xlsx)", type=["xlsx"])
    st.sidebar.download_button("⬇ Download the template workbook", data=get_template(),
                               file_name="smart_meter_input_template.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.sidebar.warning("This is a public demo. Do not upload real customer data.")
with st.sidebar.expander("Settings"):
    if mode != "Upload my own data":
        seed = st.number_input("Random seed (synthetic data)", min_value=0, max_value=10_000, value=42, step=1)
    tol_abs = st.number_input("Tolerance: minimum amount (₹)", min_value=0.0, value=5.0, step=1.0)
    tol_pct = st.slider("Tolerance: share of the actual bill", 0.0, 0.10, 0.01, 0.005, format="%.3f")
    st.caption("A variance is ignored if it is below the larger of the two tolerances. "
               "The defaults reproduce the numbers in the project report.")
if mode != "Upload my own data" and (seed, tol_abs, tol_pct) != (42, 5.0, 0.01):
    st.sidebar.info("Settings differ from the report, so numbers will differ too.")

st.markdown("#### ⚡ Smart Meter Billing Dispute Investigation")

if mode == "Upload my own data":
    st.caption("Your own data: the app rebuilds every bill and flags the ones that need checking.")
    if uploaded is None:
        st.info("Upload an Excel workbook in the sidebar to analyse your own data. Download the template there to see "
                "the six sheets (accounts, meter_readings, tariffs, estimated_bills, actual_bills, complaints). "
                "Meanwhile you can check one bill by typing its details below.")
        check_one_bill(P._DEFAULT_TARIFFS, float(tol_abs), float(tol_pct))
        st.stop()
    try:
        res = get_uploaded_results(uploaded.getvalue(), float(tol_abs), float(tol_pct))
    except ValueError as e:
        st.error(f"Could not use this workbook: {e}")
        st.stop()
    res_key = ("upload", uploaded.name, uploaded.size, float(tol_abs), float(tol_pct))
else:
    st.caption("Demo data are synthetic, with billing problems planted on purpose.")
    res = get_results(int(seed), float(tol_abs), float(tol_pct))
    res_key = ("synthetic", int(seed), float(tol_abs), float(tol_pct))
bills, case_report, q = res["bills"], res["case_report"], res["quality"]
synthetic = res["source"] == "synthetic"



# --------------------------------------------------------------------------- shared: verdict + reply letter
def pretty(code_str):
    return ", ".join(c.replace("_", " ").lower() for c in code_str.split(", ") if c) or "none"


def complaint_outcome_for(b):
    if b.direction == "OVERBILLED":
        return "SUBSTANTIATED"
    return "NEEDS_VERIFICATION" if b.needs_verification else "NOT_SUBSTANTIATED"


def reply_letter(b):
    flagged, d, v = bool(b.needs_verification), b.direction, b.variance
    head = (f"Subject: Your electricity bill {b.bill_id} ({b.period_start:%d %b %Y} to {b.period_end:%d %b %Y})\n\n"
            f"Dear {b.customer_name},\n\n"
            f"Thank you for contacting us about your bill for account {b.account_id}. "
            f"We rebuilt the bill from the validated meter readings and the tariff in force on the billed dates.\n\n")
    parts = "\n".join(f"  - {p['tariff_id']}: {p['days']} days, {p['units']} units: "
                      f"energy Rs {p['energy']:,.2f} + fixed charge Rs {p['fixed']:,.2f}" for p in b.recalc_parts)
    if d == "OVERBILLED" and flagged:
        body = (f"Our recalculation gives Rs {b.recalc_bill:,.2f}, but Rs {b.actual_bill:,.2f} was billed. "
                f"Your complaint is justified. The cause was: {pretty(b.codes)}.\n"
                f"Rs {v:,.2f} will be refunded or adjusted in your next bill.\n\nHow we calculated Rs {b.recalc_bill:,.2f}:\n{parts}\n")
    elif d == "UNDERBILLED" and flagged:
        body = (f"Our recalculation gives Rs {b.recalc_bill:,.2f}, while Rs {b.actual_bill:,.2f} was billed "
                f"(Rs {-v:,.2f} lower). The cause was: {pretty(b.codes)}. "
                f"The bill is under review and you will be told before any adjustment is made.\n\nHow we calculated Rs {b.recalc_bill:,.2f}:\n{parts}\n")
    elif flagged:
        body = (f"We could not fully confirm this bill and have marked it for verification (reason: {pretty(b.codes)}). "
                f"A meter check or corrected reading may be needed, and we will update you once it is done.\n")
    else:
        body = (f"Your bill of Rs {b.actual_bill:,.2f} matches our recalculation of Rs {b.recalc_bill:,.2f}, "
                f"so no error was found.\n\nHow the bill is calculated:\n{parts}\n")
    return (head + body + "\nRegards,\nBilling Dispute Investigation Cell\n\n"
            "(Draft generated by the Smart Meter Billing Dispute Investigation system. Review before sending.)\n")


def render_verdict(b, ctx, handler=None):
    flagged, d, v = bool(b.needs_verification), b.direction, b.variance
    st.markdown(f"**{b.customer_name}** · {b.account_id} · {b.category} · cycle {b.cycle} · "
                f"{b.period_start:%d %b %Y} → {b.period_end:%d %b %Y}")
    if d == "OVERBILLED" and flagged:
        st.error(f"**Overbilled by ₹{v:,.2f}.** Refund or rebill. Reason: {pretty(b.codes)} (severity {b.severity}).")
    elif d == "UNDERBILLED" and flagged:
        st.warning(f"**Underbilled by ₹{-v:,.2f}.** Reason: {pretty(b.codes)} (severity {b.severity}).")
    elif d == "CANNOT_RECALCULATE":
        st.warning(f"**Cannot be verified from the readings.** Reason: {pretty(b.codes)} (severity {b.severity}).")
    elif flagged:
        st.warning(f"**Flagged for verification.** Reason: {pretty(b.codes)} (severity {b.severity}).")
    else:
        st.success("**Bill is correct.** It matches the recalculation within the tolerance.")
    m = st.columns(4)
    m[0].metric("Estimated bill", f"₹{b.estimated_bill:,.2f}")
    m[1].metric("Recalculated bill", f"₹{b.recalc_bill:,.2f}" if pd.notna(b.recalc_bill) else "n/a")
    m[2].metric("Actual bill", f"₹{b.actual_bill:,.2f}")
    m[3].metric("Difference", f"₹{v:,.2f}" if pd.notna(v) else "n/a", delta_color="off", delta_arrow="off")
    if pd.notna(b.est_vs_actual):
        word = "higher" if b.est_vs_actual > 0 else "lower"
        st.caption(f"Actual vs estimated: the actual bill is ₹{abs(b.est_vs_actual):,.2f} "
                   f"({abs(b.est_vs_actual_pct):.1f}%) {word} than the estimated bill.")
    names = ["Why & what to do", "Reply letter"] + (["Case handling"] if handler else []) + ["Working"]
    tabs = st.tabs(names)
    with tabs[0]:
        if flagged:
            st.markdown(f"**Recommended action:** {b.recommended_action}")
        else:
            st.markdown("No action needed. Send the customer the explanation in the reply letter.")
        if b.has_complaint:
            st.info(f"Complaint on this bill: “{b.complaint_text}” → outcome: "
                    f"**{b.complaint_outcome.replace('_', ' ').lower()}**")
    with tabs[1]:
        letter = st.text_area("Reply letter (edit it before you download)", reply_letter(b), height=320,
                              key=f"letter_{ctx}_{b.bill_id}")
        st.download_button("⬇ Download the reply letter", data=letter,
                           file_name=f"reply_{b.bill_id}.txt", mime="text/plain", key=f"dl_{ctx}_{b.bill_id}")
    if handler:
        with tabs[2]:
            handler()
    with tabs[-1]:
        st.caption("Step-by-step reconstruction of the bill.")
        st.code(P.explain_bill(res, b.bill_id), language="text")


def pick_bill(ctx, default_bill=None):
    """Account + cycle pickers. Returns the bill row."""
    accts = res["accounts"]
    ids = list(accts.account_id)
    names = accts.set_index("account_id").customer_name
    d_acc = default_bill.account_id if default_bill is not None and default_bill.account_id in ids else ids[0]
    col_a, col_c = st.columns(2)
    acc = col_a.selectbox("Account", ids, index=ids.index(d_acc), key=f"{ctx}_acc",
                          format_func=lambda x: f"{x} - {names[x]}")
    ab = bills[bills.account_id == acc].sort_values("cycle")
    cycles = list(ab.cycle)
    flagged_c = list(ab[ab.needs_verification].cycle)
    d_cyc = default_bill.cycle if (default_bill is not None and acc == d_acc and default_bill.cycle in cycles) \
        else (flagged_c[0] if flagged_c else cycles[0])
    cyc = col_c.selectbox("Billing cycle", cycles, index=cycles.index(d_cyc), key=f"{ctx}_cyc_{acc}",
                          format_func=lambda c: f"Cycle {c}: {ab[ab.cycle == c].period_start.iloc[0]:%d %b} to "
                                                f"{ab[ab.cycle == c].period_end.iloc[0]:%d %b %Y}"
                                                + ("  (flagged)" if c in flagged_c else ""))
    return ab[ab.cycle == cyc].iloc[0]


# --------------------------------------------------------------------------- complaint handling (session only)
STATUSES = ["Open", "In progress", "Resolved"]


def handle_panel(b, ctx, complaint_text=None):
    """Status, notes and refund for one complaint. Kept for this browser session; downloadable as CSV."""
    log = st.session_state.setdefault("case_log", {})
    prev = log.get(b.bill_id, {})
    c1, c2 = st.columns(2)
    status = c1.selectbox("Status", STATUSES, index=STATUSES.index(prev.get("status", "Open")),
                          key=f"st_{ctx}_{b.bill_id}")
    suggested = float(b.variance) if (b.direction == "OVERBILLED" and pd.notna(b.variance)) else 0.0
    refund = c2.number_input("Refund / adjustment issued (₹)", min_value=0.0, step=10.0,
                             value=float(prev.get("refund", suggested)), key=f"rf_{ctx}_{b.bill_id}")
    notes = st.text_area("Notes", prev.get("notes", ""), key=f"nt_{ctx}_{b.bill_id}")
    if st.button("Save to case log", type="primary", key=f"sv_{ctx}_{b.bill_id}"):
        log[b.bill_id] = dict(bill_id=b.bill_id, complaint_id=b.complaint_id if b.has_complaint else "new",
                              customer=b.customer_name,
                              complaint=complaint_text or (b.complaint_text if b.has_complaint else ""),
                              outcome=complaint_outcome_for(b).replace("_", " ").lower(),
                              status=status, refund=refund, notes=notes,
                              saved_at=dt.datetime.now().strftime("%d %b %Y %H:%M"))
        st.success("Saved to the case log below.")


def case_log_view():
    log = st.session_state.get("case_log")
    if not log:
        return
    st.divider()
    st.subheader("Case log (this session)")
    df = pd.DataFrame(list(log.values()))
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("⬇ Download the case log (CSV)", data=df.to_csv(index=False),
                       file_name="case_log.csv", mime="text/csv")
    st.caption("The log lives only in this browser session. Download it to keep it.")


# --------------------------------------------------------------------------- page 1: investigate a bill
top_bill = None
if len(case_report):
    top_bill = bills[bills.bill_id == case_report.bill_id.iloc[0]].iloc[0]

if page == PAGES[0]:
    st.caption("Pick a bill or type one in to see if it is correct.")
    how = st.radio("How do you want to investigate?", ["Pick a bill from the records", "Type in a bill"],
                   horizontal=True, label_visibility="collapsed")
    if how == "Type in a bill":
        check_one_bill(res["tariffs"], float(tol_abs), float(tol_pct))
    else:
        render_verdict(pick_bill("inv", top_bill), "inv")

# --------------------------------------------------------------------------- page 2: handle a complaint
elif page == PAGES[1]:
    st.caption("Open a complaint on file or log a new one.")
    t_file, t_new = st.tabs(["Complaints on file", "Log a new complaint"])
    with t_file:
        cb = bills[bills.has_complaint].sort_values(["complaint_id"])
        if cb.empty:
            st.info("There are no complaints in this data.")
        else:
            oc = cb.complaint_outcome.value_counts()
            k = st.columns(4)
            k[0].metric("Complaints", len(cb))
            k[1].metric("Substantiated", int(oc.get("SUBSTANTIATED", 0)))
            k[2].metric("Not substantiated", int(oc.get("NOT_SUBSTANTIATED", 0)))
            k[3].metric("Needs verification", int(oc.get("NEEDS_VERIFICATION", 0)))
            sub = cb[cb.complaint_outcome == "SUBSTANTIATED"]
            first = sub.complaint_id.iloc[0] if len(sub) else cb.complaint_id.iloc[0]
            cids = list(cb.complaint_id)
            cid = st.selectbox("Complaint", cids, index=cids.index(first),
                               format_func=lambda x: f"{x} - {cb.set_index('complaint_id').loc[x, 'customer_name']}: "
                                                     f"{cb.set_index('complaint_id').loc[x, 'complaint_text']}")
            st.markdown(f"**Complaint:** “{cb.set_index('complaint_id').loc[cid, 'complaint_text']}”")
            row = cb[cb.complaint_id == cid].iloc[0]
            render_verdict(row, "cf", lambda: handle_panel(row, "cf"))
    with t_new:
        b = pick_bill("new", top_bill)
        text = st.text_area("What did the customer say?", "My bill is much higher than usual", key="new_text")
        if st.button("Investigate this complaint", type="primary"):
            st.session_state["last_new"] = b.bill_id
        if st.session_state.get("last_new") == b.bill_id:
            outcome = complaint_outcome_for(b)
            if outcome == "SUBSTANTIATED":
                st.error(f"Complaint **substantiated**: the customer was overbilled by ₹{b.variance:,.2f}.")
            elif outcome == "NEEDS_VERIFICATION":
                st.warning("Complaint **needs verification**: the bill is flagged for a reason that must be checked.")
            else:
                st.success("Complaint **not substantiated**: the bill is correct. Send the customer the explanation.")
            render_verdict(b, "new", lambda: handle_panel(b, "new", text))
    case_log_view()

# --------------------------------------------------------------------------- page 3: dashboard
elif page == PAGES[2]:
    # --------------------------------------------------------------------------- headline numbers
    over = bills.variance.clip(lower=0).sum()
    under = -bills.variance.clip(upper=0).sum()
    c = st.columns(5)
    c[0].metric("Bills analysed", f"{len(bills):,}")
    c[1].metric("Flagged for verification", int(bills.needs_verification.sum()),
                f"{100 * bills.needs_verification.mean():.1f}% of bills", delta_color="off", delta_arrow="off")
    c[2].metric("Overbilled", f"₹{over:,.0f}")
    c[3].metric("Underbilled", f"₹{under:,.0f}")
    c[4].metric("Complaints", int(bills.has_complaint.sum()),
                f"{int((bills.complaint_outcome == 'SUBSTANTIATED').sum())} substantiated", delta_color="off", delta_arrow="off")

    tabs = st.tabs(["Findings", "Where & how much", "Cases", "ML anomalies"])

    # --------------------------------------------------------------------------- tab: findings
    with tabs[0]:
        left, right = st.columns([3, 2])
        flag = bills[bills.primary_code != "OK"].primary_code.value_counts().sort_values()
        with left:
            st.subheader("Why are bills flagged?")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(flag.index, flag.values, color="#4c78a8")
            for y, v in enumerate(flag.values):
                ax.text(v + 0.3, y, str(v), va="center", fontsize=9)
            ax.set_xlabel("Number of bills")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.subheader("Reason codes")
            tbl = flag.sort_values(ascending=False).rename("bills").to_frame()
            tbl["share"] = (100 * tbl.bills / tbl.bills.sum()).round(1).astype(str) + "%"
            st.dataframe(tbl, width="stretch")
            st.markdown("**Meter reading validation**")
            rv = res["grid"].status.value_counts()
            st.write(f"OK **{rv.get('OK', 0):,}** · missing **{rv.get('MISSING', 0)}** · rollbacks "
                     f"**{rv.get('ROLLBACK', 0)}** · duplicate rows removed **{len(res['dup_log'])}**")
            basis = res["cycles"].recalc_basis.value_counts()
            st.write(f"Cycles recalculated from readings **{basis.get('READINGS', 0):,}**, with the "
                     f"estimation rule **{basis.get('ESTIMATION_RULE', 0)}**")

        with st.expander("More: actual vs recalculated bill"):
            fig, ax = plt.subplots(figsize=(7, 5))
            for code_, g in bills.dropna(subset=["recalc_bill"]).groupby("primary_code"):
                ax.scatter(g.recalc_bill, g.actual_bill, s=18 if code_ != "OK" else 8,
                           alpha=0.8 if code_ != "OK" else 0.35, label=code_)
            lim = [0, bills[["recalc_bill", "actual_bill"]].max().max() * 1.05]
            ax.plot(lim, lim, "k--", lw=1, label="actual = recalculated")
            ax.set_xlabel("Recalculated bill (₹)"); ax.set_ylabel("Actual bill (₹)")
            ax.legend(fontsize=7)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # --------------------------------------------------------------------------- tab: where / how much
    with tabs[1]:
        st.subheader("Money impact per billing cycle")
        per_cycle = bills.groupby("cycle").variance.agg(over=lambda s: s.clip(lower=0).sum(),
                                                        under=lambda s: s.clip(upper=0).sum())
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        top = bills.groupby(["account_id", "customer_name"]).variance.sum().nlargest(10).reset_index()
        axes[0].barh(top.account_id + "  " + top.customer_name, top.variance, color="#e15759")
        axes[0].invert_yaxis(); axes[0].set_title("Top 10 accounts by net overbilling (₹)")
        axes[1].bar(per_cycle.index, per_cycle.over, color="#e15759", label="Overbilled")
        axes[1].bar(per_cycle.index, per_cycle.under, color="#4e79a7", label="Underbilled")
        axes[1].set_xlabel("Billing cycle"); axes[1].set_title("Money impact per cycle (₹)"); axes[1].legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(per_cycle.round(0).astype(int).rename(columns={"over": "overbilled ₹", "under": "underbilled ₹"}),
                     width="stretch")

        with st.expander("More: problem timeline by account"):
            code_num = {"OK": 0, "READING_GAP": 1, "METER_ROLLBACK": 2, "ACCOUNT_METER_MISMATCH": 3,
                        "TARIFF_DATE_MISMATCH": 4, "TARIFF_CATEGORY_MISMATCH": 4, "PRORATION_MISSING": 4,
                        "DUPLICATE_FIXED_CHARGE": 5, "UNEXPLAINED_VARIANCE": 5}
            mat = bills.assign(n=bills.primary_code.map(code_num)).pivot(index="account_id", columns="cycle", values="n")
            mat = mat[(mat > 0).any(axis=1)]
            cmap = ListedColormap(["#e8e8e8", "#f28e2b", "#e15759", "#b07aa1", "#4e79a7", "#76b7b2"])
            labels = ["OK", "Reading gap", "Meter rollback", "Account/meter mismatch", "Tariff issue", "Charge / calc error"]
            fig, ax = plt.subplots(figsize=(9, max(4, len(mat) * 0.17)))
            ax.imshow(mat.values, cmap=cmap, vmin=0, vmax=5, aspect="auto")
            ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index, fontsize=6)
            ax.set_xticks(range(res["n_cycles"])); ax.set_xticklabels([f"C{k}" for k in range(1, res["n_cycles"] + 1)])
            ax.legend(handles=[Patch(color=cmap(i), label=l) for i, l in enumerate(labels)],
                      bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            if synthetic:
                st.caption("The tariff changes on 1 April 2026, which falls inside cycle 3 (15 Mar to 15 Apr).")

    # --------------------------------------------------------------------------- tab: cases
    with tabs[2]:
        st.subheader("Case-by-case discrepancy report")
        f1, f2, f3 = st.columns(3)
        sev = f1.multiselect("Severity", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
        reasons = sorted({x for s in case_report.codes for x in s.split(", ") if x})
        rsel = f2.multiselect("Reason code", reasons)
        only_c = f3.checkbox("Only bills with a complaint")
        view = case_report[case_report.severity.isin(sev)]
        if rsel:
            view = view[view.codes.apply(lambda s: any(r in s.split(", ") for r in rsel))]
        if only_c:
            view = view[view.complaint_id.notna()]
        st.write(f"**{len(view)}** of {len(case_report)} cases")
        view = view.assign(period_start=view.period_start.dt.strftime("%d %b %Y"),
                           period_end=view.period_end.dt.strftime("%d %b %Y"))
        st.dataframe(view, width="stretch", hide_index=True, height=420)
        st.download_button("⬇ Download the Excel report (5 sheets)",
                           data=get_excel(res_key, res),
                           file_name="smart_meter_discrepancy_report.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # --------------------------------------------------------------------------- tab: ML anomalies
    with tabs[3]:
        st.subheader("Meter-side anomalies the rules cannot see")
        st.caption("The rules rebuild each bill from the meter readings, so a faulty meter (stuck, wrong CT ratio, "
                   "drift, unexplained load) gives a bill that matches the readings and passes. This tab scores each "
                   "bill's consumption against the account's own history and its peer cohort (Isolation Forest, "
                   "no labels used) and surfaces the most unusual bills the rules did not already flag.")
        budget = st.slider("Alert budget (share of unflagged bills to review)", 1, 10, 3, format="%d%%") / 100
        mlb = ML.flag_by_budget(bills, get_ml_scores(res_key, res), budget)
        hits = mlb[mlb.ml_flag].sort_values("ml_score", ascending=False)
        m = st.columns(3)
        m[0].metric("Flagged by rules", int(bills.needs_verification.sum()))
        m[1].metric("Extra flags from ML", len(hits))
        m[2].metric("Combined review queue", int(bills.needs_verification.sum()) + len(hits))
        if synthetic:
            truth = hits.injected_issue.isin(P.NOVEL_FAULTS)
            nov = mlb[mlb.injected_issue.isin(P.NOVEL_FAULTS)]
            st.caption(f"Demo data only: {int(truth.sum())} of the {len(hits)} ML flags are real planted meter faults; "
                       f"{int(nov.ml_flag.sum())} of {len(nov)} planted meter-fault bills were caught "
                       f"(rules caught {int(nov.needs_verification.sum())}). "
                       "See *About & tests > Held-out evaluation* for results on unseen simulations.")
        show = hits[["bill_id", "account_id", "customer_name", "cycle", "actual_bill", "ml_score", "ml_note"]
                    + (["injected_issue"] if synthetic else [])].rename(columns={"injected_issue": "planted_fault (demo)"})
        st.dataframe(show.round(3), width="stretch", hide_index=True, height=380)
        acc = st.selectbox("Account history", hits.account_id.unique() if len(hits) else bills.account_id.unique()[:1])
        h = mlb[mlb.account_id == acc].sort_values("cycle")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(h.cycle, h.recalc_units.fillna(h.billed_units), marker="o", label="units (from readings)")
        bad = h[h.ml_flag]
        ax.scatter(bad.cycle, bad.recalc_units.fillna(bad.billed_units), color="crimson", s=120, zorder=3, label="ML flag")
        ax.set_xlabel("billing cycle"); ax.set_ylabel("kWh"); ax.legend()
        st.pyplot(fig); plt.close(fig)


# --------------------------------------------------------------------------- page 4: validation and method
elif page == PAGES[3]:
    t_quality, t_eval, t_tests, t_method = st.tabs(["Detection quality", "Held-out evaluation", "Tests", "Method & data"])
    # --------------------------------------------------------------------------- tab: detection quality
    with t_quality:
        st.subheader("How good is the detection?")
        if not synthetic:
            st.info("Detection quality needs the planted-problem labels that only the synthetic demo data has. "
                    "For your own data, use the Dashboard > Cases tab to review each flag.")
        else:
            st.caption("Planted problems are known, so this checks the rules' logic, not accuracy on real data.")
            m = st.columns(4)
            m[0].metric("Bills with a planted problem", q["planted"])
            m[1].metric("Flagged by the pipeline", q["flagged"])
            m[2].metric("Precision", f"{q['precision']:.2%}")
            m[3].metric("Recall", f"{q['recall']:.2%}")
            st.write(f"True positives **{q['tp']}** · false positives **{q['fp']}** · false negatives **{q['fn']}**")
            st.markdown("**Planted problem (rows) vs reason code found (columns)**")
            st.dataframe(pd.crosstab(bills.injected_issue, bills.primary_code), width="stretch")

    # --------------------------------------------------------------------------- tab: held-out evaluation
    with t_eval:
        st.subheader("Rules vs ML vs hybrid, on simulations the models never saw")
        ev, by = get_eval_tables()
        if ev is None:
            st.info("Run `python evaluation.py` to generate the results table.")
        else:
            st.caption("5 unseen simulated utilities (6,750 bills). Alert threshold fixed on 3 other simulations at a 3% "
                       "false-alert budget. 'Rule' faults are the ones the rules were built for; 'novel' faults are "
                       "meter-side and invisible to them. Consumption comes from a real household's data.")
            pretty = (ev * 100).round(1).rename(columns={
                "recall_rule": "recall: rule faults %", "recall_novel": "recall: novel faults %", "recall_all": "recall: all %",
                "rs_caught": "₹ of mis-billing caught %", "false_alert_rate": "false alerts %", "precision": "precision %"})
            st.dataframe(pretty, width="stretch")
            st.markdown("**Novel-fault recall by type (%)**")
            st.dataframe((by * 100).round(1), width="stretch")
            st.caption("Honest reading: the rules+ML hybrid recovers far more mis-billed money than rules alone, "
                       "but ML only modestly beats a plain robust z-score, and slow meter drift is largely missed.")

    # --------------------------------------------------------------------------- tab: tests
    with t_tests:
        st.subheader("Automated tests T-01 to T-18")
        if not synthetic:
            st.info("The 18 tests check the demo data and its planted problems. Switch to the demo data to run them.")
        else:
            tests = get_tests(int(seed), float(tol_abs), float(tol_pct))
            n_ok = int((tests.Result == "PASS").sum())
            (st.success if n_ok == len(tests) else st.error)(f"{n_ok} / {len(tests)} tests passed")
            st.dataframe(tests, width="stretch", hide_index=True, height=680)

    # --------------------------------------------------------------------------- tab: method & data
    with t_method:
        st.markdown(
            "**How it works.** Validate meter readings (missing, backwards, duplicate) and tariff dates, "
            "recalculate each bill with slab charges and proration, compare with the bill issued, "
            "and give each flagged bill a reason code, severity and action. Where a reading is unusable, "
            "the mean of the last 3 valid cycles is used.")
        with st.expander("Tariff table" + (" (assumed)" if synthetic else "")):
            st.dataframe(res["tariffs"].assign(effective_to=lambda d: d.effective_to.where(d.effective_to.dt.year < 2100)),
                         width="stretch", hide_index=True)
        with st.expander("Source tables"):
            names = {"accounts": "Accounts", "readings": "Meter readings", "estimated_bills": "Estimated bills",
                     "actual_bills": "Actual bills" + (" (planted-problem label shown)" if synthetic else ""),
                     "complaints": "Complaints"}
            pick = st.selectbox("Table", list(names), format_func=names.get)
            st.dataframe(res[pick], width="stretch", hide_index=True, height=360)
