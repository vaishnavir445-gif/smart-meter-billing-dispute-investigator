import pipeline as P


def test_deterministic():
    a, b = P.generate_data(3), P.generate_data(3)
    assert a["actual_bills"].equals(b["actual_bills"])


def test_one_bill_per_account_cycle(res):
    assert res["bills"].bill_id.is_unique and len(res["bills"]) == P.N_ACCOUNTS * P.N_CYCLES


def test_rules_catch_every_rule_fault_without_false_alarms(res):
    q = res["quality"]
    assert q["recall"] >= 0.95 and q["precision"] >= 0.95


def test_rules_are_blind_to_meter_side_faults(res):
    """If this ever fails the 'novel' faults are no longer novel and the ML evaluation is meaningless."""
    b = res["bills"]
    nov = b[b.injected_issue.isin(P.NOVEL_FAULTS)]
    assert len(nov) > 30
    assert nov.needs_verification.mean() < 0.05


def test_ground_truth_columns_not_in_upload_template():
    import io
    import pandas as pd
    sheets = pd.read_excel(io.BytesIO(P.make_template()), sheet_name=None)
    assert "injected_issue" not in sheets["actual_bills"] and "correct_bill" not in sheets["actual_bills"]


def test_builtin_18_checks_pass(res):
    t = P.run_tests(res)
    assert (t.Result == "PASS").all(), t[t.Result != "PASS"]


def test_upload_roundtrip_runs_end_to_end():
    out = P.run_uploaded(P.make_template())
    assert len(out["bills"]) == P.N_ACCOUNTS * P.N_CYCLES and out["quality"] is None
