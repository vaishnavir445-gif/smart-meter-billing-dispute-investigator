import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import ml
import pipeline as P


def test_features_are_finite_and_label_free(res):
    X = ml.build_features(res["bills"])
    assert list(X.columns) == ml.FEATURES and np.isfinite(X.to_numpy()).all()
    assert not any("inject" in c or "correct" in c for c in X.columns)       # no label leakage


def test_scores_separate_stuck_meters_from_clean_bills(res):
    b = res["bills"]
    s = ml.fit_score(b)
    m = b.injected_issue.isin(["NONE", "METER_STUCK"])
    assert roc_auc_score(b.injected_issue[m] == "METER_STUCK", s[m]) > 0.9


def test_scores_do_not_depend_on_row_order(res):
    b = res["bills"]
    a = ml.build_features(b)
    c = ml.build_features(b.sample(frac=1, random_state=0)).loc[b.index]
    pd.testing.assert_frame_equal(a, c)


def test_budget_flags_respect_budget_and_skip_rule_flagged(res):
    b = res["bills"]
    out = ml.flag_by_budget(b, ml.score_table(b), budget=0.03)
    pool = (~b.needs_verification).sum()
    assert not (out.ml_flag & out.needs_verification).any()
    assert 0.02 * pool <= out.ml_flag.sum() <= 0.04 * pool


def test_hybrid_beats_rules_on_mis_billed_money():
    import evaluation
    t = evaluation._run(301)
    thr = evaluation.pick_threshold(t, "ml_score", 0.03)             # in-sample threshold: smoke test only
    f = t[t.fault]
    rules = f[f.needs_verification].misbilled_rs.sum()
    hybrid = f[f.needs_verification | (f.ml_score >= thr)].misbilled_rs.sum()
    assert hybrid > rules
