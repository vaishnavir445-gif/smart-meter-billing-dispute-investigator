"""
Consumption-pattern anomaly detection - the layer that catches what the rule engine cannot.

The rules recompute a bill from the meter readings, so any fault *in* the readings (stuck register,
wrong CT ratio, drift, unexplained load) produces a bill that agrees with the readings and passes.
Here each bill is compared with the account's own history and with its peer cohort instead.

Key design choice: usage is divided by the cohort median for the same cycle and category before any
feature is built. Real consumption is strongly seasonal; without this step a cold month or a holiday
looks like a fault for every account at once.

Unsupervised: no labels are used to fit anything. Labels (injected_issue) are only used in evaluation.py.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["rel_vs_neighbours", "rel_vs_account", "rel_step_prev", "rel_step_next", "z_robust",
            "rel_vs_cohort", "bill_vs_estimate"]


def _units(bills):
    u = bills.recalc_units.where(bills.recalc_units.notna(), bills.billed_units)
    return u.astype(float)


def build_features(bills):
    """One row per bill, aligned to bills.index. Uses only information a utility would have."""
    df = pd.DataFrame({"account_id": bills.account_id, "cycle": bills.cycle, "category": bills.category,
                       "units": _units(bills), "est": bills.estimated_bill, "act": bills.actual_bill},
                      index=bills.index)
    cohort = df.groupby(["category", "cycle"]).units.transform("median")
    df["rel"] = np.log1p(df.units.clip(lower=0)) - np.log1p(cohort.clip(lower=0))          # seasonality removed
    df = df.sort_values(["account_id", "cycle"])
    g = df.groupby("account_id").rel

    def neighbours_median(x):                                                              # +/-2 cycles, self excluded
        v = x.to_numpy()
        out = np.full(len(v), np.nan)
        for k in range(len(v)):
            nb = np.r_[v[max(0, k - 2):k], v[k + 1:k + 3]]
            nb = nb[~np.isnan(nb)]
            out[k] = np.median(nb) if len(nb) >= 2 else np.nan
        return pd.Series(out, index=x.index)

    med_acc = g.transform("median")
    mad = g.transform(lambda x: np.median(np.abs(x - np.median(x)))).clip(lower=0.05)
    df["rel_vs_neighbours"] = df.rel - g.transform(neighbours_median)
    df["rel_vs_account"] = df.rel - med_acc
    df["rel_step_prev"] = df.rel - g.shift(1)
    df["rel_step_next"] = df.rel - g.shift(-1)
    df["z_robust"] = (df.rel - med_acc) / (1.4826 * mad)
    df["rel_vs_cohort"] = df.rel
    df["bill_vs_estimate"] = np.log1p(df.act.clip(lower=0)) - np.log1p(df.est.clip(lower=0))
    return df.loc[bills.index, FEATURES].fillna(0.0)


def fit_score(bills, seed=0, n_estimators=300):
    """Isolation Forest anomaly score per bill (higher = more unusual). Fitted on the bills it scores."""
    X = build_features(bills)
    m = IsolationForest(n_estimators=n_estimators, random_state=seed, contamination="auto", n_jobs=1).fit(X)
    return pd.Series(-m.score_samples(X), index=bills.index, name="ml_score")


def baseline_score(bills):
    """Naive comparator: the biggest robust z-score of the account's own history. No ML."""
    return build_features(bills)["z_robust"].abs().rename("z_score")


def add_ml_flags(bills, threshold, seed=0):
    """Return bills with ml_score and ml_flag. A bill the rules already flagged is not double-counted."""
    out = bills.copy()
    out["ml_score"] = fit_score(bills, seed)
    out["ml_flag"] = (out.ml_score >= threshold) & ~out.needs_verification
    out["hybrid_flag"] = out.needs_verification | out.ml_flag
    return out


def score_table(bills, seed=0):
    """ml_score plus a plain-English 'usage vs this account's usual' ratio, for the app."""
    f = build_features(bills)
    t = pd.DataFrame({"ml_score": fit_score(bills, seed),
                      "usage_vs_usual": np.exp(f.rel_vs_account)})        # season-adjusted multiple of the account's median
    return t


def flag_by_budget(bills, scores, budget=0.03):
    """
    Flag the highest-scoring `budget` share of bills the rules did NOT already flag.
    Works on any data (no labels needed), so it is what the app uses for uploaded workbooks.
    """
    out = bills.join(scores)
    pool = out[~out.needs_verification]
    cut = pool.ml_score.quantile(1 - budget)
    out["ml_flag"] = (out.ml_score >= cut) & ~out.needs_verification
    out["ml_note"] = np.where(out.usage_vs_usual >= 1,
                              "Usage " + out.usage_vs_usual.round(2).astype(str) + "x this account's usual (season-adjusted)",
                              "Usage only " + out.usage_vs_usual.round(2).astype(str) + "x this account's usual (season-adjusted)")
    return out
