"""
Held-out evaluation of rules vs ML vs hybrid.

Protocol
  * Validation seeds pick the ML alert threshold so that false alerts hit a fixed budget
    (default 3 % of clean bills). Test seeds (different simulated utilities) are then scored once.
  * Faults come in two families: RULE (the rule engine was designed for them) and NOVEL (meter-side
    faults the rules cannot see). Results are reported per family, never blended into one flattering number.
  * Money view: rupees of mis-billing (|actual - correct|) caught vs missed.
Run:  python evaluation.py
"""
import numpy as np
import pandas as pd

import ml
import pipeline as p

VAL_SEEDS = (101, 102, 103)
TEST_SEEDS = (201, 202, 203, 204, 205)


def _run(seed):
    res = p.run(seed)
    b = res["bills"].copy()
    b["ml_score"] = ml.fit_score(b)
    b["z_score"] = ml.baseline_score(b)
    b["fault"] = b.injected_issue != "NONE"
    b["family"] = np.where(b.injected_issue.isin(p.NOVEL_FAULTS), "NOVEL",
                           np.where(b.fault, "RULE", "CLEAN"))
    b["misbilled_rs"] = (b.actual_bill - b.correct_bill).abs()
    b["seed"] = seed
    return b


def pick_threshold(val, col, fp_budget):
    """Score cut-off that lets `fp_budget` of clean, rule-unflagged bills through as false alerts."""
    c = val[(val.family == "CLEAN") & ~val.needs_verification][col]
    return float(np.quantile(c, 1 - fp_budget))


def evaluate(fp_budget=0.03, val_seeds=VAL_SEEDS, test_seeds=TEST_SEEDS, verbose=True):
    val = pd.concat([_run(s) for s in val_seeds], ignore_index=True)
    test = pd.concat([_run(s) for s in test_seeds], ignore_index=True)
    thr = {c: pick_threshold(val, c, fp_budget) for c in ("ml_score", "z_score")}
    test["rule_flag"] = test.needs_verification
    test["ml_flag"] = test.ml_score >= thr["ml_score"]
    test["z_flag"] = test.z_score >= thr["z_score"]
    test["hybrid_flag"] = test.rule_flag | test.ml_flag
    test["hybrid_z_flag"] = test.rule_flag | test.z_flag

    detectors = {"Rules only": "rule_flag", "Robust-z only": "z_flag", "ML only (IsoForest)": "ml_flag",
                 "Rules + robust-z": "hybrid_z_flag", "Rules + ML (hybrid)": "hybrid_flag"}
    rows = []
    for name, col in detectors.items():
        row = {"detector": name}
        for fam in ("RULE", "NOVEL"):
            f = test[test.family == fam]
            row[f"recall_{fam.lower()}"] = f[col].mean()
        fault = test[test.fault]
        row["recall_all"] = fault[col].mean()
        row["rs_caught"] = fault.loc[fault[col], "misbilled_rs"].sum() / fault.misbilled_rs.sum()
        clean = test[test.family == "CLEAN"]
        row["false_alert_rate"] = clean[col].mean()
        flagged = test[col]
        row["precision"] = (flagged & test.fault).sum() / max(flagged.sum(), 1)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("detector")

    by_type = (test[test.family == "NOVEL"].groupby("injected_issue")[["rule_flag", "z_flag", "ml_flag"]]
               .mean().rename(columns={"rule_flag": "rules", "z_flag": "robust-z", "ml_flag": "isolation forest"}))
    info = dict(thresholds=thr, n_test_bills=len(test), n_faults=int(test.fault.sum()),
                n_novel=int((test.family == "NOVEL").sum()), fp_budget=fp_budget,
                val_seeds=val_seeds, test_seeds=test_seeds)
    if verbose:
        pd.set_option("display.width", 200)
        print(f"Test: {info['n_test_bills']:,} bills, {info['n_faults']} faults ({info['n_novel']} novel), "
              f"seeds {test_seeds}; false-alert budget {fp_budget:.0%} set on seeds {val_seeds}\n")
        print((table * 100).round(1).to_string(), "\n")
        print("Novel-fault recall by type (%):")
        print((by_type * 100).round(1).to_string())
    return table, by_type, info, test


if __name__ == "__main__":
    t, by, info, _ = evaluate()
    import pathlib
    out = pathlib.Path(__file__).parent / "docs"
    out.mkdir(exist_ok=True)
    t.round(4).to_csv(out / "evaluation_results.csv")
    by.round(4).to_csv(out / "novel_fault_recall.csv")
