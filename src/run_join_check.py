"""Does a cheap before-you-join check predict which hospitals sharing hurts?

For many random synthetic networks, compute (a) the join check for each
hospital and (b) what actually happened: shared model errors minus own-model
errors per 100 patients (positive = sharing hurt). Then see how well the check
predicts harm. Cut-offs are chosen on half the networks and tested on the
other half, so the score is not just fitted to itself.

Run:  python src/run_join_check.py
Writes results/join_check_results.csv and prints a summary.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from join_check import join_check
from network_eval import evaluate_network, summarise
from synthetic import HOSPITAL_COLUMN, LABEL_COLUMN, make_synthetic_hospitals

SIZE_SETS = [(300, 200, 120), (60, 60, 60, 60), (400, 80, 40), (150, 150, 150)]
DIFFERENCES = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = range(6)
HARM_POINTS = 1.0  # sharing "hurt" if at least this many more wrong per 100


def build_rows(repeats=3):
    rows = []
    for sizes in SIZE_SETS:
        for diff in DIFFERENCES:
            for seed in SEEDS:
                table = make_synthetic_hospitals(sizes=sizes, difference=diff,
                                                 seed=seed)
                feats = [c for c in table.columns if c.startswith("measurement")]
                results, usable, _ = evaluate_network(
                    table, HOSPITAL_COLUMN, LABEL_COLUMN, feats, repeats=repeats)
                summary = summarise(results).set_index("hospital")
                for hospital in usable:
                    check = join_check(table, hospital, HOSPITAL_COLUMN,
                                       LABEL_COLUMN, feats)
                    check.update({"sizes": str(sizes), "difference": diff,
                                  "seed": seed,
                                  "gap": float(summary.loc[hospital, "gap"]),
                                  "fed_bias_gap": float(
                                      summary.loc[hospital, "fed+bias"]
                                      - summary.loc[hospital, "local"])})
                    rows.append(check)
    return pd.DataFrame(rows)


def best_cutoffs(df):
    """Pick the cut-offs that best separate harmed hospitals (training half)."""
    harmed = df["gap"] >= HARM_POINTS
    best = (0.0, 25.0, 0.5)
    for pc in [10, 15, 20, 25, 30, 40]:
        for sc in [0.2, 0.3, 0.5, 0.75, 1.0]:
            pred = (df["prevalence_gap"].abs() >= pc) | (df["feature_shift"] >= sc)
            score = ((pred == harmed).mean())
            if score > best[0]:
                best = (score, pc, sc)
    return best[1], best[2]


def evaluate(df, pc, sc):
    harmed = df["gap"] >= HARM_POINTS
    pred = (df["prevalence_gap"].abs() >= pc) | (df["feature_shift"] >= sc)
    tp = int((pred & harmed).sum()); fn = int((~pred & harmed).sum())
    fp = int((pred & ~harmed).sum()); tn = int((~pred & ~harmed).sum())
    return {"hospitals": len(df), "harmed": int(harmed.sum()),
            "caught": tp, "missed": fn, "false_alarms": fp, "correct_ok": tn,
            "accuracy": (tp + tn) / len(df)}


if __name__ == "__main__":
    df = build_rows()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/join_check_results.csv", index=False)
    print(f"{len(df)} hospital cases from "
          f"{len(SIZE_SETS) * len(DIFFERENCES) * len(SEEDS)} networks")
    for col in ["prevalence_gap", "feature_shift", "size"]:
        x = df[col].abs() if col == "prevalence_gap" else df[col]
        print(f"Spearman correlation of {col} with harm: "
              f"{x.corr(df['gap'], method='spearman'):.2f}")
    train = df[df["seed"] % 2 == 0]
    test = df[df["seed"] % 2 == 1]
    pc, sc = best_cutoffs(train)
    print(f"Cut-offs chosen on even seeds: prevalence {pc} points, shift {sc}")
    print("Held-out odd seeds:", evaluate(test, pc, sc))
    base = (test["gap"] < HARM_POINTS).mean()
    print(f"Baseline (say 'fine' for everyone) accuracy: {base:.2f}")
    print(f"Fed+bias fix: mean gap {df['fed_bias_gap'].mean():.2f} vs plain "
          f"sharing {df['gap'].mean():.2f} (wrong per 100, lower is better)")
