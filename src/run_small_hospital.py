"""What if one hospital had only a handful of patients?

Each of the four UCI hospitals takes a turn as the "small hospital". Its
training patients are cut down to 20, 40, 60 or 80 (or all of them), while the
other three hospitals keep all of theirs. The small hospital is always tested
on its own held-out patients, using 5-fold cross-validation repeated with
different random folds.

Methods compared at the small hospital:
  local      trained only on its own (few) patients
  federated  one shared model from federated averaging
  fed+bias   the shared model with only the bias re-fitted locally
  adaptive   a mix of local and fed+bias, weighted by size, disease-rate
             difference and local uncertainty (see adaptive.py)

Results are errors per 100 patients, sensitivity (share of sick patients
caught), specificity (share of healthy patients correctly cleared) and
balanced accuracy (the average of the two).

Run from the main folder:
    python src/run_small_hospital.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from adaptive import adaptive_predict, adaptive_trust, local_uncertainty
from federated import federated_averaging
from heart_data import (DISPLAY_NAMES, HOSPITALS, N_FEATURES, apply_preparation,
                        fit_preparation, load_all)
from models import init_weights, predict_proba, train
from run_heart import train_bias_only

SIZES = [20, 40, 60, 80, "all"]
METHODS = ["local", "federated", "fed+bias", "adaptive"]


def cut_down(df, size, rng):
    """Keep `size` random patients, making sure both outcomes appear if possible."""
    if size == "all" or size >= len(df):
        return df
    for _ in range(50):
        pick = df.sample(n=size, random_state=int(rng.integers(1 << 31)))
        if pick["disease"].nunique() == 2:
            return pick
    return pick


def scores(y, p):
    pred = p >= 0.5
    sens = (pred[y == 1]).mean() if (y == 1).any() else np.nan
    spec = (~pred[y == 0]).mean() if (y == 0).any() else np.nan
    return {"errors_per_100": 100 * (pred != y).mean(),
            "sensitivity": sens, "specificity": spec,
            "balanced_acc": np.nanmean([sens, spec])}


def one_setting(data, small, size, repeat, folds=5):
    """Out-of-fold predictions at the small hospital for every method."""
    rng = np.random.default_rng(1000 * repeat + HOSPITALS.index(small))
    splits = {name: list(StratifiedKFold(folds, shuffle=True, random_state=repeat)
                         .split(df, df["disease"]))
              for name, df in data.items()}
    y_all = data[small]["disease"].to_numpy()
    preds = {m: np.zeros(len(y_all)) for m in METHODS}
    trusts = []

    for fold in range(folds):
        prepared, test = {}, None
        for name, df in data.items():
            tr_idx, te_idx = splits[name][fold]
            train_df = df.iloc[tr_idx]
            if name == small:
                train_df = cut_down(train_df, size, rng)
            stats = fit_preparation(train_df)
            prepared[name] = (apply_preparation(train_df, stats),
                              train_df["disease"].to_numpy())
            if name == small:
                test = (te_idx, apply_preparation(df.iloc[te_idx], stats))

        X, y = prepared[small]
        shared = federated_averaging([prepared[n] for n in HOSPITALS], N_FEATURES)
        w_local = train(init_weights(N_FEATURES), X, y, epochs=200, lr=0.1)
        w_bias = train_bias_only(shared, X, y)

        # Disease rate of the other hospitals, from their counts only.
        others = [prepared[n][1] for n in HOSPITALS if n != small]
        other_rate = sum(o.sum() for o in others) / sum(len(o) for o in others)
        trust = adaptive_trust(len(y), y.mean() - other_rate,
                               local_uncertainty(X, y, seed=repeat))
        trusts.append(trust)

        te_idx, X_test = test
        preds["local"][te_idx] = predict_proba(w_local, X_test)
        preds["federated"][te_idx] = predict_proba(shared, X_test)
        preds["fed+bias"][te_idx] = predict_proba(w_bias, X_test)
        preds["adaptive"][te_idx] = adaptive_predict(w_local, w_bias, X_test, trust)

    rows = []
    for m in METHODS:
        rows.append({"hospital": DISPLAY_NAMES[small], "train_size": str(size),
                     "repeat": repeat, "method": m,
                     "trust": np.mean(trusts) if m == "adaptive" else np.nan,
                     **scores(y_all, preds[m])})
    return rows


def plot(summary, path):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    order = [str(s) for s in SIZES]
    for ax, name in zip(axes, [DISPLAY_NAMES[h] for h in HOSPITALS]):
        part = summary[summary["hospital"] == name]
        for m in METHODS:
            line = part[part["method"] == m].set_index("train_size").reindex(order)
            ax.plot(order, line["errors_per_100"], marker="o", label=m)
        ax.set_title(name)
        ax.set_xlabel("training patients at this hospital")
    axes[0].set_ylabel("wrong per 100 patients")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/heart")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    data = load_all(args.data_dir)
    rows = []
    for small in HOSPITALS:
        for size in SIZES:
            for repeat in range(args.repeats):
                rows += one_setting(data, small, size, repeat)
            print(f"done: {DISPLAY_NAMES[small]}, {size} patients")
    results = pd.DataFrame(rows)

    summary = (results.groupby(["hospital", "train_size", "method"], sort=False)
               [["errors_per_100", "sensitivity", "specificity",
                 "balanced_acc", "trust"]].mean().round(3).reset_index())
    wide = results.pivot_table(index=["hospital", "train_size", "repeat"],
                               columns="method", values="errors_per_100")
    gap = pd.DataFrame({
        m + "_minus_local": (wide[m] - wide["local"]).groupby(
            level=["hospital", "train_size"], sort=False).mean().round(1)
        for m in ("federated", "fed+bias", "adaptive")}).reset_index()

    os.makedirs("results", exist_ok=True)
    results.to_csv("results/small_hospital_results.csv", index=False)
    summary.to_csv("results/small_hospital_summary.csv", index=False)
    gap.to_csv("results/small_hospital_gap.csv", index=False)
    plot(summary, "results/small_hospital.png")

    print("\nMean over repeats:")
    print(summary.to_string(index=False))
    print("\nExtra wrong per 100 compared with local (negative = better):")
    print(gap.to_string(index=False))
