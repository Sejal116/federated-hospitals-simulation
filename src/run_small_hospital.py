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
    python3 src/run_small_hospital.py
US hospitals only (Cleveland and VA Long Beach):
    python3 src/run_small_hospital.py --hospitals cleveland va
Redraw the table and chart from saved results without re-running:
    python3 src/run_small_hospital.py --from-results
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


def one_setting(data, small, size, repeat, folds=5, hospitals=HOSPITALS):
    """Out-of-fold predictions at the small hospital for every method."""
    rng = np.random.default_rng(1000 * repeat + HOSPITALS.index(small))
    data = {n: data[n] for n in hospitals}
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
        shared = federated_averaging([prepared[n] for n in hospitals], N_FEATURES)
        w_local = train(init_weights(N_FEATURES), X, y, epochs=200, lr=0.1)
        w_bias = train_bias_only(shared, X, y)

        # Disease rate of the other hospitals, from their counts only.
        others = [prepared[n][1] for n in hospitals if n != small]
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


def paired_gap(results):
    """Each method minus local, repeat by repeat, with the middle 95% range."""
    wide = results.pivot_table(index=["hospital", "train_size", "repeat"],
                               columns="method", values="errors_per_100")
    rows = []
    for (hospital, size), part in wide.groupby(level=["hospital", "train_size"],
                                                sort=False):
        for m in ("federated", "fed+bias", "adaptive"):
            gap = part[m] - part["local"]
            rows.append({"hospital": hospital, "train_size": size, "method": m,
                         "gap_mean": round(gap.mean(), 1),
                         "gap_low": round(gap.quantile(0.025), 1),
                         "gap_high": round(gap.quantile(0.975), 1),
                         "worse_than_local_in": f"{(gap > 0).sum()} of {len(gap)}"})
    return pd.DataFrame(rows)


def summarise(results):
    return (results.groupby(["hospital", "train_size", "method"], sort=False)
            [["errors_per_100", "sensitivity", "specificity",
              "balanced_acc", "trust"]].mean().round(3).reset_index())


def plot(gap, path):
    """Extra wrong results per 100 compared with training alone, by size."""
    names = list(dict.fromkeys(gap["hospital"]))
    order = [str(s) for s in SIZES]
    colours = {"federated": "#c0504d", "fed+bias": "#1f6fb2", "adaptive": "#8c8c8c"}
    labels = {"federated": "shared model", "fed+bias": "shared model + local fix",
              "adaptive": "adaptive mix"}
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.8))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        part = gap[gap["hospital"] == name]
        for i, m in enumerate(["federated", "fed+bias", "adaptive"]):
            line = part[part["method"] == m].set_index("train_size").reindex(order)
            x = np.arange(len(order)) + (i - 1) * 0.12
            ax.errorbar(x, line["gap_mean"],
                        yerr=[line["gap_mean"] - line["gap_low"],
                              line["gap_high"] - line["gap_mean"]],
                        marker="o", ms=4, capsize=2, lw=1.5,
                        color=colours[m], label=labels[m])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(order)), order)
        ax.set_title(name)
        ax.set_xlabel("training patients at this hospital")
    axes[0].set_ylabel("extra wrong per 100 vs training alone\n(below 0 = better)")
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/heart")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--hospitals", nargs="+", default=HOSPITALS,
                        choices=HOSPITALS)
    parser.add_argument("--from-results", action="store_true",
                        help="redraw from saved results instead of re-running")
    args = parser.parse_args()

    tag = "" if args.hospitals == HOSPITALS else "_" + "_".join(args.hospitals)
    out = f"results/small_hospital{tag}"

    if args.from_results:
        results = pd.read_csv(f"{out}_results.csv", dtype={"train_size": str})
    else:
        data = load_all(args.data_dir)
        rows = []
        for small in args.hospitals:
            for size in SIZES:
                for repeat in range(args.repeats):
                    rows += one_setting(data, small, size, repeat,
                                        hospitals=args.hospitals)
                print(f"done: {DISPLAY_NAMES[small]}, {size} patients")
        results = pd.DataFrame(rows)

    summary = summarise(results)
    gap = paired_gap(results)

    os.makedirs("results", exist_ok=True)
    if not args.from_results:
        results.to_csv(f"{out}_results.csv", index=False)
    summary.to_csv(f"{out}_summary.csv", index=False)
    gap.to_csv(f"{out}_gap.csv", index=False)
    plot(gap, f"{out}.png")

    print("\nMean over repeats:")
    print(summary.to_string(index=False))
    print("\nExtra wrong per 100 compared with local (negative = better), "
          "with the middle 95% of repeats:")
    print(gap.to_string(index=False))
