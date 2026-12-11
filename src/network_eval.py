"""Test whether a hospital would gain from sharing a model with others.

Give this module a table with one row per patient: a hospital column, a 0/1
outcome column and numeric measurement columns. For every hospital it
compares, on that hospital's own held-out patients:

  local         a model trained only on that hospital's patients
  federated     one shared model from federated averaging across all hospitals
  fed+bias      the shared model with only its starting point (bias) re-fitted
                on the hospital's own patients
  majority      always guess the hospital's most common outcome

This follows the method in src/run_heart.py (5-fold cross-validation inside
each hospital, repeated with different random folds), but works on any table.
Numbers are wrong results per 100 patients, so lower is better.

Preparation is done by each hospital using only its own training patients:
missing values are filled with its own median, then values are scaled.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from federated import federated_averaging
from models import init_weights, predict_proba, train
from run_heart import train_bias_only

METHODS = ["local", "federated", "fed+bias", "majority"]
MIN_PATIENTS = 20
MIN_PER_CLASS = 5


def check_table(table, hospital_col, label_col, feature_cols):
    """Return (clean table, list of plain-language notes). Raises ValueError."""
    notes = []
    for col in [hospital_col, label_col] + list(feature_cols):
        if col not in table.columns:
            raise ValueError(f"Column '{col}' is not in the table.")
    if not feature_cols:
        raise ValueError("Choose at least one measurement column.")
    if label_col in feature_cols or hospital_col in feature_cols:
        raise ValueError("The hospital and outcome columns cannot also be "
                         "measurements.")

    data = table[[hospital_col, label_col] + list(feature_cols)].copy()
    data[label_col] = pd.to_numeric(data[label_col], errors="coerce")
    for col in feature_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    before = len(data)
    data = data.dropna(subset=[hospital_col, label_col])
    if len(data) < before:
        notes.append(f"Dropped {before - len(data)} rows with no hospital "
                     "or no outcome.")
    if not set(data[label_col].unique()) <= {0, 1}:
        raise ValueError("The outcome column must contain only 0 and 1.")
    data[label_col] = data[label_col].astype(int)

    kept = []
    for col in feature_cols:
        if data[col].notna().sum() == 0:
            notes.append(f"Left out '{col}': it has no numbers.")
        else:
            kept.append(col)
    if not kept:
        raise ValueError("None of the chosen measurement columns has numbers.")

    usable = []
    for name, group in data.groupby(hospital_col):
        counts = group[label_col].value_counts()
        n0, n1 = int(counts.get(0, 0)), int(counts.get(1, 0))
        if len(group) < MIN_PATIENTS or min(n0, n1) < MIN_PER_CLASS:
            notes.append(f"Left out hospital '{name}': it needs at least "
                         f"{MIN_PATIENTS} patients and {MIN_PER_CLASS} of each "
                         f"outcome (it has {n0} with 0 and {n1} with 1).")
        else:
            usable.append(name)
    if len(usable) < 2:
        raise ValueError("At least 2 hospitals are needed after the checks.")
    data = data[data[hospital_col].isin(usable)].reset_index(drop=True)
    return data, kept, usable, notes


def _fit_prep(train_df, cols):
    stats = {}
    for col in cols:
        observed = train_df[col].dropna()
        median = observed.median() if len(observed) else 0.0
        filled = train_df[col].fillna(median)
        std = filled.std()
        stats[col] = (median, filled.mean(), std if std and std > 0 else 1.0)
    return stats


def _apply_prep(df, cols, stats):
    parts = []
    for col in cols:
        median, mean, std = stats[col]
        parts.append(((df[col].fillna(median) - mean) / std).to_numpy()[:, None])
    return np.hstack(parts).astype(float)


def _one_repeat(groups, cols, label_col, repeat, folds):
    names = list(groups)
    splits = {n: list(StratifiedKFold(folds, shuffle=True, random_state=repeat)
                      .split(groups[n], groups[n][label_col])) for n in names}
    predictions = {m: {n: np.zeros(len(groups[n])) for n in names}
                   for m in METHODS}
    n_features = len(cols)

    for fold in range(folds):
        prepared_train, prepared_test, test_index = {}, {}, {}
        for n in names:
            train_idx, test_idx = splits[n][fold]
            train_df, test_df = groups[n].iloc[train_idx], groups[n].iloc[test_idx]
            stats = _fit_prep(train_df, cols)
            prepared_train[n] = (_apply_prep(train_df, cols, stats),
                                 train_df[label_col].to_numpy())
            prepared_test[n] = _apply_prep(test_df, cols, stats)
            test_index[n] = test_idx

        shared = federated_averaging([prepared_train[n] for n in names],
                                     n_features)
        for n in names:
            X, y = prepared_train[n]
            local = train(init_weights(n_features), X, y, epochs=200, lr=0.1)
            adapted = train_bias_only(shared, X, y)
            X_test = prepared_test[n]
            predictions["local"][n][test_index[n]] = predict_proba(local, X_test)
            predictions["federated"][n][test_index[n]] = predict_proba(shared, X_test)
            predictions["fed+bias"][n][test_index[n]] = predict_proba(adapted, X_test)
            predictions["majority"][n][test_index[n]] = float(y.mean() >= 0.5)

    rows = []
    for n in names:
        y = groups[n][label_col].to_numpy()
        for method in METHODS:
            error = 100 * ((predictions[method][n] >= 0.5) != y).mean()
            rows.append({"repeat": repeat, "hospital": n, "method": method,
                         "errors_per_100": error})
    return rows


def evaluate_network(table, hospital_col, label_col, feature_cols,
                     repeats=5, folds=5, progress=None):
    """Run the comparison. Returns (per-repeat results, usable hospitals, notes)."""
    data, cols, usable, notes = check_table(table, hospital_col, label_col,
                                            feature_cols)
    groups = {n: data[data[hospital_col] == n].reset_index(drop=True)
              for n in usable}
    smallest_class = min(g[label_col].value_counts().min() for g in groups.values())
    folds = int(max(2, min(folds, smallest_class)))
    rows = []
    for repeat in range(repeats):
        rows.extend(_one_repeat(groups, cols, label_col, repeat, folds))
        if progress:
            progress((repeat + 1) / repeats)
    return pd.DataFrame(rows), usable, notes


def summarise(results):
    """One row per hospital: mean errors per method and a plain-language verdict."""
    wide = results.pivot_table(index=["hospital", "repeat"], columns="method",
                               values="errors_per_100").reset_index()
    rows = []
    for hospital, group in wide.groupby("hospital"):
        gap = group["federated"] - group["local"]
        rows.append({
            "hospital": hospital,
            "local": group["local"].mean(),
            "federated": group["federated"].mean(),
            "fed+bias": group["fed+bias"].mean(),
            "majority": group["majority"].mean(),
            "gap": gap.mean(),
            "share_worse": float((gap > 0).mean()),
            "share_better": float((gap < 0).mean()),
            "verdict": verdict(gap),
        })
    return pd.DataFrame(rows)


def verdict(gap, points=1.0, share=0.7):
    """Plain wording for the shared-minus-local gap across repeats.

    A rule of thumb, not a statistical test: a difference of at least
    `points` wrong per 100 that points the same way in at least `share` of
    the repeats counts as clear.
    """
    gap = np.asarray(gap, dtype=float)
    if gap.mean() <= -points and (gap < 0).mean() >= share:
        return "Sharing helped"
    if gap.mean() >= points and (gap > 0).mean() >= share:
        return "Sharing hurt"
    return "No clear difference"
