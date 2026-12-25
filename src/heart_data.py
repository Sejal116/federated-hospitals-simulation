"""Load the UCI Heart Disease data as four separate hospitals.

The dataset comes from four hospitals: Cleveland and VA Long Beach (USA),
Hungary, and Switzerland. Each hospital is already a separate file, so this
is a more natural federated setting than slicing one dataset at random.

Each hospital prepares its own data using only its own training patients
(filling gaps and scaling), so nothing is shared between hospitals before
training. This also avoids the scaler problem noted for the breast cancer
experiment.
"""
import os
import urllib.request

import numpy as np
import pandas as pd

HOSPITALS = ["cleveland", "hungarian", "switzerland", "va"]
DISPLAY_NAMES = {
    "cleveland": "Cleveland",
    "hungarian": "Hungary",
    "switzerland": "Switzerland",
    "va": "VA Long Beach",
}
URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "heart-disease/processed.{}.data")

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# slope, ca and thal are left out: they are missing for most patients at
# three of the four hospitals.
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2]}

# In these columns a value of 0 is impossible, so it means "not recorded".
ZERO_MEANS_MISSING = ["trestbps", "chol"]


def load_hospital(name, data_dir="data/heart"):
    """Return one hospital's patients. Downloads the file on first use."""
    path = os.path.join(data_dir, f"processed.{name}.data")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        urllib.request.urlretrieve(URL.format(name), path)
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    # Some copies of these files contain a stray text line. Turn every value
    # into a number and drop any row that has no outcome label.
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["num"]).reset_index(drop=True)
    for col in ZERO_MEANS_MISSING:
        df.loc[df[col] == 0, col] = np.nan
    # Label 1 = any heart disease (original values 1 to 4), 0 = none.
    df["disease"] = (df["num"] > 0).astype(int)
    return df


def load_all(data_dir="data/heart"):
    return {name: load_hospital(name, data_dir) for name in HOSPITALS}


def missing_table(hospitals):
    """Share of patients with each measurement missing, per hospital."""
    columns = NUMERIC + BINARY + list(CATEGORICAL)
    rows = {DISPLAY_NAMES[n]: df[columns].isna().mean() * 100
            for n, df in hospitals.items()}
    return pd.DataFrame(rows).round(0).astype(int)


def fit_preparation(train_df):
    """Learn how to fill gaps and scale, from one hospital's own patients."""
    stats = {}
    for col in NUMERIC:
        observed = train_df[col].dropna()
        # NaN marks a measurement this hospital never recorded (for example
        # cholesterol at Switzerland), so later steps can fill it sensibly.
        median = observed.median() if len(observed) else np.nan
        filled = train_df[col].fillna(median if len(observed) else 0.0)
        std = filled.std()
        stats[col] = (median, filled.mean(), std if std and std > 0 else 1.0)
    for col in BINARY:
        observed = train_df[col].dropna()
        stats[col] = observed.mode().iloc[0] if len(observed) else 0.0
    return stats


def apply_preparation(df, stats):
    """Turn a hospital's patients into a number-only table of 17 features."""
    parts = []
    for col in NUMERIC:
        median, mean, std = stats[col]
        fill = median if np.isfinite(median) else 0.0
        parts.append(((df[col].fillna(fill) - mean) / std).to_numpy()[:, None])
    for col in BINARY:
        parts.append(df[col].fillna(stats[col]).to_numpy()[:, None])
    for col, levels in CATEGORICAL.items():
        for level in levels:
            # A missing value gives zeros in every column of this group.
            parts.append((df[col] == level).astype(float).to_numpy()[:, None])
    return np.hstack(parts).astype(float)


N_FEATURES = len(NUMERIC) + len(BINARY) + sum(len(v) for v in CATEGORICAL.values())


def fit_shared_scaling(train_dfs):
    """Calculate common numeric scaling from observed training values only.

    Each hospital contributes feature counts, sums and squared sums.
    No individual patient records are combined or sent to this function.
    """
    if not train_dfs:
        raise ValueError("At least one hospital training dataframe is required.")

    shared = {}

    for col in NUMERIC:
        count = 0
        total = 0.0
        total_sq = 0.0

        for train_df in train_dfs:
            observed = train_df[col].dropna().to_numpy(dtype=float)

            count += len(observed)
            total += observed.sum()
            total_sq += np.square(observed).sum()

        if count == 0:
            mean = 0.0
            std = 1.0
        else:
            mean = total / count

            if count > 1:
                variance = (total_sq - (total * total / count)) / (count - 1)
                variance = max(variance, 0.0)
                std = np.sqrt(variance)
            else:
                std = 1.0

            if not np.isfinite(std) or std == 0:
                std = 1.0

        shared[col] = (mean, std)

    return shared


def apply_shared_preparation(df, local_stats, shared_scaling):
    """Impute locally, but scale numeric features using common statistics."""
    parts = []

    for col in NUMERIC:
        median, _, _ = local_stats[col]
        mean, std = shared_scaling[col]

        # If this hospital never recorded the measurement, fill with the
        # shared mean (which scales to 0) instead of 0, which would land
        # several standard deviations below the other hospitals.
        fill = median if np.isfinite(median) else mean
        values = df[col].fillna(fill)
        scaled = (values - mean) / std
        parts.append(scaled.to_numpy()[:, None])

    for col in BINARY:
        parts.append(
            df[col].fillna(local_stats[col]).to_numpy()[:, None]
        )

    for col, levels in CATEGORICAL.items():
        for level in levels:
            parts.append(
                (df[col] == level).astype(float).to_numpy()[:, None]
            )

    return np.hstack(parts).astype(float)
