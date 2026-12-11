"""Make synthetic patients for several pretend hospitals.

Nothing here is real patient data. The patients are drawn from simple
statistical rules so that one setting, `difference`, controls how unlike each
other the hospitals are:

  difference = 0   every hospital has the same kind of patients
  difference = 1   hospitals differ a lot, both in their measurements and in
                   how common the disease is (from rare to very common)

This lets you see when sharing a model helps and when it hurts, without
using any real patient records. It is a demonstration, not a model of any
real population.
"""
import numpy as np
import pandas as pd

from models import sigmoid

LABEL_COLUMN = "outcome"
HOSPITAL_COLUMN = "hospital"


def make_synthetic_hospitals(sizes=(300, 200, 120), n_features=6,
                             difference=0.5, seed=0):
    """Return one table with columns hospital, measurement_1.., outcome.

    sizes: number of patients at each hospital.
    difference: from 0 (identical hospitals) to 1 (very different hospitals).
    """
    if not 0 <= difference <= 1:
        raise ValueError("difference must be between 0 and 1.")
    if len(sizes) < 2 or min(sizes) < 20:
        raise ValueError("Use at least 2 hospitals with 20 or more patients.")
    if n_features < 1:
        raise ValueError("Use at least 1 measurement.")

    rng = np.random.default_rng(seed)
    true_weights = rng.normal(0, 1, n_features) * 0.8
    # Spread the disease rate across hospitals, then shuffle who gets which.
    shifts = np.linspace(-2, 2, len(sizes)) * difference
    rng.shuffle(shifts)

    tables = []
    for number, (size, shift) in enumerate(zip(sizes, shifts)):
        mean_shift = rng.normal(0, 1, n_features) * difference
        X = rng.normal(mean_shift, 1.0, (size, n_features))
        probability = sigmoid(X @ true_weights + shift)
        y = (rng.random(size) < probability).astype(int)
        table = pd.DataFrame(
            X, columns=[f"measurement_{i + 1}" for i in range(n_features)])
        table[LABEL_COLUMN] = y
        table.insert(0, HOSPITAL_COLUMN, f"Synthetic {chr(ord('A') + number)}")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
