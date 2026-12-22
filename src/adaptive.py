"""Adaptive personalisation: how much should a hospital trust its own model?

A hospital ends up with two models:
  shared   the federated model, with its bias re-fitted on local patients
  local    a model trained only on the hospital's own patients

The adaptive model mixes them:

    final score = trust * local score + (1 - trust) * shared score

where "score" is the model's log-odds before the sigmoid, and trust is a
number between 0 (use only the shared model) and 1 (use only the local one).

Trust is set from three things the hospital can work out by itself:

  1. Size        how many training patients it has. More patients, more trust.
  2. Difference  how far its disease rate is from the rest of the network.
                 A very different hospital should start trusting itself sooner.
  3. Uncertainty how much its local model's predictions change when it is
                 retrained on resampled patients. Unstable, less trust.

Only summary numbers (patient counts and disease counts) are needed from the
other hospitals. No patient records are shared.

The constants below were set before running the real-hospital experiment.
"""
import numpy as np

from models import init_weights, predict_proba, train

BASE_SIZE = 100          # patients at which a typical hospital trusts itself 50%
MAX_GAP = 0.5            # a disease-rate gap this large halves BASE_SIZE
N_RESAMPLES = 10         # local models trained on resampled patients
LOCAL_EPOCHS = 200


def size_trust(n_patients, rate_gap, base_size=BASE_SIZE, max_gap=MAX_GAP):
    """Trust from size alone, adjusted for how different the hospital is.

    With no difference, trust = n / (n + base_size). A bigger disease-rate gap
    lowers the number of patients needed, down to half of base_size.
    """
    gap = min(abs(rate_gap) / max_gap, 1.0)
    needed = base_size * (1 - 0.5 * gap)
    return n_patients / (n_patients + needed)


def local_uncertainty(X, y, n_resamples=N_RESAMPLES, seed=0):
    """How much local predictions move when the local model is retrained.

    Returns a number between 0 (stable) and 1 (very unstable): the average
    spread (standard deviation) of each patient's predicted probability across
    resampled models, doubled and capped at 1. A spread of 0.5 is the most a
    probability can move, so doubling maps the range onto 0 to 1.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    preds = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        w = train(init_weights(X.shape[1]), X[idx], y[idx],
                  epochs=LOCAL_EPOCHS, lr=0.1)
        preds.append(predict_proba(w, X))
    spread = np.std(preds, axis=0).mean()
    return float(min(2 * spread, 1.0))


def adaptive_trust(n_patients, rate_gap, uncertainty, **kwargs):
    """Combine the three factors into one trust value between 0 and 1."""
    return size_trust(n_patients, rate_gap, **kwargs) * (1 - uncertainty)


def log_odds(w, X):
    return X @ w[:-1] + w[-1]


def adaptive_predict(w_local, w_shared, X, trust):
    """Probability from the mix of the local and shared models."""
    z = trust * log_odds(w_local, X) + (1 - trust) * log_odds(w_shared, X)
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
