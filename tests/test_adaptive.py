import numpy as np

from adaptive import (adaptive_predict, adaptive_trust, local_uncertainty,
                      size_trust)
from models import predict_proba


def test_trust_grows_with_patients():
    small = size_trust(20, rate_gap=0.0)
    big = size_trust(200, rate_gap=0.0)
    assert 0 < small < big < 1


def test_different_hospital_trusts_itself_sooner():
    assert size_trust(50, rate_gap=0.4) > size_trust(50, rate_gap=0.0)


def test_uncertainty_lowers_trust():
    assert adaptive_trust(50, 0.0, uncertainty=0.6) < adaptive_trust(50, 0.0, uncertainty=0.1)
    assert adaptive_trust(50, 0.0, uncertainty=1.0) == 0


def test_trust_zero_and_one_give_the_two_models():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 3))
    w_local, w_shared = rng.normal(size=4), rng.normal(size=4)
    assert np.allclose(adaptive_predict(w_local, w_shared, X, 0.0), predict_proba(w_shared, X))
    assert np.allclose(adaptive_predict(w_local, w_shared, X, 1.0), predict_proba(w_local, X))


def test_uncertainty_is_higher_with_fewer_patients():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=300) > 0).astype(float)
    few = local_uncertainty(X[:20], y[:20])
    many = local_uncertainty(X, y)
    assert 0 <= many < few <= 1
