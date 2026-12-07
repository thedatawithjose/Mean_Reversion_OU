import numpy as np
import pytest

from core.estimator import estimate_ou_params
from core.simulator import simulate_ou


def test_recovers_known_parameters():
    # Long simulated path with known parameters: estimates must land close to them.
    mu, theta, sigma = 100.0, 0.05, 1.5
    series = simulate_ou(mu, theta, sigma, n=50_000, seed=1)

    params = estimate_ou_params(series)

    assert params.is_mean_reverting
    assert params.mu == pytest.approx(mu, abs=1.0)
    assert params.theta == pytest.approx(theta, rel=0.1)
    assert params.sigma == pytest.approx(sigma, rel=0.05)
    # Equilibrium std of an OU process is sigma / sqrt(2 * theta).
    assert params.eq_std == pytest.approx(sigma / np.sqrt(2 * theta), rel=0.1)
    assert params.half_life == pytest.approx(np.log(2) / theta, rel=0.1)


def test_trending_series_is_not_mean_reverting():
    # A straight upward line has AR(1) slope 1: no pull back to a mean.
    params = estimate_ou_params(np.arange(1.0, 101.0))
    assert not params.is_mean_reverting


def test_too_short_series_is_rejected():
    with pytest.raises(ValueError):
        estimate_ou_params([1.0, np.nan, 2.0])
