"""Simulate Ornstein-Uhlenbeck paths, used to test the estimator and the strategy."""
from typing import Optional

import numpy as np
import pandas as pd


def simulate_ou(
    mu: float,
    theta: float,
    sigma: float,
    n: int,
    x0: Optional[float] = None,
    dt: float = 1.0,
    seed: Optional[int] = None,
) -> pd.Series:
    """Exact discretization of dX = theta * (mu - X) dt + sigma dW.

    Returns n values on a business-day index starting 2000-01-03.
    """
    rng = np.random.default_rng(seed)
    decay = np.exp(-theta * dt)
    step_std = sigma * np.sqrt((1 - decay**2) / (2 * theta))
    x = np.empty(n)
    x[0] = mu if x0 is None else x0
    shocks = rng.standard_normal(n - 1)
    for t in range(1, n):
        x[t] = mu + (x[t - 1] - mu) * decay + step_std * shocks[t - 1]
    index = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(x, index=index, name="price")


def simulate_random_walk(
    start: float, daily_vol: float, n: int, seed: Optional[int] = None
) -> pd.Series:
    """Geometric random walk with no drift: no mean reversion, no edge."""
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(0.0, daily_vol, n - 1)
    log_path = np.concatenate([[0.0], np.cumsum(log_returns)])
    index = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(start * np.exp(log_path), index=index, name="price")
