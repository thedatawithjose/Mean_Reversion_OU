"""Estimate Ornstein-Uhlenbeck parameters from a price series.

An OU process sampled every dt is exactly an AR(1) process:

    X[t+1] = a + b * X[t] + e[t],   e ~ N(0, s^2)

with b = exp(-theta * dt), a = mu * (1 - b) and s^2 = sigma^2 * (1 - b^2) / (2 * theta).
Fitting the AR(1) by least squares gives the maximum-likelihood estimates
(conditional on the first value) in closed form, with no numerical optimizer.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd


class OUParams(NamedTuple):
    mu: float  # long-run mean level
    theta: float  # speed of mean reversion per period (nan if not mean reverting)
    sigma: float  # diffusion: size of the random shocks per sqrt(period)
    eq_std: float  # equilibrium std: typical distance of price from mu

    @property
    def is_mean_reverting(self) -> bool:
        return bool(np.isfinite(self.theta) and self.theta > 0)

    @property
    def half_life(self) -> float:
        """Periods for a deviation from mu to shrink by half."""
        return float(np.log(2) / self.theta) if self.is_mean_reverting else float("nan")


SLOPE_TOLERANCE = 1e-9  # slopes this close to 1 are treated as a random walk
NOT_MEAN_REVERTING = OUParams(float("nan"), float("nan"), float("nan"), float("nan"))


def estimate_ou_params(series, dt: float = 1.0) -> OUParams:
    """Fit OU parameters to a 1-D series. NaNs are dropped.

    Returns NOT_MEAN_REVERTING when the fitted AR(1) slope is not in (0, 1),
    i.e. the data shows no mean reversion (a random walk has slope ~1).
    """
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    x = np.asarray(series, dtype=float).ravel()
    x = x[~np.isnan(x)]
    if len(x) < 3:
        raise ValueError("Input series must have at least 3 data points after cleaning.")

    x_prev, x_next = x[:-1], x[1:]
    b, a = np.polyfit(x_prev, x_next, 1)
    if not 0 < b < 1 - SLOPE_TOLERANCE:
        return NOT_MEAN_REVERTING

    residuals = x_next - (a + b * x_prev)
    resid_var = residuals.var(ddof=2)  # two fitted coefficients
    theta = -np.log(b) / dt
    mu = a / (1 - b)
    sigma = np.sqrt(resid_var * 2 * theta / (1 - b**2))
    eq_std = np.sqrt(resid_var / (1 - b**2))
    return OUParams(float(mu), float(theta), float(sigma), float(eq_std))
