"""Mean-reversion signals using only data available at each decision time.

At the close of day t, the OU model is fitted on the last `window` closes
(days t-window+1 .. t). The z-score says how many equilibrium standard
deviations today's close sits from the fitted mean. Nothing after day t is used.
"""
import numpy as np
import pandas as pd

from core.estimator import estimate_ou_params


def rolling_ou_zscores(prices: pd.Series, window: int = 252) -> pd.DataFrame:
    """Fit OU on a trailing window at every date and return mu, eq_std, half_life, z.

    Rows before the first full window, and windows with no mean reversion, get NaN.
    """
    values = prices.to_numpy(dtype=float)
    n = len(values)
    out = np.full((n, 4), np.nan)
    for t in range(window - 1, n):
        params = estimate_ou_params(values[t - window + 1 : t + 1])
        if params.is_mean_reverting and params.eq_std > 0:
            z = (values[t] - params.mu) / params.eq_std
            out[t] = (params.mu, params.eq_std, params.half_life, z)
    return pd.DataFrame(out, index=prices.index, columns=["mu", "eq_std", "half_life", "z"])


def mean_reversion_positions(
    zscores: pd.Series, entry: float = 1.0, exit: float = 0.0
) -> pd.Series:
    """Target position decided at each close: +1 long, -1 short, 0 flat.

    Flat:  go long when z < -entry, short when z > entry.
    Long:  close when z >= -exit (price is back to the mean when exit = 0).
    Short: close when z <= exit.
    A NaN z-score (no model) forces the position flat.
    """
    position = 0
    out = []
    for z in zscores.to_numpy(dtype=float):
        if np.isnan(z):
            position = 0
        elif position == 0:
            if z < -entry:
                position = 1
            elif z > entry:
                position = -1
        elif position == 1 and z >= -exit:
            position = 0
        elif position == -1 and z <= exit:
            position = 0
        out.append(position)
    return pd.Series(out, index=zscores.index, name="target_position")
