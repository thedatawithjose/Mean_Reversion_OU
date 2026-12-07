import numpy as np
import pandas as pd

from core.simulator import simulate_ou
from core.strategy import mean_reversion_positions, rolling_ou_zscores


def test_positions_follow_entry_and_exit_rules():
    # z:        flat  -> below -1: long -> still below 0: hold -> back to 0: exit
    #           -> above +1: short -> above 0: hold -> below 0: exit -> NaN: flat
    z = pd.Series([0.5, -1.2, -0.3, 0.0, 1.5, 0.2, -0.1, np.nan])
    expected = [0, 1, 1, 0, -1, -1, 0, 0]
    assert mean_reversion_positions(z, entry=1.0).tolist() == expected


def test_nan_forces_flat_while_in_a_trade():
    z = pd.Series([-2.0, np.nan, -2.0])
    assert mean_reversion_positions(z).tolist() == [1, 0, 1]


def test_no_look_ahead():
    # Changing prices after day t must not change anything computed up to day t.
    prices = simulate_ou(100, 0.05, 1.5, n=160, seed=3)
    window = 60
    base_z = rolling_ou_zscores(prices, window)
    base_pos = mean_reversion_positions(base_z["z"])

    for t in (window - 1, 90, 130):
        changed = prices.copy()
        changed.iloc[t + 1 :] *= 3.0
        z = rolling_ou_zscores(changed, window)
        pos = mean_reversion_positions(z["z"])
        pd.testing.assert_frame_equal(z.iloc[: t + 1], base_z.iloc[: t + 1])
        pd.testing.assert_series_equal(pos.iloc[: t + 1], base_pos.iloc[: t + 1])


def test_no_signal_before_first_full_window():
    prices = simulate_ou(100, 0.05, 1.5, n=100, seed=4)
    z = rolling_ou_zscores(prices, window=50)
    assert z["z"].iloc[:49].isna().all()
    assert z["z"].iloc[49:].notna().any()
