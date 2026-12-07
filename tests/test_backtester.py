import pandas as pd
import pytest

from core.backtester import performance_summary, run_backtest

PRICES = pd.Series([100.0, 100.0, 110.0, 121.0, 108.9])
# Decide long at the close of day 0, flip to short at day 2, flat at day 3.
TARGETS = pd.Series([1, 1, -1, 0, 0])


def test_same_close_execution_by_hand():
    # lag 0: position held on day d is the target decided at day d-1.
    res = run_backtest(PRICES, TARGETS, initial_capital=1000, cost_bps=0, execution_lag=0)
    assert res["position"].tolist() == [0, 1, 1, -1, 0]
    # held: d1 long (price flat, 0%), d2 long (+10%), d3 short while price rises 10% (-10%),
    # d4 flat.
    expected = [0.0, 0.0, 0.10, -0.10, 0.0]
    assert res["strategy_return"].tolist() == pytest.approx(expected)
    assert res["equity"].iloc[-1] == pytest.approx(1000 * 1.10 * 0.90)


def test_one_day_lag_shifts_everything_by_one_day():
    res = run_backtest(PRICES, TARGETS, cost_bps=0, execution_lag=1)
    assert res["position"].tolist() == [0, 0, 1, 1, -1]
    # d2 +10%, d3 +10%, d4 short while price falls 10% -> +10%
    assert res["strategy_return"].tolist() == pytest.approx([0, 0, 0.10, 0.10, 0.10])


def test_costs_charged_per_unit_traded():
    # lag 0, 10 bps: trades of size 1 (d0), 2 (flip, d2) and 1 (d3).
    res = run_backtest(PRICES, TARGETS, cost_bps=10, execution_lag=0)
    assert res["cost"].tolist() == pytest.approx([0.001, 0.0, 0.002, 0.001, 0.0])


def test_summary_counts_trades_and_drawdown():
    returns = pd.Series([0.0, 0.10, -0.10, 0.0])
    positions = pd.Series([0, 1, 1, 0])
    s = performance_summary(returns, positions)
    assert s["total_return_pct"] == pytest.approx((1.1 * 0.9 - 1) * 100)
    assert s["max_drawdown_pct"] == pytest.approx(-10.0)
    assert s["trades"] == 1
    assert s["time_in_market_pct"] == pytest.approx(50.0)
