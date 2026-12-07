"""Sanity check on simulated data where the right answer is known.

1. A true OU process (mean reversion exists): the strategy should make money.
2. A random walk (no mean reversion, like most stock prices): it should not.

Run from the repo root:  python examples/synthetic_check.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.backtester import performance_summary, run_backtest  # noqa: E402
from core.simulator import simulate_ou, simulate_random_walk  # noqa: E402
from core.strategy import mean_reversion_positions, rolling_ou_zscores  # noqa: E402

N_DAYS = 2520  # 10 years
WINDOW = 252
SEEDS = range(1, 11)


def run(prices: pd.Series) -> dict:
    z = rolling_ou_zscores(prices, WINDOW)
    results = run_backtest(prices, mean_reversion_positions(z["z"]), cost_bps=5)
    live = results.iloc[WINDOW:]
    return performance_summary(live["strategy_return"], live["position"])


def main() -> None:
    rows = []
    for seed in SEEDS:
        ou = simulate_ou(mu=100, theta=0.05, sigma=1.5, n=N_DAYS, seed=seed)
        rw = simulate_random_walk(start=100, daily_vol=0.015, n=N_DAYS, seed=seed)
        for name, prices in (("OU (mean-reverting)", ou), ("random walk", rw)):
            s = run(prices)
            rows.append({"series": name, "seed": seed, "cagr_pct": s["cagr_pct"],
                         "sharpe": s["sharpe"], "trades": s["trades"]})
    df = pd.DataFrame(rows)
    print(f"{len(SEEDS)} seeds, {N_DAYS} days each, window {WINDOW}, entry ±1, 5 bps, 1-day lag\n")
    summary = df.groupby("series").agg(
        median_cagr_pct=("cagr_pct", "median"),
        median_sharpe=("sharpe", "median"),
        seeds_profitable=("cagr_pct", lambda x: f"{(x > 0).sum()}/{len(x)}"),
        median_trades=("trades", "median"),
    )
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
