"""Run the walk-forward OU mean-reversion backtest on real daily prices.

Example:
    python main.py --symbol AAPL --start 2015-01-01 --end 2024-12-31
"""
import argparse

import pandas as pd
import yfinance as yf

from core.backtester import performance_summary, run_backtest
from core.strategy import mean_reversion_positions, rolling_ou_zscores


def get_data(symbol: str, start: str, end: str) -> pd.Series:
    """Daily closes adjusted for splits and dividends, from Yahoo Finance."""
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"No data returned for {symbol}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # yfinance may return one column per ticker
        close = close.iloc[:, 0]
    close = close.dropna()
    close.index = pd.to_datetime(close.index)
    return close.rename(symbol)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--symbol", default="AAPL")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--window", type=int, default=252, help="days used to fit the OU model")
    p.add_argument("--entry", type=float, default=1.0, help="entry threshold in eq. std")
    p.add_argument("--cost-bps", type=float, default=5.0, help="cost per unit traded, in bps")
    p.add_argument("--execution-lag", type=int, default=1, help="days between decision and fill")
    p.add_argument("--plot", action="store_true", help="show charts")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    prices = get_data(args.symbol, args.start, args.end)

    zscores = rolling_ou_zscores(prices, window=args.window)
    targets = mean_reversion_positions(zscores["z"], entry=args.entry)
    results = run_backtest(prices, targets, cost_bps=args.cost_bps,
                           execution_lag=args.execution_lag)

    # Compare only the period where the strategy could trade (after the first window).
    live = results.iloc[args.window:]
    strategy = performance_summary(live["strategy_return"], live["position"])
    buy_hold = performance_summary(live["asset_return"])

    print(f"\n{args.symbol}  {live.index[0].date()} -> {live.index[-1].date()}  "
          f"({len(live)} days)")
    print(f"window={args.window}  entry=±{args.entry}  cost={args.cost_bps} bps  "
          f"execution_lag={args.execution_lag}\n")
    table = pd.DataFrame({"strategy": strategy, "buy_and_hold": buy_hold})
    print(table.round(2).fillna("").to_string())
    mean_reverting = zscores["z"].iloc[args.window - 1:].notna().mean() * 100
    print(f"\nDays where the fitted model showed mean reversion: {mean_reverting:.0f}%")
    print(f"Median half-life of deviations: {zscores['half_life'].median():.0f} days")

    if args.plot:
        from core.visualizer import plot_portfolio, plot_signals

        plot_signals(prices, zscores, entry=args.entry)
        plot_portfolio(results)


if __name__ == "__main__":
    main()
