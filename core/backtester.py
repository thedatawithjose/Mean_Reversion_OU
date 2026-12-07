"""Daily backtest with execution delay and transaction costs.

Timeline for a decision made at the close of day t:
  - execution_lag = 1 (default): the trade fills at the close of day t+1,
    so the position earns returns from day t+2 onward. Conservative.
  - execution_lag = 0: the trade fills at the same close used to decide
    (only realistic with market-on-close orders).

The whole account is invested in each position (long or short, no leverage).
Costs are charged on every change of position, in basis points of equity
per unit of position traded (a flip from +1 to -1 counts as 2 units).
"""
import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def run_backtest(
    prices: pd.Series,
    target_positions: pd.Series,
    initial_capital: float = 10_000.0,
    cost_bps: float = 5.0,
    execution_lag: int = 1,
) -> pd.DataFrame:
    """Return a daily table with held position, returns and equity."""
    held = target_positions.shift(execution_lag + 1).fillna(0)
    executed = target_positions.shift(execution_lag).fillna(0)
    traded = executed.diff().fillna(executed).abs()  # first row: trade from flat
    asset_return = prices.pct_change().fillna(0)
    cost = traded * cost_bps / 10_000
    strategy_return = held * asset_return - cost
    return pd.DataFrame(
        {
            "price": prices,
            "position": held,
            "asset_return": asset_return,
            "cost": cost,
            "strategy_return": strategy_return,
            "equity": initial_capital * (1 + strategy_return).cumprod(),
            "buy_hold_equity": initial_capital * (1 + asset_return).cumprod(),
        }
    )


def performance_summary(daily_returns: pd.Series, positions: pd.Series = None) -> dict:
    """Total return, CAGR, volatility, Sharpe (risk-free rate 0), max drawdown."""
    equity = (1 + daily_returns).cumprod()
    years = len(daily_returns) / TRADING_DAYS_PER_YEAR
    total = equity.iloc[-1] - 1
    vol = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (
        daily_returns.mean() / daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        if daily_returns.std() > 0
        else float("nan")
    )
    drawdown = equity / equity.cummax() - 1
    summary = {
        "total_return_pct": total * 100,
        "cagr_pct": ((1 + total) ** (1 / years) - 1) * 100 if years > 0 else float("nan"),
        "ann_vol_pct": vol * 100,
        "sharpe": sharpe,
        "max_drawdown_pct": drawdown.min() * 100,
    }
    if positions is not None:
        entries = ((positions != 0) & (positions != positions.shift(1).fillna(0))).sum()
        summary["trades"] = int(entries)
        summary["time_in_market_pct"] = float((positions != 0).mean() * 100)
    return summary
