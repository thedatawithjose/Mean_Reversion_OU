import matplotlib.pyplot as plt
import pandas as pd


def plot_signals(prices: pd.Series, zscores: pd.DataFrame, entry: float = 1.0):
    """Price with the rolling OU mean and entry bands (all known at each date)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(prices, label="Price", color="black", linewidth=1)
    ax.plot(zscores["mu"], label="Rolling OU mean", color="tab:blue")
    upper = zscores["mu"] + entry * zscores["eq_std"]
    lower = zscores["mu"] - entry * zscores["eq_std"]
    ax.fill_between(prices.index, lower, upper, color="tab:blue", alpha=0.15,
                    label=f"Entry bands (±{entry} eq. std)")
    ax.set_title("Mean reversion: price vs rolling OU mean")
    ax.legend()
    plt.show()


def plot_portfolio(results: pd.DataFrame):
    """Strategy equity against buy and hold."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(results["equity"], label="Strategy (after costs)")
    ax.plot(results["buy_hold_equity"], label="Buy and hold", alpha=0.7)
    ax.set_title("Equity curve")
    ax.legend()
    plt.show()
