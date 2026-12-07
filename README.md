# Mean Reversion with an Ornstein-Uhlenbeck Model

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/thedatawithjose/Mean_Reversion_OU/main?labpath=mean_reversion_demo.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thedatawithjose/Mean_Reversion_OU/blob/main/mean_reversion_demo.ipynb)

A walk-forward backtest of a mean-reversion rule. At each close it fits an Ornstein-Uhlenbeck (OU) model to the **past year of prices only**, measures how far price sits from the fitted mean, and trades back toward it.

The goal is an honest measurement, not a profitable strategy. The backtest uses no future data, fills one day late and pays costs. On real stocks the result may well be a loss, and that is a valid answer.

## The idea in one paragraph

An OU process is a price that gets pulled back to a mean level `mu`, like a rubber band. Three numbers describe it: `mu` (where the band is anchored), `theta` (how hard it pulls back, also shown as a **half-life** in days) and the equilibrium standard deviation (how far price usually wanders from `mu`). If a stock really behaved this way, buying when price is stretched far below `mu` and selling when it is far above would make money. Most stock prices behave closer to a random walk, which has no anchor at all.

## How the backtest avoids fooling itself

| Step | What happens | Why it matters |
|---|---|---|
| Fit | At the close of day *t*, fit OU on days *t-251 … t* | The model never sees later prices. A test checks that changing future prices leaves past decisions untouched. |
| No model, no trade | If the fitted window shows no mean reversion, stay flat | Avoids forcing trades on a series with no anchor. |
| Signal | z = (price − mu) / equilibrium std. Long below −1, short above +1, exit at 0 | Bands are measured in the right unit: distance from the mean, not daily noise. |
| Execution | Trade fills at the next day's close | Conservative. `--execution-lag 0` assumes market-on-close fills. |
| Costs | 5 bps per unit of position traded (a long-to-short flip pays twice) | Frequent trading is not free. |
| Comparison | Same period against buy and hold | A strategy should beat simply owning the asset. |

## Sanity check on simulated data

Before trusting results on real prices, the method is run on data where the right answer is known: 10 simulated price series that truly mean-revert (OU) and 10 random walks, 10 years each.

```
$ python examples/synthetic_check.py
10 seeds, 2520 days each, window 252, entry ±1, 5 bps, 1-day lag

                     median_cagr_pct  median_sharpe seeds_profitable  median_trades
series
OU (mean-reverting)            37.29           1.81            10/10           55.5
random walk                    -3.12          -0.07             4/10           38.0
```

When mean reversion exists, the strategy finds it every time. On a random walk it is a coin flip that loses slightly after costs. So the question for a real stock is not "does the code work" but "does this stock actually mean-revert".

## Run it on real data

```bash
git clone https://github.com/thedatawithjose/Mean_Reversion_OU.git
cd Mean_Reversion_OU
pip install -r requirements.txt

python main.py --symbol AAPL --start 2015-01-01 --end 2024-12-31
python main.py --symbol AAPL --plot          # with charts
python main.py --help                        # window, entry, costs, execution lag
```

The script prints the strategy against buy and hold (total return, CAGR, volatility, Sharpe, max drawdown, trades, time in market), plus how often the fitted model showed mean reversion and the median half-life.

Prefer a notebook? Open `mean_reversion_demo.ipynb` locally, or use the Binder or Colab badges above.

## Tests

```bash
pytest
```

- The estimator recovers known parameters from a long simulated OU path.
- Changing future prices does not change any earlier z-score or position (no look-ahead).
- Entry and exit rules, execution delay, costs and drawdown are checked against small examples worked out by hand.

## Project structure

```
core/
  estimator.py   OU parameters from an AR(1) fit (closed form)
  strategy.py    rolling fit, z-scores and positions
  backtester.py  execution delay, costs, performance summary
  simulator.py   OU and random-walk generators for tests
  visualizer.py  price with bands, equity vs buy and hold
examples/synthetic_check.py
tests/
main.py                    command-line backtest on real data
mean_reversion_demo.ipynb  the same steps in a notebook
```

## Limitations

- **One asset, daily closes.** No intraday data, no pairs or spreads, which is where mean reversion is more often found.
- **Parameter choices.** The window (252 days), entry (±1) and exit (0) are fixed by hand. Trying many values and keeping the best one overstates future results.
- **Data.** Yahoo Finance adjusted closes. Survivorship bias and data errors are not handled.
- **Costs.** A flat 5 bps. No slippage model, borrowing cost for shorts, or market impact.
- **Statistics.** No significance test of the mean reversion itself (for example an ADF test), and no correction for multiple testing.

## Disclaimer

For education and research only. Not investment advice.
