# Statistical Arbitrage: Cointegration-Based Pairs Trading with Walk-Forward Validation

A market-neutral trading strategy that identifies pairs of stocks whose prices are cointegrated and trades the mean-reverting spread between them. The strategy holds one stock long and the other short at the same time, so returns depend on the spread reverting to its mean rather than on overall market direction. Robustness is verified with a walk-forward analysis across rolling windows.

## TL;DR

Two stocks can be correlated (move together) yet still drift apart over the long run. Cointegration is the stronger property: their spread is statistically pulled back toward a stable average. This project screens a stock universe for cointegrated pairs on an early "formation" window, trades the spread on a strictly-later out-of-sample window, and then rolls that entire process forward through time (walk-forward validation) to confirm the same pairs keep re-qualifying and the edge holds on unseen data. All results are net of transaction costs.

## Results (out-of-sample, net of costs)

Formation window **2020-07 → 2023-06** (pair selection) · Trading window **2023-07 → 2025-06** (backtest). Of 78 candidate pairs, 7 passed the cointegration test (ADF p < 0.05); the 5 strongest were traded as an equal-weight portfolio.

| Portfolio | Total return | Sharpe | Sortino | Max drawdown | Win rate | Trades |
|---|---|---|---|---|---|---|
| Cointegration strategy | +2.5% | 0.25 | 0.37 | -4.4% | 45% | 76 |
| Naive correlation baseline | -1.5% | -0.19 | -0.27 | -7.1% | 53% | 74 |

### Strategy vs. naive baseline
![Equity: cointegration strategy vs naive baseline](images/equity_vs_baseline.png)

### Spread & z-score with entry / exit / stop markers
Enter when the z-score stretches past ±2σ, exit when it reverts inside ±0.5σ, stop out past ±3.5σ.
![WMT vs HD spread and z-score](images/spread_zscore_WMT_HD.png)

### Cointegration screening
ADF statistic vs. return correlation; pairs passing the test (p < 0.05) highlighted in green.
![Cointegration screening scatter](images/screening_scatter.png)

### Entry-threshold sensitivity
Performance across entry thresholds of ±1.5, ±2.0, and ±2.5.
![Entry threshold sensitivity](images/sensitivity.png)

### Drawdown
![Strategy drawdown](images/drawdown.png)

## Walk-forward validation

A 2-year formation window is rolled forward in 6-month steps. In each fold the universe is re-screened from scratch, the top pairs are re-selected, and they are traded on the following 6 months. Because consecutive trading windows are contiguous, they stitch into one continuous out-of-sample equity curve in which every day was traded on pairs chosen only from prior data.

Stitched out-of-sample result (**2022-07 → 2024-12, 5 folds, net of costs**): total return **+5.4%**, Sharpe **0.30**, Sortino **0.39**, max drawdown **-15.7%**.

![Walk-forward out-of-sample equity](images/walkforward_equity.png)

Pairs that re-qualify fold after fold are more likely to reflect durable relationships. USB-PNC and BAC-PNC (both bank pairs) re-qualified in 3 of 5 folds.

![Pair persistence across folds](images/pair_persistence.png)

### Per-fold breakdown

| Fold | Formation | Trading | # cointegrated | Sharpe | Return | Max DD |
|---|---|---|---|---|---|---|
| 0 | 2020-07 → 2022-07 | 2022-07 → 2023-01 | 6 | 0.47 | +2.3% | -4.8% |
| 1 | 2021-01 → 2023-01 | 2023-01 → 2023-07 | 16 | 2.35 | +9.9% | -2.9% |
| 2 | 2021-07 → 2023-07 | 2023-07 → 2024-01 | 8 | 0.25 | +0.4% | -2.6% |
| 3 | 2022-01 → 2024-01 | 2024-01 → 2024-07 | 35 | -2.22 | -11.5% | -14.5% |
| 4 | 2022-07 → 2024-07 | 2024-07 → 2025-01 | 14 | 1.36 | +5.0% | -3.4% |

## Methodology

1. **Candidate generation** — all pairwise combinations within a multi-sector universe (energy, banks, big-box retail).
2. **Cointegration screening** (formation window only) — OLS regression `A = α + β·B` gives the hedge ratio β; an Augmented Dickey-Fuller test on the residual decides whether the spread is stationary. A Johansen trace test cross-checks. Pairs are ranked by ADF strength.
3. **Spread & signal** (trading window) — `spread = A − β·B`, standardized into a rolling z-score (60-day window).
4. **Trading rules** — enter at |z| ≥ 2, exit at |z| ≤ 0.5, stop at |z| ≥ 3.5; legs are hedge-ratio-weighted for rough dollar neutrality.
5. **Walk-forward hedge ratio** — β is refit every 60 trading days using only past data.
6. **Cost-aware backtest** — transaction costs charged on both legs of every entry and exit.
7. **Out-of-sample validation** — cointegration is tested only on formation data; signals fire only on the later trading window. Includes a naive baseline, a threshold sensitivity sweep, and a walk-forward loop across rolling windows.

### Top cointegrated pairs (formation window)

| Pair | Hedge ratio β | ADF stat | ADF p-value | Return corr |
|---|---|---|---|---|
| BAC-PNC | 0.226 | -3.77 | 0.003 | 0.82 |
| WMT-LOW | 0.047 | -3.25 | 0.017 | 0.34 |
| WMT-HD | 0.026 | -3.13 | 0.025 | 0.37 |
| WMT-COST | 0.016 | -3.05 | 0.031 | 0.56 |
| WFC-LOW | 0.277 | -3.01 | 0.034 | 0.30 |

## Project structure

```
pairs-trading/
├── src/
│   ├── config.py          # universe, dates, thresholds, cost params
│   ├── data_loader.py     # yfinance pulls + parquet caching, formation/trading split
│   ├── cointegration.py   # OLS hedge ratio, ADF test, Johansen, pair screening/ranking
│   ├── spread.py          # spread, rolling z-score, walk-forward hedge-ratio refits
│   ├── strategy.py        # z-score entry/exit/stop state machine, position sizing
│   ├── backtest.py        # transaction-cost-aware backtest engine
│   ├── metrics.py         # Sharpe / Sortino / drawdown / win-rate / holding period
│   ├── walkforward.py     # rolling-window walk-forward validation + pair persistence
│   ├── plotting.py        # figure generation
│   └── pipeline.py        # end-to-end runner
├── tests/                 # pytest suite (offline synthetic fixtures)
├── notebooks/
│   └── pair_screening_analysis.ipynb
├── dashboard/
│   └── streamlit_app.py   # interactive spread / z-score viewer
├── reports/               # generated CSVs
├── images/                # generated figures
├── data/                  # cached prices (gitignored)
└── run.py                 # CLI entry point
```

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
pytest                                        # run the test suite (offline)
python run.py                                 # full study: screen → backtest → figures/reports
python run.py --refresh                       # force a fresh yfinance download
streamlit run dashboard/streamlit_app.py      # interactive dashboard
```

`python run.py` writes CSV reports to `reports/` and regenerates every figure in `images/`. The first run requires internet access (yfinance); the parquet cache makes later runs offline. Tests do not access the network.

## Implementation notes

- **Train/test separation** — the trading data is split off up front and never passed into the screening function.
- **No lookahead** — rolling z-scores and walk-forward betas use `min_periods` / as-of-date slicing, and the backtest earns each day's PnL on the prior day's position.
- **Costs on every leg** — all reported performance is net of transaction costs.
- **Per-pair reporting** — `reports/performance_summary.csv` breaks results out by pair, not just in aggregate.

## Generated outputs

| Output | File |
|---|---|
| Cointegration screening report | `reports/cointegration_screening.csv` |
| Performance summary (per pair + portfolio + baseline) | `reports/performance_summary.csv` |
| Threshold sensitivity | `reports/sensitivity.csv`, `images/sensitivity.png` |
| Walk-forward folds | `reports/walkforward_folds.csv`, `images/walkforward_equity.png` |
| Pair persistence | `reports/pair_persistence.csv`, `images/pair_persistence.png` |
| Spread & z-score charts | `images/spread_zscore_*.png` |
| Strategy vs. baseline / drawdown / screening | `images/equity_vs_baseline.png`, `images/drawdown.png`, `images/screening_scatter.png` |

## Tech stack

Python · statsmodels · pandas · numpy · matplotlib · plotly · streamlit · pytest
