# Statistical Arbitrage: Cointegration-Based Pairs Trading with Walk-Forward Validation

A **market-neutral** trading strategy that finds pairs of stocks whose prices are economically bound together (*cointegrated*), and profits when their price relationship temporarily diverges and then snaps back. You are long one stock and short the other at the same time, so the strategy doesn't care whether the market goes up or down — only whether the **spread** between the two names reverts to its mean. Every claim is stress-tested with a full **walk-forward validation** across rolling windows, not a single lucky split.

> **The 30-second version:** Two stocks can be correlated (move together) yet still drift apart forever. *Cointegration* is the stronger property — their spread is statistically pulled back to a stable average. This project screens a stock universe for cointegrated pairs on an early "formation" window, then trades the spread on a strictly-later, out-of-sample window, betting the spread reverts each time it stretches too far from normal. It then rolls that entire process forward through time (**walk-forward validation**) to check the same pairs keep re-qualifying and the edge survives on genuinely unseen data. Every result below is **net of transaction costs** and generated on data the pair-selection step never saw.

---

## Headline results (out-of-sample, net of costs)

Formation window **2020-07 → 2023-06** (pick pairs) · Trading window **2023-07 → 2025-06** (backtest).
Of **78** candidate pairs, **7** passed the cointegration test (ADF p < 0.05). The 5 strongest were traded as an equal-weight portfolio.

| Portfolio | Total return | Sharpe | Sortino | Max drawdown | Win rate | Trades |
|---|---|---|---|---|---|---|
| **Cointegration strategy** | **+2.5%** | **0.25** | **0.37** | **-4.4%** | 45% | 76 |
| Naive correlation baseline | -1.5% | -0.19 | -0.27 | -7.1% | 53% | 74 |

The cointegration filter turns a **losing** naive strategy (just trade highly-correlated names) into a **profitable, lower-drawdown** one — that gap is the whole point of the project.

### Strategy vs. naive baseline
![Equity: cointegration strategy vs naive baseline](images/equity_vs_baseline.png)

### A traded pair — spread & z-score with entry / exit / stop markers
The z-score is the signal: enter when it stretches past ±2σ, exit when it reverts inside ±0.5σ, stop out past ±3.5σ (the relationship may have broken).
![WMT vs HD spread and z-score](images/spread_zscore_WMT_HD.png)

### Which pairs are actually cointegrated?
Passed pairs (green) combine a strongly-negative ADF statistic with economically-sensible correlation — not statistical accidents.
![Cointegration screening scatter](images/screening_scatter.png)

### Robustness: entry-threshold sensitivity
A strategy that only works at one exact threshold is overfit. Performance stays positive across ±1.5 / ±2.0 / ±2.5.
![Entry threshold sensitivity](images/sensitivity.png)

### Drawdown (underwater curve)
![Strategy drawdown](images/drawdown.png)

---

## Walk-forward validation — the real robustness test

A single formation/trading split can get lucky once. The stronger question is: **do the same pairs keep re-qualifying as cointegrated as the window rolls forward, and does the strategy hold up on genuinely unseen data every step of the way?**

The walk-forward loop rolls a 2-year formation window forward in 6-month steps. In each fold it **re-screens the universe from scratch**, re-selects the top pairs, and trades them on the *next* 6 months. Because consecutive trading windows are contiguous, they stitch into one continuous out-of-sample curve where every single day was traded on pairs chosen only from prior data.

**Stitched out-of-sample result (2022-07 → 2024-12, 5 folds, net of costs):** total return **+5.4%**, Sharpe **0.30**, Sortino **0.39**, max drawdown **-15.7%**.

![Walk-forward out-of-sample equity](images/walkforward_equity.png)

### Do relationships persist?

Pairs that re-qualify in fold after fold are real; one-off passers are noise. **USB-PNC and BAC-PNC (two bank pairs) re-qualified in 3 of 5 folds** — economically sensible and statistically durable.

![Pair persistence across folds](images/pair_persistence.png)

### Per-fold breakdown (out-of-sample)

| Fold | Formation | Trading | # cointegrated | Sharpe | Return | Max DD |
|---|---|---|---|---|---|---|
| 0 | 2020-07 → 2022-07 | 2022-07 → 2023-01 | 6 | 0.47 | +2.3% | -4.8% |
| 1 | 2021-01 → 2023-01 | 2023-01 → 2023-07 | 16 | 2.35 | +9.9% | -2.9% |
| 2 | 2021-07 → 2023-07 | 2023-07 → 2024-01 | 8 | 0.25 | +0.4% | -2.6% |
| 3 | 2022-01 → 2024-01 | 2024-01 → 2024-07 | 35 | -2.22 | -11.5% | -14.5% |
| 4 | 2022-07 → 2024-07 | 2024-07 → 2025-01 | 14 | 1.36 | +5.0% | -3.4% |

**What fold 3 teaches (and why it's in the README):** the worst fold is also the one where **35 pairs suddenly "passed"** cointegration. A spike in passers usually means a common market move is making everything look co-moving — not that 35 durable relationships appeared. Those energy-heavy pairs then broke down out-of-sample. Reporting the losing fold instead of hiding it is the difference between validation and marketing.

---

## How it works (methodology)

1. **Candidate generation** — all pairwise combinations within a multi-sector universe (energy, banks, big-box retail).
2. **Cointegration screening** *(formation window only)* — OLS regression `A = α + β·B` gives the hedge ratio β; an **Augmented Dickey-Fuller** test on the residual decides whether the spread is stationary. A **Johansen** trace test cross-checks. Pairs are ranked by ADF strength.
3. **Spread & signal** *(trading window)* — `spread = A − β·B`, standardized into a **rolling z-score** (60-day window, so the mean/σ adapt as the relationship drifts).
4. **Trading rules** — enter at |z| ≥ 2, exit at |z| ≤ 0.5, stop at |z| ≥ 3.5; legs are hedge-ratio-weighted for rough dollar neutrality.
5. **Walk-forward re-estimation** — the hedge ratio is refit every 60 trading days using only past data, so a stale year-1 β never governs a year-3 trade.
6. **Cost-aware backtest** — transaction costs charged on **both legs of every entry and every exit** (a full round trip pays cost on 4 legs).
7. **Out-of-sample validation** — cointegration is tested *only* on formation data; signals fire *only* on the later trading window. Plus a naive baseline, a threshold sensitivity sweep, and a full **walk-forward** loop (see above) that re-screens and re-trades across rolling windows.

### Top cointegrated pairs (formation window)

| Pair | Hedge ratio β | ADF stat | ADF p-value | Return corr |
|---|---|---|---|---|
| BAC-PNC | 0.226 | -3.77 | 0.003 | 0.82 |
| WMT-LOW | 0.047 | -3.25 | 0.017 | 0.34 |
| WMT-HD | 0.026 | -3.13 | 0.025 | 0.37 |
| WMT-COST | 0.016 | -3.05 | 0.031 | 0.56 |
| WFC-LOW | 0.277 | -3.01 | 0.034 | 0.30 |

---

## Project structure

```
pairs-trading/
├── src/
│   ├── config.py          # universe, dates, thresholds, cost params (single source of truth)
│   ├── data_loader.py     # yfinance pulls + parquet caching, formation/trading split
│   ├── cointegration.py   # OLS hedge ratio, ADF test, Johansen, pair screening/ranking
│   ├── spread.py          # spread, rolling z-score, walk-forward hedge-ratio refits
│   ├── strategy.py        # z-score entry/exit/stop state machine, position sizing
│   ├── backtest.py        # transaction-cost-aware backtest engine
│   ├── metrics.py         # Sharpe / Sortino / drawdown / win-rate / holding period
│   ├── walkforward.py     # rolling-window walk-forward validation + pair persistence
│   ├── plotting.py        # figure generation
│   └── pipeline.py        # end-to-end runner
├── tests/                 # 29 pytest tests (offline synthetic fixtures — no network)
├── notebooks/
│   └── pair_screening_analysis.ipynb
├── dashboard/
│   └── streamlit_app.py   # interactive spread / z-score viewer
├── reports/               # generated CSVs (screening, performance, sensitivity, walk-forward)
├── images/                # generated figures (embedded above)
├── data/                  # cached prices (gitignored)
└── run.py                 # CLI entry point
```

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                        # run the test suite (offline)
python run.py                                 # full study: screen → backtest → figures/reports
python run.py --refresh                       # force a fresh yfinance download
streamlit run dashboard/streamlit_app.py      # interactive dashboard
```

`python run.py` writes `reports/*.csv` and regenerates every figure in `images/`. First run needs internet (yfinance); the parquet cache makes later runs offline. **Tests never hit the network.**

---

## Design choices that keep it honest (not curve-fit)

- **Strict train/test separation** — the trading frame is never passed into the screening function; it's split off up front.
- **No lookahead** — rolling z-scores and walk-forward betas use `min_periods` / as-of-date slicing, and the backtest earns each day's PnL on *yesterday's* position.
- **Costs on every leg** — all performance is net.
- **Reported per-pair, not just aggregate** — `reports/performance_summary.csv` shows which relationships held up (WMT-HD carried the portfolio; WFC-LOW broke down) instead of hiding the losers in an average.

---

## Deliverables checklist

- [x] Cointegration screening report — `reports/cointegration_screening.csv`
- [x] Spread & z-score visualizations with entry/exit points — `images/spread_zscore_*.png`
- [x] Backtest performance report (Sharpe, Sortino, drawdown, win rate), net of costs — `reports/performance_summary.csv`
- [x] Sensitivity analysis on entry/exit thresholds — `reports/sensitivity.csv`, `images/sensitivity.png`
- [x] Comparison against a naive non-cointegrated baseline — `images/equity_vs_baseline.png`
- [x] Walk-forward validation across rolling windows + pair persistence — `reports/walkforward_folds.csv`, `reports/pair_persistence.csv`, `images/walkforward_equity.png`, `images/pair_persistence.png`
- [x] pytest suite validating cointegration logic and backtest mechanics — `tests/`
- [x] README a non-technical reader can follow in under 2 minutes — this file
