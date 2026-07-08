"""Walk-forward validation across rolling formation/trading windows.

This is the strongest robustness check in the project (spec Step 7). Instead of a
single formation/trading split, we roll a formation window forward in fixed
steps and, in each fold:

  1. re-screen the universe for cointegration on *that fold's* formation window,
  2. re-select the top pairs,
  3. backtest them on the *immediately following* trading window.

Two things fall out that a single split cannot show:

* **Pair persistence** — do the *same* pairs keep re-qualifying as cointegrated
  fold after fold? A pair that is cointegrated once and never again is noise, not
  a relationship.
* **Stitched out-of-sample equity** — because consecutive trading windows are
  contiguous (step == trading length), their daily returns concatenate into one
  continuous OOS curve where *every* day was traded on pairs chosen only from
  prior data.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.tseries.offsets import DateOffset

from . import metrics
from .backtest import backtest_pair, backtest_portfolio
from .cointegration import screen_pairs, select_top_pairs
from .config import CONFIG
from .spread import compute_spread, rolling_hedge_ratios, rolling_zscore
from .strategy import generate_signals


@dataclass
class Fold:
    index: int
    formation_start: pd.Timestamp
    formation_end: pd.Timestamp   # == trading_start
    trading_end: pd.Timestamp
    n_candidates: int
    n_passed: int
    selected: list[tuple[str, str]]
    returns: pd.Series            # daily portfolio returns over the trading window
    stats: dict


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    persistence: pd.DataFrame     # pair x fold boolean 'passed' matrix + counts
    stitched_returns: pd.Series
    stitched_equity: pd.Series
    fold_table: pd.DataFrame


def generate_windows(
    index: pd.DatetimeIndex,
    formation_years: int,
    trading_months: int,
    step_months: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Return (formation_start, formation_end, trading_end) triples.

    With ``step_months == trading_months`` the trading windows are contiguous and
    non-overlapping, so their returns stitch into one continuous series.
    """
    start, end = index.min(), index.max()
    windows = []
    form_start = start
    while True:
        form_end = form_start + DateOffset(years=formation_years)
        trade_end = form_end + DateOffset(months=trading_months)
        if trade_end > end:
            break
        windows.append((form_start, form_end, trade_end))
        form_start = form_start + DateOffset(months=step_months)
    return windows


def _run_pair_window(
    prices: pd.DataFrame,
    a_sym: str,
    b_sym: str,
    formation_beta: float,
    trading_start: pd.Timestamp,
    trading_end: pd.Timestamp,
):
    """Backtest one pair on [trading_start, trading_end).

    Rolling stats use all history up to ``trading_end`` so the trading window
    opens with a formation-derived mean/std/beta (past data only — no lookahead).
    """
    history = prices.loc[:trading_end]
    a_full, b_full = history[a_sym], history[b_sym]
    betas_full = rolling_hedge_ratios(a_full, b_full).fillna(formation_beta)
    spread_full = compute_spread(a_full, b_full, betas_full)
    z_full = rolling_zscore(spread_full)

    tr_idx = prices.loc[(prices.index >= trading_start) & (prices.index < trading_end)].index
    signals = generate_signals(z_full.reindex(tr_idx))
    return backtest_pair(a_full, b_full, betas_full, signals, pair=(a_sym, b_sym))


def walk_forward(
    prices: pd.DataFrame,
    formation_years: int = 2,
    trading_months: int = 6,
    step_months: int = 6,
    top_n: int | None = None,
) -> WalkForwardResult:
    """Run the full walk-forward study over ``prices``."""
    top_n = CONFIG.top_n_pairs if top_n is None else top_n
    windows = generate_windows(prices.index, formation_years, trading_months, step_months)
    if not windows:
        raise ValueError("history too short for the requested walk-forward windows")

    folds: list[Fold] = []
    persistence_rows: dict[tuple[str, str], dict[int, bool]] = {}
    stitched_returns_parts: list[pd.Series] = []

    for i, (fstart, fend, tend) in enumerate(windows):
        formation = prices.loc[(prices.index >= fstart) & (prices.index < fend)]
        screening = screen_pairs(formation, run_johansen=False)
        top = select_top_pairs(screening, top_n=top_n)

        # Record persistence for every pair that passed this fold.
        for r in screening[screening["passed"]].itertuples():
            key = (r.asset_a, r.asset_b)
            persistence_rows.setdefault(key, {})[i] = True

        beta_map = {(r.asset_a, r.asset_b): r.beta for r in screening.itertuples()}
        results = [
            _run_pair_window(prices, r.asset_a, r.asset_b,
                             beta_map[(r.asset_a, r.asset_b)], fend, tend)
            for r in top.itertuples()
        ]

        if results:
            portfolio = backtest_portfolio(results)
            fold_returns = portfolio.returns
            stats = metrics.summary(portfolio.equity, portfolio.returns, portfolio.trades)
        else:
            tr_idx = prices.loc[(prices.index >= fend) & (prices.index < tend)].index
            fold_returns = pd.Series(0.0, index=tr_idx)
            stats = metrics.summary(pd.Series([1.0, 1.0]), fold_returns, pd.DataFrame())

        stitched_returns_parts.append(fold_returns)
        folds.append(
            Fold(
                index=i,
                formation_start=fstart,
                formation_end=fend,
                trading_end=tend,
                n_candidates=len(screening),
                n_passed=int(screening["passed"].sum()),
                selected=[(r.asset_a, r.asset_b) for r in top.itertuples()],
                returns=fold_returns,
                stats=stats,
            )
        )

    # --- Pair persistence matrix -----------------------------------------
    n_folds = len(windows)
    persistence = pd.DataFrame(
        [
            {
                "pair": f"{a}-{b}",
                **{f"fold_{k}": persistence_rows[(a, b)].get(k, False) for k in range(n_folds)},
                "n_folds_passed": sum(persistence_rows[(a, b)].get(k, False) for k in range(n_folds)),
            }
            for (a, b) in persistence_rows
        ]
    )
    if not persistence.empty:
        persistence = persistence.sort_values("n_folds_passed", ascending=False).reset_index(drop=True)

    # --- Stitched continuous OOS equity ----------------------------------
    stitched_returns = pd.concat(stitched_returns_parts).sort_index()
    stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="first")]
    stitched_equity = (1.0 + stitched_returns).cumprod()

    fold_table = pd.DataFrame(
        [
            {
                "fold": f.index,
                "formation": f"{f.formation_start.date()}..{f.formation_end.date()}",
                "trading": f"{f.formation_end.date()}..{f.trading_end.date()}",
                "n_passed": f.n_passed,
                "selected": ", ".join(f"{a}-{b}" for a, b in f.selected),
                "sharpe": f.stats["sharpe"],
                "total_return": f.stats["total_return"],
                "max_drawdown": f.stats["max_drawdown"],
            }
            for f in folds
        ]
    )

    return WalkForwardResult(
        folds=folds,
        persistence=persistence,
        stitched_returns=stitched_returns,
        stitched_equity=stitched_equity,
        fold_table=fold_table,
    )
