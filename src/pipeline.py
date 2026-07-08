"""End-to-end pipeline: screen → backtest → baseline → sensitivity → figures/reports.

Run via ``python run.py``. Produces:
  * reports/cointegration_screening.csv    (all candidate pairs, ADF stats)
  * reports/performance_summary.csv        (per-pair + portfolio + baseline)
  * reports/sensitivity.csv                (metrics across entry thresholds)
  * images/*.png                           (spread/z-score, equity, drawdown, ...)
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import metrics, plotting
from .backtest import BacktestResult, backtest_pair, backtest_portfolio
from .cointegration import screen_pairs, select_top_pairs
from .config import CONFIG, REPORTS_DIR
from .data_loader import load_prices, split_formation_trading
from .spread import compute_spread, rolling_hedge_ratios, rolling_zscore
from .strategy import generate_signals
from .walkforward import walk_forward


@dataclass
class PairRun:
    """Everything computed for one pair on the trading window."""
    a: str
    b: str
    result: BacktestResult
    spread: pd.Series
    zscore: pd.Series
    signals: pd.DataFrame


def run_pair(
    prices: pd.DataFrame,
    a_sym: str,
    b_sym: str,
    formation_beta: float,
    entry_z: float | None = None,
    exit_z: float | None = None,
    stop_z: float | None = None,
) -> PairRun:
    """Build spread/z-score/signals and backtest one pair on the trading window.

    Rolling stats are computed over the *full* history so that the first day of
    the trading window already has a formation-derived mean/std/beta (past data
    only — no lookahead). Only the trading-window slice is ever traded.
    """
    a_full, b_full = prices[a_sym], prices[b_sym]
    _, trading = split_formation_trading(prices)
    tr_idx = trading.index

    # Walk-forward hedge ratios seeded from formation history, fall back to the
    # static formation beta for the initial lookback gap.
    betas_full = rolling_hedge_ratios(a_full, b_full).fillna(formation_beta)
    spread_full = compute_spread(a_full, b_full, betas_full)
    z_full = rolling_zscore(spread_full)

    signals = generate_signals(z_full.reindex(tr_idx), entry_z, exit_z, stop_z)
    result = backtest_pair(a_full, b_full, betas_full, signals, pair=(a_sym, b_sym))

    return PairRun(
        a=a_sym,
        b=b_sym,
        result=result,
        spread=spread_full.reindex(tr_idx),
        zscore=z_full.reindex(tr_idx),
        signals=signals,
    )


def naive_baseline_pairs(screening: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Pick the highest return-correlation pairs, ignoring cointegration.

    This is the strawman the cointegration filter must beat: "just trade any two
    highly-correlated stocks". We exclude pairs that also passed the ADF test so
    the comparison isolates the value of the cointegration screen.
    """
    non_coint = screening[~screening["passed"]].copy()
    return non_coint.sort_values("return_corr", ascending=False).head(top_n).reset_index(drop=True)


def run_pipeline(force_refresh: bool = False) -> dict:
    """Execute the full study and write all reports/figures. Returns a summary."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/8] Loading prices ...")
    prices = load_prices(force_refresh=force_refresh)
    formation, trading = split_formation_trading(prices)
    print(f"      universe={list(prices.columns)}")
    print(f"      formation={formation.index.min().date()}..{formation.index.max().date()} "
          f"({len(formation)} days)  trading={trading.index.min().date()}.."
          f"{trading.index.max().date()} ({len(trading)} days)")

    print("[2/8] Screening pairs on formation window (OLS + ADF + Johansen) ...")
    screening = screen_pairs(formation)
    screening.to_csv(REPORTS_DIR / "cointegration_screening.csv", index=False)
    n_passed = int(screening["passed"].sum())
    print(f"      {len(screening)} candidate pairs, {n_passed} cointegrated (p<{CONFIG.adf_pvalue})")

    top = select_top_pairs(screening)
    if top.empty:
        print("      No cointegrated pairs found — nothing to trade.")
        return {"screening": screening, "top": top}
    print(f"      trading top {len(top)}: "
          + ", ".join(f"{r.asset_a}-{r.asset_b}" for r in top.itertuples()))

    print("[3/8] Backtesting cointegrated pairs on trading window ...")
    beta_map = {(r.asset_a, r.asset_b): r.beta for r in screening.itertuples()}
    pair_runs = [run_pair(prices, r.asset_a, r.asset_b, beta_map[(r.asset_a, r.asset_b)])
                 for r in top.itertuples()]
    strat_results = [pr.result for pr in pair_runs]
    strat_portfolio = backtest_portfolio(strat_results)

    print("[4/8] Backtesting naive correlation baseline ...")
    base_pairs = naive_baseline_pairs(screening, len(top))
    base_runs = [run_pair(prices, r.asset_a, r.asset_b, beta_map[(r.asset_a, r.asset_b)])
                 for r in base_pairs.itertuples()]
    base_portfolio = (backtest_portfolio([r.result for r in base_runs])
                      if base_runs else strat_portfolio)

    print("[5/8] Sensitivity analysis across entry thresholds ...")
    sens_rows = []
    for ez in CONFIG.entry_z_grid:
        runs = [run_pair(prices, r.asset_a, r.asset_b, beta_map[(r.asset_a, r.asset_b)],
                         entry_z=ez) for r in top.itertuples()]
        port = backtest_portfolio([r.result for r in runs])
        s = metrics.summary(port.equity, port.returns, port.trades)
        sens_rows.append({"entry_z": ez, "sharpe": s["sharpe"],
                          "total_return": s["total_return"],
                          "max_drawdown": s["max_drawdown"], "num_trades": s["num_trades"]})
    sensitivity = pd.DataFrame(sens_rows)
    sensitivity.to_csv(REPORTS_DIR / "sensitivity.csv", index=False)

    print("[6/8] Computing performance summary ...")
    perf_rows = []
    for pr in pair_runs:
        s = metrics.summary(pr.result.equity, pr.result.returns, pr.result.trades)
        perf_rows.append({"pair": f"{pr.a}-{pr.b}", "type": "cointegrated", **s})
    perf_rows.append({"pair": "PORTFOLIO", "type": "cointegrated",
                      **metrics.summary(strat_portfolio.equity, strat_portfolio.returns,
                                        strat_portfolio.trades)})
    perf_rows.append({"pair": "PORTFOLIO", "type": "naive_baseline",
                      **metrics.summary(base_portfolio.equity, base_portfolio.returns,
                                        base_portfolio.trades)})
    performance = pd.DataFrame(perf_rows)
    performance.to_csv(REPORTS_DIR / "performance_summary.csv", index=False)

    print("[7/9] Walk-forward validation (rolling formation/trading folds) ...")
    wf = walk_forward(prices)
    wf.fold_table.to_csv(REPORTS_DIR / "walkforward_folds.csv", index=False)
    wf.persistence.to_csv(REPORTS_DIR / "pair_persistence.csv", index=False)
    wf_stats = metrics.summary(wf.stitched_equity, wf.stitched_returns, pd.DataFrame())
    print(f"      {len(wf.folds)} folds  stitched OOS Sharpe={wf_stats['sharpe']:.2f}  "
          f"total_return={wf_stats['total_return']*100:.1f}%")

    print("[8/9] Generating figures ...")
    for pr in pair_runs:
        plotting.plot_spread_and_zscore((pr.a, pr.b), pr.spread, pr.zscore, pr.signals)
    plotting.plot_equity_vs_baseline(strat_portfolio.equity, base_portfolio.equity)
    plotting.plot_drawdown(strat_portfolio.equity)
    plotting.plot_sensitivity(sensitivity)
    plotting.plot_screening_scatter(screening)
    plotting.plot_walkforward_equity(wf.stitched_equity, wf.folds)
    plotting.plot_pair_persistence(wf.persistence, len(wf.folds))

    print("[9/9] Done. Reports in reports/, figures in images/.")
    _print_console_summary(performance, sensitivity)
    _print_walkforward_summary(wf)

    return {
        "screening": screening,
        "top": top,
        "pair_runs": pair_runs,
        "strategy_portfolio": strat_portfolio,
        "baseline_portfolio": base_portfolio,
        "performance": performance,
        "sensitivity": sensitivity,
        "walk_forward": wf,
    }


def _print_console_summary(performance: pd.DataFrame, sensitivity: pd.DataFrame) -> None:
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print("\n=== Performance summary (net of costs) ===")
    print(performance.to_string(index=False))
    print("\n=== Entry-threshold sensitivity ===")
    print(sensitivity.to_string(index=False))


def _print_walkforward_summary(wf) -> None:
    print("\n=== Walk-forward folds (out-of-sample) ===")
    print(wf.fold_table.to_string(index=False))
    print("\n=== Pair persistence (folds re-qualified as cointegrated) ===")
    if wf.persistence.empty:
        print("  none")
    else:
        cols = ["pair", "n_folds_passed"]
        print(wf.persistence[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    run_pipeline()
