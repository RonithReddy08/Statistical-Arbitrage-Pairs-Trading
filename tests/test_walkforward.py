"""Walk-forward validation: window generation, persistence, stitched equity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.walkforward import generate_windows, walk_forward


def _make_prices(n_days: int = 1200, seed: int = 7) -> pd.DataFrame:
    """A persistently-cointegrated pair plus two independent random walks."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n_days)
    base = 100 + np.cumsum(rng.normal(0, 1, n_days))
    coint_a = 5 + 0.8 * base + rng.normal(0, 1.2, n_days)  # cointegrated with base
    rw1 = 100 + np.cumsum(rng.normal(0, 1, n_days))
    rw2 = 100 + np.cumsum(rng.normal(0, 1, n_days))
    return pd.DataFrame(
        {"CA": coint_a, "CB": base, "RW1": rw1, "RW2": rw2}, index=idx
    )


def test_generate_windows_are_contiguous_when_step_equals_trading():
    idx = pd.bdate_range("2018-01-01", periods=1200)
    windows = generate_windows(idx, formation_years=2, trading_months=6, step_months=6)
    assert len(windows) >= 2
    # Trading window of fold i ends where fold i+1's trading window begins.
    for (_, fend_i, tend_i), (_, fend_j, _) in zip(windows, windows[1:]):
        assert fend_j == tend_i  # contiguous, non-overlapping


def test_walk_forward_runs_and_stitches_equity():
    prices = _make_prices()
    wf = walk_forward(prices, formation_years=2, trading_months=6, step_months=6, top_n=2)
    assert len(wf.folds) >= 2
    # Stitched OOS returns cover roughly the union of trading windows.
    assert len(wf.stitched_returns) > 0
    assert len(wf.stitched_equity) == len(wf.stitched_returns)
    # Equity starts near 1.0 (indexed) and is finite.
    assert np.isfinite(wf.stitched_equity.iloc[-1])


def test_persistent_pair_requalifies_across_folds():
    prices = _make_prices()
    wf = walk_forward(prices, formation_years=2, trading_months=6, step_months=6, top_n=2)
    assert not wf.persistence.empty
    # The genuinely cointegrated pair should pass in a majority of folds; a pair
    # of independent random walks should not dominate the persistence ranking.
    top_pair = wf.persistence.iloc[0]
    assert top_pair["pair"] in ("CA-CB", "CB-CA")
    assert top_pair["n_folds_passed"] >= max(2, len(wf.folds) // 2)


def test_fold_table_has_expected_columns():
    prices = _make_prices()
    wf = walk_forward(prices, formation_years=2, trading_months=6, step_months=6, top_n=2)
    for col in ["fold", "formation", "trading", "n_passed", "selected",
                "sharpe", "total_return", "max_drawdown"]:
        assert col in wf.fold_table.columns
