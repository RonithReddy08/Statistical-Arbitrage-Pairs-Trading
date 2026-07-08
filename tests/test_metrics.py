"""Metrics checked against hand-computed values on tiny fixed series."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import metrics


def test_sharpe_matches_hand_computation():
    r = pd.Series([0.01, 0.02, 0.03])
    # mean=0.02, sample std=0.01 → sqrt(252)*0.02/0.01
    expected = np.sqrt(252) * 0.02 / 0.01
    assert abs(metrics.sharpe(r) - expected) < 1e-9


def test_sharpe_zero_when_no_variance():
    r = pd.Series([0.01, 0.01, 0.01])
    assert metrics.sharpe(r) == 0.0


def test_sortino_positive_with_downside():
    r = pd.Series([0.02, -0.01, 0.03, -0.02])
    assert metrics.sortino(r) > 0


def test_sortino_zero_without_enough_downside():
    r = pd.Series([0.01, 0.02, 0.03])  # no negative returns
    assert metrics.sortino(r) == 0.0


def test_max_drawdown_known_curve():
    equity = pd.Series([100.0, 120.0, 90.0, 110.0])
    # peak 120 → trough 90 = -25%
    assert abs(metrics.max_drawdown(equity) - (-0.25)) < 1e-9


def test_win_rate_and_holding_period():
    trades = pd.DataFrame(
        {"net_pnl": [1.0, -1.0, 2.0, -3.0], "holding_days": [2, 4, 6, 8]}
    )
    assert metrics.win_rate(trades) == 0.5
    assert metrics.avg_holding_period(trades) == 5.0


def test_total_return():
    equity = pd.Series([100.0, 130.0, 150.0])
    assert abs(metrics.total_return(equity) - 0.5) < 1e-9


def test_summary_bundles_all_keys():
    equity = pd.Series([100.0, 105.0, 102.0, 110.0])
    returns = equity.pct_change().fillna(0.0)
    trades = pd.DataFrame({"net_pnl": [5.0, -3.0], "holding_days": [3, 7]})
    s = metrics.summary(equity, returns, trades)
    for key in ["total_return", "sharpe", "sortino", "max_drawdown",
                "win_rate", "avg_holding_days", "num_trades"]:
        assert key in s
    assert s["num_trades"] == 2
