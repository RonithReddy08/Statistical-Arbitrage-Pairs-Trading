"""Backtest engine: cost accounting, PnL sign, and equity-curve integrity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import backtest_pair
from src.strategy import LONG_SPREAD


def _signals(index, positions, reasons, zscore=0.0):
    return pd.DataFrame(
        {"position": positions, "reason": reasons, "zscore": zscore}, index=index
    )


def test_round_trip_charges_costs_on_all_four_legs():
    # Constant prices → zero holding PnL, so equity change is purely costs.
    idx = pd.bdate_range("2022-01-03", periods=6)
    a = pd.Series(100.0, index=idx)
    b = pd.Series(50.0, index=idx)
    betas = pd.Series(1.0, index=idx)
    # flat, enter long (day1), hold, exit (day4), flat
    positions = [0, 1, 1, 1, 0, 0]
    reasons = ["", "entry_long", "", "", "exit", ""]
    sig = _signals(idx, positions, reasons)

    res = backtest_pair(a, b, betas, sig, cost_bps=5.0, capital=1_000_000,
                        pair=("A", "B"))

    # Open notional = close notional = capital (prices constant) → 5bps each way.
    # 2 legs on open + 2 legs on close, all rolled into 2 fills of 5bps*capital.
    expected = 2 * (5.0 / 1e4) * 1_000_000  # ≈ 1000
    assert abs(res.total_costs - expected) < 1e-6
    # No price movement → final equity is starting capital minus costs.
    assert abs(res.equity.iloc[-1] - (1_000_000 - expected)) < 1e-6


def test_reverting_spread_produces_expected_pnl_sign():
    # A rises steadily, B flat, held LONG_SPREAD (long A / short B) → profit.
    idx = pd.bdate_range("2022-01-03", periods=10)
    a = pd.Series(np.arange(100.0, 110.0), index=idx)
    b = pd.Series(100.0, index=idx)
    betas = pd.Series(1.0, index=idx)
    positions = [0] + [LONG_SPREAD] * 8 + [0]
    reasons = ["", "entry_long"] + [""] * 7 + ["exit"]
    sig = _signals(idx, positions, reasons)

    res = backtest_pair(a, b, betas, sig, cost_bps=1.0, capital=1_000_000,
                        pair=("A", "B"))

    assert res.equity.iloc[-1] > res.capital       # net profit after costs
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["net_pnl"] > 0
    assert res.trades.iloc[0]["holding_days"] > 0


def test_equity_curve_length_matches_input():
    idx = pd.bdate_range("2022-01-03", periods=20)
    a = pd.Series(np.linspace(100, 120, 20), index=idx)
    b = pd.Series(np.linspace(50, 55, 20), index=idx)
    betas = pd.Series(1.0, index=idx)
    positions = [0] * 20
    sig = _signals(idx, positions, [""] * 20)

    res = backtest_pair(a, b, betas, sig, cost_bps=1.0, capital=1_000_000)
    assert len(res.equity) == len(idx)
    assert len(res.daily_pnl) == len(idx)
    # No positions ever opened → no costs, flat equity.
    assert res.total_costs == 0.0
    assert (res.equity == res.capital).all()
