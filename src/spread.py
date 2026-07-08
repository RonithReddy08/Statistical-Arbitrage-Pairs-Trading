"""Spread construction, rolling z-score, and walk-forward hedge-ratio refits.

The z-score is the scale-independent signal the strategy actually trades. All
rolling statistics use ``min_periods == window`` so that no signal is emitted
until a full window of *past* data exists — this is what keeps the backtest free
of lookahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cointegration import estimate_hedge_ratio
from .config import CONFIG


def compute_spread(
    a: pd.Series, b: pd.Series, beta: float | pd.Series, alpha: float | pd.Series = 0.0
) -> pd.Series:
    """spread = a - (alpha + beta * b).

    ``beta`` may be a scalar (static hedge ratio) or a Series aligned to the
    index (walk-forward hedge ratio). ``alpha`` defaults to 0 so the spread is
    centred by the rolling mean of the z-score rather than the formation intercept.
    """
    a, b = a.align(b, join="inner")
    if isinstance(beta, pd.Series):
        beta = beta.reindex(a.index).ffill()
    if isinstance(alpha, pd.Series):
        alpha = alpha.reindex(a.index).ffill()
    return a - (alpha + beta * b)


def rolling_zscore(spread: pd.Series, window: int | None = None) -> pd.Series:
    """Rolling z-score: (spread - rolling_mean) / rolling_std.

    Uses a rolling (not full-sample static) mean/std because the cointegrating
    relationship drifts. ``min_periods == window`` leaves the first ``window-1``
    values NaN so no position can open before a full lookback exists.
    """
    window = CONFIG.z_window if window is None else window
    mean = spread.rolling(window, min_periods=window).mean()
    std = spread.rolling(window, min_periods=window).std()
    return (spread - mean) / std


def rolling_hedge_ratios(
    a: pd.Series,
    b: pd.Series,
    reestimate_every: int | None = None,
    lookback: int | None = None,
) -> pd.Series:
    """Walk-forward hedge ratio: refit OLS every ``reestimate_every`` days.

    Each refit uses only data in the trailing ``lookback`` window (strictly up to
    and including the current day), then holds that beta until the next refit.
    This models re-estimating the relationship over time without ever using
    future data (spec Step 5).
    """
    reestimate_every = CONFIG.reestimate_every if reestimate_every is None else reestimate_every
    lookback = CONFIG.reestimate_lookback if lookback is None else lookback
    a, b = a.align(b, join="inner")

    betas = pd.Series(index=a.index, dtype=float)
    last_beta = np.nan
    for i in range(len(a)):
        if i >= lookback - 1 and (i - (lookback - 1)) % reestimate_every == 0:
            window_a = a.iloc[i - lookback + 1 : i + 1]
            window_b = b.iloc[i - lookback + 1 : i + 1]
            last_beta = estimate_hedge_ratio(window_a, window_b).beta
        betas.iloc[i] = last_beta

    return betas.ffill()
