"""Spread, rolling z-score, and walk-forward hedge-ratio behaviour."""
from __future__ import annotations

import numpy as np

from src.spread import compute_spread, rolling_hedge_ratios, rolling_zscore
from tests.conftest import TRUE_BETA


def test_compute_spread_scalar_beta(cointegrated_pair):
    a, b = cointegrated_pair
    spread = compute_spread(a, b, beta=TRUE_BETA)
    # spread = a - beta*b should be stationary-ish: bounded, mean well below prices.
    assert len(spread) == len(a)
    assert abs(spread.mean()) < a.mean()  # centred far below raw price level


def test_rolling_zscore_is_standardized(cointegrated_pair):
    a, b = cointegrated_pair
    spread = compute_spread(a, b, beta=TRUE_BETA)
    z = rolling_zscore(spread, window=60)
    valid = z.dropna()
    # Over the whole sample the rolling z-score should sit around 0 with ~unit scale.
    assert abs(valid.mean()) < 0.5
    assert 0.5 < valid.std() < 2.0


def test_rolling_zscore_has_no_leading_lookahead(cointegrated_pair):
    a, b = cointegrated_pair
    spread = compute_spread(a, b, beta=TRUE_BETA)
    window = 60
    z = rolling_zscore(spread, window=window)
    # First window-1 values must be NaN (not enough past data to standardize).
    assert z.iloc[: window - 1].isna().all()
    assert not np.isnan(z.iloc[window])


def test_rolling_hedge_ratio_tracks_true_beta_without_future_data(cointegrated_pair):
    a, b = cointegrated_pair
    betas = rolling_hedge_ratios(a, b, reestimate_every=60, lookback=252)
    settled = betas.dropna()
    assert not settled.empty
    # Once enough history accrues, the estimate should be near the true beta.
    assert abs(settled.iloc[-1] - TRUE_BETA) < 0.15
    # Beta series is right-aligned to the price index.
    assert betas.index.equals(a.index)
