"""Synthetic fixtures so the whole suite runs offline (no yfinance calls).

We build two kinds of series deterministically (fixed seed):
  * a genuinely COINTEGRATED pair: b is a random walk, a = alpha + beta*b + noise
    where noise is stationary → the spread mean-reverts.
  * two INDEPENDENT random walks: not cointegrated, spread drifts forever.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

SEED = 42
N = 800
TRUE_ALPHA = 5.0
TRUE_BETA = 0.8


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


@pytest.fixture
def dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2019-01-01", periods=N)


@pytest.fixture
def cointegrated_pair(rng, dates) -> tuple[pd.Series, pd.Series]:
    """a = alpha + beta*b + stationary noise; b is a random walk."""
    b = 100 + np.cumsum(rng.normal(0, 1, N))
    noise = rng.normal(0, 1.5, N)  # stationary residual
    a = TRUE_ALPHA + TRUE_BETA * b + noise
    return (
        pd.Series(a, index=dates, name="A"),
        pd.Series(b, index=dates, name="B"),
    )


@pytest.fixture
def independent_random_walks(rng, dates) -> tuple[pd.Series, pd.Series]:
    """Two independent random walks — should NOT be cointegrated."""
    a = 100 + np.cumsum(rng.normal(0, 1, N))
    b = 100 + np.cumsum(rng.normal(0, 1, N))
    return (
        pd.Series(a, index=dates, name="A"),
        pd.Series(b, index=dates, name="B"),
    )


@pytest.fixture
def reverting_zscore(dates) -> pd.Series:
    """A clean deterministic z-series: dips to -3, reverts to 0, spikes to +3.

    Drives the strategy state machine through a full long entry→exit and a
    short entry→exit cycle.
    """
    z = np.zeros(N)
    # segment 1: fall to -3 (long entry), then back through -0.5 (exit)
    z[50:60] = -3.0
    z[60:70] = 0.0
    # segment 2: rise to +3 (short entry), then back to 0 (exit)
    z[120:130] = 3.0
    z[130:140] = 0.0
    # segment 3: brief blow-out past +4 (enter at 200, stop at 201), then revert.
    # Kept to two days so it does not immediately re-enter after the stop.
    z[200:202] = 4.0
    return pd.Series(z, index=dates, name="zscore")
