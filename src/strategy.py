"""Trading rules: z-score state machine and hedge-ratio-weighted position sizing.

The signal generator is a pure function of the z-score series. Position is one of
{+1 long-spread, -1 short-spread, 0 flat}. "Long the spread" means long A / short
B (bet the spread rises back to its mean from below); "short the spread" is the
mirror. Positions are held until exit or stop, so there is no double-entry.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONFIG

FLAT = 0
LONG_SPREAD = 1   # long A, short B  (entered when z <= -entry_z)
SHORT_SPREAD = -1  # short A, long B  (entered when z >= +entry_z)


def generate_signals(
    zscore: pd.Series,
    entry_z: float | None = None,
    exit_z: float | None = None,
    stop_z: float | None = None,
) -> pd.DataFrame:
    """Convert a z-score series into a stateful position series.

    Rules:
      * z >= +entry_z  → enter SHORT_SPREAD (spread too high, expect it to fall)
      * z <= -entry_z  → enter LONG_SPREAD  (spread too low, expect it to rise)
      * |z| <= exit_z  → close to FLAT (mean reversion achieved)
      * |z| >= stop_z  → close to FLAT (stop-loss; relationship may have broken)

    Returns a DataFrame with columns ``zscore``, ``position`` (today's held
    position) and ``reason`` (entry/exit/stop marker for reporting).
    """
    entry_z = CONFIG.entry_z if entry_z is None else entry_z
    exit_z = CONFIG.exit_z if exit_z is None else exit_z
    stop_z = CONFIG.stop_z if stop_z is None else stop_z

    positions = np.zeros(len(zscore), dtype=int)
    reasons: list[str] = [""] * len(zscore)
    state = FLAT

    for i, z in enumerate(zscore.values):
        reason = ""
        if np.isnan(z):
            positions[i] = FLAT
            state = FLAT
            continue

        if state == FLAT:
            if z >= entry_z:
                state = SHORT_SPREAD
                reason = "entry_short"
            elif z <= -entry_z:
                state = LONG_SPREAD
                reason = "entry_long"
        else:
            if abs(z) >= stop_z:
                state = FLAT
                reason = "stop"
            elif abs(z) <= exit_z:
                state = FLAT
                reason = "exit"

        positions[i] = state
        reasons[i] = reason

    return pd.DataFrame(
        {"zscore": zscore.values, "position": positions, "reason": reasons},
        index=zscore.index,
    )


def position_sizes(
    price_a: float, price_b: float, beta: float, capital: float | None = None
) -> tuple[float, float]:
    """Hedge-ratio-weighted, dollar-neutral leg sizing for one unit of exposure.

    Returns ``(units_a, units_b)`` for a LONG_SPREAD position (long A, short B).
    Leg A gets ``capital`` of notional; leg B is scaled by beta so the two legs
    are hedge-ratio matched, keeping the combined position roughly market-neutral.
    Multiply by the position sign (+1/-1) to get the actual trade direction.
    """
    capital = CONFIG.capital if capital is None else capital
    units_a = capital / price_a
    units_b = beta * capital / price_b
    return units_a, units_b
