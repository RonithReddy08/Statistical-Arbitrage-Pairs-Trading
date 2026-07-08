"""The z-score state machine must enter/exit/stop exactly as specified."""
from __future__ import annotations

from src.strategy import LONG_SPREAD, SHORT_SPREAD, generate_signals, position_sizes


def test_long_entry_below_negative_threshold(reverting_zscore):
    sig = generate_signals(reverting_zscore, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    # z drops to -3 at index 50 → enter long spread.
    assert sig["reason"].iloc[50] == "entry_long"
    assert sig["position"].iloc[50] == LONG_SPREAD
    # Holds until z reverts inside ±0.5 at index 60 → exit to flat.
    assert sig["reason"].iloc[60] == "exit"
    assert sig["position"].iloc[60] == 0


def test_short_entry_above_positive_threshold(reverting_zscore):
    sig = generate_signals(reverting_zscore, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    assert sig["reason"].iloc[120] == "entry_short"
    assert sig["position"].iloc[120] == SHORT_SPREAD
    assert sig["reason"].iloc[130] == "exit"
    assert sig["position"].iloc[130] == 0


def test_stop_loss_triggers_beyond_stop_threshold(reverting_zscore):
    sig = generate_signals(reverting_zscore, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    # Enter short at index 200 (z=4 >= 2), then |z| stays >= 3.5 → stop next day.
    assert sig["position"].iloc[200] == SHORT_SPREAD
    assert sig["reason"].iloc[201] == "stop"
    assert sig["position"].iloc[201] == 0


def test_no_double_entry_while_in_position(reverting_zscore):
    sig = generate_signals(reverting_zscore, entry_z=2.0, exit_z=0.5, stop_z=3.5)
    entries = sig["reason"].str.startswith("entry").sum()
    exits = (sig["reason"].isin(["exit", "stop"])).sum()
    # Every entry is matched by exactly one exit/stop (3 cycles in the fixture).
    assert entries == exits == 3


def test_position_sizes_are_hedge_weighted():
    units_a, units_b = position_sizes(price_a=100.0, price_b=50.0, beta=0.8, capital=1_000_000)
    # units_b / units_a should reflect beta * (price_a / price_b).
    assert units_a > 0 and units_b > 0
    assert abs(units_b / units_a - 0.8 * (100.0 / 50.0)) < 1e-6
