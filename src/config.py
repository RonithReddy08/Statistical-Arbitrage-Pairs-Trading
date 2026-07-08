"""Central configuration for the pairs-trading project.

All tunable parameters live here so the pipeline, dashboard, and tests share a
single source of truth. Dates are anchored to a fixed END so backtest runs are
reproducible regardless of when they are executed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"
REPORTS_DIR = ROOT / "reports"

# --- Universe --------------------------------------------------------------
# Multi-sector large caps: energy, banks, big-box retail. Pairs are only ever
# formed *within* this universe; cross-sector pairs are allowed but the
# economically-sensible ones tend to be intra-sector.
TICKERS: list[str] = [
    # Energy majors
    "XOM", "CVX", "COP",
    # Banks
    "JPM", "BAC", "WFC", "USB", "PNC",
    # Big-box retail
    "WMT", "TGT", "COST", "HD", "LOW",
]


@dataclass(frozen=True)
class Config:
    tickers: list[str] = field(default_factory=lambda: list(TICKERS))

    # Data window: 5 years of daily adjusted close, END anchored for reproducibility.
    start: str = "2020-07-01"
    end: str = "2025-07-01"
    # Formation window = first 3 years (pair selection + hedge ratio).
    # Trading window   = remaining 2 years (out-of-sample backtest).
    formation_end: str = "2023-07-01"

    # Signal parameters
    z_window: int = 60          # rolling window for z-score mean/std (trading days)
    entry_z: float = 2.0        # |z| >= entry_z opens a position
    exit_z: float = 0.5         # |z| <= exit_z closes a position
    stop_z: float = 3.5         # |z| >= stop_z stops out (relationship may have broken)

    # Cointegration screening
    adf_pvalue: float = 0.05    # ADF p-value threshold to call a pair cointegrated
    top_n_pairs: int = 5        # how many surviving pairs to actually trade

    # Walk-forward hedge-ratio re-estimation
    reestimate_every: int = 60  # trading days between hedge-ratio refits
    reestimate_lookback: int = 252  # lookback window for each refit (~1yr)

    # Transaction costs (applied per leg, per fill)
    commission_bps: float = 1.0  # broker commission in basis points of notional
    slippage_bps: float = 4.0    # market-impact / slippage in basis points

    # Capital
    capital: float = 1_000_000.0  # dollar capital allocated per pair

    # Sensitivity analysis grid for entry thresholds
    entry_z_grid: tuple[float, ...] = (1.5, 2.0, 2.5)

    # Annualization
    trading_days: int = 252

    @property
    def cost_bps(self) -> float:
        """Total one-way cost per leg in basis points."""
        return self.commission_bps + self.slippage_bps


CONFIG = Config()
