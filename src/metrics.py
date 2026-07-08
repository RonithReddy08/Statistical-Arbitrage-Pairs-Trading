"""Performance metrics, all computed on net-of-cost returns.

Sharpe/Sortino are annualized from daily returns. Drawdown is on the equity
curve. Win rate and average holding period come from the per-trade log.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONFIG


def sharpe(returns: pd.Series, trading_days: int | None = None) -> float:
    """Annualized Sharpe ratio (risk-free assumed 0)."""
    trading_days = CONFIG.trading_days if trading_days is None else trading_days
    r = returns.dropna()
    if r.std() == 0 or len(r) == 0:
        return 0.0
    return float(np.sqrt(trading_days) * r.mean() / r.std())


def sortino(returns: pd.Series, trading_days: int | None = None) -> float:
    """Annualized Sortino ratio: uses downside deviation only."""
    trading_days = CONFIG.trading_days if trading_days is None else trading_days
    r = returns.dropna()
    downside = r[r < 0]
    dd = downside.std()  # NaN when fewer than 2 downside observations
    if len(r) == 0 or len(downside) < 2 or dd == 0 or np.isnan(dd):
        return 0.0
    return float(np.sqrt(trading_days) * r.mean() / dd)


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a negative fraction (e.g. -0.18)."""
    eq = equity.dropna()
    if eq.empty:
        return 0.0
    running_max = eq.cummax()
    drawdown = (eq - running_max) / running_max
    return float(drawdown.min())


def win_rate(trades: pd.DataFrame) -> float:
    """Fraction of completed trades with positive net PnL."""
    if trades is None or trades.empty or "net_pnl" not in trades:
        return 0.0
    return float((trades["net_pnl"] > 0).mean())


def avg_holding_period(trades: pd.DataFrame) -> float:
    """Average trade holding period in calendar days."""
    if trades is None or trades.empty or "holding_days" not in trades:
        return 0.0
    return float(trades["holding_days"].mean())


def total_return(equity: pd.Series) -> float:
    """Total return over the backtest as a fraction of starting equity."""
    eq = equity.dropna()
    if len(eq) < 2 or eq.iloc[0] == 0:
        return 0.0
    return float(eq.iloc[-1] / eq.iloc[0] - 1.0)


def summary(equity: pd.Series, returns: pd.Series, trades: pd.DataFrame) -> dict:
    """Bundle all headline metrics into one dict for reporting."""
    return {
        "total_return": total_return(equity),
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown": max_drawdown(equity),
        "win_rate": win_rate(trades),
        "avg_holding_days": avg_holding_period(trades),
        "num_trades": int(len(trades)) if trades is not None else 0,
    }
