"""Transaction-cost-aware backtest engine for pair trades.

Simulates holding a hedge-ratio-weighted long/short position driven by the
z-score signals. Key modelling choices:

* **No lookahead.** The position held *into* day ``t`` is the one decided at the
  close of ``t-1``; PnL on day ``t`` uses that lagged position and the ``t-1→t``
  price change.
* **Costs on every leg, every fill.** Opening and closing each charge
  ``cost_bps`` on the notional of *both* legs, so a full round trip pays cost on
  4 legs (2 open + 2 close).
* Position sizing targets ``capital`` of gross notional split across the two legs
  by the (walk-forward) hedge ratio, keeping the pair roughly market-neutral.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CONFIG


@dataclass
class BacktestResult:
    pair: tuple[str, str]
    daily_pnl: pd.Series          # dollar PnL per day (net of costs)
    equity: pd.Series             # capital + cumulative PnL
    returns: pd.Series            # daily return on capital
    trades: pd.DataFrame          # one row per completed round-trip
    total_costs: float = 0.0
    capital: float = field(default=CONFIG.capital)


def backtest_pair(
    price_a: pd.Series,
    price_b: pd.Series,
    betas: pd.Series,
    signals: pd.DataFrame,
    cost_bps: float | None = None,
    capital: float | None = None,
    pair: tuple[str, str] = ("A", "B"),
) -> BacktestResult:
    """Backtest a single pair over the index of ``signals``.

    ``betas`` is the (walk-forward) hedge ratio aligned to the trading index;
    ``signals`` must contain a ``position`` column (+1 long-spread / -1
    short-spread / 0 flat) and a ``zscore`` column for trade logging.
    """
    cost_bps = CONFIG.cost_bps if cost_bps is None else cost_bps
    capital = CONFIG.capital if capital is None else capital
    cost_rate = cost_bps / 1e4

    idx = signals.index
    a = price_a.reindex(idx)
    b = price_b.reindex(idx)
    beta = betas.reindex(idx).ffill()
    pos = signals["position"]
    z = signals["zscore"]

    daily_pnl = pd.Series(0.0, index=idx)
    trades: list[dict] = []
    total_costs = 0.0

    cur = 0                       # position held coming into the current day
    shares_a = shares_b = 0.0
    prev_a = prev_b = None
    entry: dict | None = None
    trade_pnl = 0.0               # accumulated PnL for the open trade

    for t in idx:
        at, bt, bet, want = a[t], b[t], beta[t], int(pos[t])

        # 1) PnL from holding yesterday's position into today.
        if cur != 0 and prev_a is not None:
            step = cur * (shares_a * (at - prev_a) - shares_b * (bt - prev_b))
            daily_pnl[t] += step
            trade_pnl += step

        # 2) Adjust position at today's close if the signal changed.
        if want != cur:
            # Close the existing position first.
            if cur != 0:
                cost = cost_rate * (shares_a * at + shares_b * bt)
                daily_pnl[t] -= cost
                trade_pnl -= cost
                total_costs += cost
                if entry is not None:
                    trades.append(
                        {
                            **entry,
                            "exit_date": t,
                            "exit_z": float(z[t]),
                            "exit_price_a": at,
                            "exit_price_b": bt,
                            "net_pnl": trade_pnl,
                            "holding_days": (t - entry["entry_date"]).days,
                        }
                    )
                entry = None
                trade_pnl = 0.0
                shares_a = shares_b = 0.0

            # Open a new position (unless flattening or beta not yet available).
            if want != 0 and not np.isnan(bet) and (at + bet * bt) > 0:
                gross = capital
                shares_a = gross / (at + bet * bt)
                shares_b = bet * shares_a
                cost = cost_rate * (shares_a * at + shares_b * bt)
                daily_pnl[t] -= cost
                total_costs += cost
                trade_pnl = -cost
                entry = {
                    "pair": f"{pair[0]}-{pair[1]}",
                    "direction": "long_spread" if want == 1 else "short_spread",
                    "entry_date": t,
                    "entry_z": float(z[t]),
                    "entry_price_a": at,
                    "entry_price_b": bt,
                    "beta": float(bet),
                }
                cur = want
            else:
                cur = 0

        prev_a, prev_b = at, bt

    equity = capital + daily_pnl.cumsum()
    returns = daily_pnl / capital

    return BacktestResult(
        pair=pair,
        daily_pnl=daily_pnl,
        equity=equity,
        returns=returns,
        trades=pd.DataFrame(trades),
        total_costs=total_costs,
        capital=capital,
    )


def backtest_portfolio(results: list[BacktestResult]) -> BacktestResult:
    """Aggregate per-pair results into an equal-capital portfolio.

    Each pair is allocated ``capital`` independently; the portfolio equity is the
    sum of daily PnL across pairs on ``capital * n_pairs`` of total capital.
    """
    if not results:
        raise ValueError("no pair results to aggregate")

    idx = results[0].daily_pnl.index
    total_capital = sum(r.capital for r in results)
    daily_pnl = pd.Series(0.0, index=idx)
    all_trades = []
    total_costs = 0.0
    for r in results:
        daily_pnl = daily_pnl.add(r.daily_pnl.reindex(idx).fillna(0.0), fill_value=0.0)
        total_costs += r.total_costs
        if not r.trades.empty:
            all_trades.append(r.trades)

    equity = total_capital + daily_pnl.cumsum()
    returns = daily_pnl / total_capital
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

    return BacktestResult(
        pair=("PORTFOLIO", ""),
        daily_pnl=daily_pnl,
        equity=equity,
        returns=returns,
        trades=trades,
        total_costs=total_costs,
        capital=total_capital,
    )
