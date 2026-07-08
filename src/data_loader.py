"""Price data loading with local caching.

Pulls daily adjusted-close prices from yfinance and caches them to a parquet
file so repeat runs (and the Streamlit dashboard) work offline. The cache key is
derived from the ticker set and date window, so changing any of those triggers a
fresh download.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import CONFIG, DATA_DIR


def _cache_path(tickers: list[str], start: str, end: str, cache_dir: Path) -> Path:
    key = "|".join(sorted(tickers)) + f"|{start}|{end}"
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    return cache_dir / f"prices_{digest}.parquet"


def load_prices(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    cache_dir: Path = DATA_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return a DataFrame of adjusted-close prices (index=date, columns=tickers).

    Results are cached to parquet keyed by (tickers, start, end). Tickers with
    insufficient history (any NaN after alignment) are dropped with a warning so
    the cointegration math never sees gaps.
    """
    tickers = list(tickers or CONFIG.tickers)
    start = start or CONFIG.start
    end = end or CONFIG.end
    cache_dir.mkdir(parents=True, exist_ok=True)

    path = _cache_path(tickers, start, end, cache_dir)
    if path.exists() and not force_refresh:
        return pd.read_parquet(path)

    import yfinance as yf  # imported lazily so tests never require the network

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,   # adjusted close accounts for splits/dividends
        progress=False,
        group_by="column",
    )

    # yfinance returns a column MultiIndex; pull the Close (already adjusted).
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:  # single ticker edge case
        prices = raw[["Close"]].copy()
        prices.columns = tickers

    prices = prices.reindex(columns=tickers)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()

    # Drop tickers missing data over the window rather than forward-filling
    # across gaps, which would corrupt the spread.
    complete = prices.dropna(axis=1, how="any")
    dropped = set(prices.columns) - set(complete.columns)
    if dropped:
        print(f"[data_loader] Dropped tickers with incomplete history: {sorted(dropped)}")

    complete.to_parquet(path)
    return complete


def split_formation_trading(
    prices: pd.DataFrame, formation_end: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split prices into (formation, trading) frames at ``formation_end``.

    Formation is used only for pair selection and hedge-ratio estimation; trading
    is the strictly-later out-of-sample window. The split is the primary guard
    against lookahead: ``screen_pairs`` must never see the trading frame.
    """
    formation_end = formation_end or CONFIG.formation_end
    cutoff = pd.Timestamp(formation_end)
    formation = prices.loc[prices.index < cutoff]
    trading = prices.loc[prices.index >= cutoff]
    return formation, trading
