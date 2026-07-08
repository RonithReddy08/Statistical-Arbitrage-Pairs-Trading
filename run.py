"""CLI entry point. Runs the full pairs-trading study.

Usage:
    python run.py            # use cached data if present
    python run.py --refresh  # force a fresh yfinance download
"""
from __future__ import annotations

import argparse

from src.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Cointegration pairs-trading backtest")
    parser.add_argument("--refresh", action="store_true",
                        help="force re-download of price data from yfinance")
    args = parser.parse_args()
    run_pipeline(force_refresh=args.refresh)


if __name__ == "__main__":
    main()
