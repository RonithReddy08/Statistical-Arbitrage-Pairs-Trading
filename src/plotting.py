"""Matplotlib figure generation for reports and the README.

All figures are saved as PNGs into ``images/``. Uses the non-interactive Agg
backend so the pipeline can render headless.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import CONFIG, IMAGES_DIR  # noqa: E402

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


def _markers(signals: pd.DataFrame, reason_prefix: str) -> pd.DatetimeIndex:
    mask = signals["reason"].str.startswith(reason_prefix)
    return signals.index[mask]


def plot_spread_and_zscore(
    pair: tuple[str, str],
    spread: pd.Series,
    zscore: pd.Series,
    signals: pd.DataFrame,
    out_dir: Path = IMAGES_DIR,
) -> Path:
    """Two-panel: spread with rolling mean/±2σ bands, and z-score with thresholds.

    Entry points are marked with triangles, exits/stops with x's.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = pair
    window = CONFIG.z_window
    mean = spread.rolling(window, min_periods=window).mean()
    std = spread.rolling(window, min_periods=window).std()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax1.plot(spread.index, spread, color="#1f77b4", lw=1.0, label="spread")
    ax1.plot(mean.index, mean, color="#333333", lw=1.0, ls="--", label="rolling mean")
    ax1.fill_between(mean.index, mean - 2 * std, mean + 2 * std, color="#1f77b4",
                     alpha=0.12, label="±2σ band")
    ax1.set_title(f"Spread & Z-Score — {a} vs {b} (trading window, out-of-sample)")
    ax1.set_ylabel("spread ($)")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(zscore.index, zscore, color="#555555", lw=1.0, label="z-score")
    for level, style in [(CONFIG.entry_z, "-"), (-CONFIG.entry_z, "-"),
                         (CONFIG.exit_z, ":"), (-CONFIG.exit_z, ":"),
                         (CONFIG.stop_z, "--"), (-CONFIG.stop_z, "--")]:
        ax2.axhline(level, color="#aaaaaa", ls=style, lw=0.8)
    ax2.axhline(0, color="black", lw=0.6)

    entries = _markers(signals, "entry")
    exits = _markers(signals, "exit")
    stops = _markers(signals, "stop")
    ax2.scatter(entries, zscore.reindex(entries), marker="^", color="green",
                s=60, zorder=5, label="entry")
    ax2.scatter(exits, zscore.reindex(exits), marker="x", color="blue",
                s=60, zorder=5, label="exit")
    ax2.scatter(stops, zscore.reindex(stops), marker="x", color="red",
                s=70, zorder=5, label="stop")
    ax2.set_ylabel("z-score")
    ax2.set_xlabel("date")
    ax2.legend(loc="upper left", fontsize=8, ncol=4)

    fig.tight_layout()
    path = out_dir / f"spread_zscore_{a}_{b}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_equity_vs_baseline(
    strategy_equity: pd.Series,
    baseline_equity: pd.Series,
    out_dir: Path = IMAGES_DIR,
) -> Path:
    """Portfolio equity: cointegration strategy vs naive correlation baseline."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    norm = lambda s: s / s.iloc[0] * 100  # noqa: E731
    ax.plot(strategy_equity.index, norm(strategy_equity), color="#2ca02c", lw=1.6,
            label="Cointegration strategy")
    ax.plot(baseline_equity.index, norm(baseline_equity), color="#d62728", lw=1.3,
            ls="--", label="Naive correlation baseline")
    ax.axhline(100, color="black", lw=0.6)
    ax.set_title("Portfolio Equity (net of costs) — Cointegration vs Naive Baseline")
    ax.set_ylabel("equity (indexed to 100)")
    ax.set_xlabel("date")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = out_dir / "equity_vs_baseline.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_drawdown(equity: pd.Series, out_dir: Path = IMAGES_DIR) -> Path:
    """Underwater (drawdown) curve for the strategy portfolio."""
    out_dir.mkdir(parents=True, exist_ok=True)
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max * 100
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.fill_between(dd.index, dd, 0, color="#d62728", alpha=0.4)
    ax.plot(dd.index, dd, color="#d62728", lw=1.0)
    ax.set_title("Strategy Drawdown (underwater curve)")
    ax.set_ylabel("drawdown (%)")
    ax.set_xlabel("date")
    fig.tight_layout()
    path = out_dir / "drawdown.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sensitivity(sensitivity: pd.DataFrame, out_dir: Path = IMAGES_DIR) -> Path:
    """Bar chart of Sharpe / total return across entry-z thresholds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = sensitivity["entry_z"].astype(str)
    ax1.bar([i - 0.2 for i in range(len(x))], sensitivity["sharpe"], width=0.4,
            color="#1f77b4", label="Sharpe")
    ax1.set_ylabel("Sharpe", color="#1f77b4")
    ax1.set_xticks(range(len(x)))
    ax1.set_xticklabels(x)
    ax1.set_xlabel("entry z-score threshold")

    ax2 = ax1.twinx()
    ax2.bar([i + 0.2 for i in range(len(x))], sensitivity["total_return"] * 100,
            width=0.4, color="#ff7f0e", label="Total return %")
    ax2.set_ylabel("total return (%)", color="#ff7f0e")
    ax1.set_title("Sensitivity to Entry Threshold")
    fig.tight_layout()
    path = out_dir / "sensitivity.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_walkforward_equity(
    stitched_equity: pd.Series, folds, out_dir: Path = IMAGES_DIR
) -> Path:
    """Continuous stitched out-of-sample equity, with fold boundaries marked."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(stitched_equity.index, stitched_equity * 100, color="#2ca02c", lw=1.6,
            label="Walk-forward OOS equity")
    ax.axhline(100, color="black", lw=0.6)
    for f in folds:
        ax.axvline(f.formation_end, color="#cccccc", ls=":", lw=0.8)
    ax.set_title("Walk-Forward Out-of-Sample Equity (pairs re-selected each fold, net of costs)")
    ax.set_ylabel("equity (indexed to 100)")
    ax.set_xlabel("date")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = out_dir / "walkforward_equity.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pair_persistence(
    persistence: pd.DataFrame, n_folds: int, top: int = 12, out_dir: Path = IMAGES_DIR
) -> Path:
    """Bar chart: how many folds each pair re-qualified as cointegrated."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if persistence.empty:
        ax.text(0.5, 0.5, "No cointegrated pairs in any fold", ha="center")
    else:
        data = persistence.head(top).iloc[::-1]
        colors = ["#2ca02c" if c >= n_folds / 2 else "#7fb3d5"
                  for c in data["n_folds_passed"]]
        ax.barh(data["pair"], data["n_folds_passed"], color=colors)
        ax.axvline(n_folds, color="#999999", ls="--", lw=0.8,
                   label=f"max = {n_folds} folds")
        ax.set_xlabel("number of folds passed (cointegrated)")
        ax.set_title("Pair Persistence Across Walk-Forward Folds")
        ax.legend(loc="lower right")
    fig.tight_layout()
    path = out_dir / "pair_persistence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_screening_scatter(screening: pd.DataFrame, out_dir: Path = IMAGES_DIR) -> Path:
    """Scatter of ADF stat vs return correlation, passed pairs highlighted."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    passed = screening[screening["passed"]]
    failed = screening[~screening["passed"]]
    ax.scatter(failed["return_corr"], failed["adf_stat"], color="#bbbbbb",
               s=40, label="not cointegrated", alpha=0.7)
    ax.scatter(passed["return_corr"], passed["adf_stat"], color="#2ca02c",
               s=70, label="cointegrated (p<0.05)", edgecolor="black")
    for _, row in passed.iterrows():
        ax.annotate(f"{row['asset_a']}-{row['asset_b']}",
                    (row["return_corr"], row["adf_stat"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("return correlation (formation)")
    ax.set_ylabel("ADF statistic (more negative = stronger)")
    ax.set_title("Cointegration Screening — ADF Strength vs Correlation")
    ax.legend(loc="upper right")
    fig.tight_layout()
    path = out_dir / "screening_scatter.png"
    fig.savefig(path)
    plt.close(fig)
    return path
