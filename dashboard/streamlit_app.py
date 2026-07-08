"""Interactive spread / z-score viewer for the pairs-trading strategy.

Run from the project root:
    streamlit run dashboard/streamlit_app.py

Lets you pick any cointegrated pair, move the entry/exit/stop thresholds, and see
the spread, z-score, trade markers, and live-recomputed performance metrics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Make ``src`` importable when Streamlit launches this file directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import metrics  # noqa: E402
from src.backtest import backtest_pair  # noqa: E402
from src.cointegration import screen_pairs  # noqa: E402
from src.config import CONFIG  # noqa: E402
from src.data_loader import load_prices, split_formation_trading  # noqa: E402
from src.spread import compute_spread, rolling_hedge_ratios, rolling_zscore  # noqa: E402
from src.strategy import generate_signals  # noqa: E402

st.set_page_config(page_title="Pairs Trading Dashboard", layout="wide")


@st.cache_data(show_spinner="Loading prices ...")
def _load():
    prices = load_prices()
    formation, trading = split_formation_trading(prices)
    screening = screen_pairs(formation)
    return prices, formation, trading, screening


@st.cache_data(show_spinner="Computing spread / z-score ...")
def _pair_series(prices, a_sym, b_sym, formation_beta):
    a_full, b_full = prices[a_sym], prices[b_sym]
    _, trading = split_formation_trading(prices)
    tr_idx = trading.index
    betas_full = rolling_hedge_ratios(a_full, b_full).fillna(formation_beta)
    spread_full = compute_spread(a_full, b_full, betas_full)
    z_full = rolling_zscore(spread_full)
    return (
        a_full, b_full, betas_full,
        spread_full.reindex(tr_idx), z_full.reindex(tr_idx),
    )


prices, formation, trading, screening = _load()

st.title("Cointegration-Based Pairs Trading")
st.caption(
    f"Formation {formation.index.min().date()} → {formation.index.max().date()} "
    f"(pair selection) · Trading {trading.index.min().date()} → "
    f"{trading.index.max().date()} (out-of-sample backtest)"
)

# --- Sidebar controls ------------------------------------------------------
passed = screening[screening["passed"]].copy()
st.sidebar.header("Pair")
if passed.empty:
    st.sidebar.warning("No cointegrated pairs found.")
    pair_labels = [f"{r.asset_a}-{r.asset_b}" for r in screening.head(10).itertuples()]
    source = screening
else:
    pair_labels = [f"{r.asset_a}-{r.asset_b}" for r in passed.itertuples()]
    source = passed
choice = st.sidebar.selectbox("Cointegrated pair", pair_labels)
a_sym, b_sym = choice.split("-")
row = source[(source.asset_a == a_sym) & (source.asset_b == b_sym)].iloc[0]

st.sidebar.header("Thresholds")
entry_z = st.sidebar.slider("Entry |z|", 1.0, 3.0, float(CONFIG.entry_z), 0.1)
exit_z = st.sidebar.slider("Exit |z|", 0.0, 1.5, float(CONFIG.exit_z), 0.1)
stop_z = st.sidebar.slider("Stop |z|", 3.0, 5.0, float(CONFIG.stop_z), 0.1)

# --- Compute ---------------------------------------------------------------
a_full, b_full, betas_full, spread, zscore = _pair_series(
    prices, a_sym, b_sym, float(row["beta"])
)
signals = generate_signals(zscore, entry_z, exit_z, stop_z)
result = backtest_pair(a_full, b_full, betas_full, signals, pair=(a_sym, b_sym))
stats = metrics.summary(result.equity, result.returns, result.trades)

# --- Stat header -----------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("ADF p-value", f"{row['adf_pvalue']:.4f}")
c2.metric("Hedge ratio β", f"{row['beta']:.3f}")
c3.metric("Sharpe (net)", f"{stats['sharpe']:.2f}")
c4.metric("Total return", f"{stats['total_return']*100:.1f}%")

# --- Spread + z-score chart -----------------------------------------------
window = CONFIG.z_window
mean = spread.rolling(window, min_periods=window).mean()
std = spread.rolling(window, min_periods=window).std()

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                    subplot_titles=("Spread with ±2σ band", "Rolling z-score"))
fig.add_trace(go.Scatter(x=spread.index, y=mean + 2 * std, line=dict(width=0),
                         showlegend=False, hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=spread.index, y=mean - 2 * std, fill="tonexty",
                         fillcolor="rgba(31,119,180,0.12)", line=dict(width=0),
                         name="±2σ"), row=1, col=1)
fig.add_trace(go.Scatter(x=spread.index, y=spread, name="spread",
                         line=dict(color="#1f77b4")), row=1, col=1)
fig.add_trace(go.Scatter(x=mean.index, y=mean, name="rolling mean",
                         line=dict(color="#333", dash="dash")), row=1, col=1)

fig.add_trace(go.Scatter(x=zscore.index, y=zscore, name="z-score",
                         line=dict(color="#555")), row=2, col=1)
for lvl in (entry_z, -entry_z):
    fig.add_hline(y=lvl, line=dict(color="gray"), row=2, col=1)
for lvl in (exit_z, -exit_z):
    fig.add_hline(y=lvl, line=dict(color="lightgray", dash="dot"), row=2, col=1)
for lvl in (stop_z, -stop_z):
    fig.add_hline(y=lvl, line=dict(color="gray", dash="dash"), row=2, col=1)

for label, prefix, color, symbol in [("entry", "entry", "green", "triangle-up"),
                                      ("exit", "exit", "blue", "x"),
                                      ("stop", "stop", "red", "x")]:
    mask = signals["reason"].str.startswith(prefix)
    pts = signals.index[mask]
    fig.add_trace(go.Scatter(x=pts, y=zscore.reindex(pts), mode="markers",
                             name=label, marker=dict(color=color, size=10, symbol=symbol)),
                  row=2, col=1)

fig.update_layout(height=650, legend=dict(orientation="h"), margin=dict(t=40))
st.plotly_chart(fig, use_container_width=True)

# --- Metrics + trades ------------------------------------------------------
left, right = st.columns([1, 2])
with left:
    st.subheader("Metrics (net of costs)")
    st.dataframe(pd.Series(stats).rename("value").to_frame(), use_container_width=True)
with right:
    st.subheader("Trade log")
    if result.trades.empty:
        st.info("No trades at these thresholds.")
    else:
        st.dataframe(result.trades, use_container_width=True, height=280)

# --- Screening table -------------------------------------------------------
st.subheader("Cointegration screening (formation window)")
st.dataframe(
    screening.style.format({"alpha": "{:.3f}", "beta": "{:.3f}", "adf_stat": "{:.3f}",
                            "adf_pvalue": "{:.4f}", "return_corr": "{:.3f}"}),
    use_container_width=True, height=320,
)
