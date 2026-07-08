"""Cointegration screening: OLS hedge ratio, ADF test, Johansen cross-check.

The core statistical evidence for the strategy. Two price series are treated as
cointegrated when the residual of their OLS relationship is stationary (ADF
rejects the unit-root null). Everything here is computed on the *formation*
window only.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np

# ComplexWarning moved to np.exceptions in NumPy 2.0; fall back for 1.x.
_ComplexWarning = getattr(getattr(np, "exceptions", np), "ComplexWarning", Warning)
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from .config import CONFIG


@dataclass
class HedgeRatio:
    alpha: float
    beta: float
    resid: pd.Series


def estimate_hedge_ratio(a: pd.Series, b: pd.Series) -> HedgeRatio:
    """OLS regression ``a = alpha + beta * b + resid``.

    ``beta`` is the hedge ratio: how many units of B hedge one unit of A.
    """
    a, b = a.align(b, join="inner")
    x = sm.add_constant(b.values)
    model = sm.OLS(a.values, x).fit()
    alpha, beta = float(model.params[0]), float(model.params[1])
    resid = pd.Series(a.values - (alpha + beta * b.values), index=a.index)
    return HedgeRatio(alpha=alpha, beta=beta, resid=resid)


def adf_test(resid: pd.Series) -> tuple[float, float]:
    """Augmented Dickey-Fuller test on residuals.

    Returns ``(adf_stat, p_value)``. A low p-value rejects the unit-root null,
    i.e. the residual (spread) is stationary → the pair is cointegrated. The ADF
    stat is used for ranking (more negative = stronger mean reversion).
    """
    result = adfuller(resid.dropna().values, autolag="AIC")
    return float(result[0]), float(result[1])


def johansen_test(a: pd.Series, b: pd.Series) -> bool:
    """Johansen trace-test cross-check for at least one cointegrating relation.

    Unlike the Engle-Granger/ADF path, Johansen does not require picking which
    asset is the dependent variable. Returns True if the trace statistic for
    rank 0 exceeds the 95% critical value.
    """
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 20:
        return False
    try:
        with warnings.catch_warnings():
            # coint_johansen can emit ComplexWarning on near-singular inputs;
            # the real part is what we use, so the cast is intentional.
            warnings.simplefilter("ignore", _ComplexWarning)
            res = coint_johansen(df.values, det_order=0, k_ar_diff=1)
        # trace stat for r=0 vs 95% critical value (column index 1)
        return bool(res.lr1[0] > res.cvt[0, 1])
    except (np.linalg.LinAlgError, ValueError):
        return False


def screen_pairs(
    formation: pd.DataFrame,
    adf_pvalue: float | None = None,
    run_johansen: bool = True,
) -> pd.DataFrame:
    """Screen all ticker pairs on formation data for cointegration.

    Returns one row per candidate pair with the hedge ratio, ADF statistic and
    p-value, return correlation (secondary sanity filter), and a boolean
    ``passed`` flag. Sorted by ADF statistic (most negative / strongest first).
    """
    adf_pvalue = CONFIG.adf_pvalue if adf_pvalue is None else adf_pvalue
    tickers = list(formation.columns)
    returns = formation.pct_change().dropna()

    rows = []
    for a_sym, b_sym in itertools.combinations(tickers, 2):
        a, b = formation[a_sym], formation[b_sym]
        hr = estimate_hedge_ratio(a, b)
        adf_stat, pval = adf_test(hr.resid)
        corr = float(returns[a_sym].corr(returns[b_sym]))
        johansen = johansen_test(a, b) if run_johansen else False
        rows.append(
            {
                "asset_a": a_sym,
                "asset_b": b_sym,
                "alpha": hr.alpha,
                "beta": hr.beta,
                "adf_stat": adf_stat,
                "adf_pvalue": pval,
                "return_corr": corr,
                "johansen_coint": johansen,
                "passed": pval < adf_pvalue,
            }
        )

    result = pd.DataFrame(rows)
    # Rank by ADF strength (ascending stat = most negative = strongest reversion).
    return result.sort_values("adf_stat").reset_index(drop=True)


def select_top_pairs(screening: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
    """Return the top-N cointegrated pairs, ranked by ADF strength."""
    top_n = CONFIG.top_n_pairs if top_n is None else top_n
    passed = screening[screening["passed"]].copy()
    return passed.head(top_n).reset_index(drop=True)
