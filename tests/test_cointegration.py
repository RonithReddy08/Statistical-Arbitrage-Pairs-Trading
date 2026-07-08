"""The cointegration screen must accept true pairs and reject spurious ones."""
from __future__ import annotations

from src.cointegration import (
    adf_test,
    estimate_hedge_ratio,
    screen_pairs,
    select_top_pairs,
)
from tests.conftest import TRUE_BETA


def test_hedge_ratio_recovers_true_beta(cointegrated_pair):
    a, b = cointegrated_pair
    hr = estimate_hedge_ratio(a, b)
    assert abs(hr.beta - TRUE_BETA) < 0.05
    assert len(hr.resid) == len(a)


def test_adf_rejects_unit_root_for_cointegrated_pair(cointegrated_pair):
    a, b = cointegrated_pair
    hr = estimate_hedge_ratio(a, b)
    stat, pval = adf_test(hr.resid)
    # Residual is stationary → ADF should strongly reject the unit-root null.
    assert pval < 0.05
    assert stat < 0


def test_adf_fails_to_reject_for_independent_random_walks(independent_random_walks):
    a, b = independent_random_walks
    hr = estimate_hedge_ratio(a, b)
    _, pval = adf_test(hr.resid)
    # Spread of two independent random walks drifts → cannot reject unit root.
    assert pval > 0.05


def test_screen_pairs_flags_cointegrated_and_ranks(cointegrated_pair, independent_random_walks):
    import pandas as pd

    a_c, b_c = cointegrated_pair
    _, b_rw = independent_random_walks
    # Frame with one cointegrated pair (A_c,B_c) and noise columns.
    df = pd.concat(
        [a_c.rename("COINT_A"), b_c.rename("COINT_B"), b_rw.rename("RW")], axis=1
    ).dropna()
    result = screen_pairs(df, run_johansen=False)

    row = result[(result.asset_a == "COINT_A") & (result.asset_b == "COINT_B")]
    assert not row.empty
    assert bool(row.iloc[0]["passed"]) is True
    # Ranking is ascending by adf_stat (strongest first).
    assert result["adf_stat"].is_monotonic_increasing


def test_select_top_pairs_only_returns_passed(cointegrated_pair, independent_random_walks):
    import pandas as pd

    a_c, b_c = cointegrated_pair
    a_rw, b_rw = independent_random_walks
    df = pd.concat(
        [a_c.rename("CA"), b_c.rename("CB"), a_rw.rename("RA"), b_rw.rename("RB")],
        axis=1,
    ).dropna()
    result = screen_pairs(df, run_johansen=False)
    top = select_top_pairs(result, top_n=10)
    assert top["passed"].all()
