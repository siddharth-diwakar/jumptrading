"""Unit tests for Dixon-Coles + decision helpers.

Focused on properties that must hold regardless of fitting noise. Real
accuracy is validated separately by probcup.eval.backtest.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from probcup.decision.blend import blend
from probcup.decision.devig import devig_multiplicative, devig_power
from probcup.decision.shrinkage import shrink
from probcup.eval.brier import brier, points_estimate
from probcup.models.match_outcome import DixonColes


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _synthetic_results(seed: int = 0, n_matches: int = 600) -> pd.DataFrame:
    """Synthetic dataset large enough to fit a tiny 4-team league.

    Teams A and B are stronger than C and D; A plays home more often.
    """
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D"]
    attack = {"A": 0.4, "B": 0.2, "C": -0.2, "D": -0.4}
    defense = {"A": 0.4, "B": 0.2, "C": -0.2, "D": -0.4}
    mu = 0.10
    gamma = 0.30

    rows = []
    for i in range(n_matches):
        h, a = rng.choice(teams, 2, replace=False)
        neutral = rng.random() < 0.30
        lh = np.exp(mu + attack[h] - defense[a] + (0.0 if neutral else gamma))
        la = np.exp(mu + attack[a] - defense[h])
        hg = int(rng.poisson(lh))
        ag = int(rng.poisson(la))
        rows.append({
            "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i * 3),
            "home_team": h,
            "away_team": a,
            "home_score": hg,
            "away_score": ag,
            "tournament": "Friendly",
            "neutral": neutral,
        })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fitted_model() -> DixonColes:
    df = _synthetic_results()
    return DixonColes(time_decay=0.0).fit(df, as_of=date(2025, 1, 1))


# ---------------------------------------------------------------------------
# Dixon-Coles model
# ---------------------------------------------------------------------------
def test_outcome_probs_sum_to_one(fitted_model: DixonColes) -> None:
    p = fitted_model.outcome_probs("A", "C", neutral=True)
    assert abs(p["p_home"] + p["p_draw"] + p["p_away"] - 1.0) < 1e-6


def test_joint_matrix_sums_to_one(fitted_model: DixonColes) -> None:
    lh, la = fitted_model.expected_goals("A", "B", neutral=True)
    j = fitted_model.joint_matrix(lh, la)
    assert abs(j.sum() - 1.0) < 1e-9


def test_stronger_team_more_likely_to_win(fitted_model: DixonColes) -> None:
    """A is stronger than D; A vs D at neutral should give P(A) > P(D)."""
    p = fitted_model.outcome_probs("A", "D", neutral=True)
    assert p["p_home"] > p["p_away"]


def test_home_advantage_increases_home_win_prob(fitted_model: DixonColes) -> None:
    p_neut = fitted_model.outcome_probs("B", "C", neutral=True)
    p_home = fitted_model.outcome_probs("B", "C", neutral=False)
    assert p_home["p_home"] > p_neut["p_home"]


def test_unknown_team_raises_clear_error(fitted_model: DixonColes) -> None:
    with pytest.raises(KeyError):
        fitted_model.outcome_probs("Nonexistent", "A")


def test_compound_btts_and_over25_is_in_valid_range(fitted_model: DixonColes) -> None:
    """P(A ∩ B) must lie in [max(0, P(A)+P(B)-1), min(P(A), P(B))]."""
    p = fitted_model.outcome_probs("A", "C", neutral=True)
    lo = max(0.0, p["p_btts"] + p["p_over_2_5"] - 1.0)
    hi = min(p["p_btts"], p["p_over_2_5"])
    assert lo - 1e-9 <= p["p_btts_and_over_2_5"] <= hi + 1e-9


def test_competition_factor_applies_when_known(fitted_model: DixonColes) -> None:
    # Inject a known factor and verify it scales λ.
    fitted_model.params.competition_factors["JuiceCup"] = 2.0
    lh1, la1 = fitted_model.expected_goals("A", "B", neutral=True)
    lh2, la2 = fitted_model.expected_goals(
        "A", "B", neutral=True, competition="JuiceCup"
    )
    assert abs(lh2 - 2.0 * lh1) < 1e-9
    assert abs(la2 - 2.0 * la1) < 1e-9


def test_competition_factor_falls_back_to_one_for_unknown(
    fitted_model: DixonColes,
) -> None:
    lh1, la1 = fitted_model.expected_goals("A", "B", neutral=True)
    lh2, la2 = fitted_model.expected_goals(
        "A", "B", neutral=True, competition="UnknownLeague"
    )
    assert lh1 == lh2 and la1 == la2


# ---------------------------------------------------------------------------
# Devig
# ---------------------------------------------------------------------------
def test_devig_multiplicative_sums_to_one() -> None:
    p = devig_multiplicative((2.10, 3.40, 3.80))
    assert abs(p.sum() - 1.0) < 1e-9


def test_devig_power_sums_to_one() -> None:
    p = devig_power((2.10, 3.40, 3.80))
    assert abs(p.sum() - 1.0) < 1e-6


def test_devig_rejects_invalid_odds() -> None:
    with pytest.raises(ValueError):
        devig_multiplicative((1.0, 2.0))


# ---------------------------------------------------------------------------
# Blend, shrinkage, Brier
# ---------------------------------------------------------------------------
def test_blend_with_zero_weight_returns_market() -> None:
    assert abs(blend(0.20, 0.70, 0.0) - 0.70) < 1e-9


def test_blend_with_full_weight_returns_model() -> None:
    assert abs(blend(0.20, 0.70, 1.0) - 0.20) < 1e-9


def test_blend_is_between_inputs() -> None:
    p = blend(0.20, 0.70, 0.4)
    assert 0.20 < p < 0.70


def test_shrink_to_zero_factor_collapses_to_half() -> None:
    assert shrink(0.85, factor=0.0) == 0.5


def test_shrink_to_one_factor_is_identity() -> None:
    assert shrink(0.85, factor=1.0) == 0.85


def test_brier_at_perfect_and_worst() -> None:
    assert brier(1.0, 1) == 0.0
    assert brier(0.0, 1) == 1.0


def test_points_estimate_matches_prd_formula() -> None:
    # crowd 0.25, you 0.10, group stage → (0.25 - 0.10) * 100 * 1 = +15
    assert abs(points_estimate(0.10, 0.25, 1.0) - 15.0) < 1e-9
    # final stage = 3x
    assert abs(points_estimate(0.10, 0.25, 3.0) - 45.0) < 1e-9
