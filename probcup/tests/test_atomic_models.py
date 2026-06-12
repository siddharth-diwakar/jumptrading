"""Tests for atomic count models (corners, cards, offsides).

Sanity-only — the math is straight Poisson but the headline claim from PRD
§5.3 (P(offsides ≥ 2) ≈ 0.54 at λ = 1.8) deserves a regression test.
"""

from __future__ import annotations

import math

from probcup.models import cards, corners, offsides
from probcup.models._poisson import p_a_greater_b, p_at_least, p_at_most


# ---------------------------------------------------------------------------
# Poisson helpers
# ---------------------------------------------------------------------------
def test_p_at_least_zero_is_one() -> None:
    assert p_at_least(2.5, 0) == 1.0


def test_p_at_least_matches_closed_form_for_lambda_1_8() -> None:
    # P(X ≥ 2) = 1 − e^(−λ)(1 + λ) for λ=1.8 → 0.5372
    lam = 1.8
    expected = 1.0 - math.exp(-lam) * (1.0 + lam)
    assert abs(p_at_least(lam, 2) - expected) < 1e-9


def test_p_at_most_compl_with_p_at_least() -> None:
    lam = 3.2
    for k in range(0, 8):
        assert abs(p_at_most(lam, k) + p_at_least(lam, k + 1) - 1.0) < 1e-9


def test_p_a_greater_b_symmetric_at_equal_rates() -> None:
    # If λ_a = λ_b then P(A > B) = (1 − P(tie)) / 2 ≈ a bit under 0.5
    p = p_a_greater_b(1.5, 1.5)
    assert 0.30 <= p <= 0.50


# ---------------------------------------------------------------------------
# Offsides — PRD §5.3 claim regression
# ---------------------------------------------------------------------------
def test_offsides_default_p2plus_around_54_percent() -> None:
    p = offsides.p_team_at_least(2)
    assert 0.52 <= p <= 0.56


def test_offsides_more_likely_at_higher_lambda() -> None:
    low = offsides.p_team_at_least(2, base=1.0)
    hi = offsides.p_team_at_least(2, base=2.5)
    assert hi > low


# ---------------------------------------------------------------------------
# Cards — PRD §5.8.5 claim regression
# ---------------------------------------------------------------------------
def test_cards_default_p_4plus_group_around_57_percent() -> None:
    # PRD §5.8.5: λ ≈ 4 → P(≥4) ≈ 0.57.
    p = cards.p_match_at_least(4, stage="group")
    assert 0.55 <= p <= 0.60


def test_cards_knockout_has_higher_card_baseline() -> None:
    g = cards.p_match_at_least(4, stage="group")
    k = cards.p_match_at_least(4, stage="final")
    assert k > g


def test_cards_2h_has_more_mass_than_1h() -> None:
    p1 = cards.p_half_at_least(2, half="1h")
    p2 = cards.p_half_at_least(2, half="2h")
    assert p2 > p1


# ---------------------------------------------------------------------------
# Corners
# ---------------------------------------------------------------------------
def test_corners_total_lambda_consistent_across_halves() -> None:
    # λ_team_ht + λ_team_2h must equal λ_team_full to within rounding.
    full = corners.lambda_team("full")
    ht = corners.lambda_team("ht")
    h2 = corners.lambda_team("2h")
    assert abs((ht + h2) - full) < 1e-9


def test_corners_default_p_total_9plus_above_50() -> None:
    # λ_total = 10 → P(≥9) ≈ 0.67. Big edge against casuals at 50%.
    p = corners.p_total_at_least(9)
    assert p > 0.60


def test_corners_a_more_than_b_at_equal_rates_is_under_half() -> None:
    # Skellam: P(A > B) when λ_a = λ_b is < 0.5 by half the tie mass.
    p = corners.p_a_more_than_b(half="ht")
    assert 0.30 <= p <= 0.50
