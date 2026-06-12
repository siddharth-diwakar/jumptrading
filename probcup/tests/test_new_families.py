"""Tests for first-event, penalty, half-specific, differentiated corners."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from probcup.models import corners, first_event, penalty
from probcup.models.match_outcome import DixonColes


def _toy_model() -> DixonColes:
    """Tiny synthetic fit so half_specific_probs has params to read."""
    rng = np.random.default_rng(0)
    rows = []
    teams = ["A", "B", "C", "D"]
    for i in range(400):
        h, a = rng.choice(teams, 2, replace=False)
        rows.append({
            "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i * 2),
            "home_team": h, "away_team": a,
            "home_score": int(rng.poisson(1.3)),
            "away_score": int(rng.poisson(1.1)),
            "tournament": "Friendly", "neutral": True,
        })
    return DixonColes(time_decay=0.0).fit(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# First-event
# ---------------------------------------------------------------------------
def test_first_event_15min_lambda_2_7_matches_prd() -> None:
    # PRD §5.6 worked example: λ_total ≈ 2.7 → P(goal by 15') ≈ 36%
    p = first_event.p_goal_in_first(15, 1.35, 1.35)
    assert 0.34 <= p <= 0.39


def test_first_event_zero_minutes_is_zero() -> None:
    assert first_event.p_goal_in_first(0, 1.5, 1.0) == 0.0


def test_team_scores_first_shares_sum_to_p_any_goal() -> None:
    lh, la = 1.4, 0.9
    home = first_event.p_team_scores_first(lh, la, team="home")
    away = first_event.p_team_scores_first(lh, la, team="away")
    p_any = 1.0 - math.exp(-(lh + la))
    assert abs(home + away - p_any) < 1e-9


def test_stronger_attack_scores_first_more_often() -> None:
    home = first_event.p_team_scores_first(2.0, 0.5, team="home")
    away = first_event.p_team_scores_first(2.0, 0.5, team="away")
    assert home > away


# ---------------------------------------------------------------------------
# Penalty
# ---------------------------------------------------------------------------
def test_penalty_group_around_20_percent() -> None:
    p = penalty.p_at_least_one(stage="group")
    assert 0.18 <= p <= 0.22


def test_penalty_knockout_higher_than_group() -> None:
    assert penalty.p_at_least_one(stage="final") > penalty.p_at_least_one(stage="group")


# ---------------------------------------------------------------------------
# Half-specific (via Dixon-Coles)
# ---------------------------------------------------------------------------
def test_ht_tied_dominated_by_low_score_states() -> None:
    m = _toy_model()
    h = m.half_specific_probs("A", "C", neutral=True)
    # For a moderate match, P(HT tied) typically falls in [0.35, 0.50]
    # (PRD §5.8.3).
    assert 0.30 <= h["p_ht_tied"] <= 0.55


def test_team_scores_2h_increases_with_lambda() -> None:
    m = _toy_model()
    h_strong = m.half_specific_probs("A", "D", neutral=True)  # A strongest
    h_weak = m.half_specific_probs("D", "A", neutral=True)    # D weakest
    assert h_strong["p_home_scores_2h"] > h_weak["p_home_scores_2h"]


# ---------------------------------------------------------------------------
# Team-differentiated corners
# ---------------------------------------------------------------------------
def test_corners_higher_intensity_more_corners() -> None:
    low = corners.p_team_at_least(5, intensity_factor=0.7)
    hi = corners.p_team_at_least(5, intensity_factor=1.4)
    assert hi > low


def test_total_corners_uses_both_intensities() -> None:
    # Asymmetric should differ from baseline.
    base = corners.p_total_at_least(9)
    asym = corners.p_total_at_least(9, home_intensity=1.3, away_intensity=0.8)
    assert abs(asym - base) > 0.005


def test_default_intensity_is_baseline() -> None:
    a = corners.p_team_at_least(5)
    b = corners.p_team_at_least(5, intensity_factor=1.0)
    assert a == b
