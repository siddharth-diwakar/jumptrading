"""Tests for the player-prop model."""

from __future__ import annotations

import math

import pytest

from probcup.models.player_props import (
    MINIMUM_EXPECTED_MINUTES,
    PropQuery,
    expected_lambda,
    prop_probability,
)


def _q(**overrides) -> PropQuery:
    defaults = dict(
        player="Test Player",
        stat="shots",
        per_90=3.0,
        expected_minutes=80.0,
        threshold=2,
        matchup_factor=1.0,
        international_form_factor=1.0,
    )
    defaults.update(overrides)
    return PropQuery(**defaults)


def test_skip_rule_returns_none_under_45_minutes() -> None:
    assert prop_probability(_q(expected_minutes=44.9)) is None


def test_skip_rule_admits_at_45_minutes() -> None:
    assert prop_probability(_q(expected_minutes=45.0)) is not None


def test_lambda_scales_linearly_with_minutes() -> None:
    a = expected_lambda(_q(expected_minutes=45.0))
    b = expected_lambda(_q(expected_minutes=90.0))
    assert abs(b - 2 * a) < 1e-9


def test_lambda_zero_at_zero_per_90() -> None:
    assert expected_lambda(_q(per_90=0.0)) == 0.0


def test_threshold_zero_is_certain() -> None:
    assert prop_probability(_q(threshold=0)) == 1.0


def test_higher_per_90_gives_higher_prob() -> None:
    lo = prop_probability(_q(per_90=1.0))
    hi = prop_probability(_q(per_90=4.0))
    assert hi is not None and lo is not None
    assert hi > lo


def test_matchup_factor_scales_lambda() -> None:
    base = expected_lambda(_q(matchup_factor=1.0))
    soft = expected_lambda(_q(matchup_factor=1.3))
    tough = expected_lambda(_q(matchup_factor=0.7))
    assert abs(soft - 1.3 * base) < 1e-9
    assert abs(tough - 0.7 * base) < 1e-9


def test_international_form_discount_applies() -> None:
    raw = expected_lambda(_q(international_form_factor=1.0))
    discounted = expected_lambda(_q(international_form_factor=0.85))
    assert abs(discounted - 0.85 * raw) < 1e-9


def test_messi_like_3_shots_example() -> None:
    # A 3.5-shots-per-90 forward playing the full 90 in a balanced matchup,
    # discounted to international form 0.85 → λ ≈ 2.975 → P(≥3) ≈ 0.57.
    q = _q(per_90=3.5, expected_minutes=90.0, threshold=3, international_form_factor=0.85)
    p = prop_probability(q)
    assert p is not None
    assert 0.55 <= p <= 0.60
