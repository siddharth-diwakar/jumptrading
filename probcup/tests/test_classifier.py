"""Comprehensive classifier tests — every question pattern seen on the live
platform plus PRD-named families."""

from __future__ import annotations

import pytest

from probcup.sportspredict.classifier import (
    ClassifiedQuestion,
    classify,
    normalize_team,
)

HOME = "South Korea"
AWAY = "Czech Republic"


def _c(q: str, home: str = HOME, away: str = AWAY) -> ClassifiedQuestion:
    return classify(q, home_team=home, away_team=away)


# ---------------------------------------------------------------------------
# Team normalisation
# ---------------------------------------------------------------------------
def test_normalize_czechia() -> None:
    assert normalize_team("Czechia") == "Czech Republic"


def test_normalize_passes_through_canonical() -> None:
    assert normalize_team("Brazil") == "Brazil"


# ---------------------------------------------------------------------------
# 1X2
# ---------------------------------------------------------------------------
def test_home_win() -> None:
    r = _c("Will South Korea win the match?")
    assert r.family == "1x2" and r.side == "home" and r.handler == "model"


def test_away_win() -> None:
    r = _c("Will Czech Republic win the match?")
    assert r.family == "1x2" and r.side == "away"


def test_away_win_via_alias() -> None:
    # Platform uses "Czechia"; classifier should match against "Czech Republic"
    r = _c("Will Czechia win the match?")
    assert r.family == "1x2" and r.side == "away"


# ---------------------------------------------------------------------------
# HT tied
# ---------------------------------------------------------------------------
def test_ht_tied_canonical_phrasing() -> None:
    r = _c("At halftime, will the match be tied?")
    assert r.family == "ht_state" and r.side == "tied"


def test_ht_tied_alt_phrasing() -> None:
    r = _c("Will the match be tied at halftime?")
    assert r.family == "ht_state" and r.side == "tied"


# ---------------------------------------------------------------------------
# Compound
# ---------------------------------------------------------------------------
def test_btts_and_over_2_5() -> None:
    r = _c("Will both teams score AND the match have 3 or more total goals?")
    assert r.family == "compound" and r.side == "btts_and_over_2_5"
    assert r.handler == "model"


def test_btts_only_full_match() -> None:
    r = _c("Will both teams to score in the match?")
    assert r.family == "btts" and r.side == "yes"


# ---------------------------------------------------------------------------
# Totals — over / under
# ---------------------------------------------------------------------------
def test_totals_over_2_5() -> None:
    r = _c("Will the match have 3 or more total goals?")
    assert r.family == "totals" and r.side == "over_2_5"
    assert r.handler == "model"


def test_totals_under_2_5_priced() -> None:
    r = _c("Will the match have 2 or fewer total goals?")
    assert r.family == "totals" and r.side == "under_2_5" and r.handler == "model"


def test_totals_over_3_5_marked_skip() -> None:
    r = _c("Will the match have 4 or more total goals?")
    assert r.family == "totals" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Offsides
# ---------------------------------------------------------------------------
def test_offsides_2plus_home() -> None:
    r = _c("Will South Korea be caught offside 2 or more times?")
    assert r.family == "offsides_2plus" and r.side == "home"
    assert r.payload["threshold"] == 2


def test_offsides_2plus_away_via_alias() -> None:
    r = _c("Will Czechia be caught offside 2 or more times?")
    assert r.family == "offsides_2plus" and r.side == "away"


# ---------------------------------------------------------------------------
# Half-team scores
# ---------------------------------------------------------------------------
def test_team_scores_in_2h_home() -> None:
    r = _c("Will South Korea score in the second half?")
    assert r.family == "half_team" and r.side == "home_2h"


def test_team_scores_in_2h_away_alias() -> None:
    r = _c("Will Czechia score in the second half?")
    assert r.family == "half_team" and r.side == "away_2h"


# ---------------------------------------------------------------------------
# Penalty
# ---------------------------------------------------------------------------
def test_penalty_awarded() -> None:
    r = _c("Will a penalty kick be awarded in the match?")
    assert r.family == "penalty" and r.side == "yes"
    assert r.handler == "model"


def test_penalty_or_red_card_skipped() -> None:
    r = _c("Will a penalty kick be awarded OR a red card be shown?")
    assert r.family == "compound" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Cards — match total + 2H total + team-half + comparative
# ---------------------------------------------------------------------------
def test_cards_match_4plus() -> None:
    r = _c("Will there be 4 or more total cards shown?")
    assert r.family == "cards_match" and r.side == "4plus"
    assert r.payload["threshold"] == 4


def test_cards_half_2plus_2h() -> None:
    r = _c("Will there be 2 or more total cards shown in the second half?")
    assert r.family == "cards_half" and r.side == "2h_2plus"


def test_cards_team_2h_skipped() -> None:
    r = _c(
        "Will Switzerland receive at least 1 card in the second half?",
        home="Qatar", away="Switzerland",
    )
    assert r.family == "cards_half" and r.handler == "skip"


def test_cards_comparative_skipped() -> None:
    r = _c(
        "Will Brazil receive more cards than Morocco?",
        home="Brazil", away="Morocco",
    )
    assert r.family == "cards_match" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Corners
# ---------------------------------------------------------------------------
def test_corners_ht_comparative_home_more() -> None:
    r = _c("At halftime, will South Korea have more corner kicks than Czechia?")
    assert r.family == "corners_ht_comparative" and r.side == "home_more"


def test_corners_ht_comparative_away_more() -> None:
    r = _c("At halftime, will Czechia have more corner kicks than South Korea?")
    assert r.family == "corners_ht_comparative" and r.side == "away_more"


def test_corners_2h_comparative_priced() -> None:
    r = _c(
        "In the second half, will Haiti have more corner kicks than Scotland?",
        home="Haiti", away="Scotland",
    )
    assert r.family == "corners_ht_comparative" and r.handler == "model"
    assert r.payload["half"] == "2h"


def test_corners_full_match_comparative_priced() -> None:
    r = _c(
        "Will Paraguay finish with more corner kicks than United States?",
        home="United States", away="Paraguay",
    )
    assert r.family == "corners_ht_comparative" and r.handler == "model"
    assert r.payload["half"] == "full"


def test_corners_per_team_count_skipped() -> None:
    r = _c(
        "Will Morocco have 5 or more corner kicks?",
        home="Brazil", away="Morocco",
    )
    assert r.family == "corners_ht" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Shots on target
# ---------------------------------------------------------------------------
def test_sot_comparative_2h_home() -> None:
    r = _c("Will South Korea have more shots on target than Czechia in the second half?")
    assert r.family == "sot_comparative" and r.side == "home_more_2h"


def test_sot_per_team_priced() -> None:
    r = _c(
        "Will Qatar have 2 or more shots on target?",
        home="Qatar", away="Switzerland",
    )
    assert r.family == "sot_comparative" and r.handler == "model"
    assert r.payload["threshold"] == 2


def test_sot_total_2h_skipped() -> None:
    r = _c("Will there be 4 or more total shots on target in the second half?")
    assert r.family == "sot_comparative" and r.handler == "skip"


def test_both_teams_sot_ht_skipped() -> None:
    r = _c(
        "At halftime, will both teams have at least 1 shot on target?",
        home="Qatar", away="Switzerland",
    )
    assert r.family == "other" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Player props
# ---------------------------------------------------------------------------
def test_player_prop_shot_on_target() -> None:
    r = _c("Will Edin Džeko have at least 1 shot on target?",
           home="Canada", away="Bosnia and Herzegovina")
    assert r.family == "player_prop" and r.handler == "manual"
    assert r.payload["player"] == "Edin Džeko"
    assert r.payload["stat"] == "shots_on_target"


def test_player_prop_goal() -> None:
    r = _c("Will Jonathan David score a goal (excluding own goals)?",
           home="Canada", away="Bosnia and Herzegovina")
    assert r.family == "player_prop" and r.payload["stat"] == "goals"


# ---------------------------------------------------------------------------
# Score-first-goal-of-2H + dual compound
# ---------------------------------------------------------------------------
def test_team_scores_first_2h_skipped() -> None:
    r = _c("Will Morocco score the first goal of the second half?",
           home="Brazil", away="Morocco")
    assert r.family == "first_event" and r.handler == "skip"


def test_dual_compound_first_and_2h_skipped() -> None:
    r = _c(
        "Will United States score the first goal of the game and Paraguay score in the second half?",
        home="United States", away="Paraguay",
    )
    assert r.family == "compound" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Fouls
# ---------------------------------------------------------------------------
def test_fouls_comparative_skipped() -> None:
    r = _c(
        "Will Morocco commit more fouls than Brazil?",
        home="Brazil", away="Morocco",
    )
    assert r.family == "other" and r.handler == "skip"


# ---------------------------------------------------------------------------
# Abstain fallback
# ---------------------------------------------------------------------------
def test_unclassified_abstains() -> None:
    r = _c("Will the referee blow a whistle?")
    assert r.handler == "abstain" and r.family == "unclassified"


def test_abstain_on_garbage() -> None:
    r = _c("xyzzy?")
    assert r.handler == "abstain"


# ---------------------------------------------------------------------------
# Goals scored 2H comparative
# ---------------------------------------------------------------------------
def test_goals_2h_comparative_skipped() -> None:
    r = _c(
        "Will Brazil score more goals than Morocco in the second half?",
        home="Brazil", away="Morocco",
    )
    assert r.handler == "skip"
