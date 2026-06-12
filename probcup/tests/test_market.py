"""Tests for the market-wiring pipeline.

We synthesize a fake The Odds API payload, run it through `parse_match` and
`build_market_probs`, and confirm the cache → lookup pipeline produces sane
probabilities and matches day1.py's match_id scheme.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from probcup.decision import market


def _fake_match_payload(*, home: str, away: str, kickoff: str) -> dict:
    return {
        "id": "x",
        "sport_key": "soccer_fifa_world_cup",
        "commence_time": kickoff,
        "home_team": home,
        "away_team": away,
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home, "price": 1.50},
                            {"name": "Draw", "price": 4.20},
                            {"name": away, "price": 7.50},
                        ],
                    },
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": "Over", "point": 2.5, "price": 1.90},
                            {"name": "Under", "point": 2.5, "price": 2.00},
                            {"name": "Over", "point": 3.5, "price": 3.10},
                            {"name": "Under", "point": 3.5, "price": 1.40},
                        ],
                    },
                    {
                        "key": "btts",
                        "outcomes": [
                            {"name": "Yes", "price": 1.85},
                            {"name": "No", "price": 2.05},
                        ],
                    },
                ],
            }
        ],
    }


def test_parse_match_devigs_h2h_to_sum_one() -> None:
    p = market.parse_match(
        _fake_match_payload(home="Mexico", away="South Africa", kickoff="2026-06-11T00:00:00Z")
    )
    assert "1x2:home" in p and "1x2:draw" in p and "1x2:away" in p
    s = p["1x2:home"] + p["1x2:draw"] + p["1x2:away"]
    assert abs(s - 1.0) < 1e-9


def test_parse_match_devigs_totals_2_5() -> None:
    p = market.parse_match(
        _fake_match_payload(home="A", away="B", kickoff="2026-06-11T00:00:00Z")
    )
    # totals over 1.90 vs under 2.00 → over_p ≈ 0.51
    assert 0.48 < p["totals:over_2_5"] < 0.55


def test_parse_match_devigs_btts() -> None:
    p = market.parse_match(
        _fake_match_payload(home="A", away="B", kickoff="2026-06-11T00:00:00Z")
    )
    # 1.85 vs 2.05 → btts_yes_p ≈ 0.53
    assert 0.51 < p["btts:yes"] < 0.56


def test_parse_match_returns_empty_for_missing_bookmaker() -> None:
    payload = _fake_match_payload(home="A", away="B", kickoff="2026-06-11T00:00:00Z")
    payload["bookmakers"] = []
    assert market.parse_match(payload) == {}


def test_build_market_probs_uses_match_id_schema() -> None:
    payloads = [
        _fake_match_payload(
            home="Mexico", away="South Africa", kickoff="2026-06-11T00:00:00Z"
        )
    ]
    probs = market.build_market_probs(api_data=payloads)
    # Match the day1.py / fixtures.py format.
    key_prefix = "WC2026-20260611-Mexico-SouthAfrica"
    keys_for_match = [k for k in probs if k.startswith(key_prefix)]
    assert any(k.endswith("|1x2:home") for k in keys_for_match)
    assert any(k.endswith("|totals:over_2_5") for k in keys_for_match)


def test_market_p_for_returns_none_when_uncached() -> None:
    assert market.market_p_for("nope", "1x2", "home", cache={}) is None


def test_market_p_for_returns_value_when_cached() -> None:
    cache = {"WC2026-20260611-A-B|1x2:home": 0.42}
    assert market.market_p_for("WC2026-20260611-A-B", "1x2", "home", cache=cache) == 0.42


def test_load_cached_probs_empty_when_no_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(market, "MARKET_PROBS_PATH", tmp_path / "missing.json")
    assert market.load_cached_probs() == {}
