"""Map bookmaker odds into per-question market probabilities.

Pipeline:
    The Odds API JSON (or cached file)
        → for each match: devig h2h + totals + btts markets
        → market_probs[(match_id, family, side)] = fair P(YES)

Storage:
    data/processed/market_probs.json   (the cache that recommend.py reads)

The cache decouples recommendation reads from live API calls — refresh
explicitly via `python -m probcup.decision.market refresh` or the CLI in
probcup/eval/refresh.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from probcup.decision.devig import devig_multiplicative
from probcup.ingest.odds import RAW_DIR as ODDS_RAW_DIR
from probcup.ingest.odds import fetch_world_cup_odds

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MARKET_PROBS_PATH = PROCESSED_DIR / "market_probs.json"


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "" for c in s)


def _match_id(date_iso: str, home: str, away: str) -> str:
    # Mirror fixtures.py
    d = date_iso[:10].replace("-", "")
    return f"WC2026-{d}-{_slug(home)}-{_slug(away)}"


def parse_match(api_match: dict[str, Any], bookmaker: str = "pinnacle") -> dict[str, float]:
    """Devig one match's payload into per-(family, side) market probs.

    Returns {} when the bookmaker isn't quoted or markets aren't present.
    Caller is responsible for filtering against the matches table.
    """
    books = {b["key"]: b for b in api_match.get("bookmakers", [])}
    book = books.get(bookmaker)
    if book is None:
        return {}

    markets = {m["key"]: m for m in book.get("markets", [])}
    out: dict[str, float] = {}

    # h2h — 3-way market with home/draw/away outcomes.
    h2h = markets.get("h2h")
    if h2h is not None:
        prices = {o["name"]: float(o["price"]) for o in h2h.get("outcomes", [])}
        home_name = api_match["home_team"]
        away_name = api_match["away_team"]
        if home_name in prices and away_name in prices and "Draw" in prices:
            home_p, draw_p, away_p = devig_multiplicative(
                (prices[home_name], prices["Draw"], prices[away_name])
            )
            out["1x2:home"] = float(home_p)
            out["1x2:draw"] = float(draw_p)
            out["1x2:away"] = float(away_p)

    # totals — over/under across multiple lines; we want 2.5 specifically.
    totals = markets.get("totals")
    if totals is not None:
        for o in totals.get("outcomes", []):
            if abs(float(o.get("point", 0.0)) - 2.5) < 1e-6 and o["name"] == "Over":
                over_price = float(o["price"])
                # Find the matching Under.
                under_price = next(
                    (
                        float(x["price"])
                        for x in totals["outcomes"]
                        if x["name"] == "Under" and abs(float(x.get("point", 0.0)) - 2.5) < 1e-6
                    ),
                    None,
                )
                if under_price is not None:
                    over_p, _under_p = devig_multiplicative((over_price, under_price))
                    out["totals:over_2_5"] = float(over_p)

    # btts — Yes/No two-way market.
    btts = markets.get("btts")
    if btts is not None:
        prices = {o["name"]: float(o["price"]) for o in btts.get("outcomes", [])}
        if "Yes" in prices and "No" in prices:
            yes_p, _no_p = devig_multiplicative((prices["Yes"], prices["No"]))
            out["btts:yes"] = float(yes_p)

    return out


def build_market_probs(
    *,
    api_data: list[dict] | None = None,
    bookmaker: str = "pinnacle",
) -> dict[str, float]:
    """Returns {match_id|family|side: market_p} for every match the API gave us.

    If `api_data` is None, attempts to load the most recent cached fetch from
    data/raw/odds/ — no network call.
    """
    if api_data is None:
        candidates = sorted((ODDS_RAW_DIR).glob("wc_*.json"))
        if not candidates:
            return {}
        api_data = json.loads(candidates[-1].read_text())

    out: dict[str, float] = {}
    for m in api_data:
        match_id = _match_id(m["commence_time"], m["home_team"], m["away_team"])
        for key, p in parse_match(m, bookmaker=bookmaker).items():
            out[f"{match_id}|{key}"] = p
    return out


def refresh_from_api(*, bookmaker: str = "pinnacle") -> dict[str, float]:
    """Pull fresh odds (needs ODDS_API_KEY), parse, and update the cache."""
    api_data = fetch_world_cup_odds(bookmaker=bookmaker)
    probs = build_market_probs(api_data=api_data, bookmaker=bookmaker)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "bookmaker": bookmaker,
        "probs": probs,
    }
    MARKET_PROBS_PATH.write_text(json.dumps(payload, indent=2))
    return probs


def load_cached_probs() -> dict[str, float]:
    """Read the most recent market_probs cache. Empty dict if none yet."""
    if not MARKET_PROBS_PATH.exists():
        return {}
    payload = json.loads(MARKET_PROBS_PATH.read_text())
    return payload.get("probs", {})


def market_p_for(
    match_id: str,
    family: str,
    side: str,
    *,
    cache: dict[str, float] | None = None,
) -> float | None:
    """Lookup; None if no market data for this (match, family, side)."""
    if cache is None:
        cache = load_cached_probs()
    return cache.get(f"{match_id}|{family}:{side}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "refresh":
        probs = refresh_from_api()
        print(f"Cached {len(probs)} (match, family, side) probabilities → {MARKET_PROBS_PATH}")
    else:
        probs = load_cached_probs()
        print(f"Cache has {len(probs)} probabilities.")
        for k, v in list(probs.items())[:8]:
            print(f"  {k}: {v:.3f}")
