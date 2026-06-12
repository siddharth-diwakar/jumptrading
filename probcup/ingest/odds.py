"""Bookmaker odds loader.

PRD §7 listed Pinnacle and Betfair as direct sources. In practice:
- Pinnacle's public site is geo-restricted in much of the US (including TX).
- Betfair Exchange requires an account.
- Scraping either is brittle.

This module routes through The Odds API (the-odds-api.com), a free-tier
aggregator that returns Pinnacle's prices (and several other books) as clean
JSON. Sign up at the-odds-api.com for a key (500 free requests/month), then
set `ODDS_API_KEY` in the environment.

Endpoint used:
    GET /v4/sports/soccer_fifa_world_cup/odds?regions=eu&markets=h2h,totals
        &oddsFormat=decimal&bookmakers=pinnacle

Returns per-match: home/draw/away decimal odds, totals over/under lines.
Devigging happens in probcup.decision.blend (PRD §A.2).

If `ODDS_API_KEY` is unset, this module raises at fetch time. The Dixon-Coles
MVP can still produce probabilities; odds blending in §9 falls back to
model-only with the shrinkage rule in §9.1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from probcup.ingest._http import HttpClient

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "odds"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"
WORLD_CUP_SLUG = "soccer_fifa_world_cup"


def _api_key() -> str:
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise RuntimeError(
            "ODDS_API_KEY not set. Sign up at https://the-odds-api.com (free tier) "
            "and export ODDS_API_KEY=... — see probcup/ingest/odds.py docstring."
        )
    return key


def fetch_world_cup_odds(
    *,
    bookmaker: str = "pinnacle",
    markets: tuple[str, ...] = ("h2h", "totals", "btts"),
    http: HttpClient | None = None,
) -> list[dict[str, Any]]:
    """Fetch current odds for all scheduled World Cup matches.

    Returns a list of per-match dicts (raw API shape; parsing/devigging
    happens downstream).
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = (
        f"{ODDS_API_BASE}/sports/{WORLD_CUP_SLUG}/odds"
        f"?apiKey={_api_key()}"
        f"&regions=eu"
        f"&markets={','.join(markets)}"
        f"&oddsFormat=decimal"
        f"&bookmakers={bookmaker}"
    )

    owns_client = http is None
    client = http or HttpClient()
    try:
        raw = client.get_text(url, use_cache=False)
    finally:
        if owns_client:
            client.close()

    data = json.loads(raw)
    out = RAW_DIR / f"wc_{bookmaker}_{'_'.join(markets)}.json"
    out.write_text(json.dumps(data, indent=2))
    return data


if __name__ == "__main__":
    data = fetch_world_cup_odds()
    print(f"Fetched odds for {len(data)} matches.")
    if data:
        print("Sample (first match):")
        print(json.dumps(data[0], indent=2)[:1000])
