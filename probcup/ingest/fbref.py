"""FBref team-match-log scraper.

FBref hides several stat tables inside HTML comments to suppress duplicate-
content penalties. The standard workaround is to strip `<!-- ... -->` wrappers
before parsing — `_extract_commented_tables` does this.

This module exposes a single `fetch_team_match_log(squad_id, season, stat_type)`
function. The caller supplies a season slug (e.g. "2025-2026") and a stat_type
slug (one of "schedule", "shooting", "passing", "misc"). The function returns
a pandas DataFrame keyed by match date.

Squad IDs are FBref's 8-char hex identifiers (e.g. "18bb7c10" for Arsenal).
A mapping for the 48 World Cup 2026 nations should be built into
probcup/data/reference/teams.csv as we go.

Politeness: FBref blocks fast scrapers. We use a 6-second min delay (overrides
the global default in _http.py). One request at a time.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Literal

import pandas as pd

from probcup.ingest._http import HttpClient

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "fbref"
BASE = "https://fbref.com"
FBREF_DELAY_SEC = 6.0

StatType = Literal["schedule", "shooting", "passing", "misc", "keeper", "gca", "defense"]

_HTML_COMMENT_RE = re.compile(r"<!--\s*(.*?)\s*-->", re.DOTALL)


def _extract_commented_tables(html: str) -> str:
    """Inline every <!-- ... --> block so pandas.read_html sees hidden tables."""
    return _HTML_COMMENT_RE.sub(lambda m: m.group(1), html)


def _fbref_http() -> HttpClient:
    return HttpClient(delay_sec=FBREF_DELAY_SEC)


def fetch_team_match_log(
    squad_id: str,
    season: str,
    stat_type: StatType = "schedule",
    *,
    competition_id: int | None = None,
    competition_slug: str | None = None,
    http: HttpClient | None = None,
) -> pd.DataFrame:
    """Fetch one team's match log for a given season + stat type.

    Examples
    --------
    >>> # Brazil senior national team, all internationals 2025-26, schedule
    >>> fetch_team_match_log("83f24878", "2025-2026", "schedule")
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if competition_id is not None and competition_slug is not None:
        path = (
            f"/en/squads/{squad_id}/{season}/matchlogs/c{competition_id}/"
            f"{stat_type}/{competition_slug}-Match-Logs"
        )
    else:
        path = f"/en/squads/{squad_id}/{season}/matchlogs/all_comps/{stat_type}/Match-Logs"
    url = f"{BASE}{path}"

    owns_client = http is None
    client = http or _fbref_http()
    try:
        html = client.get_text(url)
    finally:
        if owns_client:
            client.close()

    inlined = _extract_commented_tables(html)
    tables = pd.read_html(io.StringIO(inlined))
    if not tables:
        raise RuntimeError(f"no tables parsed from {url}")
    df = tables[0]
    # Drop FBref's MultiIndex header if present.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            c[1] if c[0].startswith("Unnamed") else f"{c[0]}_{c[1]}"
            for c in df.columns
        ]

    out = RAW_DIR / f"{squad_id}_{season}_{stat_type}.csv"
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print(
            "Usage: python -m probcup.ingest.fbref <squad_id> <season> [stat_type]"
        )
        sys.exit(1)
    squad_id = sys.argv[1]
    season = sys.argv[2]
    stat_type: StatType = sys.argv[3] if len(sys.argv) > 3 else "schedule"  # type: ignore[assignment]
    df = fetch_team_match_log(squad_id, season, stat_type)
    print(f"Fetched {len(df)} rows for {squad_id} {season}/{stat_type}")
    print(df.head())
