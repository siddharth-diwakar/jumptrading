"""ClubElo loader. Free public CSV API at api.clubelo.com.

ClubElo is CLUB football only — useful for player-prop modeling (club form
indicator for forwards/midfielders coming into the World Cup) and not for
the Dixon-Coles national-team model itself. National-team Elo is computed
separately in probcup.ingest.elo from historical international results.

API endpoints used:
- GET /YYYY-MM-DD          — current ranking of all clubs on that date
- GET /<ClubName>          — full historical Elo time series for one club

API docs: http://clubelo.com/API
"""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import pandas as pd

from probcup.ingest._http import HttpClient

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "clubelo"
API_BASE = "http://api.clubelo.com"


def fetch_snapshot(snapshot_date: date, http: HttpClient | None = None) -> pd.DataFrame:
    """Fetch the ClubElo ranking of all clubs on `snapshot_date`."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = f"{API_BASE}/{snapshot_date.isoformat()}"

    owns_client = http is None
    client = http or HttpClient()
    try:
        raw = client.get_text(url)
    finally:
        if owns_client:
            client.close()

    df = pd.read_csv(io.StringIO(raw))
    out = RAW_DIR / f"snapshot_{snapshot_date.isoformat()}.csv"
    df.to_csv(out, index=False)
    return df


def fetch_club_history(club_name: str, http: HttpClient | None = None) -> pd.DataFrame:
    """Fetch a single club's full Elo history."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    safe = club_name.replace(" ", "")
    url = f"{API_BASE}/{safe}"

    owns_client = http is None
    client = http or HttpClient()
    try:
        raw = client.get_text(url)
    finally:
        if owns_client:
            client.close()

    df = pd.read_csv(io.StringIO(raw))
    out = RAW_DIR / f"club_{safe}.csv"
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "snapshot":
        d = date.fromisoformat(sys.argv[2]) if len(sys.argv) >= 3 else date.today()
        df = fetch_snapshot(d)
        print(f"Fetched {len(df)} clubs for {d}; head:\n{df.head()}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "club":
        df = fetch_club_history(sys.argv[2])
        print(f"Fetched {len(df)} rows for {sys.argv[2]}; head:\n{df.head()}")
    else:
        print(
            "Usage:\n"
            "  python -m probcup.ingest.clubelo snapshot [YYYY-MM-DD]\n"
            "  python -m probcup.ingest.clubelo club <ClubName>"
        )
