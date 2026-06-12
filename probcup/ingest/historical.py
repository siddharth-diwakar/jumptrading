"""Historical international match results loader.

Source: github.com/martj42/international_results — a well-maintained CSV of
every international football match from 1872 onward. Columns:

    date, home_team, away_team, home_score, away_score, tournament,
    city, country, neutral

We use this to:
- Compute national-team Elo ratings (probcup.ingest.elo)
- Backfit Dixon-Coles attack/defense parameters
- Compute historical base rates for §5.7 knockout questions

There's a companion `shootouts.csv` for matches that went to penalties; the
Dixon-Coles fit only cares about regulation-time scores so we ignore it for
now (relevant later for §5.7 extra-time / penalty questions).
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from probcup.ingest._http import HttpClient

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "international"
RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
SHOOTOUTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"
)
GOALSCORERS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"
)

_REQUIRED_RESULTS_COLS = {
    "date",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "tournament",
    "city",
    "country",
    "neutral",
}


def fetch_results(http: HttpClient | None = None, force_refresh: bool = False) -> pd.DataFrame:
    """Download the full international match results CSV."""
    return _fetch_csv(RESULTS_URL, RAW_DIR / "results.csv", http, force_refresh)


def fetch_shootouts(http: HttpClient | None = None, force_refresh: bool = False) -> pd.DataFrame:
    return _fetch_csv(SHOOTOUTS_URL, RAW_DIR / "shootouts.csv", http, force_refresh)


def fetch_goalscorers(http: HttpClient | None = None, force_refresh: bool = False) -> pd.DataFrame:
    return _fetch_csv(GOALSCORERS_URL, RAW_DIR / "goalscorers.csv", http, force_refresh)


def _fetch_csv(
    url: str, out_path: Path, http: HttpClient | None, force_refresh: bool
) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    owns_client = http is None
    client = http or HttpClient()
    try:
        raw = client.get_text(url, force_refresh=force_refresh)
    finally:
        if owns_client:
            client.close()
    df = pd.read_csv(io.StringIO(raw))
    df.to_csv(out_path, index=False)
    return df


def load_recent_results(years: int = 5) -> pd.DataFrame:
    """Load cached results, parse `date`, filter to the last `years` years.

    Caller must have already run `fetch_results()` at least once. We default
    to 5 years because that's the window the PRD §8.1 prescribes for
    historical backfill of internationals.
    """
    path = RAW_DIR / "results.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing — run `python -m probcup.ingest.historical fetch` first"
        )

    df = pd.read_csv(path, parse_dates=["date"])
    missing = _REQUIRED_RESULTS_COLS - set(df.columns)
    if missing:
        raise ValueError(f"results.csv missing expected columns: {missing}")

    cutoff = df["date"].max() - pd.DateOffset(years=years)
    return df[df["date"] >= cutoff].sort_values("date").reset_index(drop=True)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if not args or args[0] == "fetch":
        with HttpClient() as http:
            results = fetch_results(http)
            shootouts = fetch_shootouts(http)
            goalscorers = fetch_goalscorers(http)
        print(f"results.csv:     {len(results):>7,} rows ({results['date'].min()} → {results['date'].max()})")
        print(f"shootouts.csv:   {len(shootouts):>7,} rows")
        print(f"goalscorers.csv: {len(goalscorers):>7,} rows")
    elif args[0] == "recent":
        years = int(args[1]) if len(args) > 1 else 5
        df = load_recent_results(years=years)
        print(f"Last {years} years: {len(df):,} matches")
        print(df.tail())
    else:
        print(
            "Usage:\n"
            "  python -m probcup.ingest.historical fetch\n"
            "  python -m probcup.ingest.historical recent [YEARS]"
        )
