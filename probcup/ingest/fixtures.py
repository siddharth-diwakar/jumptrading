"""2026 FIFA World Cup fixture loader.

Source: the same martj42/international_results CSV used in
probcup.ingest.historical. The maintainer pre-loads scheduled fixtures with
NaN scores, then fills in scores as matches complete. As of 2026-06-10 it
holds all 72 group-stage fixtures; knockout entries appear as the bracket
fills.

Output: writes a clean fixtures table to data/processed/fixtures_2026.csv
and inserts/upserts rows into the `matches` SQLite table.

Stage assignment heuristic
--------------------------
The source CSV does not carry an explicit stage field. We assign:
  - "group" for matches dated 2026-06-11 through 2026-06-27 (FIFA's published
    group-stage window).
  - "r32"   for 2026-06-28 → 2026-07-03
  - "r16"   for 2026-07-04 → 2026-07-07
  - "qf"    for 2026-07-09 → 2026-07-11
  - "sf"    for 2026-07-14 → 2026-07-15
  - "final" for 2026-07-19

These dates match the published FIFA tournament calendar. When knockout rows
appear in the source CSV, re-run this loader to upsert them.

Stage multipliers per PRD §3.2: group 1×, elimination 2×, final 3×.
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from probcup.data.db import DB_PATH, connect
from probcup.ingest.historical import RAW_DIR as INTL_RAW_DIR

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

STAGE_WINDOWS = [
    (date(2026, 6, 11), date(2026, 6, 27), "group"),
    (date(2026, 6, 28), date(2026, 7, 3), "r32"),
    (date(2026, 7, 4), date(2026, 7, 7), "r16"),
    (date(2026, 7, 9), date(2026, 7, 11), "qf"),
    (date(2026, 7, 14), date(2026, 7, 15), "sf"),
    (date(2026, 7, 19), date(2026, 7, 19), "final"),
]
STAGE_MULTIPLIER = {
    "group": 1.0,
    "r32": 2.0,
    "r16": 2.0,
    "qf": 2.0,
    "sf": 2.0,
    "final": 3.0,
}


def _assign_stage(d: pd.Timestamp) -> str:
    day = d.date()
    for start, end, stage in STAGE_WINDOWS:
        if start <= day <= end:
            return stage
    raise ValueError(f"WC2026 fixture date {day} falls outside known stage windows")


def _make_match_id(row: pd.Series) -> str:
    """Deterministic match_id: WC2026-YYYYMMDD-HOME-AWAY (slugged)."""
    def slug(s: str) -> str:
        return "".join(c if c.isalnum() else "" for c in s)
    return f"WC2026-{row['date'].strftime('%Y%m%d')}-{slug(row['home_team'])}-{slug(row['away_team'])}"


def load_fixtures() -> pd.DataFrame:
    """Load + clean the WC2026 fixtures from the cached historical CSV."""
    src = INTL_RAW_DIR / "results.csv"
    if not src.exists():
        raise FileNotFoundError(
            f"{src} missing — run `python -m probcup.ingest.historical fetch` first"
        )

    df = pd.read_csv(src, parse_dates=["date"])
    wc = df[
        (df["tournament"] == "FIFA World Cup")
        & (df["date"] >= pd.Timestamp("2026-06-11"))
        & (df["date"] <= pd.Timestamp("2026-07-19"))
    ].copy()

    wc["stage"] = wc["date"].apply(_assign_stage)
    wc["stage_multiplier"] = wc["stage"].map(STAGE_MULTIPLIER)
    wc["match_id"] = wc.apply(_make_match_id, axis=1)
    wc["kickoff_utc"] = wc["date"].dt.strftime("%Y-%m-%dT%H:%M:%fZ")
    wc["venue"] = wc["city"] + ", " + wc["country"]
    wc["is_neutral"] = wc["neutral"].astype(int)

    return wc[
        [
            "match_id",
            "stage",
            "stage_multiplier",
            "home_team",
            "away_team",
            "kickoff_utc",
            "venue",
            "is_neutral",
        ]
    ].reset_index(drop=True)


def write_processed(fixtures: pd.DataFrame) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "fixtures_2026.csv"
    fixtures.to_csv(out, index=False)
    return out


def upsert_matches(fixtures: pd.DataFrame, db_path: Path | str = DB_PATH) -> int:
    """Insert/replace rows in the `matches` table. Returns row count."""
    with connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO matches
                (match_id, stage, stage_multiplier, home_team, away_team,
                 kickoff_utc, venue, is_neutral, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'scheduled')
            ON CONFLICT(match_id) DO UPDATE SET
                stage            = excluded.stage,
                stage_multiplier = excluded.stage_multiplier,
                home_team        = excluded.home_team,
                away_team        = excluded.away_team,
                kickoff_utc      = excluded.kickoff_utc,
                venue            = excluded.venue,
                is_neutral       = excluded.is_neutral
            """,
            fixtures[
                [
                    "match_id",
                    "stage",
                    "stage_multiplier",
                    "home_team",
                    "away_team",
                    "kickoff_utc",
                    "venue",
                    "is_neutral",
                ]
            ].values.tolist(),
        )
        conn.commit()
    return len(fixtures)


if __name__ == "__main__":
    fx = load_fixtures()
    out = write_processed(fx)
    n = upsert_matches(fx)
    print(f"Loaded {n} WC2026 fixtures → {out}")
    print(fx["stage"].value_counts().to_string())
    print()
    print("First 5:")
    print(fx.head().to_string())
