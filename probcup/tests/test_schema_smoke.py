"""Schema smoke test: init DB into a temp file and verify tables exist."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from probcup.data.db import init_db


EXPECTED_TABLES = {
    "matches",
    "questions",
    "model_versions",
    "predictions",
    "submissions",
    "outcomes",
}


def test_init_db_creates_expected_tables() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "smoke.db"
        init_db(db)
        with sqlite3.connect(db) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        tables = {r[0] for r in rows}
        assert EXPECTED_TABLES.issubset(tables), tables


def test_stage_check_constraint_rejects_unknown() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "smoke.db"
        init_db(db)
        with sqlite3.connect(db) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                conn.execute(
                    "INSERT INTO matches (match_id, stage, stage_multiplier,"
                    " home_team, away_team, kickoff_utc)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    ("m1", "bogus", 1.0, "A", "B", "2026-06-11T16:00:00Z"),
                )
            except sqlite3.IntegrityError:
                return
            raise AssertionError("expected IntegrityError on bogus stage")


def test_final_submissions_view_returns_latest_per_question() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "smoke.db"
        init_db(db)
        with sqlite3.connect(db) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(
                "INSERT INTO matches (match_id, stage, stage_multiplier,"
                " home_team, away_team, kickoff_utc)"
                " VALUES ('m1', 'group', 1.0, 'A', 'B', '2026-06-11T16:00:00Z')",
            )
            conn.execute(
                "INSERT INTO questions (question_id, match_id, question_family,"
                " question_text, closes_at)"
                " VALUES ('q1', 'm1', '1x2', 'A wins?', '2026-06-11T16:00:00Z')",
            )
            conn.executemany(
                "INSERT INTO submissions (question_id, phase, submitted_p,"
                " submitted_at) VALUES (?, ?, ?, ?)",
                [
                    ("q1", 1, 0.55, "2026-06-10T08:00:00Z"),
                    ("q1", 2, 0.60, "2026-06-11T13:00:00Z"),
                    ("q1", 2, 0.58, "2026-06-11T15:30:00Z"),
                ],
            )
            row = conn.execute(
                "SELECT submitted_p FROM final_submissions WHERE question_id='q1'"
            ).fetchone()
        assert row is not None
        assert abs(row[0] - 0.58) < 1e-9
