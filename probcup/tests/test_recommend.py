"""Tests for the recommendation pipeline + submission write path.

We use a temp DB seeded with one match + a few questions/predictions so the
test is hermetic and fast.
"""

from __future__ import annotations

import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from probcup.data.db import init_db
from probcup.decision.recommend import (
    DEFAULT_DRIFT_THRESHOLD,
    load_recommendations,
    log_submission,
)
from probcup.decision.shrinkage import DEFAULT_FACTOR_UNVALIDATED


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _seed(db: Path, *, kickoff_offset_hours: int = 24) -> dict[str, str]:
    init_db(db)
    kickoff = (
        datetime.now(timezone.utc) + timedelta(hours=kickoff_offset_hours)
    ).isoformat()
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            "INSERT INTO matches (match_id, stage, stage_multiplier, home_team,"
            " away_team, kickoff_utc, is_neutral)"
            " VALUES ('m1', 'group', 1.0, 'Alpha', 'Beta', ?, 1)",
            (kickoff,),
        )
        conn.execute(
            "INSERT INTO model_versions (model_name, version_tag) VALUES ('dc', 'v0')"
        )
        mv = conn.execute("SELECT model_version_id FROM model_versions").fetchone()[0]

        # Two questions on this match.
        conn.executemany(
            "INSERT INTO questions (question_id, match_id, question_family,"
            " question_text, closes_at)"
            " VALUES (?, 'm1', ?, ?, ?)",
            [
                ("q_home", "1x2", "Alpha to win?", kickoff),
                ("q_o25", "totals", "Over 2.5?", kickoff),
            ],
        )
        conn.executemany(
            "INSERT INTO predictions (question_id, model_version_id, raw_p)"
            " VALUES (?, ?, ?)",
            [
                ("q_home", mv, 0.75),
                ("q_o25", mv, 0.58),
            ],
        )
        conn.commit()
    return {"kickoff": kickoff}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_load_recommendations_applies_shrinkage(tmp_path: Path) -> None:
    db = tmp_path / "rec.db"
    _seed(db)
    recs = load_recommendations(
        horizon_hours=72,
        shrinkage_factor=0.7,
        db_path=db,
    )
    by_id = {r.question_id: r for r in recs}
    # raw 0.75 → 0.5 + 0.7 * (0.75 - 0.5) = 0.675
    assert abs(by_id["q_home"].recommended_p - 0.675) < 1e-9
    # raw 0.58 → 0.5 + 0.7 * 0.08 = 0.556
    assert abs(by_id["q_o25"].recommended_p - 0.556) < 1e-9


def test_recommendation_orders_by_kickoff_and_leverage(tmp_path: Path) -> None:
    db = tmp_path / "rec.db"
    _seed(db)
    recs = load_recommendations(horizon_hours=72, db_path=db)
    # Single match, but ordering should be stable: 1x2 then totals
    # (alphabetical by family within same match/leverage).
    families = [r.family for r in recs]
    assert families == ["1x2", "totals"]


def test_drift_flag_when_recommendation_moves(tmp_path: Path) -> None:
    db = tmp_path / "rec.db"
    _seed(db)
    # First submission at p = 0.50 (way off recommendation).
    recs = load_recommendations(db_path=db)
    rec = next(r for r in recs if r.question_id == "q_home")
    log_submission(
        question_id="q_home",
        submitted_p=0.50,
        recommendation=rec,
        db_path=db,
    )

    # Reload — drift should be |0.675 − 0.50| = 0.175, well above 3pp threshold.
    recs2 = load_recommendations(db_path=db)
    rec2 = next(r for r in recs2 if r.question_id == "q_home")
    assert rec2.last_submitted_p == pytest.approx(0.50)
    assert rec2.drift is not None
    assert abs(rec2.drift - 0.175) < 1e-9
    assert rec2.needs_resubmission(DEFAULT_DRIFT_THRESHOLD)


def test_no_drift_after_matching_submission(tmp_path: Path) -> None:
    db = tmp_path / "rec.db"
    _seed(db)
    recs = load_recommendations(db_path=db, shrinkage_factor=DEFAULT_FACTOR_UNVALIDATED)
    rec = next(r for r in recs if r.question_id == "q_o25")
    log_submission(
        question_id="q_o25",
        submitted_p=rec.recommended_p,
        recommendation=rec,
        db_path=db,
    )
    recs2 = load_recommendations(db_path=db, shrinkage_factor=DEFAULT_FACTOR_UNVALIDATED)
    rec2 = next(r for r in recs2 if r.question_id == "q_o25")
    assert not rec2.needs_resubmission(DEFAULT_DRIFT_THRESHOLD)


def test_log_submission_rejects_out_of_range(tmp_path: Path) -> None:
    db = tmp_path / "rec.db"
    _seed(db)
    rec = load_recommendations(db_path=db)[0]
    with pytest.raises(ValueError):
        log_submission(
            question_id=rec.question_id,
            submitted_p=1.2,
            recommendation=rec,
            db_path=db,
        )


def test_log_submission_records_override_reason(tmp_path: Path) -> None:
    db = tmp_path / "rec.db"
    _seed(db)
    rec = next(r for r in load_recommendations(db_path=db) if r.question_id == "q_home")
    log_submission(
        question_id="q_home",
        submitted_p=0.55,
        recommendation=rec,
        override_reason="gut: opponent missing key striker",
        db_path=db,
    )
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT submitted_p, override_reason, was_human_approved"
            " FROM submissions WHERE question_id='q_home'"
        ).fetchone()
    assert row[0] == pytest.approx(0.55)
    assert row[1] == "gut: opponent missing key striker"
    assert row[2] == 1


def test_dashboard_module_imports() -> None:
    # Confirms the streamlit module parses + its imports resolve. The actual
    # UI is exercised by the user via `uv run streamlit run`.
    import importlib
    mod = importlib.import_module("probcup.eval.dashboard")
    assert hasattr(mod, "fetch_recommendations")
