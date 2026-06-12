"""Tests for chunk 6: settlement + calibration + kill switches."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from probcup.data.db import init_db
from probcup.eval.calibration import (
    KILL_BRIER_THRESHOLD,
    KILL_ECE_THRESHOLD,
    MIN_SETTLED_FOR_KILL,
    calibration_buckets,
    expected_calibration_error,
    per_family_metrics,
    running_totals,
)
from probcup.eval.settle import SETTLERS, manual_settle


# ---------------------------------------------------------------------------
# SETTLERS — exhaustive table check
# ---------------------------------------------------------------------------
def test_1x2_home_settler() -> None:
    assert SETTLERS[("1x2", "home")](2, 0) == 1
    assert SETTLERS[("1x2", "home")](0, 1) == 0


def test_1x2_draw_settler() -> None:
    assert SETTLERS[("1x2", "draw")](1, 1) == 1
    assert SETTLERS[("1x2", "draw")](2, 1) == 0


def test_1x2_away_settler() -> None:
    assert SETTLERS[("1x2", "away")](0, 2) == 1
    assert SETTLERS[("1x2", "away")](1, 0) == 0


def test_totals_over_2_5_settler() -> None:
    assert SETTLERS[("totals", "over_2_5")](2, 1) == 1   # 3 goals → over
    assert SETTLERS[("totals", "over_2_5")](1, 1) == 0   # 2 goals → under


def test_btts_settler() -> None:
    assert SETTLERS[("btts", "yes")](1, 1) == 1
    assert SETTLERS[("btts", "yes")](3, 0) == 0


def test_compound_btts_over_2_5_settler() -> None:
    f = SETTLERS[("compound", "btts_and_over_2_5")]
    assert f(2, 1) == 1   # both score, 3+ goals
    assert f(1, 1) == 0   # both score but only 2
    assert f(3, 0) == 0   # 3+ goals but away didn't score


# ---------------------------------------------------------------------------
# Manual settlement
# ---------------------------------------------------------------------------
def _seed_question_and_submission(tmp_path: Path) -> Path:
    db = tmp_path / "rec.db"
    init_db(db)
    with sqlite3.connect(db) as c:
        c.execute("PRAGMA foreign_keys = ON;")
        c.execute(
            "INSERT INTO matches (match_id, stage, stage_multiplier, home_team,"
            " away_team, kickoff_utc, is_neutral)"
            " VALUES ('m1', 'group', 1.0, 'A', 'B', '2026-06-11T00:00:00Z', 1)"
        )
        c.execute(
            "INSERT INTO questions (question_id, match_id, question_family,"
            " question_text, payload, closes_at)"
            " VALUES ('q1', 'm1', 'cards_match', '4+ cards?',"
            " ?, '2026-06-11T00:00:00Z')",
            (json.dumps({"side": "4plus"}),),
        )
        c.execute(
            "INSERT INTO submissions (question_id, phase, submitted_p,"
            " was_human_approved) VALUES ('q1', 1, 0.6, 1)"
        )
        c.commit()
    return db


def test_manual_settle_records_outcome_and_points(tmp_path: Path) -> None:
    db = _seed_question_and_submission(tmp_path)
    manual_settle(question_id="q1", outcome=1, db_path=db)
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            "SELECT outcome, brier_score, points_estimate FROM outcomes"
            " WHERE question_id='q1'"
        ).fetchone()
    assert row["outcome"] == 1
    # brier = (0.6 - 1)^2 = 0.16
    assert abs(row["brier_score"] - 0.16) < 1e-9
    # points = (0.25 - 0.16) × 100 × 1 = +9
    assert abs(row["points_estimate"] - 9.0) < 1e-9


def test_manual_settle_rejects_invalid_outcome(tmp_path: Path) -> None:
    db = _seed_question_and_submission(tmp_path)
    with pytest.raises(ValueError):
        manual_settle(question_id="q1", outcome=2, db_path=db)


def test_manual_settle_can_overwrite(tmp_path: Path) -> None:
    db = _seed_question_and_submission(tmp_path)
    manual_settle(question_id="q1", outcome=1, db_path=db)
    manual_settle(question_id="q1", outcome=0, db_path=db)
    with sqlite3.connect(db) as c:
        rows = c.execute(
            "SELECT outcome FROM outcomes WHERE question_id='q1'"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == 0


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------
def test_ece_zero_when_perfectly_calibrated() -> None:
    # If you always predict 0.5 and outcomes alternate 0/1, average is 0.5.
    p = np.full(100, 0.5)
    y = np.array([i % 2 for i in range(100)])
    assert expected_calibration_error(p, y, n_bins=10) < 1e-9


def test_ece_positive_when_miscalibrated() -> None:
    # Predict 0.9 every time but it never happens.
    p = np.full(50, 0.9)
    y = np.zeros(50)
    assert expected_calibration_error(p, y, n_bins=10) > 0.7


def test_ece_handles_empty() -> None:
    assert np.isnan(expected_calibration_error(np.array([]), np.array([])))


# ---------------------------------------------------------------------------
# Kill switch — confirm threshold logic
# ---------------------------------------------------------------------------
def _seed_many_settled(tmp_path: Path, *, family: str, n: int,
                       p: float, outcome: int) -> Path:
    db = tmp_path / "kill.db"
    init_db(db)
    with sqlite3.connect(db) as c:
        c.execute("PRAGMA foreign_keys = ON;")
        c.execute(
            "INSERT INTO matches (match_id, stage, stage_multiplier, home_team,"
            " away_team, kickoff_utc, is_neutral)"
            " VALUES ('m1', 'group', 1.0, 'A', 'B', '2026-06-11T00:00:00Z', 1)"
        )
        for i in range(n):
            qid = f"q{i}"
            c.execute(
                "INSERT INTO questions (question_id, match_id, question_family,"
                " question_text, payload, closes_at)"
                " VALUES (?, 'm1', ?, ?, '{}', '2026-06-11T00:00:00Z')",
                (qid, family, f"q{i}"),
            )
            c.execute(
                "INSERT INTO submissions (question_id, phase, submitted_p,"
                " was_human_approved) VALUES (?, 1, ?, 1)",
                (qid, p),
            )
        c.commit()
    for i in range(n):
        manual_settle(question_id=f"q{i}", outcome=outcome, db_path=db)
    return db


def test_kill_switch_flags_high_brier(tmp_path: Path) -> None:
    # Predict 0.9, outcome always 0 → brier = 0.81 > kill threshold
    db = _seed_many_settled(
        tmp_path, family="cards_match", n=MIN_SETTLED_FOR_KILL, p=0.9, outcome=0
    )
    [fm] = per_family_metrics(db)
    assert fm.brier > KILL_BRIER_THRESHOLD
    assert any("retire" in f for f in fm.kill_flags)


def test_kill_switch_silent_below_min_sample(tmp_path: Path) -> None:
    db = _seed_many_settled(
        tmp_path, family="cards_match", n=10, p=0.9, outcome=0
    )
    [fm] = per_family_metrics(db)
    # Brier is bad but n=10 < MIN_SETTLED_FOR_KILL → no flags raised.
    assert fm.kill_flags == []


def test_kill_switch_flags_ece(tmp_path: Path) -> None:
    # ECE should also fire here (predicted 0.9, realized 0 → |0.9 - 0| = 0.9).
    db = _seed_many_settled(
        tmp_path, family="cards_match", n=MIN_SETTLED_FOR_KILL, p=0.9, outcome=0
    )
    [fm] = per_family_metrics(db)
    assert fm.ece > KILL_ECE_THRESHOLD


def test_running_totals_reflects_settled(tmp_path: Path) -> None:
    db = _seed_many_settled(
        tmp_path, family="1x2", n=5, p=0.3, outcome=0
    )
    tot = running_totals(db)
    assert tot["n_settled"] == 5
    # brier = 0.09 each; points = (0.25 - 0.09) × 100 × 1 = +16 each → +80 total
    assert abs(tot["total_points"] - 80.0) < 1e-9


def test_calibration_buckets_returns_one_row_per_used_bin(tmp_path: Path) -> None:
    db = _seed_many_settled(
        tmp_path, family="1x2", n=10, p=0.35, outcome=0
    )
    df = calibration_buckets(db, n_bins=10)
    assert len(df) == 1  # all predictions in the (0.3, 0.4] bin
    assert df.iloc[0]["n"] == 10
