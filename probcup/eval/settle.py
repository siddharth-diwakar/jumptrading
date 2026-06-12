"""Auto-settlement of questions whose outcome is derivable from the match score.

We refresh the international_results CSV, look at matches that previously had
NaN scores but now have a result, and resolve every question we can:

    family             can auto-settle?  how
    1x2                YES               sign of (home_score − away_score)
    totals over_2_5    YES               (home + away) > 2
    btts               YES               home ≥ 1 AND away ≥ 1
    compound           YES               btts ∧ over_2_5
    everything else    NO                manual entry via retro_dashboard.py

For each settled question we write a row to `outcomes` containing the YES/NO
outcome, the realized Brier from the user's final submission (if any), and a
conservative points_estimate using the PRD's assumed field_brier of 0.25.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from probcup.data.db import DB_PATH, connect
from probcup.decision.recommend import ASSUMED_FIELD_BRIER
from probcup.eval.brier import brier, points_estimate
from probcup.ingest.historical import RAW_DIR as INTL_RAW_DIR


# Map (family, side) → callable(home_score, away_score) → 0/1 outcome.
SETTLERS: dict[tuple[str, str], object] = {
    ("1x2", "home"): lambda h, a: int(h > a),
    ("1x2", "draw"): lambda h, a: int(h == a),
    ("1x2", "away"): lambda h, a: int(h < a),
    ("totals", "over_2_5"): lambda h, a: int((h + a) > 2),
    ("btts", "yes"): lambda h, a: int(h >= 1 and a >= 1),
    ("compound", "btts_and_over_2_5"):
        lambda h, a: int(h >= 1 and a >= 1 and (h + a) > 2),
}


def auto_settle(db_path: Path | str = DB_PATH) -> dict[str, int]:
    """Settle every question we can from the latest results.csv. Returns
    counts: {'matches_settled', 'questions_settled', 'questions_skipped'}."""
    results_csv = INTL_RAW_DIR / "results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(
            f"{results_csv} missing — run `python -m probcup.ingest.historical fetch`"
        )

    df = pd.read_csv(results_csv, parse_dates=["date"])
    settled = df[
        (df["tournament"] == "FIFA World Cup")
        & df["home_score"].notna()
        & df["away_score"].notna()
        & (df["date"] >= pd.Timestamp("2026-06-11"))
    ].copy()

    # Use the same match_id schema as fixtures.py.
    def _slug(s: str) -> str:
        return "".join(c if c.isalnum() else "" for c in s)

    settled["match_id"] = [
        f"WC2026-{r.date.strftime('%Y%m%d')}-{_slug(r.home_team)}-{_slug(r.away_team)}"
        for r in settled.itertuples()
    ]

    matches_done = 0
    q_done = 0
    q_skipped = 0
    with connect(db_path) as conn:
        for _, m in settled.iterrows():
            h, a = int(m["home_score"]), int(m["away_score"])
            # Pull all questions for this match that don't yet have an outcome.
            rows = conn.execute(
                """
                SELECT q.question_id, q.question_family, q.payload,
                       m.stage_multiplier,
                       (SELECT submitted_p FROM final_submissions fs
                         WHERE fs.question_id = q.question_id) AS sub_p
                FROM questions q
                JOIN matches m ON m.match_id = q.match_id
                LEFT JOIN outcomes o ON o.question_id = q.question_id
                WHERE q.match_id = ? AND o.outcome_id IS NULL
                """,
                (m["match_id"],),
            ).fetchall()
            if not rows:
                continue
            matches_done += 1
            for r in rows:
                payload = pd.io.json.loads(r["payload"]) if r["payload"] else {}
                side = payload.get("side", "")
                settler = SETTLERS.get((r["question_family"], side))
                if settler is None:
                    q_skipped += 1
                    continue
                outcome = int(settler(h, a))
                sub_p = r["sub_p"]
                br = brier(sub_p, outcome) if sub_p is not None else None
                pts = (
                    points_estimate(br, ASSUMED_FIELD_BRIER, float(r["stage_multiplier"]))
                    if br is not None
                    else None
                )
                conn.execute(
                    """
                    INSERT INTO outcomes
                        (question_id, outcome, brier_score, field_brier_estimate,
                         points_estimate)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (r["question_id"], outcome, br, ASSUMED_FIELD_BRIER, pts),
                )
                conn.execute(
                    "UPDATE questions SET status='settled' WHERE question_id=?",
                    (r["question_id"],),
                )
                q_done += 1
            # Mark the match itself as finished.
            conn.execute(
                "UPDATE matches SET status='finished' WHERE match_id=?",
                (m["match_id"],),
            )
        conn.commit()

    return {
        "matches_settled": matches_done,
        "questions_settled": q_done,
        "questions_skipped_manual": q_skipped,
    }


def manual_settle(
    *, question_id: str, outcome: int, db_path: Path | str = DB_PATH
) -> None:
    """Record a manually-determined outcome for a question we can't auto-derive
    (corners, cards, offsides, penalty, player_prop). Called from the
    retrospective dashboard."""
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome}")
    with connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT m.stage_multiplier,
                   (SELECT submitted_p FROM final_submissions fs
                     WHERE fs.question_id = ?) AS sub_p
            FROM questions q
            JOIN matches m ON m.match_id = q.match_id
            WHERE q.question_id = ?
            """,
            (question_id, question_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"question {question_id} not found")
        sub_p = row["sub_p"]
        br = brier(sub_p, outcome) if sub_p is not None else None
        pts = (
            points_estimate(br, ASSUMED_FIELD_BRIER, float(row["stage_multiplier"]))
            if br is not None
            else None
        )
        conn.execute(
            """
            INSERT INTO outcomes
                (question_id, outcome, brier_score, field_brier_estimate, points_estimate)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(question_id) DO UPDATE SET
                outcome              = excluded.outcome,
                brier_score          = excluded.brier_score,
                field_brier_estimate = excluded.field_brier_estimate,
                points_estimate      = excluded.points_estimate
            """,
            (question_id, outcome, br, ASSUMED_FIELD_BRIER, pts),
        )
        conn.execute(
            "UPDATE questions SET status='settled' WHERE question_id=?",
            (question_id,),
        )
        conn.commit()


if __name__ == "__main__":
    print(auto_settle())
