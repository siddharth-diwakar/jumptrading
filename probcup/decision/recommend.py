"""Assemble per-question recommended probabilities.

The recommendation = blend(model_p, market_p, weight) → shrink(...).
When there is no market data yet, blend is a no-op (recommended = shrunk model).

This module also computes "drift since last submission" so the dashboard
can flag questions whose recommendation moved enough to warrant re-submission
on sportspredict.com.

PRD refs: §3.2 (relative scoring), §8.2 (refresh cadence), §8.4 (submission
phases), §9 (blend), §9.1 (shrinkage).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from probcup.data.db import DB_PATH, connect
from probcup.decision.blend import blend, model_weight_for
from probcup.decision.market import load_cached_probs, market_p_for
from probcup.decision.shrinkage import DEFAULT_FACTOR_UNVALIDATED, shrink

# Drift threshold for re-submission alert. PRD §8.2 suggests refreshing on
# market moves > a few percentage points; we default to 3pp.
DEFAULT_DRIFT_THRESHOLD = 0.03

# Assumed field-Brier for the expected-points heuristic. The Cup's actual
# field_brier per question isn't exposed pre-settlement, so we approximate:
# - 0.25 corresponds to a crowd that submits 50% on every question.
# - This is conservative on questions where the crowd uses a sharp market;
#   liberal on questions where casuals dominate (boring counts, compounds).
ASSUMED_FIELD_BRIER = 0.25


def expected_points_if_calibrated(p: float, stage_multiplier: float) -> float:
    """Expected Cup points assuming (a) you are perfectly calibrated to `p`
    and (b) the field averages Brier = `ASSUMED_FIELD_BRIER`.

    E[your Brier | calibrated to p] = p * (1 − p).
    E[points] = (field_brier − p(1−p)) × 100 × stage_multiplier.
    """
    expected_your_brier = p * (1.0 - p)
    return (ASSUMED_FIELD_BRIER - expected_your_brier) * 100.0 * stage_multiplier


@dataclass
class Recommendation:
    question_id: str
    match_id: str
    family: str
    question_text: str
    home_team: str
    away_team: str
    kickoff_utc: str
    stage: str
    stage_multiplier: float

    model_p: float
    market_p: float | None
    model_weight: float
    blended_p: float
    shrinkage_factor: float
    recommended_p: float

    last_submitted_p: float | None
    last_submitted_at: str | None
    drift: float | None  # recommended_p − last_submitted_p, if any
    expected_points: float  # if calibrated and crowd at 50%

    def needs_resubmission(self, threshold: float = DEFAULT_DRIFT_THRESHOLD) -> bool:
        if self.last_submitted_p is None:
            return True  # never submitted
        return abs(self.drift or 0.0) >= threshold

    @property
    def status(self) -> str:
        """One of 'never' / 'drifted' / 'fresh'."""
        if self.last_submitted_p is None:
            return "never"
        if self.needs_resubmission():
            return "drifted"
        return "fresh"


def load_recommendations(
    *,
    horizon_hours: int = 72,
    shrinkage_factor: float = DEFAULT_FACTOR_UNVALIDATED,
    db_path: Path | str = DB_PATH,
    now: datetime | None = None,
) -> list[Recommendation]:
    """Return one Recommendation per open question within `horizon_hours`.

    Match dates from the source CSV are date-only (no kickoff time of day).
    We therefore compare on the date portion: include matches whose date is
    in [today, today + ⌈horizon_hours/24⌉]. Once real kickoff times are
    available, switch to wall-clock comparison.
    """
    now_dt = now or datetime.now(timezone.utc)
    start_date = now_dt.date().isoformat()
    end_date = (now_dt.date() + timedelta(days=(horizon_hours + 23) // 24)).isoformat()

    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                q.question_id, q.match_id, q.question_family, q.question_text,
                q.payload, q.closes_at,
                m.home_team, m.away_team, m.kickoff_utc, m.stage, m.stage_multiplier,
                p.raw_p AS model_p,
                fs.submitted_p AS last_submitted_p,
                fs.submitted_at AS last_submitted_at
            FROM questions q
            JOIN matches   m  ON m.match_id = q.match_id
            JOIN (
                SELECT question_id, raw_p,
                       MAX(created_at) AS last_pred_at
                FROM predictions
                GROUP BY question_id
            ) p ON p.question_id = q.question_id
            LEFT JOIN final_submissions fs ON fs.question_id = q.question_id
            WHERE q.status IN ('open', 'closed')
              AND m.status = 'scheduled'
              AND substr(m.kickoff_utc, 1, 10) >= ?
              AND substr(m.kickoff_utc, 1, 10) <  ?
            ORDER BY m.kickoff_utc, m.stage_multiplier DESC, q.question_family, q.question_id
            """,
            (start_date, end_date),
        ).fetchall()

    market_cache = load_cached_probs()

    recs: list[Recommendation] = []
    for r in rows:
        model_p = float(r["model_p"])
        payload = json.loads(r["payload"]) if r["payload"] else {}
        side = payload.get("side", "")
        market_p = market_p_for(
            r["match_id"], r["question_family"], side, cache=market_cache,
        )
        mw = model_weight_for(r["question_family"])

        if market_p is None:
            blended = model_p
            mw = 1.0
        else:
            blended = blend(model_p, market_p, mw)

        recommended = shrink(blended, factor=shrinkage_factor)
        last_p = (
            float(r["last_submitted_p"])
            if r["last_submitted_p"] is not None
            else None
        )
        drift = recommended - last_p if last_p is not None else None

        recs.append(
            Recommendation(
                question_id=r["question_id"],
                match_id=r["match_id"],
                family=r["question_family"],
                question_text=r["question_text"],
                home_team=r["home_team"],
                away_team=r["away_team"],
                kickoff_utc=r["kickoff_utc"],
                stage=r["stage"],
                stage_multiplier=float(r["stage_multiplier"]),
                model_p=model_p,
                market_p=market_p,
                model_weight=mw,
                blended_p=blended,
                shrinkage_factor=shrinkage_factor,
                recommended_p=recommended,
                last_submitted_p=last_p,
                last_submitted_at=r["last_submitted_at"],
                drift=drift,
                expected_points=expected_points_if_calibrated(
                    recommended, float(r["stage_multiplier"])
                ),
            )
        )
    return recs


def log_submission(
    *,
    question_id: str,
    submitted_p: float,
    recommendation: Recommendation,
    override_reason: str | None = None,
    phase: int = 1,
    db_path: Path | str = DB_PATH,
) -> int:
    """Record a submission to the audit log.

    The Cup is manual: user moves the slider on sportspredict.com, then
    clicks "log" here so we have a record of what was actually submitted.
    Returns the new submission_id.
    """
    if not 0.0 <= submitted_p <= 1.0:
        raise ValueError(f"submitted_p must be in [0, 1], got {submitted_p}")
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO submissions
              (question_id, phase, submitted_p, model_p, market_p,
               blend_weight, shrinkage_factor, override_reason,
               was_human_approved)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                question_id,
                phase,
                submitted_p,
                recommendation.model_p,
                recommendation.market_p,
                recommendation.model_weight,
                recommendation.shrinkage_factor,
                override_reason,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
