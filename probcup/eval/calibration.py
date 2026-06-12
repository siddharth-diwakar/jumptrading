"""Calibration + kill switch evaluation (PRD §10).

Pulls every settled question, computes:
- Per-family Brier (target ≤ 0.20, kill at > 0.24 per PRD §10.3)
- Per-family realized points
- Expected Calibration Error (ECE) — binned predicted vs realized
- Kill switch flags

Kill switches per PRD §10.3:
1. Brier > 0.24 over ≥ 30 settled q's   → "retire" the family (model_p → 50%).
2. Family ECE > 8%                       → "recalibrate" (apply isotonic later).
3. Mean realized points < 0 over ≥ 30 q's → "fall back to 50%".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from probcup.data.db import DB_PATH, connect

KILL_BRIER_THRESHOLD = 0.24
KILL_ECE_THRESHOLD = 0.08
KILL_POINTS_PER_Q_THRESHOLD = 0.0
MIN_SETTLED_FOR_KILL = 30


@dataclass(frozen=True)
class FamilyMetrics:
    family: str
    n_settled: int
    brier: float
    ece: float
    mean_points: float
    total_points: float
    kill_flags: list[str]


def per_family_metrics(db_path: Path | str = DB_PATH) -> list[FamilyMetrics]:
    """Return one FamilyMetrics per family that has at least one settled q."""
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT q.question_family AS family,
                   o.outcome,
                   o.brier_score,
                   o.points_estimate,
                   fs.submitted_p
            FROM outcomes o
            JOIN questions q ON q.question_id = o.question_id
            LEFT JOIN final_submissions fs ON fs.question_id = q.question_id
            """,
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return []

    out: list[FamilyMetrics] = []
    for family, sub in df.groupby("family"):
        n = len(sub)
        with_brier = sub.dropna(subset=["brier_score"])
        brier = float(with_brier["brier_score"].mean()) if not with_brier.empty else float("nan")
        mean_pts = float(with_brier["points_estimate"].mean()) if not with_brier.empty else 0.0
        total_pts = float(with_brier["points_estimate"].sum()) if not with_brier.empty else 0.0
        ece = expected_calibration_error(
            with_brier["submitted_p"].to_numpy(),
            with_brier["outcome"].to_numpy(),
        ) if not with_brier.empty else float("nan")

        flags: list[str] = []
        if n >= MIN_SETTLED_FOR_KILL:
            if not np.isnan(brier) and brier > KILL_BRIER_THRESHOLD:
                flags.append(f"retire (Brier {brier:.3f} > {KILL_BRIER_THRESHOLD})")
            if not np.isnan(ece) and ece > KILL_ECE_THRESHOLD:
                flags.append(f"recalibrate (ECE {ece:.3f} > {KILL_ECE_THRESHOLD})")
            if mean_pts < KILL_POINTS_PER_Q_THRESHOLD:
                flags.append(f"fall-back-to-50% (mean pts {mean_pts:.2f} < 0)")

        out.append(
            FamilyMetrics(
                family=str(family),
                n_settled=int(n),
                brier=brier,
                ece=ece,
                mean_points=mean_pts,
                total_points=total_pts,
                kill_flags=flags,
            )
        )
    return sorted(out, key=lambda m: -m.total_points)


def expected_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> float:
    """Standard ECE: |bin_avg_pred − bin_avg_outcome| weighted by bin size."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    if probs.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize gives 1..n_bins for values in (0, 1]; clip to keep stable.
    idx = np.clip(np.digitize(probs, bins, right=False) - 1, 0, n_bins - 1)
    ece = 0.0
    n = probs.size
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        bin_pred = probs[mask].mean()
        bin_out = outcomes[mask].mean()
        ece += (mask.sum() / n) * abs(bin_pred - bin_out)
    return float(ece)


def calibration_buckets(db_path: Path | str = DB_PATH, n_bins: int = 10) -> pd.DataFrame:
    """Bin all settled submissions for a calibration plot."""
    with connect(db_path) as conn:
        df = pd.read_sql(
            """
            SELECT fs.submitted_p AS p, o.outcome
            FROM outcomes o
            JOIN final_submissions fs ON fs.question_id = o.question_id
            WHERE fs.submitted_p IS NOT NULL
            """,
            conn,
        )
    if df.empty:
        return pd.DataFrame(columns=["bin_left", "bin_right", "n", "pred", "realized"])
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df["bin"] = np.clip(np.digitize(df["p"], bins) - 1, 0, n_bins - 1)
    g = df.groupby("bin").agg(n=("p", "size"), pred=("p", "mean"), realized=("outcome", "mean"))
    g["bin_left"] = bins[g.index]
    g["bin_right"] = bins[g.index + 1]
    return g.reset_index(drop=True)[["bin_left", "bin_right", "n", "pred", "realized"]]


def running_totals(db_path: Path | str = DB_PATH) -> dict[str, float]:
    """Headline scoreboard numbers."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n, SUM(points_estimate) AS pts,"
            " AVG(brier_score) AS brier"
            " FROM outcomes WHERE points_estimate IS NOT NULL"
        ).fetchone()
    return {
        "n_settled": int(row["n"] or 0),
        "total_points": float(row["pts"] or 0.0),
        "mean_brier": float(row["brier"]) if row["brier"] is not None else float("nan"),
    }
