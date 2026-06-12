"""Trader — converts priced predictions in the DB into platform submissions.

For each open question with a model probability and a `platform_market_id`:
  - Apply the project's standard shrinkage (PRD §9.1).
  - Clamp to an integer in [10, 90] (the API accepts 1–99 but we refuse to
    submit beyond 10/90 to enforce the §4.1 overconfidence hard rule).
  - If we already submitted for this market on this run cycle, PATCH the
    existing prediction. Otherwise POST a new one.
  - Log every action to `submissions` with audit fields.

The trader **batches** within the platform's 50-per-request limit and respects
the 60 req/min global rate via the client's throttle.

Dry-run mode prints the batches it would send but performs no platform writes.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from probcup.data.db import DB_PATH, connect
from probcup.decision.shrinkage import DEFAULT_FACTOR_UNVALIDATED, shrink
from probcup.sportspredict.client import SportsPredictClient

# Pre-submit guards — we never send a probability outside this band.
SAFE_MIN_PCT = 10
SAFE_MAX_PCT = 90
DEFAULT_BATCH_SIZE = 50  # platform max


@dataclass
class TradeReport:
    candidates: int = 0
    skipped_no_model: int = 0
    skipped_zero_edge: int = 0
    skipped_clamped_extreme: int = 0
    skipped_no_market_id: int = 0
    new_submissions: int = 0
    updates: int = 0
    failures: int = 0
    dry_run: bool = False


@dataclass
class _Pending:
    question_id: str
    platform_market_id: str
    family: str
    model_p: float
    shrunk_p: float
    submit_pct: int
    existing_prediction_id: str | None
    last_submitted_p: float | None
    stage_multiplier: float


def _collect_pending(
    *, conn: sqlite3.Connection, shrinkage_factor: float, lobby_id: str
) -> list[_Pending]:
    """Pull every priced market that's eligible for submission."""
    rows = conn.execute(
        """
        SELECT
            q.question_id, q.question_family, q.platform_market_id,
            (SELECT raw_p FROM predictions
              WHERE question_id = q.question_id
              ORDER BY created_at DESC LIMIT 1) AS model_p,
            (SELECT platform_prediction_id FROM submissions
              WHERE question_id = q.question_id
                AND platform_prediction_id IS NOT NULL
              ORDER BY submission_id DESC LIMIT 1) AS existing_pred_id,
            (SELECT submitted_p FROM final_submissions
              WHERE question_id = q.question_id) AS last_p,
            m.stage_multiplier
        FROM questions q
        JOIN matches m ON m.match_id = q.match_id
        WHERE q.status IN ('open', 'closed')
          AND m.status = 'scheduled'
          AND q.platform_market_id IS NOT NULL
        """,
    ).fetchall()

    pending: list[_Pending] = []
    for r in rows:
        if r["model_p"] is None:
            continue
        model_p = float(r["model_p"])
        shrunk = shrink(model_p, factor=shrinkage_factor)
        # API takes integer percent; round half to even by default.
        pct = int(round(shrunk * 100))
        if pct < SAFE_MIN_PCT: pct = SAFE_MIN_PCT
        if pct > SAFE_MAX_PCT: pct = SAFE_MAX_PCT
        pending.append(_Pending(
            question_id=r["question_id"],
            platform_market_id=r["platform_market_id"],
            family=r["question_family"],
            model_p=model_p,
            shrunk_p=shrunk,
            submit_pct=pct,
            existing_prediction_id=r["existing_pred_id"],
            last_submitted_p=float(r["last_p"]) if r["last_p"] is not None else None,
            stage_multiplier=float(r["stage_multiplier"]),
        ))
    return pending


def _batches(seq: list, size: int) -> Iterable[list]:
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def _record_submission(
    conn: sqlite3.Connection,
    *,
    pending: _Pending,
    kind: str,
    platform_prediction_id: str | None,
    platform_ack: dict | None,
    shrinkage_factor: float,
) -> None:
    conn.execute(
        """
        INSERT INTO submissions
          (question_id, phase, submitted_p, model_p, shrinkage_factor,
           was_human_approved, platform_ack, platform_prediction_id,
           submission_kind)
        VALUES (?, 3, ?, ?, ?, 0, ?, ?, ?)
        """,
        (
            pending.question_id,
            pending.submit_pct / 100.0,
            pending.model_p,
            shrinkage_factor,
            json.dumps(platform_ack) if platform_ack else None,
            platform_prediction_id,
            kind,
        ),
    )


def trade(
    *,
    dry_run: bool = True,
    shrinkage_factor: float = DEFAULT_FACTOR_UNVALIDATED,
    db_path: Path | str = DB_PATH,
    drift_threshold_pct: int = 3,
    min_edge_pp: int = 1,
) -> TradeReport:
    """Submit / update every eligible priced prediction on the platform."""
    rpt = TradeReport(dry_run=dry_run)

    with SportsPredictClient() as api, connect(db_path) as conn:
        lobbies = api.list_lobbies()
        if not lobbies:
            raise RuntimeError("No lobbies — can't trade.")
        lobby_id = lobbies[0].id

        pending = _collect_pending(
            conn=conn, shrinkage_factor=shrinkage_factor, lobby_id=lobby_id,
        )
        rpt.candidates = len(pending)

        # Apply the zero-edge cutoff — skip submissions where our shrunken
        # value is within `min_edge_pp` of 50%. These have ~0 expected points
        # and add noise to the audit trail.
        if min_edge_pp > 0:
            kept = []
            for p in pending:
                if abs(p.submit_pct - 50) < min_edge_pp:
                    rpt.skipped_zero_edge += 1
                else:
                    kept.append(p)
            pending = kept

        # Partition: new POSTs vs PATCHes vs no-op (already at the submit value).
        new_subs: list[_Pending] = []
        updates: list[_Pending] = []
        for p in pending:
            if p.last_submitted_p is None or p.existing_prediction_id is None:
                new_subs.append(p)
                continue
            # If the int-percent submit value is unchanged within drift, skip.
            last_pct = int(round(p.last_submitted_p * 100))
            if abs(p.submit_pct - last_pct) < drift_threshold_pct:
                continue
            updates.append(p)

        print(
            f"Pending: {len(pending)}  "
            f"→ new POST: {len(new_subs)}  · PATCH updates: {len(updates)}  "
            f"({'DRY RUN' if dry_run else 'LIVE'})"
        )

        # --- Batch the POSTs.
        for batch in _batches(new_subs, DEFAULT_BATCH_SIZE):
            preds = [(p.platform_market_id, p.submit_pct) for p in batch]
            if dry_run:
                for p in batch:
                    print(f"  POST  {p.submit_pct:>3d}%  {p.family:25s}  {p.question_id}")
                rpt.new_submissions += len(batch)
                continue
            try:
                resp = api.submit_batch(lobby_id=lobby_id, predictions=preds)
                ack_results = (resp or {}).get("results", [])
                ack_by_market = {r.get("market_id"): r for r in ack_results}
                for p in batch:
                    ack = ack_by_market.get(p.platform_market_id, {})
                    if ack.get("success"):
                        ppid = ack.get("trade", {}).get("id")
                        _record_submission(
                            conn, pending=p, kind="api_create",
                            platform_prediction_id=ppid,
                            platform_ack=ack,
                            shrinkage_factor=shrinkage_factor,
                        )
                        rpt.new_submissions += 1
                    else:
                        rpt.failures += 1
                conn.commit()
            except Exception as exc:  # noqa: BLE001
                print(f"  batch POST failed: {exc}")
                rpt.failures += len(batch)

        # --- PATCH updates (one-at-a-time; no batch PATCH endpoint).
        for p in updates:
            if dry_run:
                last_pct = int(round((p.last_submitted_p or 0.0) * 100))
                print(f"  PATCH {last_pct:>3d}%→{p.submit_pct:>3d}%  {p.family:25s}  {p.question_id}")
                rpt.updates += 1
                continue
            try:
                resp = api.update_prediction(
                    prediction_id=p.existing_prediction_id,
                    probability_pct=p.submit_pct,
                )
                _record_submission(
                    conn, pending=p, kind="api_update",
                    platform_prediction_id=resp.id,
                    platform_ack={"id": resp.id, "probability": resp.probability},
                    shrinkage_factor=shrinkage_factor,
                )
                rpt.updates += 1
                conn.commit()
            except Exception as exc:  # noqa: BLE001
                print(f"  PATCH {p.question_id} failed: {exc}")
                rpt.failures += 1

    return rpt


def print_report(rpt: TradeReport) -> None:
    print()
    print(f"{'='*60}")
    print(f"  TRADE REPORT  ({'DRY RUN' if rpt.dry_run else 'LIVE'})")
    print(f"{'='*60}")
    print(f"  candidates considered : {rpt.candidates}")
    print(f"  skipped (zero edge)   : {rpt.skipped_zero_edge}")
    print(f"  new submissions       : {rpt.new_submissions}")
    print(f"  PATCH updates         : {rpt.updates}")
    print(f"  failures              : {rpt.failures}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true",
                        help="Actually submit. Default is dry-run.")
    parser.add_argument("--shrinkage", type=float, default=DEFAULT_FACTOR_UNVALIDATED)
    parser.add_argument("--min-edge-pp", type=int, default=1,
                        help="Skip submissions within this many pp of 50%.")
    args = parser.parse_args()
    rpt = trade(
        dry_run=not args.live,
        shrinkage_factor=args.shrinkage,
        min_edge_pp=args.min_edge_pp,
    )
    print_report(rpt)
