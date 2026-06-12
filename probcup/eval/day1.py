"""Day-1 fitter + predictor.

Fit Dixon-Coles on all settled international results through today, then
produce predictions for the next N days of World Cup fixtures. Writes a
model_version row + one `predictions` row per (question, model_version).

Run:
    uv run python -m probcup.eval.day1                # default: next 2 days
    uv run python -m probcup.eval.day1 --days 7
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import math

import pandas as pd

from probcup.data.db import DB_PATH, connect
from probcup.ingest.historical import RAW_DIR as INTL_RAW_DIR
from probcup.models import cards as cards_model
from probcup.models import corners as corners_model
from probcup.models import first_event as first_event_model
from probcup.models import offsides as offsides_model
from probcup.models import penalty as penalty_model
from probcup.models.match_outcome import DixonColes

def fit_today() -> DixonColes:
    src = INTL_RAW_DIR / "results.csv"
    df = pd.read_csv(src, parse_dates=["date"])
    settled = df.dropna(subset=["home_score", "away_score"])
    as_of = date.today()
    model = DixonColes()
    model.fit(settled, as_of=as_of)
    return model


def upcoming_fixtures(days: int, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    end = (date.today() + timedelta(days=days)).isoformat()
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT match_id, stage, stage_multiplier, home_team, away_team,
                   kickoff_utc, is_neutral
            FROM matches
            WHERE kickoff_utc >= ? AND kickoff_utc < ?
            ORDER BY kickoff_utc
            """,
            (date.today().isoformat(), end),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def _register_model_version(conn: sqlite3.Connection, model: DixonColes) -> int:
    cur = conn.execute(
        """
        INSERT INTO model_versions (model_name, version_tag, params, notes)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(model_name, version_tag) DO UPDATE SET
            params = excluded.params,
            notes  = excluded.notes
        RETURNING model_version_id
        """,
        (
            model.name,
            f"{model.version}-{date.today().isoformat()}",
            json.dumps({
                "time_decay": model.time_decay,
                "n_teams": len(model.params.teams) if model.params else 0,
                "home_advantage": model.params.home_advantage if model.params else None,
                "intercept": model.params.intercept if model.params else None,
                "rho": model.params.rho if model.params else None,
            }),
            "Day-1 fit on all settled international results",
        ),
    )
    return int(cur.fetchone()[0])


def _ensure_question(
    conn: sqlite3.Connection,
    *,
    question_id: str,
    match_id: str,
    family: str,
    text: str,
    payload: dict,
    closes_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO questions (question_id, match_id, question_family,
                               question_text, payload, closes_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(question_id) DO UPDATE SET
            question_text = excluded.question_text,
            payload       = excluded.payload,
            closes_at     = excluded.closes_at
        """,
        (question_id, match_id, family, text, json.dumps(payload), closes_at),
    )


def _record_prediction(
    conn: sqlite3.Connection,
    *,
    question_id: str,
    model_version_id: int,
    raw_p: float,
    features: dict,
) -> None:
    conn.execute(
        """
        INSERT INTO predictions (question_id, model_version_id, raw_p, features)
        VALUES (?, ?, ?, ?)
        """,
        (question_id, model_version_id, raw_p, json.dumps(features)),
    )


def predict_upcoming(model: DixonColes, fx: pd.DataFrame) -> pd.DataFrame:
    rows = []
    with connect(DB_PATH) as conn:
        mv_id = _register_model_version(conn, model)
        for _, m in fx.iterrows():
            neutral = bool(m["is_neutral"])
            try:
                probs = model.outcome_probs(
                    m["home_team"],
                    m["away_team"],
                    neutral=neutral,
                    competition="FIFA World Cup",
                )
            except KeyError:
                continue

            base_features = {
                "lambda_home": probs["lambda_home"],
                "lambda_away": probs["lambda_away"],
                "neutral": neutral,
                "competition": "FIFA World Cup",
            }

            stage = m["stage"]
            home = m["home_team"]
            away = m["away_team"]
            lh = probs["lambda_home"]
            la = probs["lambda_away"]

            # Per-team corner intensity from Dixon-Coles attack params.
            # exp(attack) ∈ ~[0.7, 1.4]; the mean across teams is constrained
            # to 0 so the factor is naturally centered on 1.
            if model.params is not None:
                h_idx = model.params.index(home)
                a_idx = model.params.index(away)
                home_intensity = float(math.exp(model.params.attack[h_idx]))
                away_intensity = float(math.exp(model.params.attack[a_idx]))
            else:
                home_intensity = away_intensity = 1.0

            # Atomic Poisson families (PRD §5.2–§5.4, §5.8.5).
            p_off_home_2plus = offsides_model.p_team_at_least(2)
            p_off_away_2plus = offsides_model.p_team_at_least(2)
            p_cards_4plus = cards_model.p_match_at_least(4, stage=stage)
            p_cards_5plus = cards_model.p_match_at_least(5, stage=stage)
            p_cards_2h_2plus = cards_model.p_half_at_least(2, half="2h", stage=stage)
            p_corners_total_9plus = corners_model.p_total_at_least(
                9, home_intensity=home_intensity, away_intensity=away_intensity
            )
            p_corners_total_11plus = corners_model.p_total_at_least(
                11, home_intensity=home_intensity, away_intensity=away_intensity
            )
            p_corners_ht_total_5plus = corners_model.p_total_at_least(
                5, half="ht",
                home_intensity=home_intensity, away_intensity=away_intensity,
            )

            # First-event (PRD §5.6).
            p_goal_first15 = first_event_model.p_goal_in_first(15, lh, la)
            p_home_scores_first = first_event_model.p_team_scores_first(
                lh, la, team="home"
            )
            p_away_scores_first = first_event_model.p_team_scores_first(
                lh, la, team="away"
            )

            # Half-specific (PRD §5.8.3).
            half = model.half_specific_probs(
                home, away, neutral=neutral, competition="FIFA World Cup"
            )

            # Penalty awarded (PRD §5.8.2).
            p_pen = penalty_model.p_at_least_one(stage=stage)

            # Comparative HT corners (PRD §5.2 / §5.8.4) — uses per-team
            # intensity factors so the answer is meaningful.
            from probcup.models._poisson import p_a_greater_b
            p_home_more_corners_ht = p_a_greater_b(
                corners_model.lambda_team(
                    "ht", intensity_factor=home_intensity
                ),
                corners_model.lambda_team(
                    "ht", intensity_factor=away_intensity
                ),
            )
            # Comparative shots-on-target in the 2H (PRD §5.8.4) — re-uses
            # the corners intensity as a proxy for attacking pressure. Coarse
            # but better than 50/50 when one side is clearly stronger.
            # Typical SoT per team per match ≈ 4.5; 55% in 2H.
            sot_per_team_2h_baseline = 4.5 * 0.55
            p_home_more_sot_2h = p_a_greater_b(
                sot_per_team_2h_baseline * home_intensity,
                sot_per_team_2h_baseline * away_intensity,
            )
            for family, side, p, text in [
                ("1x2", "home", probs["p_home"], f"Will {home} win vs {away}?"),
                ("1x2", "draw", probs["p_draw"], f"Will {home} vs {away} draw?"),
                ("1x2", "away", probs["p_away"], f"Will {away} win vs {home}?"),
                ("totals", "over_2_5", probs["p_over_2_5"], "Over 2.5 total goals?"),
                ("btts", "yes", probs["p_btts"], "Both teams to score?"),
                ("compound", "btts_and_over_2_5", probs["p_btts_and_over_2_5"],
                 "Both teams to score AND over 2.5 goals?"),
                ("offsides_2plus", "home", p_off_home_2plus,
                 f"Will {home} be caught offside 2 or more times?"),
                ("offsides_2plus", "away", p_off_away_2plus,
                 f"Will {away} be caught offside 2 or more times?"),
                ("cards_match", "4plus", p_cards_4plus,
                 "Will there be 4 or more total cards shown?"),
                ("cards_match", "5plus", p_cards_5plus,
                 "Will there be 5 or more total cards shown?"),
                ("cards_half", "2h_2plus", p_cards_2h_2plus,
                 "Will there be 2 or more cards shown in the second half?"),
                ("corners_ht", "total_5plus", p_corners_ht_total_5plus,
                 "Will there be 5 or more total corners in the first half?"),
                ("corners_ht", "total_9plus", p_corners_total_9plus,
                 "Will there be 9 or more total corners in the match?"),
                ("corners_ht", "total_11plus", p_corners_total_11plus,
                 "Will there be 11 or more total corners in the match?"),
                ("first_event", "goal_first15", p_goal_first15,
                 "Will there be a goal in the first 15 minutes?"),
                ("first_event", "home_scores_first", p_home_scores_first,
                 f"Will {home} score first?"),
                ("first_event", "away_scores_first", p_away_scores_first,
                 f"Will {away} score first?"),
                ("ht_state", "tied", half["p_ht_tied"],
                 "Will the match be tied at halftime?"),
                ("half_team", "home_2h", half["p_home_scores_2h"],
                 f"Will {home} score in the second half?"),
                ("half_team", "away_2h", half["p_away_scores_2h"],
                 f"Will {away} score in the second half?"),
                ("penalty", "yes", p_pen,
                 "Will a penalty kick be awarded in the match?"),
                ("corners_ht_comparative", "home_more", p_home_more_corners_ht,
                 f"Will {home} have more corners than {away} at halftime?"),
                ("sot_comparative", "home_more_2h", p_home_more_sot_2h,
                 f"Will {home} have more shots on target than {away} in the 2nd half?"),
            ]:
                qid = f"{m['match_id']}-{family}-{side}"
                _ensure_question(
                    conn,
                    question_id=qid,
                    match_id=m["match_id"],
                    family=family,
                    text=text,
                    payload={"side": side, "neutral": neutral},
                    closes_at=m["kickoff_utc"],
                )
                _record_prediction(
                    conn,
                    question_id=qid,
                    model_version_id=mv_id,
                    raw_p=p,
                    features=base_features,
                )
                rows.append({
                    "match_id": m["match_id"],
                    "home": m["home_team"],
                    "away": m["away_team"],
                    "family": family,
                    "side": side,
                    "p": p,
                })
        conn.commit()
    return pd.DataFrame(rows)


def main(days: int) -> None:
    print(f"Fitting Dixon-Coles as of {date.today()}…")
    model = fit_today()
    fx = upcoming_fixtures(days)
    print(f"Predicting {len(fx)} fixtures in the next {days} day(s).")
    out = predict_upcoming(model, fx)
    if out.empty:
        print("No predictions written.")
        return
    print()
    pivot = out.pivot_table(
        index=["match_id", "home", "away"],
        columns=["family", "side"],
        values="p",
    )
    print(pivot.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=2)
    args = parser.parse_args()
    main(args.days)
