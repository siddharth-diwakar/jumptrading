"""Ad-hoc player-prop calculator (PRD §5.5).

When the platform asks "Will Lionel Messi take 3 or more shots?", come here.

Workflow:
1. Pick the match and enter player + stat info.
2. Read the recommended % at the top.
3. Move the sportspredict.com slider to match.
4. Click "Log" — the question is persisted to the SQLite DB the same way
   pre-fit predictions are, so it shows up in the main dashboard's history.

Run:
    uv run streamlit run probcup/eval/props_calculator.py --server.port 8889
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import sqlite3
from datetime import datetime, timezone

import streamlit as st

from probcup.data.db import DB_PATH, connect
from probcup.decision.recommend import (
    Recommendation,
    expected_points_if_calibrated,
    log_submission,
)
from probcup.decision.shrinkage import (
    DEFAULT_FACTOR_TRUSTED,
    DEFAULT_FACTOR_UNVALIDATED,
    DEFAULT_FACTOR_VALIDATED,
    shrink,
)
from probcup.models.player_props import (
    MINIMUM_EXPECTED_MINUTES,
    PropQuery,
    expected_lambda,
    prop_probability,
)

st.set_page_config(
    page_title="Probability Cup — Player Props Calculator",
    layout="centered",
)

# -------------------------------------------------------------------------
# Sidebar — shrinkage dial, shared with main dashboard semantics
# -------------------------------------------------------------------------
st.sidebar.header("Settings")
shrinkage_label_to_value = {
    f"Cautious ({DEFAULT_FACTOR_UNVALIDATED:.0%})": DEFAULT_FACTOR_UNVALIDATED,
    f"Standard ({DEFAULT_FACTOR_VALIDATED:.0%})": DEFAULT_FACTOR_VALIDATED,
    f"Aggressive ({DEFAULT_FACTOR_TRUSTED:.0%})": DEFAULT_FACTOR_TRUSTED,
}
shrinkage_label = st.sidebar.radio(
    "Confidence dial",
    list(shrinkage_label_to_value.keys()),
    index=0,
    help=(
        "Player props are noisier than team-level models because of minutes "
        "and matchup uncertainty. Start cautious."
    ),
)
shrinkage_factor = shrinkage_label_to_value[shrinkage_label]


# -------------------------------------------------------------------------
# Match picker — needed so the submission attaches to a real match row
# -------------------------------------------------------------------------
@st.cache_data(ttl=60)
def _upcoming_matches() -> list[dict]:
    today = datetime.now(timezone.utc).date().isoformat()
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT match_id, stage, stage_multiplier, home_team, away_team,
                   kickoff_utc, is_neutral
            FROM matches
            WHERE substr(kickoff_utc, 1, 10) >= ?
            ORDER BY kickoff_utc
            LIMIT 200
            """,
            (today,),
        ).fetchall()
    return [dict(r) for r in rows]


matches = _upcoming_matches()
if not matches:
    st.error(
        "No upcoming matches in the DB. Run "
        "`uv run python -m probcup.ingest.fixtures` first."
    )
    st.stop()


def _match_label(m: dict) -> str:
    return (
        f"{m['kickoff_utc'][:10]}  ·  {m['home_team']} vs {m['away_team']}  "
        f"({m['stage']}, {m['stage_multiplier']:.0f}×)"
    )


st.title("⚽ Player Props Calculator")
st.caption(
    "Use this when the platform asks 'Will Player Y record ≥ Z of stat?'. "
    "PRD §5.5 hard rule: **skip if expected minutes < 45**."
)

match = st.selectbox("Match", matches, format_func=_match_label)

# -------------------------------------------------------------------------
# Player + stat inputs
# -------------------------------------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    player = st.text_input("Player name", placeholder="e.g. Lionel Messi")
    team_side = st.radio(
        "Team",
        options=["home", "away"],
        format_func=lambda s: match["home_team"] if s == "home" else match["away_team"],
        horizontal=True,
    )
    stat = st.selectbox(
        "Stat",
        options=[
            "shots", "shots_on_target", "goals", "assists", "key_passes",
            "passes", "tackles", "fouls",
        ],
    )
    threshold = st.number_input(
        "Threshold (≥)", min_value=1, max_value=20, value=2, step=1,
        help="The 'k' in 'Will player record k or more of stat?'.",
    )

with col_right:
    per_90 = st.number_input(
        "Per-90 rate",
        min_value=0.0, max_value=20.0, value=2.5, step=0.1, format="%.2f",
        help="Player's recent per-90 average for this stat (last 18 months club + intl).",
    )
    expected_minutes = st.number_input(
        "Expected minutes",
        min_value=0.0, max_value=120.0, value=80.0, step=1.0,
        help=f"PRD §5.5: skip the question if < {MINIMUM_EXPECTED_MINUTES:.0f}.",
    )
    matchup_factor = st.slider(
        "Matchup factor",
        min_value=0.5, max_value=1.5, value=1.0, step=0.05,
        help="> 1: opponent concedes more than average. < 1: tougher matchup.",
    )
    international_form_factor = st.slider(
        "International form factor",
        min_value=0.5, max_value=1.2, value=0.85, step=0.05,
        help="Default 0.85 (international form below club form). 1.0 if the per-90 is already from international-only data.",
    )

# -------------------------------------------------------------------------
# Compute
# -------------------------------------------------------------------------
query = PropQuery(
    player=player or "Unknown",
    stat=stat,
    per_90=per_90,
    expected_minutes=expected_minutes,
    threshold=int(threshold),
    matchup_factor=matchup_factor,
    international_form_factor=international_form_factor,
)
lam = expected_lambda(query)
raw_p = prop_probability(query)


st.divider()

if raw_p is None:
    st.warning(
        f"**Skip this question.** Expected minutes = {expected_minutes:.0f} "
        f"< {MINIMUM_EXPECTED_MINUTES:.0f}. Per PRD §5.5, minutes are too "
        "uncertain to model reliably below this threshold."
    )
    st.stop()

recommended = shrink(raw_p, factor=shrinkage_factor)
exp_pts = expected_points_if_calibrated(
    recommended, float(match["stage_multiplier"])
)

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Expected stat (λ)", f"{lam:.2f}")
col_b.metric("Raw model %", f"{raw_p * 100:.0f}%")
col_c.metric("Set slider to", f"{recommended * 100:.0f}%")
col_d.metric(
    "Expected points",
    f"{exp_pts:+.1f}",
    help=(
        "Assumes you are calibrated to the recommended % and the field "
        "averages Brier ≈ 0.25 (everyone clicks 50%)."
    ),
)

st.caption(
    f"Player props summary: {player or 'Player'} on {team_side} side, "
    f"P({stat} ≥ {int(threshold)}) given λ = {lam:.2f}."
)


# -------------------------------------------------------------------------
# Log
# -------------------------------------------------------------------------
st.divider()
st.subheader("Log this submission")

entered_pct = st.number_input(
    "I submitted (%)",
    min_value=0, max_value=100, value=int(round(recommended * 100)), step=1,
)


def _ensure_player_prop_question(
    conn: sqlite3.Connection,
    *,
    match_id: str,
    question_id: str,
    text: str,
    payload: dict,
    closes_at: str,
) -> None:
    conn.execute(
        """
        INSERT INTO questions
            (question_id, match_id, question_family, question_text, payload, closes_at)
        VALUES (?, ?, 'player_prop', ?, ?, ?)
        ON CONFLICT(question_id) DO UPDATE SET
            question_text = excluded.question_text,
            payload       = excluded.payload,
            closes_at     = excluded.closes_at
        """,
        (question_id, match_id, text, json.dumps(payload), closes_at),
    )


def _record_prop_prediction(
    conn: sqlite3.Connection,
    *,
    question_id: str,
    raw_p: float,
    features: dict,
) -> None:
    # Use a permanent "player_props" model_version row, lazy-created.
    cur = conn.execute(
        """
        INSERT INTO model_versions (model_name, version_tag, notes)
        VALUES ('player_props', 'v0.1.0', 'Calculator-driven props')
        ON CONFLICT(model_name, version_tag) DO UPDATE SET
            notes = excluded.notes
        RETURNING model_version_id
        """
    )
    mv_id = cur.fetchone()[0]
    conn.execute(
        "INSERT INTO predictions (question_id, model_version_id, raw_p, features)"
        " VALUES (?, ?, ?, ?)",
        (question_id, mv_id, raw_p, json.dumps(features)),
    )


if st.button("Log submission", type="primary", use_container_width=True):
    if not player:
        st.error("Enter a player name first.")
    else:
        slug = (
            player.lower().replace(" ", "-") + f"-{stat}-{int(threshold)}plus"
        )
        question_id = f"{match['match_id']}-prop-{slug}"
        text = f"Will {player} record {int(threshold)} or more {stat.replace('_', ' ')}?"
        features = {
            "stat": stat,
            "per_90": per_90,
            "expected_minutes": expected_minutes,
            "matchup_factor": matchup_factor,
            "international_form_factor": international_form_factor,
            "lambda": lam,
            "team_side": team_side,
        }
        with connect() as conn:
            _ensure_player_prop_question(
                conn,
                match_id=match["match_id"],
                question_id=question_id,
                text=text,
                payload=features,
                closes_at=match["kickoff_utc"],
            )
            _record_prop_prediction(
                conn,
                question_id=question_id,
                raw_p=raw_p,
                features=features,
            )
            conn.commit()

        # Build a Recommendation-shaped record so log_submission can write the
        # audit row with the same fields as the main dashboard.
        rec_for_log = Recommendation(
            question_id=question_id,
            match_id=match["match_id"],
            family="player_prop",
            question_text=text,
            home_team=match["home_team"],
            away_team=match["away_team"],
            kickoff_utc=match["kickoff_utc"],
            stage=match["stage"],
            stage_multiplier=float(match["stage_multiplier"]),
            model_p=raw_p,
            market_p=None,
            model_weight=1.0,
            blended_p=raw_p,
            shrinkage_factor=shrinkage_factor,
            recommended_p=recommended,
            last_submitted_p=None,
            last_submitted_at=None,
            drift=None,
            expected_points=exp_pts,
        )
        log_submission(
            question_id=question_id,
            submitted_p=float(entered_pct) / 100.0,
            recommendation=rec_for_log,
            override_reason=(
                None
                if abs(entered_pct / 100.0 - recommended) <= 5e-3
                else f"override {entered_pct}% vs rec {int(round(recommended * 100))}%"
            ),
        )
        st.success(f"Logged {entered_pct}% for {player} {stat} ≥ {int(threshold)}.")
        st.toast("Audit row written.", icon="✅")
