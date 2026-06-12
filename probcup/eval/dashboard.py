"""Streamlit dashboard for manual submission on sportspredict.com.

Run:
    uv run streamlit run probcup/eval/dashboard.py

Workflow (PRD §8.4):
1. Read the "Set slider to" percentage for a question.
2. Move the sportspredict.com slider to match in your browser.
3. Click "Log" here so we keep an audit trail.
"""

from __future__ import annotations

# Ensure the project root is importable when streamlit runs this as a script
# rather than via `python -m`. Has to happen before any `from probcup …` import.
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import io
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from probcup.decision.recommend import (
    Recommendation,
    load_recommendations,
    log_submission,
)
from probcup.decision.shrinkage import (
    DEFAULT_FACTOR_TRUSTED,
    DEFAULT_FACTOR_UNVALIDATED,
    DEFAULT_FACTOR_VALIDATED,
)

st.set_page_config(
    page_title="Probability Cup — Submission Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Human-readable labels keyed by the internal `question_family` slug.
FAMILY_LABEL = {
    "1x2": "Match result",
    "totals": "Total goals",
    "btts": "Both teams to score",
    "compound": "BTTS + Over 2.5",
    "corners_ht": "Corners",
    "corners_ht_comparative": "Corners (A vs B)",
    "cards_match": "Cards (full match)",
    "cards_half": "Cards (per half)",
    "offsides_2plus": "Offsides (2+)",
    "player_prop": "Player prop",
    "first_event": "First goal / opening",
    "knockout": "Knockout outcome",
    "penalty": "Penalty awarded",
    "ht_state": "Halftime score",
    "half_team": "Team scores in 2H",
    "sot_comparative": "Shots on target (A vs B)",
}

STATUS_COLORS = {
    "never":   "#7a2222",   # red — never submitted
    "drifted": "#7a5a22",   # amber — recommendation moved
    "fresh":   "#22542a",   # green — already logged
}
STATUS_EMOJI = {"never": "🔴", "drifted": "🟡", "fresh": "🟢"}
STATUS_LABEL = {
    "never":   "Not yet logged",
    "drifted": "Needs re-submission",
    "fresh":   "Already logged",
}


def _pct(p: float | None, places: int = 0) -> str:
    """0.6803 → '68%'. None → '—'."""
    if p is None:
        return "—"
    return f"{p * 100:.{places}f}%"


def _pp(x: float | None) -> str:
    """Signed pp diff. 0.018 → '+1.8 pp'."""
    if x is None:
        return "—"
    return f"{x * 100:+.1f} pp"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("View")

horizon_hours = st.sidebar.slider(
    "Look ahead (hours)",
    min_value=4, max_value=240, value=72, step=4,
    help="Show questions for matches kicking off within this many hours.",
)

shrinkage_label_to_value = {
    f"Cautious ({DEFAULT_FACTOR_UNVALIDATED:.0%})":  DEFAULT_FACTOR_UNVALIDATED,
    f"Standard ({DEFAULT_FACTOR_VALIDATED:.0%})":    DEFAULT_FACTOR_VALIDATED,
    f"Aggressive ({DEFAULT_FACTOR_TRUSTED:.0%})":    DEFAULT_FACTOR_TRUSTED,
}
shrinkage_label = st.sidebar.radio(
    "Confidence dial",
    list(shrinkage_label_to_value.keys()),
    help=(
        "How much we trust the model vs the safe 50% guess. Cautious pulls "
        "recommendations toward 50% — lower risk and lower upside. Aggressive "
        "uses the raw model. Start cautious until the model is validated."
    ),
)
shrinkage_factor = shrinkage_label_to_value[shrinkage_label]

drift_threshold = st.sidebar.slider(
    "Re-submit if changed by (pp)",
    min_value=1, max_value=10, value=3,
    help="Highlight questions whose recommended % moved at least this much "
         "since your last logged submission.",
) / 100.0

st.sidebar.divider()

family_options = sorted(FAMILY_LABEL.keys())
family_filter = st.sidebar.multiselect(
    "Question families",
    options=family_options,
    default=family_options,
    format_func=lambda x: FAMILY_LABEL.get(x, x),
)

stage_filter = st.sidebar.multiselect(
    "Stages",
    options=["group", "r32", "r16", "qf", "sf", "final"],
    default=["group", "r32", "r16", "qf", "sf", "final"],
)

view_mode = st.sidebar.radio(
    "View",
    ["Triage list (best bets first)", "Grouped by match"],
    index=0,
    help=(
        "Triage: every question in one flat list, ranked by expected points "
        "— easy to know what to bet on next. "
        "Grouped: one card per match."
    ),
)

sort_by = st.sidebar.radio(
    "Sort matches by",
    [
        "Kickoff (soonest first)",
        "Expected points (biggest first)",
        "Urgency (pending + kickoff)",
    ],
    help="Only applies in 'Grouped by match' view.",
)

show_only_pending = st.sidebar.checkbox(
    "Hide already-logged",
    value=False,
)
hide_low_ev = st.sidebar.checkbox(
    "Hide low-EV questions (|exp pts| < 1)",
    value=False,
    help="Cuts the noise — focuses on bets that actually matter.",
)

st.sidebar.divider()
if st.sidebar.button("🔄 Refresh data"):
    st.cache_data.clear()
    st.rerun()


# ---------------------------------------------------------------------------
# Data load
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_recommendations(
    horizon_hours: int, shrinkage_factor: float
) -> list[Recommendation]:
    return load_recommendations(
        horizon_hours=horizon_hours,
        shrinkage_factor=shrinkage_factor,
    )


recs_all = fetch_recommendations(horizon_hours, shrinkage_factor)
recs = [
    r for r in recs_all
    if r.family in family_filter and r.stage in stage_filter
]
if show_only_pending:
    recs = [r for r in recs if r.needs_resubmission(drift_threshold)]
if hide_low_ev:
    recs = [r for r in recs if abs(r.expected_points) >= 1.0]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
n_total = len(recs)
n_never = sum(1 for r in recs if r.status == "never")
n_drifted = sum(1 for r in recs if r.status == "drifted")
n_fresh = sum(1 for r in recs if r.status == "fresh")
total_expected = sum(r.expected_points for r in recs)

st.title("⚽ Jump Probability Cup — Dashboard")

# Market freshness — tells the user when blending kicks in.
from probcup.decision.market import MARKET_PROBS_PATH as _MK_PATH
import json as _json
_mkt_status = "no market cache (model-only)"
if _MK_PATH.exists():
    try:
        _payload = _json.loads(_MK_PATH.read_text())
        n_probs = len(_payload.get("probs", {}))
        _mkt_status = f"market cache: {n_probs} probs, fetched {_payload.get('fetched_at', '?')[:19]}Z"
    except Exception:  # noqa: BLE001
        pass

st.caption(
    f"Now: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
    f"Looking at the next {horizon_hours} h · {_mkt_status}"
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Questions waiting", n_total)
c2.metric("🔴 Not yet logged", n_never)
c3.metric("🟡 Needs re-submission", n_drifted)
c4.metric("🟢 Already logged", n_fresh)
c5.metric(
    "Expected points",
    f"{total_expected:+.0f}",
    help=(
        "If you are calibrated to the recommended % and the field clicks 50% "
        "on every question, this is your expected score across the visible "
        "questions. Conservative on questions where books are sharp."
    ),
)

st.markdown(
    f"<small><b>How to use:</b> for each row, set the slider on "
    f"sportspredict.com to the big <b>Set slider to</b> number, then click "
    f"<b>Log</b> here so we have an audit trail. "
    f"Use the confidence dial in the sidebar to dampen extreme predictions.</small>",
    unsafe_allow_html=True,
)

if n_total == 0:
    st.info(
        "No questions in this window. Run "
        "`uv run python -m probcup.eval.day1 --days 21` to generate "
        "predictions, then click 🔄 Refresh data."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Sort matches
# ---------------------------------------------------------------------------
by_match: dict[str, list[Recommendation]] = {}
for r in recs:
    by_match.setdefault(r.match_id, []).append(r)


def _match_sort_key(match_recs: list[Recommendation]):
    head = match_recs[0]
    if sort_by.startswith("Kickoff"):
        return head.kickoff_utc
    if sort_by.startswith("Expected"):
        return -sum(r.expected_points for r in match_recs)
    pending = sum(1 for r in match_recs if r.status != "fresh")
    return (-pending, head.kickoff_utc)


sorted_matches = sorted(by_match.values(), key=_match_sort_key)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------
def _export_csv(recs: list[Recommendation]) -> bytes:
    df = pd.DataFrame({
        "kickoff": [r.kickoff_utc[:10] for r in recs],
        "stage": [r.stage for r in recs],
        "stage_multiplier": [r.stage_multiplier for r in recs],
        "match": [f"{r.home_team} vs {r.away_team}" for r in recs],
        "family": [FAMILY_LABEL.get(r.family, r.family) for r in recs],
        "question": [r.question_text for r in recs],
        "model_pct": [round(r.model_p * 100, 1) for r in recs],
        "set_slider_to_pct": [round(r.recommended_p * 100, 1) for r in recs],
        "last_logged_pct": [
            round(r.last_submitted_p * 100, 1) if r.last_submitted_p is not None else None
            for r in recs
        ],
        "drift_pp": [
            round(r.drift * 100, 2) if r.drift is not None else None
            for r in recs
        ],
        "expected_points": [round(r.expected_points, 2) for r in recs],
        "status": [STATUS_LABEL[r.status] for r in recs],
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


st.download_button(
    "⬇️ Download visible questions as CSV",
    data=_export_csv(recs),
    file_name=f"probcup_checklist_{datetime.now(timezone.utc).date().isoformat()}.csv",
    mime="text/csv",
)


# ---------------------------------------------------------------------------
# Question row renderer (shared by triage + grouped views)
# ---------------------------------------------------------------------------
STAGE_LABEL = {
    "group": "GROUP STAGE",
    "r32":   "ROUND OF 32",
    "r16":   "ROUND OF 16",
    "qf":    "QUARTERFINAL",
    "sf":    "SEMIFINAL",
    "final": "FINAL",
}


def _render_question_row(r: Recommendation, *, show_match_context: bool) -> None:
    bg = STATUS_COLORS[r.status]
    cols = st.columns([0.5, 3.5, 1.3, 1.0, 1.0, 1.0])

    # Status pill
    cols[0].markdown(
        f"<div style='background:{bg};color:white;width:100%;height:64px;"
        f"border-radius:6px;display:flex;align-items:center;justify-content:center;"
        f"font-size:1.4em' title='{STATUS_LABEL[r.status]}'>"
        f"{STATUS_EMOJI[r.status]}</div>",
        unsafe_allow_html=True,
    )

    # Question text + (in triage) match context + small detail line
    last = _pct(r.last_submitted_p) if r.last_submitted_p is not None else "never"
    drift_str = _pp(r.drift) if r.drift is not None else ""
    market_bit = f" · Market: {_pct(r.market_p)}" if r.market_p is not None else ""
    if show_match_context:
        stage_badge = "🏆" if r.stage_multiplier >= 3.0 else ("⚔️" if r.stage_multiplier >= 2.0 else "")
        match_line = (
            f"<small style='color:#bbb'>"
            f"{stage_badge} <b>{r.home_team} vs {r.away_team}</b> · "
            f"{STAGE_LABEL.get(r.stage, r.stage)} ({r.stage_multiplier:.0f}×) · "
            f"kickoff {r.kickoff_utc[:10]}"
            f"</small><br>"
        )
    else:
        match_line = ""
    cols[1].markdown(
        f"{match_line}"
        f"**{r.question_text}**  \n"
        f"<small style='color:#888'>"
        f"{FAMILY_LABEL.get(r.family, r.family)} · "
        f"Model raw: {_pct(r.model_p)}{market_bit} · "
        f"Last logged: {last}{f' ({drift_str})' if drift_str else ''}"
        f"</small>",
        unsafe_allow_html=True,
    )

    # The headline — what to set the slider to.
    cols[2].markdown(
        f"<div style='text-align:center'>"
        f"<small style='color:#aaa'>SET SLIDER TO</small>"
        f"<div style='font-size:2.0em;font-weight:700;line-height:1.1'>"
        f"{_pct(r.recommended_p)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Expected points
    col_pts_color = "#5fd87a" if r.expected_points >= 0 else "#e57b7b"
    cols[3].markdown(
        f"<div style='text-align:center'>"
        f"<small style='color:#aaa'>EXPECTED</small>"
        f"<div style='font-size:1.4em;color:{col_pts_color};font-weight:600'>"
        f"{r.expected_points:+.1f}</div>"
        f"<small style='color:#aaa'>pts</small>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Override input
    default_pct = int(round(r.recommended_p * 100))
    with cols[4]:
        entered_pct = st.number_input(
            "I submitted (%)",
            min_value=0,
            max_value=100,
            value=default_pct,
            step=1,
            key=f"p_{r.question_id}",
            label_visibility="collapsed",
        )

    # Log button
    with cols[5]:
        if st.button("Log", key=f"log_{r.question_id}", use_container_width=True):
            submitted_p = float(entered_pct) / 100.0
            override_reason = None
            if abs(submitted_p - r.recommended_p) > 5e-3:
                override_reason = (
                    f"override {entered_pct}% vs rec {default_pct}%"
                )
            log_submission(
                question_id=r.question_id,
                submitted_p=submitted_p,
                recommendation=r,
                override_reason=override_reason,
            )
            fetch_recommendations.clear()
            st.toast(f"Logged {entered_pct}%", icon="✅")
            st.rerun()


# ---------------------------------------------------------------------------
# Dispatch — flat triage list or grouped view
# ---------------------------------------------------------------------------
if view_mode.startswith("Triage"):
    recs_ranked = sorted(recs, key=lambda r: -r.expected_points)
    st.caption(
        f"Showing **{len(recs_ranked)}** questions, ranked by expected points "
        f"(best bets first). Click **Log** after moving the slider on "
        f"sportspredict.com."
    )
    for r in recs_ranked:
        _render_question_row(r, show_match_context=True)
else:
    for match_recs in sorted_matches:
        head = match_recs[0]
        n_logged = sum(1 for r in match_recs if r.last_submitted_p is not None)
        n_pending = sum(1 for r in match_recs if r.status != "fresh")
        match_expected = sum(r.expected_points for r in match_recs)

        badge = "🏆" if head.stage_multiplier >= 3.0 else ("⚔️" if head.stage_multiplier >= 2.0 else "")
        progress_emoji = "🟢" if n_pending == 0 else ("🟡" if n_logged > 0 else "🔴")

        st.markdown(f"### {badge} {head.home_team} vs {head.away_team}")
        st.caption(
            f"{STAGE_LABEL.get(head.stage, head.stage)} "
            f"({head.stage_multiplier:.0f}× points)  ·  "
            f"Kickoff {head.kickoff_utc[:10]}  ·  "
            f"{progress_emoji} {n_logged}/{len(match_recs)} logged  ·  "
            f"Expected points for this match: {match_expected:+.0f}"
        )

        for r in match_recs:
            _render_question_row(r, show_match_context=False)

        st.divider()
