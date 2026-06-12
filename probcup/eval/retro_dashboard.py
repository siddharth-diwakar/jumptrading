"""Retrospective dashboard — track scoreboard, calibration, kill switches.

Run:
    uv run streamlit run probcup/eval/retro_dashboard.py --server.port 8890

Shows everything we know about our settled questions: scoreboard, per-family
Brier, calibration plot, kill-switch warnings, and a manual-settlement form
for atomic families that the auto-settler can't resolve.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st

from probcup.data.db import connect
from probcup.eval.calibration import (
    calibration_buckets,
    per_family_metrics,
    running_totals,
)
from probcup.eval.settle import auto_settle, manual_settle

st.set_page_config(
    page_title="Probability Cup — Retrospective",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Sidebar — actions
# ---------------------------------------------------------------------------
st.sidebar.header("Actions")

if st.sidebar.button("🔄 Pull latest results + auto-settle"):
    from probcup.ingest.historical import fetch_results
    fetch_results(force_refresh=True)
    res = auto_settle()
    st.sidebar.success(
        f"Auto-settled {res['questions_settled']} questions across "
        f"{res['matches_settled']} matches. {res['questions_skipped_manual']} "
        f"need manual entry."
    )
    st.cache_data.clear()
    st.rerun()


# ---------------------------------------------------------------------------
# Headline scoreboard
# ---------------------------------------------------------------------------
st.title("📊 Probability Cup — Retrospective")
totals = running_totals()
c1, c2, c3 = st.columns(3)
c1.metric("Questions settled", totals["n_settled"])
c2.metric("Total points", f"{totals['total_points']:+.0f}")
c3.metric(
    "Mean Brier (lower is better)",
    f"{totals['mean_brier']:.3f}" if not pd.isna(totals["mean_brier"]) else "—",
)

if totals["n_settled"] == 0:
    st.info(
        "Nothing settled yet. Once matches finish, click "
        "**🔄 Pull latest results + auto-settle** to refresh."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Per-family scoreboard
# ---------------------------------------------------------------------------
st.header("By question family")

fms = per_family_metrics()
fm_df = pd.DataFrame([{
    "family": fm.family,
    "n": fm.n_settled,
    "brier": fm.brier,
    "ece": fm.ece,
    "mean_pts": fm.mean_points,
    "total_pts": fm.total_points,
    "kill_flags": ", ".join(fm.kill_flags) if fm.kill_flags else "",
} for fm in fms])
st.dataframe(
    fm_df.style.format({
        "brier": "{:.3f}",
        "ece": "{:.3f}",
        "mean_pts": "{:+.1f}",
        "total_pts": "{:+.0f}",
    }),
    use_container_width=True,
    hide_index=True,
)

# Surface kill switches loudly.
any_flag = [fm for fm in fms if fm.kill_flags]
if any_flag:
    st.error(
        f"⚠️ Kill switches triggered on **{len(any_flag)}** "
        f"famil{'y' if len(any_flag) == 1 else 'ies'}. Review and adjust "
        f"`probcup/decision/blend.py` model weights, or apply shrinkage."
    )
    for fm in any_flag:
        st.markdown(f"- **{fm.family}**: {' · '.join(fm.kill_flags)}")


# ---------------------------------------------------------------------------
# Calibration plot
# ---------------------------------------------------------------------------
st.header("Calibration")
buckets = calibration_buckets(n_bins=10)
if buckets.empty:
    st.caption("Not enough settled questions for a calibration plot yet.")
else:
    chart = pd.DataFrame({
        "predicted": buckets["pred"],
        "realized": buckets["realized"],
        "ideal": buckets["pred"],
    }).set_index("predicted")
    st.line_chart(chart)
    st.dataframe(
        buckets.style.format({
            "bin_left": "{:.2f}", "bin_right": "{:.2f}",
            "pred": "{:.3f}", "realized": "{:.3f}",
        }),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Manual settlement form — for families auto-settler can't handle
# ---------------------------------------------------------------------------
st.header("Manual settlement")
st.caption(
    "Auto-settler covers match-score-derived families (1x2, totals, btts, "
    "compound). For corners, cards, offsides, penalty, player_prop, and "
    "first-event families, enter the YES/NO outcome here."
)


@st.cache_data(ttl=30)
def _unsettled_finished_questions() -> pd.DataFrame:
    with connect() as conn:
        df = pd.read_sql(
            """
            SELECT q.question_id, q.question_family, q.question_text,
                   m.home_team, m.away_team, m.kickoff_utc, m.stage,
                   fs.submitted_p
            FROM questions q
            JOIN matches m ON m.match_id = q.match_id
            LEFT JOIN outcomes o ON o.question_id = q.question_id
            LEFT JOIN final_submissions fs ON fs.question_id = q.question_id
            WHERE m.status = 'finished' AND o.outcome_id IS NULL
            ORDER BY m.kickoff_utc DESC, q.question_family, q.question_id
            """,
            conn,
        )
    return df


unsettled = _unsettled_finished_questions()
if unsettled.empty:
    st.caption("No finished matches with unsettled questions right now.")
else:
    st.markdown(f"**{len(unsettled)}** unsettled questions on finished matches.")
    family_pick = st.selectbox(
        "Filter by family",
        ["(all)"] + sorted(unsettled["question_family"].unique().tolist()),
    )
    view = unsettled if family_pick == "(all)" else unsettled[
        unsettled["question_family"] == family_pick
    ]
    view = view.head(30)
    for _, q in view.iterrows():
        cols = st.columns([4, 1, 1, 1])
        sub_p = q["submitted_p"]
        sub_label = f"{sub_p * 100:.0f}%" if pd.notna(sub_p) else "—"
        cols[0].markdown(
            f"**{q['question_text']}**  \n"
            f"<small>{q['home_team']} vs {q['away_team']} · "
            f"{q['stage']} · You submitted: {sub_label}</small>",
            unsafe_allow_html=True,
        )
        if cols[1].button("YES", key=f"y_{q['question_id']}"):
            manual_settle(question_id=q["question_id"], outcome=1)
            _unsettled_finished_questions.clear()
            st.toast("Settled YES.", icon="✅")
            st.rerun()
        if cols[2].button("NO", key=f"n_{q['question_id']}"):
            manual_settle(question_id=q["question_id"], outcome=0)
            _unsettled_finished_questions.clear()
            st.toast("Settled NO.", icon="✅")
            st.rerun()
        cols[3].caption("")
