"""Submissions monitor.

What it shows: every prediction the bot has submitted to the platform, grouped
by match, with the probability we took, the raw model output, and (once
settled) the brier score + estimated points.

Run:
    uv run streamlit run probcup/eval/submissions_dashboard.py --server.port 8891
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from probcup.data.db import connect

st.set_page_config(
    page_title="Probability Cup — Submissions Monitor",
    layout="wide",
)

FAMILY_LABEL = {
    "1x2": "Match result",
    "totals": "Total goals",
    "btts": "Both teams to score",
    "compound": "Compound",
    "corners_ht": "Corners (per team)",
    "corners_ht_comparative": "Corners (comparative)",
    "cards_match": "Cards (full match)",
    "cards_half": "Cards (per half)",
    "offsides_2plus": "Offsides (2+)",
    "player_prop": "Player prop",
    "first_event": "First goal / opening",
    "knockout": "Knockout outcome",
    "penalty": "Penalty awarded",
    "ht_state": "Halftime state",
    "half_team": "Team scoring half",
    "sot_comparative": "Shots on target",
    "other": "Other",
    "unclassified": "Unclassified",
}

STAGE_LABEL = {
    "group": "GROUP", "r32": "R32", "r16": "R16",
    "qf": "QF", "sf": "SF", "final": "FINAL",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def load_submissions() -> pd.DataFrame:
    with connect() as conn:
        df = pd.read_sql(
            """
            SELECT
                s.submission_id,
                s.question_id,
                s.submitted_p,
                s.model_p,
                s.shrinkage_factor,
                s.platform_prediction_id,
                s.submission_kind,
                s.submitted_at,
                q.question_family,
                q.question_text,
                m.match_id,
                m.home_team,
                m.away_team,
                m.kickoff_utc,
                m.stage,
                m.stage_multiplier,
                m.status        AS match_status,
                o.outcome,
                o.brier_score,
                o.points_estimate
            FROM submissions s
            JOIN questions q ON q.question_id = s.question_id
            JOIN matches m   ON m.match_id   = q.match_id
            LEFT JOIN outcomes o ON o.question_id = s.question_id
            WHERE s.submission_kind IN ('api_create', 'api_update')
            ORDER BY m.kickoff_utc ASC, m.match_id, s.submitted_at DESC
            """,
            conn,
        )
    return df


df_all = load_submissions()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
fams_present = sorted(df_all["question_family"].unique().tolist()) if not df_all.empty else []
fam_filter = st.sidebar.multiselect(
    "Question family",
    options=fams_present,
    default=fams_present,
    format_func=lambda x: FAMILY_LABEL.get(x, x),
)
stage_options = sorted(df_all["stage"].unique().tolist()) if not df_all.empty else []
stage_filter = st.sidebar.multiselect("Stage", options=stage_options, default=stage_options)

status_options = ["scheduled", "live", "finished", "abandoned"]
status_filter = st.sidebar.multiselect(
    "Match status",
    options=status_options,
    default=["scheduled", "live"],
)

show_only_settled = st.sidebar.checkbox("Show only settled questions", value=False)

st.sidebar.divider()
if st.sidebar.button("🔄 Refresh"):
    st.cache_data.clear()
    st.rerun()

# Filter
df = df_all.copy()
if fam_filter:
    df = df[df["question_family"].isin(fam_filter)]
if stage_filter:
    df = df[df["stage"].isin(stage_filter)]
if status_filter:
    df = df[df["match_status"].isin(status_filter)]
if show_only_settled:
    df = df[df["outcome"].notna()]

# Latest submission per (question_id) — we may have logged PATCHes, only the
# latest is what's currently on the platform.
df = df.sort_values("submitted_at", ascending=False)
df = df.drop_duplicates(subset=["question_id"], keep="first").reset_index(drop=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📡 Submissions Monitor")
st.caption(
    f"Now: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
    f"What the bot has live on the platform."
)

if df.empty:
    st.info(
        "No submissions match the filters. If you haven't traded yet, run "
        "`uv run python -m probcup.sportspredict.trader --live`."
    )
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Submissions on platform", len(df))
c2.metric("Mean submitted %", f"{(df['submitted_p'] * 100).mean():.1f}%")
c3.metric("Distinct matches", df["match_id"].nunique())
settled_mask = df["outcome"].notna()
if settled_mask.any():
    total_pts = df.loc[settled_mask, "points_estimate"].sum()
    c4.metric("Realized points (settled)", f"{total_pts:+.0f}")
else:
    c4.metric("Realized points (settled)", "—")

# ---------------------------------------------------------------------------
# Distribution histogram
# ---------------------------------------------------------------------------
with st.expander("📊 Submission distribution", expanded=False):
    pct = (df["submitted_p"] * 100).round().astype(int)
    bins = list(range(0, 105, 5))
    hist = pd.cut(pct, bins=bins, right=False, include_lowest=True).value_counts().sort_index()
    chart_df = pd.DataFrame({"count": hist.values}, index=[str(i) for i in hist.index.categories])
    st.bar_chart(chart_df, height=200)

    # Per-family means
    fam_means = (
        df.groupby("question_family")
          .agg(n=("submitted_p", "size"),
               mean_pct=("submitted_p", lambda s: (s * 100).mean()))
          .sort_values("n", ascending=False)
    )
    fam_means["family"] = fam_means.index.map(lambda f: FAMILY_LABEL.get(f, f))
    fam_means = fam_means[["family", "n", "mean_pct"]].reset_index(drop=True)
    st.dataframe(
        fam_means.style.format({"mean_pct": "{:.1f}%"}),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Per-match groups
# ---------------------------------------------------------------------------
st.divider()
st.subheader("By match")

# Sort matches by kickoff
match_groups = df.groupby("match_id", sort=False)
matches_sorted = sorted(
    match_groups.groups.keys(),
    key=lambda mid: df.loc[match_groups.groups[mid][0], "kickoff_utc"],
)


def _color_for_p(pct: float) -> str:
    """Heatmap from 50% (neutral grey) to extremes (deep blue / deep red)."""
    if pct >= 75:    return "#1e3a52"   # confident YES
    if pct >= 60:    return "#2c4a64"
    if pct >= 55:    return "#3a5870"
    if 45 <= pct < 55: return "#3a3a3a"  # near-neutral
    if pct >= 40:    return "#583838"
    if pct >= 25:    return "#6a3838"
    return "#7a2828"                   # confident NO


def _outcome_badge(row) -> str:
    if pd.notna(row["outcome"]):
        b = row["brier_score"]
        pts = row["points_estimate"]
        sign = "✓" if int(row["outcome"]) == 1 else "✗"
        return f"<span style='color:#888;font-size:0.85em'>{sign} · Brier {b:.3f} · {pts:+.1f} pt</span>"
    if row["match_status"] == "live":
        return "<span style='color:#d8b34a;font-size:0.85em'>LIVE</span>"
    if row["match_status"] == "finished":
        return "<span style='color:#888;font-size:0.85em'>finished · unsettled</span>"
    return "<span style='color:#7c7c7c;font-size:0.85em'>open</span>"


for match_id in matches_sorted:
    rows = df[df["match_id"] == match_id].sort_values(
        ["submitted_p"], ascending=False
    )
    head = rows.iloc[0]
    stage_label = STAGE_LABEL.get(head["stage"], head["stage"])
    badge = "🏆" if head["stage_multiplier"] >= 3.0 else (
        "⚔️" if head["stage_multiplier"] >= 2.0 else ""
    )
    settled_n = rows["outcome"].notna().sum()

    st.markdown(
        f"### {badge} {head['home_team']} vs {head['away_team']}  "
        f"<small>· {stage_label} ({int(head['stage_multiplier'])}×)  "
        f"· kickoff {head['kickoff_utc'][:16].replace('T', ' ')} UTC  "
        f"· {len(rows)} submissions  · {settled_n} settled</small>",
        unsafe_allow_html=True,
    )

    for _, r in rows.iterrows():
        cols = st.columns([4, 1.2, 1.2, 1.0, 1.4])
        cols[0].markdown(
            f"**{r['question_text']}**  \n"
            f"<small style='color:#888'>"
            f"{FAMILY_LABEL.get(r['question_family'], r['question_family'])}"
            f"</small>",
            unsafe_allow_html=True,
        )

        pct = r["submitted_p"] * 100
        bg = _color_for_p(pct)
        cols[1].markdown(
            f"<div style='background:{bg};color:white;border-radius:6px;"
            f"padding:6px 10px;text-align:center;font-weight:700;font-size:1.15em'>"
            f"{pct:.0f}%</div>",
            unsafe_allow_html=True,
        )

        # Model raw (rounded — useful to see how much shrinkage moved it)
        model_pct = (r["model_p"] or 0.0) * 100
        cols[2].markdown(
            f"<div style='text-align:center;color:#999'>"
            f"<small>model</small><br>{model_pct:.0f}%"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Shrinkage factor used (so user can see what dial it was at)
        cols[3].markdown(
            f"<div style='text-align:center;color:#999'><small>shrink</small><br>"
            f"{r['shrinkage_factor']:.2f}</div>",
            unsafe_allow_html=True,
        )

        cols[4].markdown(_outcome_badge(r), unsafe_allow_html=True)

    st.divider()
