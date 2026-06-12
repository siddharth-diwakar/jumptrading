"""Morning briefing — a printable checklist for the day.

Run:
    uv run python -m probcup.eval.briefing               # next 36h
    uv run python -m probcup.eval.briefing --hours 48
    uv run python -m probcup.eval.briefing --min-pts 1   # skip low-edge

For each upcoming match, prints questions ranked by expected points with
the recommended slider % alongside. Designed to be readable in a terminal
or piped to a text file for the workflow.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from probcup.decision.recommend import load_recommendations
from probcup.decision.shrinkage import DEFAULT_FACTOR_UNVALIDATED


STAGE_BADGE = {
    "group": "GROUP", "r32": "R32 (2×)", "r16": "R16 (2×)",
    "qf": "QF (2×)", "sf": "SF (2×)", "final": "FINAL (3×)",
}


def main(*, hours: int, min_pts: float, shrinkage_factor: float) -> None:
    recs = load_recommendations(
        horizon_hours=hours, shrinkage_factor=shrinkage_factor
    )
    if not recs:
        print(f"No open questions in next {hours}h.")
        return

    by_match = defaultdict(list)
    for r in recs:
        by_match[r.match_id].append(r)

    matches_sorted = sorted(
        by_match.values(),
        key=lambda rs: rs[0].kickoff_utc,
    )

    total_kept = 0
    total_pts = 0.0
    print(f"\n{'='*78}")
    print(f"  PROBABILITY CUP — BRIEFING (next {hours}h, shrinkage {shrinkage_factor:.2f})")
    print(f"  Filter: skip questions with |expected pts| < {min_pts}")
    print(f"{'='*78}")

    for match_recs in matches_sorted:
        head = match_recs[0]
        kept = [r for r in match_recs if abs(r.expected_points) >= min_pts]
        if not kept:
            continue
        kept.sort(key=lambda r: -r.expected_points)
        match_pts = sum(r.expected_points for r in kept)
        total_kept += len(kept)
        total_pts += match_pts

        print()
        print(
            f"  {head.home_team} vs {head.away_team}   "
            f"[{STAGE_BADGE.get(head.stage, head.stage)}]   "
            f"kickoff {head.kickoff_utc[:10]}   "
            f"({len(kept)} questions · expected {match_pts:+.0f} pts)"
        )
        print(f"  {'─'*74}")
        print(
            f"    {'PTS':>5s}  {'SET TO':>6s}  "
            f"{'MODEL':>6s}  {'MKT':>4s}  QUESTION"
        )
        for r in kept:
            mkt = f"{r.market_p*100:.0f}%" if r.market_p is not None else "—"
            print(
                f"    {r.expected_points:+5.1f}  "
                f"{r.recommended_p*100:>5.0f}%  "
                f"{r.model_p*100:>5.0f}%  "
                f"{mkt:>4s}  {r.question_text}"
            )

    print()
    print(f"{'='*78}")
    print(f"  Total: {total_kept} questions, expected {total_pts:+.0f} points.")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=int, default=36)
    parser.add_argument(
        "--min-pts", type=float, default=0.5,
        help="Skip questions whose absolute expected points are below this.",
    )
    parser.add_argument(
        "--shrinkage", type=float, default=DEFAULT_FACTOR_UNVALIDATED,
        help="0.7 cautious, 0.9 standard, 1.0 raw.",
    )
    args = parser.parse_args()
    main(hours=args.hours, min_pts=args.min_pts, shrinkage_factor=args.shrinkage)
