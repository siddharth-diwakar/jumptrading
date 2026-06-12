"""Daily refresh CLI. Runs the morning routine in one shot.

    uv run python -m probcup.eval.refresh           # default: 21 day horizon
    uv run python -m probcup.eval.refresh --no-odds # skip market fetch
    uv run python -m probcup.eval.refresh --days 7

Steps:
1. Pull latest international match results (martj42 CSV).
2. Re-upsert fixtures into the matches table.
3. Re-fit Dixon-Coles + regenerate predictions for the next N days.
4. Auto-settle any newly-completed matches.
5. (Optional) Refresh the odds cache from The Odds API.

Designed to run before each match day. Idempotent.
"""

from __future__ import annotations

import argparse
import os
import sys

from probcup.eval.day1 import main as day1_main
from probcup.eval.settle import auto_settle
from probcup.ingest.fixtures import (
    load_fixtures,
    upsert_matches,
    write_processed,
)
from probcup.ingest.historical import fetch_results


def _step(label: str) -> None:
    print(f"\n── {label} " + "─" * (60 - len(label)))


def run(*, days: int, skip_odds: bool) -> None:
    _step("1) Pull historical international results")
    results = fetch_results(force_refresh=True)
    print(f"   results.csv now has {len(results):,} rows.")

    _step("2) Refresh WC2026 fixtures + matches table")
    fx = load_fixtures()
    write_processed(fx)
    n = upsert_matches(fx)
    print(f"   {n} fixtures upserted.")

    _step(f"3) Re-fit Dixon-Coles + regenerate predictions ({days} day horizon)")
    day1_main(days)

    _step("4) Auto-settle finished matches")
    out = auto_settle()
    print(
        f"   {out['matches_settled']} matches settled, "
        f"{out['questions_settled']} questions auto-settled, "
        f"{out['questions_skipped_manual']} need manual entry."
    )

    if skip_odds:
        print("\n5) Skipping odds refresh (--no-odds).")
        return

    if not os.environ.get("ODDS_API_KEY"):
        print(
            "\n5) Skipping odds refresh: ODDS_API_KEY not set.\n"
            "   Sign up at https://the-odds-api.com and export ODDS_API_KEY "
            "to enable market blending."
        )
        return

    _step("5) Refresh odds cache")
    try:
        from probcup.decision.market import refresh_from_api
        probs = refresh_from_api()
        print(f"   Cached {len(probs)} market probabilities.")
    except Exception as exc:  # noqa: BLE001
        print(f"   odds fetch failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--no-odds", action="store_true")
    args = parser.parse_args()
    run(days=args.days, skip_odds=args.no_odds)
