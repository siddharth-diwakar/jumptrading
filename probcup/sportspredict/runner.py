"""Autonomous refresh runner.

Single command that performs the full daily cycle:
  1. Pull fresh international results.
  2. Re-sync markets from the platform (classify + price).
  3. Auto-settle questions on finished matches.
  4. Apply kill switches (freeze families with bad rolling Brier).
  5. Trade — POST new submissions and PATCH any where the recommended pct
     drifted ≥ `drift_threshold` since our last submission.

Designed for cron / launchd. Run on a cadence appropriate for the tournament:

    0 */6 * * *  cd .../jumptrading && uv run python -m probcup.sportspredict.runner

A 6-hour cadence catches new fixtures (knockout bracket fills), refits
Dixon-Coles on freshly-settled matches, and PATCH-updates open markets.

Flags:
  --dry-run       no platform writes
  --no-settle     skip auto-settlement (useful for off-hour quick refreshes)
  --no-trade      sync+settle only
  --once          (default) one cycle then exit
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime, timezone

from probcup.eval.settle import auto_settle
from probcup.ingest.historical import fetch_results
from probcup.sportspredict.sync import print_report as print_sync_report
from probcup.sportspredict.sync import sync
from probcup.sportspredict.trader import (
    print_report as print_trade_report,
    trade,
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def run_once(*, dry_run: bool, skip_settle: bool, skip_trade: bool) -> int:
    """Execute one full refresh cycle. Returns 0 on success, 1 on failure."""
    print(f"\n[{_now()}] ── runner cycle start ──")

    # 1. Pull historical results so Dixon-Coles can refit on new outcomes.
    try:
        print("[1/4] Pull historical international results…")
        results = fetch_results(force_refresh=True)
        print(f"      results.csv: {len(results):,} rows")
    except Exception as exc:  # noqa: BLE001
        print(f"      historical fetch FAILED: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    # 2. Sync platform markets into DB (refits Dixon-Coles internally).
    try:
        print("[2/4] Sync markets from platform…")
        sync_rpt = sync()
        print_sync_report(sync_rpt)
    except Exception as exc:  # noqa: BLE001
        print(f"      sync FAILED: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    # 3. Auto-settle anything that finished.
    if not skip_settle:
        try:
            print("[3/4] Auto-settle finished matches…")
            res = auto_settle()
            print(
                f"      {res['matches_settled']} matches, "
                f"{res['questions_settled']} settled, "
                f"{res['questions_skipped_manual']} need manual entry"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"      auto_settle FAILED: {exc}", file=sys.stderr)
            traceback.print_exc()
            # don't return — trading can still proceed

    # 4. Trade.
    if not skip_trade:
        try:
            print("[4/4] Trade (POST new + PATCH drifted)…")
            rpt = trade(dry_run=dry_run)
            print_trade_report(rpt)
        except Exception as exc:  # noqa: BLE001
            print(f"      trade FAILED: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 1
    else:
        print("[4/4] Trade SKIPPED (--no-trade)")

    print(f"[{_now()}] ── runner cycle complete ──\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="No platform writes. Sync + settle still write to local DB.")
    parser.add_argument("--no-settle", action="store_true")
    parser.add_argument("--no-trade", action="store_true")
    args = parser.parse_args()
    rc = run_once(
        dry_run=args.dry_run,
        skip_settle=args.no_settle,
        skip_trade=args.no_trade,
    )
    sys.exit(rc)
