"""Backtest the Dixon-Coles model on WC2022.

Fit on all international results through 2022-11-19 (the day before the WC
opened), then predict each of the 64 WC2022 matches and report Brier per
question family for 1X2, O2.5 totals, and BTTS.

Run:
    uv run python -m probcup.eval.backtest
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from probcup.eval.brier import brier_batch
from probcup.ingest.historical import RAW_DIR as INTL_RAW_DIR
from probcup.models.match_outcome import DixonColes


def run_backtest() -> dict[str, float]:
    src = INTL_RAW_DIR / "results.csv"
    df = pd.read_csv(src, parse_dates=["date"])

    cutoff = pd.Timestamp("2022-11-19")
    train = df[df["date"] <= cutoff].dropna(subset=["home_score", "away_score"])
    test = df[
        (df["tournament"] == "FIFA World Cup")
        & (df["date"] > cutoff)
        & (df["date"] <= pd.Timestamp("2022-12-18"))
    ].dropna(subset=["home_score", "away_score"])

    if len(test) == 0:
        raise RuntimeError("No WC2022 matches in cached results.csv")

    print(f"Training matches: {len(train):,} (through {cutoff.date()})")
    print(f"Test matches (WC2022): {len(test)}")

    model = DixonColes()
    model.fit(train, as_of=date(2022, 11, 19))

    rows = []
    for _, m in test.iterrows():
        try:
            p = model.outcome_probs(
                m["home_team"],
                m["away_team"],
                neutral=bool(m["neutral"]),
                competition="FIFA World Cup",
            )
        except KeyError:
            continue  # unseen team
        hg, ag = int(m["home_score"]), int(m["away_score"])
        rows.append({
            "home": m["home_team"],
            "away": m["away_team"],
            "hg": hg,
            "ag": ag,
            "p_home": p["p_home"],
            "p_draw": p["p_draw"],
            "p_away": p["p_away"],
            "p_over_2_5": p["p_over_2_5"],
            "p_btts": p["p_btts"],
            "p_btts_and_o2_5": p["p_btts_and_over_2_5"],
        })

    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("All test matches dropped — no fittable teams")

    # Outcomes
    out["home_win"] = (out["hg"] > out["ag"]).astype(int)
    out["draw"] = (out["hg"] == out["ag"]).astype(int)
    out["away_win"] = (out["hg"] < out["ag"]).astype(int)
    out["over_2_5"] = (out["hg"] + out["ag"] > 2).astype(int)
    out["btts"] = ((out["hg"] > 0) & (out["ag"] > 0)).astype(int)
    out["btts_and_o2_5"] = ((out["hg"] > 0) & (out["ag"] > 0) & (out["hg"] + out["ag"] > 2)).astype(int)

    metrics = {
        "n": float(len(out)),
        "brier_p_home": float(brier_batch(out["p_home"].to_numpy(), out["home_win"].to_numpy()).mean()),
        "brier_p_draw": float(brier_batch(out["p_draw"].to_numpy(), out["draw"].to_numpy()).mean()),
        "brier_p_away": float(brier_batch(out["p_away"].to_numpy(), out["away_win"].to_numpy()).mean()),
        "brier_o2_5":   float(brier_batch(out["p_over_2_5"].to_numpy(), out["over_2_5"].to_numpy()).mean()),
        "brier_btts":   float(brier_batch(out["p_btts"].to_numpy(), out["btts"].to_numpy()).mean()),
        "brier_btts_o2_5": float(brier_batch(out["p_btts_and_o2_5"].to_numpy(), out["btts_and_o2_5"].to_numpy()).mean()),
    }
    # Naive 50% baseline for context.
    baseline = {
        "brier_50_pct_baseline_binary": float(((0.5 - out["home_win"]) ** 2).mean()),
    }

    metrics["mean_1x2_brier"] = float(np.mean([metrics["brier_p_home"], metrics["brier_p_draw"], metrics["brier_p_away"]]))
    return {**metrics, **baseline}


if __name__ == "__main__":
    m = run_backtest()
    print()
    print(f"WC2022 backtest — n = {int(m['n'])}")
    print(f"  Brier P(home win):      {m['brier_p_home']:.4f}")
    print(f"  Brier P(draw):          {m['brier_p_draw']:.4f}")
    print(f"  Brier P(away win):      {m['brier_p_away']:.4f}")
    print(f"  Mean 1X2 Brier:         {m['mean_1x2_brier']:.4f}")
    print(f"  Brier P(O2.5):          {m['brier_o2_5']:.4f}")
    print(f"  Brier P(BTTS):          {m['brier_btts']:.4f}")
    print(f"  Brier P(BTTS ∩ O2.5):   {m['brier_btts_o2_5']:.4f}")
    print(f"  --")
    print(f"  Naive 50% baseline:     {m['brier_50_pct_baseline_binary']:.4f}")
