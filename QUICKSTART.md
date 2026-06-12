# Probability Cup — Quickstart

The full plan lives in `PRD.MD`. This is the daily-workflow cheat sheet.

## Morning routine (≤ 60 seconds)

```bash
uv run python -m probcup.eval.refresh
```

That single command:
1. Pulls fresh international match results.
2. Refreshes the WC2026 fixtures into the DB.
3. Re-fits Dixon-Coles on data through today.
4. Re-generates predictions for the next 21 days.
5. Auto-settles any newly-finished matches (1x2 / totals / btts / compound).
6. Refreshes the odds cache **iff** `ODDS_API_KEY` is set.

Add `--no-odds` to skip step 6, or `--days 7` to limit the prediction horizon.

## Daily briefing — what to submit

```bash
uv run python -m probcup.eval.briefing --hours 36 --min-pts 1.0
```

Prints a ranked checklist of every question you should actually log on
sportspredict.com, sorted by expected points per match. Drop `--min-pts`
to include everything; raise it (e.g. `--min-pts 3`) to focus on top edges.

## Interactive dashboard

```bash
uv run streamlit run probcup/eval/dashboard.py
```

Opens at <http://localhost:8501>. Per question shows:
- **Set slider to** — the recommended % on sportspredict.com
- **Model raw / Market** — the raw model output and devigged market quote (if cached)
- **Expected** — expected points if you're calibrated and the field clusters at 50%
- **Status** — 🔴 not yet logged · 🟡 drifted from last submission · 🟢 fresh

Move the slider on sportspredict.com, then click **Log** in the dashboard
to keep our audit trail.

## Player-prop calculator

```bash
uv run streamlit run probcup/eval/props_calculator.py --server.port 8889
```

For the platform's "Will Player X record ≥ Z of stat?" questions. Enter
per-90 rate + expected minutes + threshold → get a recommended %.

## Retrospective dashboard

```bash
uv run streamlit run probcup/eval/retro_dashboard.py --server.port 8890
```

Track running points, per-family Brier, calibration, and **kill switches**.
Manually mark YES/NO outcomes for atomic-family questions the auto-settler
can't resolve (corners, cards, offsides, penalty, player props).

## Workflow cadence per match

| When | Action |
|------|--------|
| T-24h | `uv run python -m probcup.eval.refresh` → submit everything once |
| T-3h  | `uv run python -m probcup.eval.refresh` → submit anything where drift > 3pp |
| T-30m | Final pass on the dashboard's drift column |
| T+2h  | `uv run python -m probcup.eval.refresh` → auto-settles finished match |

## Tests + sanity

```bash
uv run pytest                                  # 85 tests
uv run python -m probcup.eval.backtest         # WC2022 sanity
```

## Keys to set (optional)

```bash
# In your shell rc, or a `.env` you source:
export ODDS_API_KEY="..."   # free tier at https://the-odds-api.com
```

Without the key the pipeline still runs — recommendations fall back to
model-only with the §9.1 shrinkage. Adding the key activates §9 blending.

## Where the moving parts live

```
probcup/
├── ingest/        external data — historical results, fixtures, ClubElo, odds
├── models/        Dixon-Coles + atomic Poisson + player props
├── decision/      blend, devig, shrinkage, recommendation pipeline, market lookup
├── eval/          dashboards, briefing, backtest, settlement, calibration, refresh
└── data/          SQLite DB + raw scrape caches + processed parquet/json
```

Key files when something breaks:
- `probcup/data/schema.sql` — DB structure
- `probcup/eval/day1.py` — what questions get emitted per match
- `probcup/decision/recommend.py` — assembles the dashboard rows
- `probcup/eval/settle.py` — converts match results into outcomes

`PRD.MD` is the canonical reference for *why* anything works the way it does.
