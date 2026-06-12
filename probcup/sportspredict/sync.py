"""Pull markets from the platform → classify → price → write to DB.

Pipeline per platform refresh:
  1. Fetch the active Probability Cup event + joined lobby.
  2. Fetch every match for that event/lobby.
  3. For each match: fetch markets.
     a. Map FIFA-code match name → canonical home/away team names.
     b. Upsert into `matches` (link via platform_match_id).
     c. Classify each market.question → (family, side, handler).
     d. If handler == "model": ask the appropriate model for raw_p.
        Else: store the question, skip pricing.
     e. Upsert into `questions` (link via platform_market_id) + `predictions`.

This module does NOT submit predictions. That's the trader's job (next chunk).

Dry-run semantics: this module is *always* dry-run with respect to writes to
the platform. Local DB writes are how we track what we'd submit. Idempotent —
running again updates existing rows by platform_market_id.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from probcup.data.db import DB_PATH, connect
from probcup.ingest.historical import RAW_DIR as INTL_RAW_DIR
from probcup.models import cards as cards_model
from probcup.models import corners as corners_model
from probcup.models import first_event as first_event_model
from probcup.models import offsides as offsides_model
from probcup.models import penalty as penalty_model
from probcup.models.match_outcome import DixonColes
from probcup.sportspredict.classifier import (
    ClassifiedQuestion,
    classify,
    normalize_team,
)
from probcup.sportspredict.client import Market, SportsPredictClient

# ---------------------------------------------------------------------------
# Team-name resolution — FIFA short codes seen in match.name
# ---------------------------------------------------------------------------
FIFA_TO_CANONICAL: dict[str, str] = {
    "ALG": "Algeria", "ARG": "Argentina", "AUS": "Australia", "AUT": "Austria",
    "BEL": "Belgium", "BIH": "Bosnia and Herzegovina", "BRA": "Brazil",
    "CAN": "Canada", "CIV": "Ivory Coast", "COD": "DR Congo", "COL": "Colombia",
    "CPV": "Cape Verde", "CRO": "Croatia", "Curacao": "Curaçao",
    "CZE": "Czech Republic", "ECU": "Ecuador", "EGY": "Egypt", "ENG": "England",
    "ESP": "Spain", "FRA": "France", "GER": "Germany", "GHA": "Ghana",
    "Haiti": "Haiti", "IRN": "Iran", "IRQ": "Iraq", "JOR": "Jordan",
    "JPN": "Japan", "KOR": "South Korea", "KSA": "Saudi Arabia",
    "MAR": "Morocco", "MEX": "Mexico", "NED": "Netherlands",
    "New Zealand": "New Zealand", "NOR": "Norway", "PAN": "Panama",
    "PAR": "Paraguay", "POR": "Portugal", "QAT": "Qatar", "RSA": "South Africa",
    "SCO": "Scotland", "SEN": "Senegal", "SUI": "Switzerland", "SWE": "Sweden",
    "TUN": "Tunisia", "TUR": "Turkey", "URU": "Uruguay", "USA": "United States",
    "UZB": "Uzbekistan",
}


def _resolve_match_teams(match_name: str) -> tuple[str, str] | None:
    """`'BRA vs MAR'` → (`'Brazil'`, `'Morocco'`). None if either side unknown."""
    parts = match_name.split(" vs ")
    if len(parts) != 2:
        return None
    h_code, a_code = parts[0].strip(), parts[1].strip()
    home = FIFA_TO_CANONICAL.get(h_code, h_code)
    away = FIFA_TO_CANONICAL.get(a_code, a_code)
    return home, away


# ---------------------------------------------------------------------------
# Stage assignment — same windows as ingest/fixtures.py
# ---------------------------------------------------------------------------
STAGE_WINDOWS = [
    (date(2026, 6, 11), date(2026, 6, 27), "group", 1.0),
    (date(2026, 6, 28), date(2026, 7, 3), "r32", 2.0),
    (date(2026, 7, 4), date(2026, 7, 7), "r16", 2.0),
    (date(2026, 7, 9), date(2026, 7, 11), "qf", 2.0),
    (date(2026, 7, 14), date(2026, 7, 15), "sf", 2.0),
    (date(2026, 7, 19), date(2026, 7, 19), "final", 3.0),
]


def _stage_and_mult(opening_time: str) -> tuple[str, float]:
    d = datetime.fromisoformat(opening_time.replace("Z", "+00:00")).date()
    for start, end, stage, mult in STAGE_WINDOWS:
        if start <= d <= end:
            return stage, mult
    # Default to group if outside known windows; sync will still record but
    # downstream code will warn on unknown stage.
    return "group", 1.0


# ---------------------------------------------------------------------------
# Pricing — given a classified question + Dixon-Coles model, compute raw_p.
# Returns None when the family is recognised but we don't yet wire a model.
# ---------------------------------------------------------------------------
def price(
    cq: ClassifiedQuestion,
    *,
    model: DixonColes,
    home: str,
    away: str,
    stage: str,
    neutral: bool,
) -> float | None:
    """Compute raw probability for a classified question. None on skip/abstain."""
    if cq.handler != "model":
        return None

    fam = cq.family
    side = cq.side or ""

    # Match outcome
    if fam == "1x2":
        probs = model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")
        if side == "home": return probs["p_home"]
        if side == "draw": return probs["p_draw"]
        if side == "away": return probs["p_away"]
        return None

    if fam == "totals" and side == "over_2_5":
        return model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")["p_over_2_5"]

    if fam == "totals" and side == "under_2_5":
        return 1.0 - model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")["p_over_2_5"]

    if fam == "btts" and side == "yes":
        return model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")["p_btts"]

    if fam == "compound" and side == "btts_and_over_2_5":
        return model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")["p_btts_and_over_2_5"]

    if fam == "ht_state" and side == "tied":
        return model.half_specific_probs(home, away, neutral=neutral, competition="FIFA World Cup")["p_ht_tied"]

    if fam == "half_team":
        if side in ("home_2h", "away_2h"):
            h = model.half_specific_probs(home, away, neutral=neutral, competition="FIFA World Cup")
            return h["p_home_scores_2h"] if side == "home_2h" else h["p_away_scores_2h"]
        # "Will team X score at least N goals?" — derived from λ.
        if "_full_" in (side or "") and side.endswith("plus"):
            # parse: side like "home_full_1plus"
            try:
                team_side, _, rest = side.partition("_full_")
                n = int(rest.replace("plus", ""))
            except ValueError:
                return None
            probs = model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")
            lam = probs["lambda_home"] if team_side == "home" else probs["lambda_away"]
            from probcup.models._poisson import p_at_least
            return p_at_least(lam, n)
        return None

    if fam == "penalty" and side == "yes":
        return penalty_model.p_at_least_one(stage=stage)

    if fam == "cards_match":
        thr = cq.payload.get("threshold", 4)
        return cards_model.p_match_at_least(thr, stage=stage)

    if fam == "cards_half":
        thr = cq.payload.get("threshold", 2)
        return cards_model.p_half_at_least(thr, half="2h", stage=stage)

    if fam == "offsides_2plus":
        thr = cq.payload.get("threshold", 2)
        return offsides_model.p_team_at_least(thr)

    if fam == "corners_ht_comparative":
        if model.params is None:
            return None
        try:
            h_idx = model.params.index(home)
            a_idx = model.params.index(away)
        except KeyError:
            return None
        home_intensity = float(math.exp(model.params.attack[h_idx]))
        away_intensity = float(math.exp(model.params.attack[a_idx]))
        from probcup.models._poisson import p_a_greater_b
        # Pick the window from the side: home_more/away_more (HT, default),
        # 2h_home_more/2h_away_more, full_home_more/full_away_more.
        half = cq.payload.get("half", "ht")
        lam_home = corners_model.lambda_team(half, intensity_factor=home_intensity)
        lam_away = corners_model.lambda_team(half, intensity_factor=away_intensity)
        side_clean = side.replace("2h_", "").replace("full_", "")
        if side_clean == "home_more":
            return p_a_greater_b(lam_home, lam_away)
        if side_clean == "away_more":
            return p_a_greater_b(lam_away, lam_home)
        return None

    if fam == "sot_comparative":
        if model.params is None:
            return None
        try:
            h_idx = model.params.index(home)
            a_idx = model.params.index(away)
        except KeyError:
            return None
        home_intensity = float(math.exp(model.params.attack[h_idx]))
        away_intensity = float(math.exp(model.params.attack[a_idx]))
        from probcup.models._poisson import p_a_greater_b, p_at_least
        # Comparative 2H
        if side == "home_more_2h":
            baseline_2h = 4.5 * 0.55
            return p_a_greater_b(baseline_2h * home_intensity, baseline_2h * away_intensity)
        if side == "away_more_2h":
            baseline_2h = 4.5 * 0.55
            return p_a_greater_b(baseline_2h * away_intensity, baseline_2h * home_intensity)
        # Per-team threshold: "Will X have N+ SoT?" (full or 2H)
        if side and "plus" in side:
            # side format: "home_2plus_full" or "away_1plus_2h"
            parts = side.split("_")
            if len(parts) >= 3 and parts[0] in ("home", "away") and parts[2] in ("full", "2h"):
                team_side, thr_token, window = parts[0], parts[1], parts[2]
                try:
                    n = int(thr_token.replace("plus", ""))
                except ValueError:
                    return None
                baseline = 4.5 * (0.55 if window == "2h" else 1.0)
                intensity = home_intensity if team_side == "home" else away_intensity
                return p_at_least(baseline * intensity, n)
        return None

    if fam == "first_event":
        probs = model.outcome_probs(home, away, neutral=neutral, competition="FIFA World Cup")
        lh, la = probs["lambda_home"], probs["lambda_away"]
        if side == "goal_first15":
            return first_event_model.p_goal_in_first(15, lh, la)
        if side == "home_scores_first":
            return first_event_model.p_team_scores_first(lh, la, team="home")
        if side == "away_scores_first":
            return first_event_model.p_team_scores_first(lh, la, team="away")
        return None

    return None


# ---------------------------------------------------------------------------
# DB upsert helpers
# ---------------------------------------------------------------------------
@dataclass
class SyncReport:
    matches_seen: int = 0
    matches_upserted: int = 0
    markets_seen: int = 0
    markets_classified: int = 0
    markets_priced: int = 0
    markets_skipped: int = 0
    markets_abstained: int = 0
    markets_player_props: int = 0
    by_family: dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.by_family = {}


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "" for c in s)


def _local_match_id(opening_time: str, home: str, away: str) -> str:
    d = opening_time[:10].replace("-", "")
    return f"WC2026-{d}-{_slug(home)}-{_slug(away)}"


def _upsert_match(conn, *, match_id, stage, mult, home, away, opening_time, platform_match_id) -> None:
    conn.execute(
        """
        INSERT INTO matches
            (match_id, stage, stage_multiplier, home_team, away_team,
             kickoff_utc, is_neutral, platform_match_id, status)
        VALUES (?, ?, ?, ?, ?, ?, 1, ?, 'scheduled')
        ON CONFLICT(match_id) DO UPDATE SET
            stage             = excluded.stage,
            stage_multiplier  = excluded.stage_multiplier,
            kickoff_utc       = excluded.kickoff_utc,
            platform_match_id = excluded.platform_match_id
        """,
        (match_id, stage, mult, home, away, opening_time, platform_match_id),
    )


def _ensure_model_version(conn, model: DixonColes) -> int:
    tag = f"{model.version}-{date.today().isoformat()}"
    cur = conn.execute(
        """
        INSERT INTO model_versions (model_name, version_tag, params, notes)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(model_name, version_tag) DO UPDATE SET notes = excluded.notes
        RETURNING model_version_id
        """,
        (model.name, tag, json.dumps({"time_decay": model.time_decay}), "platform sync"),
    )
    return int(cur.fetchone()[0])


def _upsert_question(conn, *, question_id, match_id, family, text, payload, closes_at, platform_market_id) -> None:
    conn.execute(
        """
        INSERT INTO questions
            (question_id, match_id, question_family, question_text, payload,
             closes_at, platform_market_id, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'open')
        ON CONFLICT(question_id) DO UPDATE SET
            question_family    = excluded.question_family,
            question_text      = excluded.question_text,
            payload            = excluded.payload,
            closes_at          = excluded.closes_at,
            platform_market_id = excluded.platform_market_id
        """,
        (question_id, match_id, family, text, json.dumps(payload), closes_at, platform_market_id),
    )


def _record_prediction(conn, *, question_id, model_version_id, raw_p, features) -> None:
    conn.execute(
        "INSERT INTO predictions (question_id, model_version_id, raw_p, features)"
        " VALUES (?, ?, ?, ?)",
        (question_id, model_version_id, raw_p, json.dumps(features)),
    )


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------
def fit_dixon_coles_today() -> DixonColes:
    df = pd.read_csv(INTL_RAW_DIR / "results.csv", parse_dates=["date"])
    settled = df.dropna(subset=["home_score", "away_score"])
    return DixonColes().fit(settled, as_of=datetime.now(timezone.utc).date())


def sync(*, db_path: Path | str = DB_PATH) -> SyncReport:
    """Pull every open market, classify, price, write to DB. No platform writes."""
    rpt = SyncReport()
    print("Fitting Dixon-Coles on settled data…")
    model = fit_dixon_coles_today()

    with SportsPredictClient() as api, connect(db_path) as conn:
        mv_id = _ensure_model_version(conn, model)

        lobbies = api.list_lobbies()
        if not lobbies:
            raise RuntimeError("No lobbies returned by API")
        lobby = lobbies[0]

        matches = api.list_matches(lobby_id=lobby.id)
        print(f"Got {len(matches)} matches.")

        for m in matches:
            rpt.matches_seen += 1
            teams = _resolve_match_teams(m.name)
            if teams is None:
                continue
            home, away = teams
            home, away = normalize_team(home), normalize_team(away)
            stage, mult = _stage_and_mult(m.opening_time)
            match_id = _local_match_id(m.opening_time, home, away)
            _upsert_match(
                conn,
                match_id=match_id, stage=stage, mult=mult,
                home=home, away=away, opening_time=m.opening_time,
                platform_match_id=m.id,
            )
            rpt.matches_upserted += 1

            markets = api.list_markets(lobby_id=lobby.id, match_id=m.id)
            for mk in markets:
                rpt.markets_seen += 1
                cq = classify(mk.question, home_team=home, away_team=away)
                rpt.by_family[cq.family] = rpt.by_family.get(cq.family, 0) + 1

                if cq.handler == "abstain":
                    rpt.markets_abstained += 1
                    continue
                rpt.markets_classified += 1

                if cq.handler == "manual":
                    rpt.markets_player_props += 1
                if cq.handler == "skip":
                    rpt.markets_skipped += 1

                raw_p = price(cq, model=model, home=home, away=away,
                              stage=stage, neutral=True)

                qid = f"{match_id}-{cq.family}-{cq.side or 'x'}"
                _upsert_question(
                    conn,
                    question_id=qid, match_id=match_id, family=cq.family,
                    text=mk.question, payload={**cq.payload, "side": cq.side},
                    closes_at=m.opening_time, platform_market_id=mk.id,
                )
                if raw_p is not None:
                    _record_prediction(
                        conn,
                        question_id=qid, model_version_id=mv_id,
                        raw_p=raw_p,
                        features={
                            "handler": cq.handler,
                            "confidence": cq.confidence,
                            "note": cq.note,
                            "stage": stage,
                        },
                    )
                    rpt.markets_priced += 1
        conn.commit()
    return rpt


def print_report(rpt: SyncReport) -> None:
    print(f"\n{'='*70}")
    print(f"  PLATFORM SYNC — DRY RUN  ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})")
    print(f"{'='*70}")
    print(f"  Matches seen / upserted   : {rpt.matches_seen} / {rpt.matches_upserted}")
    print(f"  Markets seen              : {rpt.markets_seen}")
    print(f"  Classified (any handler)  : {rpt.markets_classified}")
    print(f"  Priced (handler=model)    : {rpt.markets_priced}")
    print(f"  Skipped (recognised, no model) : {rpt.markets_skipped}")
    print(f"  Player props (manual)     : {rpt.markets_player_props}")
    print(f"  Abstained (unclassifiable): {rpt.markets_abstained}")
    if rpt.markets_seen:
        coverage = (rpt.markets_priced / rpt.markets_seen) * 100
        print(f"  >>> Auto-priced coverage  : {coverage:.0f}%")
    print(f"\n  By family:")
    for fam, n in sorted(rpt.by_family.items(), key=lambda kv: -kv[1]):
        print(f"    {fam:25s}  {n}")
    print()


if __name__ == "__main__":
    rpt = sync()
    print_report(rpt)
