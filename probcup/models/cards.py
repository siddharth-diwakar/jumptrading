"""Card-counts model (PRD §5.4 + §5.8.5).

Total cards per match modeled as Poisson(λ). Defaults are tuned for World Cup
matches where stakes push referees toward higher card counts than typical
friendlies. League averages from FBref:

    Premier League         ≈ 3.6
    La Liga                ≈ 4.7
    Serie A                ≈ 4.6
    World Cup (group)      ≈ 4.0
    World Cup (knockout)   ≈ 4.5

Distribution by half: 1st ≈ 40%, 2nd ≈ 60% (fatigue + frustration + late
tackles per PRD §5.4).

Referee identity is the dominant adjuster; modeling that needs the referee
DB (Transfermarkt), which is a P2 ingest. Until then we lean on the
competition-stage default.
"""

from __future__ import annotations

from probcup.models._poisson import p_at_least

DEFAULT_LAMBDA_GROUP = 4.0
DEFAULT_LAMBDA_KNOCKOUT = 4.5
SECOND_HALF_FRACTION = 0.60


def lambda_match(stage: str = "group") -> float:
    if stage == "group":
        return DEFAULT_LAMBDA_GROUP
    if stage in {"r32", "r16", "qf", "sf", "final"}:
        return DEFAULT_LAMBDA_KNOCKOUT
    return DEFAULT_LAMBDA_GROUP


def lambda_half(half: str, *, stage: str = "group") -> float:
    base = lambda_match(stage)
    if half == "1h":
        return base * (1.0 - SECOND_HALF_FRACTION)
    if half == "2h":
        return base * SECOND_HALF_FRACTION
    raise ValueError(f"unknown half: {half!r}")


def p_match_at_least(k: int, *, stage: str = "group") -> float:
    """P(total cards in match ≥ k)."""
    return p_at_least(lambda_match(stage), k)


def p_half_at_least(k: int, *, half: str, stage: str = "group") -> float:
    """P(cards in given half ≥ k)."""
    return p_at_least(lambda_half(half, stage=stage), k)
