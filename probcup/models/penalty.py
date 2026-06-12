"""Penalty-awarded model (PRD §5.8.2).

P(≥ 1 penalty in regulation) = 1 − e^(−λ_pen), with empirical λ table from
PRD §5.8.2:

    World Cup, group stage     λ_pen ≈ 0.22   P(≥1) ≈ 0.20
    World Cup, knockouts       λ_pen ≈ 0.26   P(≥1) ≈ 0.23
    Premier League             λ_pen ≈ 0.28   P(≥1) ≈ 0.24
    La Liga                    λ_pen ≈ 0.30   P(≥1) ≈ 0.26

Adjusters in priority order (none wired yet — they need referee + style data):
1. Referee tendency (top-quartile officials ≈ 2× median rate).
2. VAR effect (~10–15% bump in the VAR era).
3. Team profile (high-cross attacks draw more; deep block defenses concede).
"""

from __future__ import annotations

from probcup.models._poisson import p_at_least

LAMBDA_GROUP = 0.22
LAMBDA_KNOCKOUT = 0.26
LAMBDA_PREMIER_LEAGUE = 0.28
LAMBDA_LA_LIGA = 0.30


def lambda_pen(stage: str = "group") -> float:
    if stage == "group":
        return LAMBDA_GROUP
    if stage in {"r32", "r16", "qf", "sf", "final"}:
        return LAMBDA_KNOCKOUT
    return LAMBDA_GROUP


def p_at_least_one(*, stage: str = "group") -> float:
    return p_at_least(lambda_pen(stage), 1)
