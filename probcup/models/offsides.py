"""Offsides model (PRD §5.3).

Per-team offsides over a full match ~ Poisson(λ). League-average λ ≈ 1.8 per
team per match for international football. The key insight per PRD §5.3:

    P(X ≥ 2) for λ = 1.8 ≈ 0.537

So the *default* answer to "Will Team X be caught offside 2+ times?" is
**yes, ~54%** — not 50%. Casuals defaulting to the slider's 50% midpoint
leave easy points on the table on this family.

Adjusters (not yet wired):
- High-line teams concede more offsides against them.
- Strikers with habitual offside trap losses bump their team's λ.
- Referee strictness on marginal calls.
"""

from __future__ import annotations

from probcup.models._poisson import p_at_least

DEFAULT_LAMBDA_TEAM = 1.8


def lambda_team(base: float = DEFAULT_LAMBDA_TEAM) -> float:
    return base


def p_team_at_least(k: int, base: float = DEFAULT_LAMBDA_TEAM) -> float:
    """P(team offsides ≥ k)."""
    return p_at_least(base, k)


def p_total_at_least(k: int, base: float = DEFAULT_LAMBDA_TEAM) -> float:
    """P(total offsides across both teams ≥ k)."""
    return p_at_least(2 * base, k)
