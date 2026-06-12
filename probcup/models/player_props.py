"""Player-prop Poisson model (PRD §5.5).

Math:
    λ_player_stat = per_90_rate × (expected_minutes / 90) × matchup_factor
    P(stat ≥ k)    = 1 − cdf(Poisson(λ), k − 1)

`matchup_factor` defaults to 1.0; pass > 1 when the opponent concedes more
of this stat than league average (e.g., open midfield = more shots for a
forward) and < 1 for tougher matchups.

PRD §5.5 hard rule: **skip the question if expected minutes < 45.** Minutes
are the dominant source of uncertainty in international football — a striker
who plays 30 minutes off the bench can't be reliably modeled by per-90 form.
The `prop_probability` function returns `None` when the skip rule triggers
so callers know to abstain.
"""

from __future__ import annotations

from dataclasses import dataclass

from probcup.models._poisson import p_at_least

MINIMUM_EXPECTED_MINUTES = 45.0


@dataclass(frozen=True)
class PropQuery:
    player: str
    stat: str          # "shots", "shots_on_target", "passes", "key_passes", ...
    per_90: float
    expected_minutes: float
    threshold: int     # the "k" in "Will player record ≥ k of stat?"
    matchup_factor: float = 1.0
    international_form_factor: float = 0.85  # default discount; see below


def expected_lambda(query: PropQuery) -> float:
    """λ for the player's stat over the expected playing window.

    `international_form_factor` defaults to 0.85 because international form
    is consistently below club form across most attacking-stat studies
    (different teammates, defensive schemes, fitness windows). Set to 1.0
    if you've separately calibrated the per_90 on international-only data.
    """
    minutes_share = max(query.expected_minutes, 0.0) / 90.0
    return (
        query.per_90
        * minutes_share
        * query.matchup_factor
        * query.international_form_factor
    )


def prop_probability(query: PropQuery) -> float | None:
    """P(stat ≥ threshold), or None if PRD §5.5 skip rule triggers.

    Skip rule: expected_minutes < 45.0 → return None.
    """
    if query.expected_minutes < MINIMUM_EXPECTED_MINUTES:
        return None
    if query.threshold <= 0:
        return 1.0
    lam = expected_lambda(query)
    return p_at_least(lam, query.threshold)
