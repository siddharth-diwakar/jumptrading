"""First-event timing model (PRD §5.6).

Given Dixon-Coles per-team λ over the full 90 minutes, the time-to-first-goal
for each team is approximately Exponential(λ/90 per minute). Independent
sums of exponentials → first-goal arrival is Exponential(λ_total/90).

    P(no goal in first t minutes) = exp(−λ_total × t/90)
    P(at least one goal in first t) = 1 − exp(−λ_total × t/90)
    P(home scores first | a goal occurs) = λ_home / λ_total

`90` is the regulation match length — extra-time is handled by §5.7 (out of
scope for first-event questions in the Cup).
"""

from __future__ import annotations

import math


def p_goal_in_first(minutes: int, lambda_home: float, lambda_away: float) -> float:
    """P(at least one goal in the first `minutes` of regulation time)."""
    if minutes <= 0:
        return 0.0
    if minutes >= 90:
        # Equivalent to "any goal in the match", computed from total λ.
        return 1.0 - math.exp(-(lambda_home + lambda_away))
    lam = (lambda_home + lambda_away) * (minutes / 90.0)
    return 1.0 - math.exp(-lam)


def p_team_scores_first(
    lambda_home: float, lambda_away: float, *, team: str = "home"
) -> float:
    """P(team scores first | a goal occurs in the match) × P(any goal).

    Returns the joint P(team scores first goal of the match). Combines:
      - P(home scores first | goal occurs) = λ_h / (λ_h + λ_a)
      - P(any goal in match) = 1 − exp(−(λ_h + λ_a))
    """
    total = lambda_home + lambda_away
    if total <= 0:
        return 0.0
    p_any_goal = 1.0 - math.exp(-total)
    share = lambda_home / total if team == "home" else lambda_away / total
    return p_any_goal * share


def p_team_scores_first_in_window(
    minutes: int,
    lambda_home: float,
    lambda_away: float,
    *,
    team: str = "home",
) -> float:
    """P(team scores first AND within the first `minutes`)."""
    total = lambda_home + lambda_away
    if total <= 0 or minutes <= 0:
        return 0.0
    share = lambda_home / total if team == "home" else lambda_away / total
    p_any = p_goal_in_first(minutes, lambda_home, lambda_away)
    return p_any * share
