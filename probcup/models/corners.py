"""Corners model (PRD §5.2 + §5.8.4).

Each team's corner count over a half or match modeled as Poisson(λ). Without
FBref team match logs we use league-average baselines for international
football; the constants are tuned so that:

    λ_team_full       ≈ 5.0   (~10 corners per match, evenly split)
    λ_team_HT         = λ_team_full × 0.45
    λ_team_2H         = λ_team_full × 0.55

For comparative HT questions ("Team A > Team B corners at HT"), with equal
baselines this just gives 0.5 — useless. The model exposes a `home_lambda`
and `away_lambda` override so an upstream signal (e.g. Dixon-Coles attack
ratio, FBref team rates when they come online) can differentiate teams.
"""

from __future__ import annotations

from probcup.models._poisson import p_a_greater_b, p_at_least

DEFAULT_LAMBDA_TEAM_FULL = 5.0
HT_FRACTION = 0.45  # ~45% of corners occur in the 1st half


def lambda_team(
    half: str = "full",
    *,
    base: float = DEFAULT_LAMBDA_TEAM_FULL,
    intensity_factor: float = 1.0,
) -> float:
    """λ for one team over the chosen window.

    `intensity_factor` lets the caller scale the baseline by team-specific
    attacking strength. A natural choice is `exp(attack_team - mean_attack)`
    from a fitted Dixon-Coles model (strong attackers create more corners),
    which yields factors typically in [0.7, 1.4].
    """
    if half == "full":
        lam = base
    elif half == "ht":
        lam = base * HT_FRACTION
    elif half == "2h":
        lam = base * (1.0 - HT_FRACTION)
    else:
        raise ValueError(f"unknown half: {half!r}")
    return lam * intensity_factor


def p_team_at_least(
    k: int,
    *,
    half: str = "full",
    base: float = DEFAULT_LAMBDA_TEAM_FULL,
    intensity_factor: float = 1.0,
    home_advantage: float = 0.0,
) -> float:
    """P(team's corners in window ≥ k)."""
    return p_at_least(
        lambda_team(half, base=base, intensity_factor=intensity_factor)
        + home_advantage,
        k,
    )


def p_total_at_least(
    k: int,
    *,
    half: str = "full",
    base: float = DEFAULT_LAMBDA_TEAM_FULL,
    home_intensity: float = 1.0,
    away_intensity: float = 1.0,
) -> float:
    """P(total corners across both teams ≥ k)."""
    lam = (
        lambda_team(half, base=base, intensity_factor=home_intensity)
        + lambda_team(half, base=base, intensity_factor=away_intensity)
    )
    return p_at_least(lam, k)


def p_a_more_than_b(
    *,
    half: str = "ht",
    lam_a: float | None = None,
    lam_b: float | None = None,
    base: float = DEFAULT_LAMBDA_TEAM_FULL,
) -> float:
    """P(Team A corners > Team B corners) over the given window.

    Without team-specific rates this evaluates to 0.5 — caller should pass
    differentiated lambdas if they want a meaningful answer.
    """
    if lam_a is None:
        lam_a = lambda_team(half, base=base)
    if lam_b is None:
        lam_b = lambda_team(half, base=base)
    return p_a_greater_b(lam_a, lam_b)
