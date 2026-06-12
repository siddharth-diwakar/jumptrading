"""Shared Poisson math for the atomic count models (corners, cards, offsides).

Kept small and vectorized so each question-family model in PRD §5 reduces to
a few lines of math + sensible defaults.
"""

from __future__ import annotations

from scipy.stats import poisson, skellam


def p_at_least(lam: float, k: int) -> float:
    """P(X >= k) for X ~ Poisson(λ).

    Useful identity (PRD §A.3):
        P(X ≥ 1) = 1 − e^(−λ)
        P(X ≥ 2) = 1 − e^(−λ)(1 + λ)
    """
    if k <= 0:
        return 1.0
    return float(poisson.sf(k - 1, lam))


def p_at_most(lam: float, k: int) -> float:
    """P(X <= k)."""
    if k < 0:
        return 0.0
    return float(poisson.cdf(k, lam))


def p_a_greater_b(lam_a: float, lam_b: float) -> float:
    """P(A > B) for independent A ~ Poisson(λ_a), B ~ Poisson(λ_b)
    via the Skellam distribution (PRD §A.4)."""
    return float(skellam.sf(0, lam_a, lam_b))


def p_a_greater_or_equal_b(lam_a: float, lam_b: float) -> float:
    """P(A >= B). For comparative questions on the same side of 'or more'."""
    return float(skellam.sf(-1, lam_a, lam_b))
