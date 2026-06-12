"""Devig bookmaker odds → fair implied probabilities.

PRD §A.2. We expose:
- `multiplicative` (default; fine for low-margin books like Pinnacle, ~2% vig)
- `power`         (Shin-like; more accurate for higher-margin books)

Both operate on a tuple of decimal odds for a mutually exclusive, exhaustive
outcome set (e.g. (home_odds, draw_odds, away_odds)).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

Method = Literal["multiplicative", "power"]


def implied_probs(odds: tuple[float, ...]) -> np.ndarray:
    """Raw inverse-odds (sums > 1 by the margin)."""
    arr = np.asarray(odds, dtype=float)
    if np.any(arr <= 1.0):
        raise ValueError(f"decimal odds must all be > 1, got {odds}")
    return 1.0 / arr


def devig_multiplicative(odds: tuple[float, ...]) -> np.ndarray:
    raw = implied_probs(odds)
    return raw / raw.sum()


def devig_power(odds: tuple[float, ...], tol: float = 1e-9, max_iter: int = 200) -> np.ndarray:
    """Solve for k such that sum((1/o_i)**k) = 1."""
    raw = implied_probs(odds)
    lo, hi = 0.5, 2.0
    for _ in range(max_iter):
        k = 0.5 * (lo + hi)
        s = float(np.sum(raw**k))
        if abs(s - 1.0) < tol:
            return raw**k
        if s > 1.0:
            lo = k
        else:
            hi = k
    return raw**k  # last estimate; close enough


def devig(odds: tuple[float, ...], method: Method = "multiplicative") -> np.ndarray:
    if method == "multiplicative":
        return devig_multiplicative(odds)
    if method == "power":
        return devig_power(odds)
    raise ValueError(f"unknown devig method: {method!r}")
