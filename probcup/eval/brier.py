"""Brier + log-loss helpers.

Brier for a binary prediction is `(p − y)²` with `y ∈ {0, 1}`. The Cup's
relative scoring (PRD §3.2) wraps this in `(field_brier − your_brier) × 100
× stage_multiplier`, but the per-prediction Brier is what drives everything
internally (backtest, calibration, kill switches).
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-12


def brier(p: float, outcome: int) -> float:
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome}")
    return (p - outcome) ** 2


def brier_batch(probs: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    if probs.shape != outcomes.shape:
        raise ValueError(f"shape mismatch: {probs.shape} vs {outcomes.shape}")
    return (probs - outcomes) ** 2


def log_loss(p: float, outcome: int) -> float:
    if outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {outcome}")
    p = min(max(p, EPS), 1.0 - EPS)
    return -math.log(p if outcome == 1 else 1.0 - p)


def points_estimate(
    your_brier: float, field_brier: float, stage_multiplier: float
) -> float:
    """Cup scoring per PRD §3.2."""
    return (field_brier - your_brier) * 100.0 * stage_multiplier
