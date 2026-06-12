"""Probability blending — log-odds weighted mean.

PRD §9. The geometric mean on log-odds (logit-space linear mean) pulls
extreme predictions toward the more conservative source, which is desirable
when one signal is a sharp market and the other is a model that may have
calibration error.

Default weights (PRD §9):
    match outcome:       model 30%, market 70%
    corners/cards/...:   model 70%, market 30%
    player props:        model 50%, market 50%
    no-market questions: model 100% (then apply shrinkage per §9.1)
"""

from __future__ import annotations

import math

EPS = 1e-9


def _logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def blend(model_p: float, market_p: float, model_weight: float) -> float:
    """Log-odds weighted mean of model_p and market_p.

    `model_weight` ∈ [0, 1] — market weight is 1 − model_weight.
    """
    if not 0.0 <= model_weight <= 1.0:
        raise ValueError(f"model_weight must be in [0, 1], got {model_weight}")
    z = model_weight * _logit(model_p) + (1.0 - model_weight) * _logit(market_p)
    return _sigmoid(z)


DEFAULT_MODEL_WEIGHTS: dict[str, float] = {
    "1x2": 0.30,
    "totals": 0.30,
    "btts": 0.30,
    "corners_ht": 0.70,
    "corners_ht_comparative": 0.70,
    "cards_half": 0.70,
    "cards_match": 0.70,
    "offsides_2plus": 0.70,
    "player_prop": 0.50,
    "first_event": 0.60,
    "compound": 0.60,
    "penalty": 0.70,
    "ht_state": 0.70,
    "half_team": 0.70,
    "knockout": 0.40,
    "sot_comparative": 0.70,
}


def model_weight_for(family: str, *, default: float = 0.50) -> float:
    return DEFAULT_MODEL_WEIGHTS.get(family, default)
