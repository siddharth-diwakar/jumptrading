"""Shrinkage toward 0.5. PRD §9.1.

    final_p = 0.5 + factor × (p − 0.5)

Defaults: factor = 0.7 until a model is validated (≥ 50 settled predictions
of its family with mean realized points > 0), then raise to 0.9, then 1.0.

Under the Cup's relative-Brier scoring, over-shrinking caps upside vs. the
crowd. The §10.3 kill-switch is responsible for raising the factor once the
family is validated.
"""

from __future__ import annotations

DEFAULT_FACTOR_UNVALIDATED = 0.70
DEFAULT_FACTOR_VALIDATED = 0.90
DEFAULT_FACTOR_TRUSTED = 1.00


def shrink(p: float, factor: float = DEFAULT_FACTOR_UNVALIDATED) -> float:
    if not 0.0 <= factor <= 1.0:
        raise ValueError(f"factor must be in [0, 1], got {factor}")
    return 0.5 + factor * (p - 0.5)
