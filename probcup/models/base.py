"""Abstract Model interface. Every question-family model implements it.

See PRD.MD §5 for the taxonomy and §9 for how outputs are blended/shrunk
before submission.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MatchContext:
    """Per-match inputs the models share."""

    match_id: str
    home_team: str
    away_team: str
    stage: str
    stage_multiplier: float
    kickoff_utc: str
    # Optional pre-match signals — populated as ingest layers come online.
    lambda_home: float | None = None       # Dixon-Coles attack vs. defense
    lambda_away: float | None = None
    elo_home: float | None = None
    elo_away: float | None = None
    referee: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Question:
    """One Cup question. `payload` carries family-specific params (thresholds,
    player IDs, half indicator)."""

    question_id: str
    match_id: str
    family: str
    text: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Prediction:
    """Model output. `p` is the raw model probability of YES; `metadata`
    captures features and assumptions for the audit log (PRD §10.1)."""

    p: float
    model_name: str
    model_version: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {self.p}")


class Model(ABC):
    """Base class for all question-family models."""

    name: str
    version: str

    @abstractmethod
    def predict(self, question: Question, context: MatchContext) -> Prediction:
        """Return P(YES) for `question` given `context`. Must be deterministic
        for the same (question, context) so submissions are reproducible."""
        ...

    def supports(self, question: Question) -> bool:
        """Override to declare which question families this model handles.
        Default: matches the model's `name` against `question.family`."""
        return question.family == self.name
