"""TAM (Trajectory Advantage Modulation) helpers."""

from .manager import TAMManager
from .types import TrajectoryRecord, TrajectoryTurn, accumulate_transition
from .scorers import (
    BaseScorer,
    EvolutionScorer,
    ScoreResult,
    TransferabilityScorer,
)

__all__ = [
    "TrajectoryRecord",
    "TrajectoryTurn",
    "accumulate_transition",
    "BaseScorer",
    "TransferabilityScorer",
    "EvolutionScorer",
    "ScoreResult",
    "TAMManager",
]
