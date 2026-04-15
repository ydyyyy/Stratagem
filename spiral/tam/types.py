"""Data structures and helpers for TAM trajectory reconstruction."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from oat.types import TransitionData


@dataclass
class TrajectoryTurn:
    """Stores per-turn information for a trajectory."""

    index: int
    prompt: str
    response: str
    prompt_ids: List[int]
    response_ids: List[int]
    reward: float
    info: Dict[str, Any]


@dataclass
class TrajectoryRecord:
    """Aggregated trajectory reconstructed from individual transitions."""

    trajectory_id: str
    game_uuid: str
    env_id: str
    player_id: int
    total_steps: int
    turns: List[Optional[TrajectoryTurn]] = field(default_factory=list)
    final_reward: Optional[float] = None
    long_history: Optional[Any] = None

    def __post_init__(self):
        if not self.turns:
            self.turns = [None] * self.total_steps

    def add_turn(self, turn: TrajectoryTurn) -> None:
        self.turns[turn.index] = turn

    def is_complete(self) -> bool:
        return all(turn is not None for turn in self.turns)


def _create_record(transition: TransitionData) -> TrajectoryRecord:
    info = transition.info or {}
    trajectory_steps = info.get("actor/trajectory_steps", 0) or 0
    if trajectory_steps <= 0:
        trajectory_steps = 1
    return TrajectoryRecord(
        trajectory_id=info.get("actor/trajectory_id", ""),
        game_uuid=info.get("actor/game_uuid", ""),
        env_id=info.get("actor/env_id", ""),
        player_id=info.get("actor/player_id", -1),
        total_steps=trajectory_steps,
    )


def accumulate_transition(
    record_cache: Dict[str, TrajectoryRecord], transition: TransitionData
) -> Optional[TrajectoryRecord]:
    """Accumulate a transition into the trajectory cache.

    Args:
        record_cache: Dict mapping trajectory_id to TrajectoryRecord.
        transition: TransitionData emitted by actors.

    Returns:
        TrajectoryRecord if the trajectory is complete after this transition,
        otherwise None.
    """

    info = transition.info or {}
    trajectory_id = info.get("actor/trajectory_id")
    if not trajectory_id:
        return None

    record = record_cache.get(trajectory_id)
    if record is None:
        record = _create_record(transition)
        record_cache[trajectory_id] = record

    step_index = info.get("actor/trajectory_step", 0)
    reward = info.get("actor/discounted_turn_reward", 0.0)
    turn = TrajectoryTurn(
        index=step_index,
        prompt=transition.prompt,
        response=transition.response,
        prompt_ids=list(transition.prompt_ids),
        response_ids=list(transition.response_ids),
        reward=reward,
        info=info,
    )
    record.add_turn(turn)

    if "actor/final_reward" in info:
        record.final_reward = info["actor/final_reward"]
    if transition.long_history is not None:
        record.long_history = transition.long_history

    if record.is_complete():
        record_cache.pop(trajectory_id, None)
        return record

    return None
