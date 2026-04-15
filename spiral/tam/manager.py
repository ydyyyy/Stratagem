"""TAM manager for aggregating trajectories and running scorers."""

from __future__ import annotations

import random
from typing import Dict, Iterable, List, Tuple

from oat.types import TransitionData

from .scorers import EvolutionScorer, ScoreResult, TransferabilityScorer
from .types import TrajectoryRecord, accumulate_transition


class TAMManager:
    """Handles trajectory aggregation and TAM scoring."""

    def __init__(self, args) -> None:
        self.sample_rate = max(0.0, min(1.0, args.tam_sample_rate))
        backend = args.tam_scoring_backend
        cache_size = args.tam_cache_size
        # 如仅想测试可迁移性 φ，可将 tam_beta 设为 0，跳过 ψ 评分
        self.disable_psi = getattr(args, "tam_beta", 0.0) == 0.0
        self.record_cache: Dict[str, TrajectoryRecord] = {}
        self.completed_records: List[TrajectoryRecord] = []

        transfer_weights = {
            "abstraction_level": args.tam_transfer_weights[0],
            "structural_clarity": args.tam_transfer_weights[1],
            "principle_based": args.tam_transfer_weights[2],
        }
        evolution_weights = {
            "reasoning_deepening": args.tam_evolution_weights[0],
            "strategy_adaptation": args.tam_evolution_weights[1],
            "logical_coherence": args.tam_evolution_weights[2],
        }

        self.transfer_scorer = TransferabilityScorer(
            weights=transfer_weights,
            backend=backend,
            cache_size=cache_size,
        )
        self.evolution_scorer = None
        if not self.disable_psi:
            self.evolution_scorer = EvolutionScorer(
                weights=evolution_weights,
                backend=backend,
                cache_size=cache_size,
            )

    def ingest(self, data_list: List[TransitionData]) -> Dict[str, Tuple[float, float]]:
        """Aggregate transitions and return trajectory-level scores."""

        for transition in data_list:
            completed = accumulate_transition(self.record_cache, transition)
            if completed is not None:
                self.completed_records.append(completed)

        if not self.completed_records:
            return {}

        scored_records = self._select_records(self.completed_records)
        transfer_scores: Dict[str, ScoreResult] = {}
        evolution_scores: Dict[str, ScoreResult] = {}

        if scored_records:
            transfer_scores = self.transfer_scorer.score(scored_records)
            if self.evolution_scorer is not None:
                evolution_scores = self.evolution_scorer.score(scored_records)

        results: Dict[str, Tuple[float, float]] = {}
        scored_ids = set()
        for record in scored_records:
            trajectory_id = record.trajectory_id
            scored_ids.add(trajectory_id)
            phi = transfer_scores.get(trajectory_id)
            psi = (
                evolution_scores.get(trajectory_id)
                if self.evolution_scorer is not None
                else None
            )
            results[trajectory_id] = (
                phi.value if phi is not None else 1.0,
                psi.value if psi is not None else 0.0,
            )

        # Records not selected receive default values.
        for record in self.completed_records:
            if record.trajectory_id not in results:
                results[record.trajectory_id] = (1.0, 0.0)

        self.completed_records.clear()
        return results

    def _select_records(
        self, records: List[TrajectoryRecord]
    ) -> List[TrajectoryRecord]:
        if self.sample_rate <= 0.0:
            return []
        if self.sample_rate >= 1.0:
            return list(records)

        sample_size = max(1, int(len(records) * self.sample_rate))
        sample_size = min(sample_size, len(records))
        return random.sample(records, sample_size)
