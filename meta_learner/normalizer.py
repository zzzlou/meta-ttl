

from __future__ import annotations

import json
import os
from typing import Dict, List, Mapping, Tuple

import numpy as np

_EPS = 1e-9


class TaskScoreHistory:
    """Score history for a fixed set of validation tasks."""

    def __init__(self, history: Mapping[str, List[float]] | None = None):
        self._hist: Dict[str, List[float]] = {k: list(v) for k, v in (history or {}).items()}

    # ------------------------------------------------------------------ read
    def history(self, task_id: str) -> List[float]:
        return list(self._hist.get(task_id, []))

    def task_ids(self) -> List[str]:
        return sorted(self._hist.keys())

    def __len__(self) -> int:
        return sum(len(v) for v in self._hist.values())

    # ----------------------------------------------------------------- write
    def observe(self, task_id: str, score: float) -> None:
        self._hist.setdefault(task_id, []).append(float(score))

    def observe_many(self, scores_by_task: Mapping[str, float]) -> None:
        for task_id, score in scores_by_task.items():
            self.observe(task_id, score)

    # ------------------------------------------------------------ normalise
    def normalize(
        self,
        candidate_scores: Mapping[str, Mapping[str, float]],
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Normalise several candidates against a shared per-task pool.

        Args:
            candidate_scores: ``{candidate_name: {task_id: score}}``. One score
                per task (already aggregated over repeats).

        Returns:
            ``(mean_z_by_candidate, z_by_candidate_by_task)``. Tasks missing
            from any candidate are dropped so that every candidate is scored on
            exactly the same tasks.
        """
        names = list(candidate_scores.keys())
        if not names:
            return {}, {}

        common = set(candidate_scores[names[0]].keys())
        for name in names[1:]:
            common &= set(candidate_scores[name].keys())
        task_ids = sorted(common)

        per_task_z: Dict[str, Dict[str, float]] = {name: {} for name in names}
        for task_id in task_ids:
            pool = self.history(task_id) + [float(candidate_scores[n][task_id]) for n in names]
            mu = float(np.mean(pool))
            sigma = float(np.std(pool))
            for name in names:
                raw = float(candidate_scores[name][task_id])
                per_task_z[name][task_id] = 0.0 if sigma < _EPS else (raw - mu) / sigma

        mean_z = {
            name: (float(np.mean([per_task_z[name][t] for t in task_ids])) if task_ids else 0.0)
            for name in names
        }
        return mean_z, per_task_z

    # --------------------------------------------------------- (de)serialise
    def to_dict(self) -> Dict[str, List[float]]:
        return {k: list(v) for k, v in self._hist.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, List[float]]) -> "TaskScoreHistory":
        return cls(data)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TaskScoreHistory":
        with open(path) as f:
            return cls.from_dict(json.load(f))
