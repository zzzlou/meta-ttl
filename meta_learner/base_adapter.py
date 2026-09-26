"""Domain adapter contract for the Meta-TTL outer loop."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass
class EvaluationBatch:
    """Scores and optional traces returned by a domain adapter.

    ``task_validity`` is aligned with ``scores``.  A missing mask means every
    score is valid; adapters should set it when infrastructure failures can be
    distinguished from genuine task failures.
    """

    outputs: Sequence[Any]
    scores: Sequence[float]
    trajectories: Any = None
    task_validity: Sequence[bool] | None = None


class BaseAdapter(ABC):
    """Minimal interface required by :class:`MetaPromptOptimizer`."""

    @abstractmethod
    def evaluate(
        self,
        batch: Sequence[Mapping[str, Any]],
        candidate: Mapping[str, str],
        capture_traces: bool = False,
        meta_env_config: Mapping[str, Any] | None = None,
    ) -> EvaluationBatch:
        """Evaluate one candidate on a batch of tasks."""

    @abstractmethod
    def make_reflective_dataset(
        self,
        candidate: Mapping[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: Sequence[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Convert captured traces into records consumed by the reflector."""
