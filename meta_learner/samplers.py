"""Proposal-task samplers used by :mod:`meta_learner.optimizer`."""

from __future__ import annotations

import random
from typing import Any, Mapping, Protocol, Sequence


def _task_id(task: Mapping[str, Any], fallback: int | None = None) -> str:
    for key in ("uid", "task_name", "id"):
        if task.get(key):
            return str(task[key])
    if fallback is None:
        raise ValueError(f"cannot determine task ID from {task!r}")
    return f"task_{fallback}"


class TaskSampler(Protocol):
    """Stateful proposal-task sampler interface."""

    def sample(
        self,
        trainset: Sequence[Mapping[str, Any]],
        rng: random.Random,
    ) -> Mapping[str, Any]: ...


class RandomTaskSampler:
    """The original sampler: shuffled, without replacement per pass."""

    def __init__(self) -> None:
        self._pool: list[int] = []

    def sample(
        self,
        trainset: Sequence[Mapping[str, Any]],
        rng: random.Random,
    ) -> Mapping[str, Any]:
        if not trainset:
            raise ValueError("trainset is empty")
        if not self._pool:
            self._pool = list(range(len(trainset)))
            rng.shuffle(self._pool)
        return trainset[self._pool.pop()]


class DifferentDomainTaskSampler:
    """Uniformly choose a domain different from the previous proposal domain.

    Tasks are shuffled without replacement within each domain. Domain choice
    is uniform among all domains except the one sampled immediately before it;
    no weighting by domain size is applied.
    """

    def __init__(self, domain_key: str = "domain") -> None:
        self.domain_key = domain_key
        self._indices_by_domain: dict[Any, list[int]] = {}
        self._pools_by_domain: dict[Any, list[int]] = {}
        self._last_domain: Any = None
        self._initialized = False

    def _initialize(self, trainset: Sequence[Mapping[str, Any]]) -> None:
        if not trainset:
            raise ValueError("trainset is empty")

        for index, task in enumerate(trainset):
            domain = task.get(self.domain_key)
            if domain is None:
                raise ValueError(
                    f"train task at index {index} has no {self.domain_key!r} field"
                )
            self._indices_by_domain.setdefault(domain, []).append(index)

        if len(self._indices_by_domain) < 2:
            raise ValueError(
                "DifferentDomainTaskSampler requires at least two task domains"
            )
        self._pools_by_domain = {
            domain: [] for domain in self._indices_by_domain
        }
        self._initialized = True

    def sample(
        self,
        trainset: Sequence[Mapping[str, Any]],
        rng: random.Random,
    ) -> Mapping[str, Any]:
        if not self._initialized:
            self._initialize(trainset)

        eligible_domains = [
            domain
            for domain in self._indices_by_domain
            if domain != self._last_domain
        ]
        domain = rng.choice(eligible_domains)

        pool = self._pools_by_domain[domain]
        if not pool:
            pool.extend(self._indices_by_domain[domain])
            rng.shuffle(pool)

        self._last_domain = domain
        return trainset[pool.pop()]

    def restore(
        self,
        trainset: Sequence[Mapping[str, Any]],
        rng: random.Random,
        sampled_task_ids: Sequence[str],
        *,
        last_domain: Any = None,
    ) -> None:
        """Restore a without-replacement pool from actual prior proposals.
        """
        self._indices_by_domain = {}
        self._pools_by_domain = {}
        self._last_domain = None
        self._initialized = False
        self._initialize(trainset)

        sampled = {str(task_id) for task_id in sampled_task_ids}
        for domain, indices in self._indices_by_domain.items():
            remaining = [
                index
                for index in indices
                if _task_id(trainset[index], index) not in sampled
            ]
            rng.shuffle(remaining)
            self._pools_by_domain[domain] = remaining

        if last_domain in self._indices_by_domain:
            self._last_domain = last_domain
        else:
            by_id = {
                _task_id(task, index): task.get(self.domain_key)
                for index, task in enumerate(trainset)
            }
            for task_id in reversed(sampled_task_ids):
                if str(task_id) in by_id:
                    self._last_domain = by_id[str(task_id)]
                    break
