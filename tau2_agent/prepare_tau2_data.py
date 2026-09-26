"""Task construction for the tau2 Meta-TTL eval harness.

A "task" here is one ``(domain, task_id)`` to be played for several episodes.
We expand each task by ``repeats`` (independent replays with distinct seed bands)
for variance estimation, mirroring the Jericho harness's seed/run expansion.

Domain task counts and official splits (verified against tau2's split files):
    airline : base 50  = train 30 / test 20
    retail  : base 114 = train 74 / test 40
    telecom : base 114 = train 74 / test 40  (telecom-workflow shares this split)
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from tau2_agent.tau2_episode import list_split_task_ids

# In-distribution (training) vs out-of-distribution (held-out) domains.
ID_DOMAINS = ["airline", "retail"]
OOD_DOMAINS = ["telecom"]


def build_tau2_tasks(
    domains: List[str],
    split: str = "test",
    num_tasks: Optional[int] = None,
    repeats: int = 1,
    base_seed: int = 42,
    sample_frac: float = 1.0,
    sample_seed: int = 42,
    sample_complement: bool = False,
) -> List[Dict]:
    """Expand (domain x task_id x repeat) into a flat list of task dicts.

    Each repeat gets a distinct seed band so replays differ; the meta-env further
    offsets the seed per episode within a task.

    ``sample_frac`` < 1.0 deterministically sub-samples that fraction of each
    domain's split (seeded shuffle by ``sample_seed``, then a stable-ordered
    subset) — e.g. 0.5 takes half of each domain's tasks reproducibly.
    ``sample_complement`` returns the OTHER part of that same seeded shuffle
    (the tasks NOT picked by the non-complement call) — e.g. frac=0.5 +
    complement = the disjoint second half.
    """
    tasks: List[Dict] = []
    for domain in domains:
        ids = list_split_task_ids(domain, split)
        if sample_frac < 1.0:
            shuffled = ids[:]
            random.Random(sample_seed).shuffle(shuffled)
            k = max(1, round(len(ids) * sample_frac))
            chosen = shuffled[k:] if sample_complement else shuffled[:k]
            ids = sorted(chosen, key=lambda x: (len(x), x))  # deterministic subset
        if num_tasks is not None:
            ids = ids[:num_tasks]
        for task_id in ids:
            for run_i in range(repeats):
                tasks.append(
                    {
                        "domain": domain,
                        "task_id": task_id,
                        "split": split,
                        "run_id": run_i,
                        "seed": base_seed + run_i * 100,
                        "uid": f"{domain}_{task_id}_r{run_i}",
                    }
                )
    return tasks
