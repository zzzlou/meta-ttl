from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from tau2_agent.prepare_tau2_data import ID_DOMAINS, OOD_DOMAINS
from tau2_agent.tau2_episode import list_split_task_ids


CURATED_VAL_TASK_IDS = {
    
    "airline": ["21", "15", "7", "14"],
    "retail": ["34", "66", "30", "6"],
}


def _make_item(domain: str, task_id: str, split: str, n_repeats: int, seed: int) -> Dict:
    return {
        "domain": domain,
        "task_id": str(task_id),
        "uid": f"{domain}_{task_id}",
        "split": split,
        "n_repeats": n_repeats,
        "seed": seed,
    }


def create_datasets(
    id_domains: Optional[List[str]] = None,
    n_val_per_domain: int = 8,
    n_train_per_domain: Optional[int] = None,
    train_repeats: int = 1,
    val_repeats: int = 1,
    seed: int = 42,
    val_task_ids: Optional[Dict[str, List[str]]] = CURATED_VAL_TASK_IDS,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Return ``(trainset, valset, id_evalset)`` drawn from ID domains.

    train/val come from each ID domain's official "train" split; id_eval is each
    ID domain's "test" split. By default ``val_task_ids`` pins a curated,
    headroom-screened val set (see ``CURATED_VAL_TASK_IDS``); pass
    ``val_task_ids=None`` to fall back to carving the first ``n_val_per_domain``
    tasks off a deterministic per-domain shuffle instead.
    """
    id_domains = id_domains or ID_DOMAINS
    rng = random.Random(seed)

    trainset: List[Dict] = []
    valset: List[Dict] = []
    id_evalset: List[Dict] = []

    for domain in id_domains:
        train_ids = list_split_task_ids(domain, "train")[:]
        rng.shuffle(train_ids)
        if val_task_ids and domain in val_task_ids:
            val_ids = [str(t) for t in val_task_ids[domain]]
            rest = [i for i in train_ids if i not in set(val_ids)]
        else:
            n_val = min(n_val_per_domain, max(0, len(train_ids) - 1))
            val_ids = train_ids[:n_val]
            rest = train_ids[n_val:]
        if n_train_per_domain is not None:
            rest = rest[:n_train_per_domain]

        for tid in rest:
            trainset.append(_make_item(domain, tid, "train", train_repeats, seed))
        for tid in val_ids:
            valset.append(_make_item(domain, tid, "val", val_repeats, seed))
        for tid in list_split_task_ids(domain, "test"):
            id_evalset.append(_make_item(domain, tid, "id_eval", 1, seed))

    rng.shuffle(trainset)  # mix domains across proposal iterations
    return trainset, valset, id_evalset


def create_ood_eval_set(
    ood_domains: Optional[List[str]] = None,
    split: str = "test",
    seed: int = 42,
) -> List[Dict]:
    """Return the held-out OOD eval set (all tasks of the OOD domains' split)."""
    ood_domains = ood_domains or OOD_DOMAINS
    out: List[Dict] = []
    for domain in ood_domains:
        for tid in list_split_task_ids(domain, split):
            out.append(_make_item(domain, tid, "ood_eval", 1, seed))
    return out
