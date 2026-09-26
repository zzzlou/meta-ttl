"""Fixed, stratified WebArena-Lite splits for Meta-TTL training.

This file preserves the split agreed after auditing the corrected 165-task
Gemini baseline.  Validation contains four tasks per ID domain, all of which
failed the corrected zero-shot baseline. Membership is explicit: it does not
depend on the contents of a mutable installed package or on a random shuffle.

Single-site split sizes:
    train=59, val=12, ID eval=30, OOD eval=44

"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple


SPLIT_VERSION = "webarena_lite"

META_TRAIN_DOMAINS = ["shopping", "gitlab", "map"]
META_TEST_DOMAINS = ["reddit", "shopping_admin"]


TRAIN_TASK_IDS: Dict[str, List[int]] = {
    "shopping": [
        4, 10, 22, 29, 31, 36, 37, 46, 55, 56, 58, 65, 66, 67, 72, 74,
        77, 79, 84, 86, 89, 93, 94, 104, 109, 118, 119, 120, 123, 148, 162,
    ],
    "gitlab": [
        43, 44, 49, 62, 63, 75, 81, 83, 100, 105, 112, 124, 128, 130,
        143, 157,
    ],
    "map": [7, 11, 12, 15, 18, 35, 38, 57, 60, 85, 87, 92],
}

VAL_TASK_IDS: Dict[str, List[int]] = {
    "shopping": [68, 76, 121, 142],
    "gitlab": [25, 45, 122, 156],
    "map": [6, 16, 19, 24],
}

ID_EVAL_TASK_IDS: Dict[str, List[int]] = {
    "shopping": [28, 41, 42, 54, 78, 82, 95, 103, 117, 129],
    "gitlab": [9, 34, 39, 71, 73, 96, 99, 111, 163, 164],
    "map": [1, 3, 20, 52, 53, 61, 69, 90, 91, 159],
}

OOD_EVAL_TASK_IDS: Dict[str, List[int]] = {
    "reddit": [
        5, 14, 97, 98, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140,
        141, 151, 152, 153, 154,
    ],
    "shopping_admin": [
        0, 17, 21, 26, 27, 32, 33, 40, 48, 50, 59, 80, 101, 106, 107,
        108, 113, 114, 115, 116, 125, 126, 145, 149, 160,
    ],
}


_EXPECTED_COUNTS = {
    "train": 59,
    "val": 12,
    "id_eval": 30,
    "ood_eval": 44,
}

_LITE_RAW_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "webarena"
    / "config_files_lite"
    / "test.raw.json"
)


def _flatten(by_domain: Dict[str, List[int]]) -> List[int]:
    return [task_id for domain in by_domain for task_id in by_domain[domain]]


def _validate_fixed_split() -> None:
    """Fail loudly if the fixed IDs drift from the checked-in Lite config."""
    split_maps = {
        "train": TRAIN_TASK_IDS,
        "val": VAL_TASK_IDS,
        "id_eval": ID_EVAL_TASK_IDS,
        "ood_eval": OOD_EVAL_TASK_IDS,
    }

    for split, by_domain in split_maps.items():
        ids = _flatten(by_domain)
        if len(ids) != _EXPECTED_COUNTS[split]:
            raise ValueError(
                f"{split} has {len(ids)} tasks; expected {_EXPECTED_COUNTS[split]}"
            )
        if len(ids) != len(set(ids)):
            raise ValueError(f"{split} contains duplicate task IDs")

    split_sets = {name: set(_flatten(ids)) for name, ids in split_maps.items()}
    names = list(split_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = split_sets[left] & split_sets[right]
            if overlap:
                raise ValueError(
                    f"{left} and {right} overlap on task IDs {sorted(overlap)}"
                )

    configs = json.loads(_LITE_RAW_CONFIG.read_text())
    configured_by_domain: Dict[str, set[int]] = {}
    task_domain: Dict[int, str] = {}
    for config in configs:
        sites = config.get("sites", [])
        if len(sites) != 1:
            continue
        domain = sites[0]
        task_id = int(config["task_id"])
        configured_by_domain.setdefault(domain, set()).add(task_id)
        task_domain[task_id] = domain

    for split, by_domain in split_maps.items():
        for domain, ids in by_domain.items():
            wrong_domain = [tid for tid in ids if task_domain.get(tid) != domain]
            if wrong_domain:
                raise ValueError(
                    f"{split}/{domain} has IDs not configured for that domain: "
                    f"{wrong_domain}"
                )

    configured_id = set().union(
        *(configured_by_domain.get(domain, set()) for domain in META_TRAIN_DOMAINS)
    )
    selected_id = (
        split_sets["train"] | split_sets["val"] | split_sets["id_eval"]
    )
    if selected_id != configured_id:
        raise ValueError(
            "Fixed ID split does not exactly cover all eligible tasks: "
            f"missing={sorted(configured_id - selected_id)}, "
            f"extra={sorted(selected_id - configured_id)}"
        )

    configured_ood = set().union(
        *(configured_by_domain.get(domain, set()) for domain in META_TEST_DOMAINS)
    )
    extra_ood = split_sets["ood_eval"] - configured_ood
    if extra_ood:
        raise ValueError(
            "Fixed OOD split contains ineligible task IDs: "
            f"{sorted(extra_ood)}"
        )


def create_webarena_datasets(
    n_val_per_domain: int = 4,
    n_train_per_domain: Optional[int] = None,
    val_repeats: int = 1,
    n_id_eval_per_domain: int = 10,
    seed: int = 42,
    config_dir: str = "config_files_lite",
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    if n_val_per_domain != 4:
        raise ValueError()
    if n_id_eval_per_domain != 10:
        raise ValueError()

    _validate_fixed_split()

    trainset = [
        _make_task_dict(tid, domain, "train", 1, seed, config_dir)
        for domain in META_TRAIN_DOMAINS
        for tid in TRAIN_TASK_IDS[domain]
    ]
    if n_train_per_domain is not None:
        trainset = [
            task
            for domain in META_TRAIN_DOMAINS
            for task in [t for t in trainset if t["domain"] == domain][
                :n_train_per_domain
            ]
        ]

    random.Random(seed).shuffle(trainset)

    valset = [
        _make_task_dict(tid, domain, "val", val_repeats, seed, config_dir)
        for domain in META_TRAIN_DOMAINS
        for tid in VAL_TASK_IDS[domain]
    ]
    id_evalset = [
        _make_task_dict(tid, domain, "id_eval", 1, seed, config_dir)
        for domain in META_TRAIN_DOMAINS
        for tid in ID_EVAL_TASK_IDS[domain]
    ]

    print(f"WebArena Meta-TTL dataset created ({SPLIT_VERSION}):")
    print(f"  Train:   {len(trainset)} tasks")
    print(f"  Val:     {len(valset)} tasks")
    print(f"  ID Eval: {len(id_evalset)} tasks")
    return trainset, valset, id_evalset


def create_ood_eval_set(
    config_dir: str = "config_files_lite",
    seed: int = 42,
) -> List[Dict]:
    """Return the fixed 44-task Reddit and Shopping Admin OOD set."""
    _validate_fixed_split()
    ood_set = [
        _make_task_dict(tid, domain, "ood_eval", 1, seed, config_dir)
        for domain in META_TEST_DOMAINS
        for tid in OOD_EVAL_TASK_IDS[domain]
    ]
    print(f"  OOD Eval: {len(ood_set)} tasks ({SPLIT_VERSION})")
    return ood_set


def _make_task_dict(
    task_id: int,
    domain: str,
    split: str,
    n_repeats: int,
    seed: int,
    config_dir: str,
) -> Dict:
    return {
        "task_id": task_id,
        "task_name": f"webarena.{task_id}",
        "game_name": "webarena",
        "uid": f"webarena.{task_id}",
        "domain": domain,
        "split": split,
        "n_repeats": n_repeats,
        "seed": seed,
        "config_dir": config_dir,
    }


if __name__ == "__main__":
    create_webarena_datasets()
    create_ood_eval_set()
