#!/usr/bin/env python
"""Evaluate one meta-prompt on a WebArena-Lite validation set.

This is the validation-only counterpart of ``webarena_meta.train``. It
uses the same dataset, WebArena prompt scaffolding, actor configuration,
meta-environment, runner, early-stop behaviour, and W-AUC reporting without
running reflection or proposing a new prompt.

``max_episodes`` counts meta-guided attempts after episode 0.  Therefore the
default value 2 runs at most three actor episodes per task.  A real success
stops execution early; score extraction pads the remaining fixed horizon with
ones.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "webarena"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a meta-prompt on a WebArena-Lite validation set"
    )
    parser.add_argument(
        "--meta_model",
        default="google/gemini-3-flash-preview",
        help="Model used by the meta agent",
    )
    parser.add_argument(
        "--actor_model",
        default="google/gemini-3-flash-preview",
        help="Model used by the browser actor",
    )
    parser.add_argument(
        "--strategy_file",
        type=Path,
        default=None,
        help="Optional file containing the strategy_section to evaluate; default is empty",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=2,
        help="Meta-guided attempts after episode 0 (default 2 = at most 3 actor episodes)",
    )
    parser.add_argument("--env_step_limit", type=int, default=10)
    parser.add_argument("--max_concurrent", type=int, default=12)
    parser.add_argument("--val_repeats", type=int, default=1)
    parser.add_argument(
        "--log_dir",
        default="outputs/webarena_validation",
        help="Evaluation logs and per-task logs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Delay project imports until after argparse so ``--help`` remains cheap
    # and does not initialize model/tokenizer clients.
    from webarena.config import load_environment
    from webarena.evaluate_webarena import evaluate
    from webarena.prompts import build_meta_system_prompt
    from webarena_meta.dataset import SPLIT_VERSION, create_webarena_datasets

    load_environment()

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY/OPENROUTER_API_KEY is missing"
        )
    api_config = {
        "base_url": os.environ.get("OPENAI_API_BASE", "https://openrouter.ai/api/v1"),
        "api_key": api_key,
    }

    _, valset, _ = create_webarena_datasets(val_repeats=args.val_repeats)
    task_ids = [task["task_id"] for task in valset]

    strategy = ""
    if args.strategy_file is not None:
        strategy = args.strategy_file.read_text(encoding="utf-8").strip()

    system_prompt = build_meta_system_prompt(strategy)

    print(f"Split: {SPLIT_VERSION}")
    print(f"Validation tasks ({len(task_ids)}): {task_ids}")
    print(
        "Episode horizon: "
        f"episode 0 + {args.max_episodes} guided = {args.max_episodes + 1} maximum"
    )
    print(f"Parallel workers: {args.max_concurrent}")
    print(f"Strategy: {args.strategy_file or '(empty seed strategy)'}")

    evaluate(
        meta_llm_config={
            "model": args.meta_model,
            "temperature": 0.7,
        },
        system_prompt=system_prompt,
        api_config=api_config,
        task_ids=task_ids,
        num_repeats=args.val_repeats,
        meta_env_config={
            "max_episodes": args.max_episodes,
            "env_step_limit": args.env_step_limit,
            "initial_prompt": "You are a helpful web agent. Complete the task carefully.",
        },
        actor_config={
            "llm_model": args.actor_model,
            "llm_temperature": 0.5,
            "max_memory": 0,
            "recent_window_size": 0,
            "config_dir": "config_files_lite",
        },
        max_concurrent=args.max_concurrent,
        log_dir=args.log_dir,
    )


if __name__ == "__main__":
    main()
