"""Meta-TTL evaluation entry point for tau2-bench.

A meta-agent (teacher) gives free-text guidance between episodes; the tau2 agent
(student) replays the same task each episode with the latest guidance. We measure
how fast the reward improves over episodes (time-weighted AUC + final reward).

Reuses ``SimpleRunnerMP`` + ``TTLCumulativeAgent`` unchanged; the only tau2-specific
piece is ``Tau2MetaEnv`` (one step = one full tau2 episode).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import datetime
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from metattl_core.agents.ttl_cum_agent import TTLCumulativeAgent
from metattl_core.engine.mp_simple_runner import SimpleRunnerMP
from metattl_core.environments.jericho.openai_helpers import init_global_client
from metattl_core.environments.tau2.meta_tau2_env import Tau2MetaEnv

from tau2_agent.eval_utils import (
    extract_score_trajectories,
    include_missing_tasks_as_zero,
    plot_learning_curve_internal,
    report_hierarchical_text,
    report_worker_failures,
    str2bool,
    summarize,
)
from tau2_agent.llm_setup import DEFAULT_API_CONFIG
from tau2_agent.prepare_tau2_data import ID_DOMAINS, OOD_DOMAINS, build_tau2_tasks
from tau2_agent.prompts import INITIAL_GUIDANCE, build_meta_system_prompt


def run_evaluation_batch(
    tasks: List[Dict],
    meta_llm_config: Dict[str, Any],
    meta_system_prompt: str,
    api_config: Dict[str, str],
    meta_env_config: Dict[str, Any],
    max_concurrent: int = 16,
    log: bool = False,
):
    runner = SimpleRunnerMP(
        agent_class=TTLCumulativeAgent,
        env_class=Tau2MetaEnv,
        agent_args={"system_prompt": meta_system_prompt},
        meta_llm_config=meta_llm_config,
        env_args={"meta_cfg": meta_env_config, "log": log},
        log=log,
    )
    print(f"🚀 Submitting {len(tasks)} tasks to MP Runner (max_concurrent={max_concurrent})...")
    results = runner.execute_tasks(tasks, api_cfg=api_config, max_concurrent=max_concurrent)
    results.sort(key=lambda x: x.task["uid"])
    return results


def evaluate(
    meta_llm_config: Dict[str, Any],
    system_prompt: str,
    api_config: Dict,
    domains: List[str],
    split: str = "test",
    num_tasks: Optional[int] = None,
    repeats: int = 1,
    sample_frac: float = 1.0,
    sample_complement: bool = False,
    meta_env_config: Optional[Dict] = None,
    max_concurrent: int = 16,
    save_dir: str = "outputs/eval/tau2",
    prompt_label: str = "default",
    save_and_plot: bool = True,
):
    print(f"\n🔥 TAU2 META-TTL EVAL | Meta: {meta_llm_config.get('model')} "
          f"| Actor: {meta_env_config.get('actor_model')} | User: {meta_env_config.get('user_model')}")
    print(f"   Domains: {domains} | Split: {split} | num_tasks={num_tasks} | repeats={repeats}")
    print(f"   Episodes: {meta_env_config.get('max_episodes')} | max_steps={meta_env_config.get('env_step_limit')}")

    start = time.perf_counter()
    tasks = build_tau2_tasks(domains, split=split, num_tasks=num_tasks, repeats=repeats, sample_frac=sample_frac, sample_complement=sample_complement)
    print(f"   Built {len(tasks)} task instances.")

    results = run_evaluation_batch(
        tasks=tasks,
        meta_llm_config=meta_llm_config,
        meta_system_prompt=system_prompt,
        api_config=api_config,
        meta_env_config=meta_env_config,
        max_concurrent=max_concurrent,
    )
    results = include_missing_tasks_as_zero(
        results,
        tasks,
        score_horizon=int(meta_env_config.get("max_episodes", 0)) + 1,
    )
    elapsed = time.perf_counter() - start

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    meta_short = str(meta_llm_config.get("model", "meta")).split("/")[-1]
    actor_short = str(meta_env_config.get("actor_model", "actor")).split("/")[-1]
    fname = f"tau2eval_{meta_short}_{actor_short}_{prompt_label}_{'-'.join(domains)}_{split}_{timestamp}.pkl"

    if save_and_plot:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, fname)
        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print(f"\n💾 Saved raw results to {save_path}")

    worker_failures_by_domain = report_worker_failures(results)
    data_map = extract_score_trajectories(results)
    metadata = {
        "meta_model": meta_short,
        "actor_model": actor_short,
        "steps": meta_env_config.get("env_step_limit"),
        "prompt_tag": prompt_label,
        "max_episodes": meta_env_config.get("max_episodes"),
        "worker_failures_by_domain": worker_failures_by_domain,
    }
    for domain in data_map.keys():
        single = {domain: data_map[domain]}
        report_hierarchical_text(single, metadata)
        if save_and_plot:
            plot_learning_curve_internal(single, metadata, save_dir=os.path.join(save_dir, "plots"))

    print("📈 Summary:", summarize(data_map))
    print("-" * 60)
    print(f"✅ Done in {datetime.timedelta(seconds=int(elapsed))}")
    print("-" * 60)
    return results


def main():
    parser = argparse.ArgumentParser(description="Tau2 Meta-TTL Evaluation")
    parser.add_argument("--meta_model", type=str, required=True, help="Meta-agent (teacher) model")
    parser.add_argument("--actor_model", type=str, required=True, help="tau2 agent (student) model")
    parser.add_argument("--user_model", type=str, default=None, help="User-simulator model (default: actor_model)")
    parser.add_argument("--domains", nargs="+", default=None,
                        help="Domains to evaluate (default: ID domains airline+retail)")
    parser.add_argument("--ood", action="store_true", help="Shortcut: evaluate OOD domains instead")
    parser.add_argument("--split", type=str, default="test", help="tau2 split (train/test/base)")
    parser.add_argument("--num_tasks", type=int, default=None, help="Cap tasks per domain")
    parser.add_argument("--sample_frac", type=float, default=1.0,
                        help="Deterministically sub-sample this fraction of each domain's split (0.5 = half).")
    parser.add_argument("--sample_complement", type=str2bool, default=False, help="Use the complement of the sampled fraction (e.g. the disjoint second half).")
    parser.add_argument("--repeats", type=int, default=1, help="Replays per task")
    parser.add_argument("--max_episodes", type=int, default=2, help="Meta feedback rounds after baseline (total episodes per traj = max_episodes + 1)")
    parser.add_argument("--env_step_limit", type=int, default=50, help="Max conversation turns per episode")
    parser.add_argument("--max_concurrent", type=int, default=16)
    parser.add_argument("--actor_temperature", type=float, default=0.5)
    parser.add_argument("--user_temperature", type=float, default=0.0)
    parser.add_argument("--meta_temperature", type=float, default=0.7)
    parser.add_argument("--vary_seed", type=str2bool, default=True)
    parser.add_argument(
        "--strategy_file",
        type=Path,
        default=None,
        help="Outer-loop strategy_section file; default uses the empty seed strategy",
    )
    parser.add_argument("--save_and_plot", type=str2bool, default=True)
    parser.add_argument("--save_dir", type=str, default="outputs/eval/tau2")
    args = parser.parse_args()

    api_config = DEFAULT_API_CONFIG
    if not api_config["api_key"]:
        parser.error("set OPENROUTER_API_KEY or OPENAI_API_KEY before evaluation")
    init_global_client(base_url=api_config["base_url"], api_key=api_config["api_key"])

    strategy = (
        args.strategy_file.read_text(encoding="utf-8")
        if args.strategy_file
        else ""
    )
    system_prompt = build_meta_system_prompt(strategy)
    prompt_label = args.strategy_file.stem if args.strategy_file else "default"

    domains = args.domains or (OOD_DOMAINS if args.ood else ID_DOMAINS)

    meta_llm_config = {"model": args.meta_model, "temperature": args.meta_temperature}

    meta_env_config = {
        "max_episodes": args.max_episodes,
        "env_step_limit": args.env_step_limit,
        "actor_model": args.actor_model,
        "user_model": args.user_model or args.actor_model,
        "actor_llm_args": {"temperature": args.actor_temperature},
        "user_llm_args": {"temperature": args.user_temperature},
        "api_config": api_config,
        "vary_seed_per_episode": args.vary_seed,
        "initial_prompt": INITIAL_GUIDANCE,
    }

    evaluate(
        meta_llm_config=meta_llm_config,
        system_prompt=system_prompt,
        api_config=api_config,
        domains=domains,
        split=args.split,
        num_tasks=args.num_tasks,
        repeats=args.repeats,
        sample_frac=args.sample_frac,
        sample_complement=args.sample_complement,
        meta_env_config=meta_env_config,
        max_concurrent=args.max_concurrent,
        prompt_label=prompt_label,
        save_and_plot=args.save_and_plot,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
