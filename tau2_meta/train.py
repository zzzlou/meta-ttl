"""Train the tau2 meta-agent prompt with the repository's meta outer loop.

It uses the shared single-prompt ``MetaPromptOptimizer`` with tau2 task splits,
rollout configuration, and prompt scaffolding.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# This must be set before importing tau2/loguru in this process or spawn workers.
os.environ.setdefault("LOGURU_LEVEL", "ERROR")

import argparse

import litellm

from meta_learner import (
    DifferentDomainTaskSampler,
    MetaPromptOptimizer,
    RandomTaskSampler,
)
from tau2_agent.llm_setup import DEFAULT_API_CONFIG
from tau2_agent.prompts import INITIAL_STRATEGY
from tau2_meta.dataset import create_datasets
from tau2_meta.adapter import Tau2Adapter

API_CONFIG = DEFAULT_API_CONFIG

DOMAIN_CONTEXT = """Domain: tau2 customer-service tasks. The ACTOR converses with a
simulated customer, follows a fixed domain policy, and calls tools that read or
modify a backend database. Reward 1 requires the correct final database state,
required tool actions, and required user-facing communication. Training tasks
come from airline and retail, with different users, records, requested changes,
and policy constraints. Instance-specific identifiers, amounts, products,
flights, and action sequences must not be copied into the global meta-prompt. A
task's score is the time-weighted AUC over its episode rewards."""

def make_reflection_lm(model: str):
    """Build the reflection-model route used by tau2 meta-training."""

    # Match the Jericho/OpenAI-helper policy: this account cannot use
    # OpenRouter's OpenAI provider, so pin OpenAI-family reflection models to
    # Azure and do not silently fall back to another provider.
    extra_body = (
        {"provider": {"order": ["azure"], "allow_fallbacks": False}}
        if model.startswith("openai/")
        else None
    )

    def reflection_lm_func(prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=1.0,
                api_base=API_CONFIG["base_url"],
                api_key=API_CONFIG["api_key"],
                custom_llm_provider="openai",
                drop_params=True,
                extra_body=extra_body,
            )
            return response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001 - a failed proposal is skippable
            print(f"Reflection LM error: {exc}")
            return ""

    return reflection_lm_func


def main() -> None:
    parser = argparse.ArgumentParser(description="tau2 meta-agent training (meta_learner)")
    parser.add_argument(
        "--meta_model",
        default="openai/gpt-5",
        help="Meta-agent (teacher) model whose strategy prompt is trained",
    )
    parser.add_argument("--actor_model", default="google/gemini-3-flash-preview")
    parser.add_argument("--user_model", default=None)
    parser.add_argument("--reflection_model", default="openai/gpt-5.6-sol")
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=2,
        help="Post-baseline rounds (total episodes = max_episodes + 1)",
    )
    parser.add_argument("--env_step_limit", type=int, default=50)
    parser.add_argument("--actor_temperature", type=float, default=0.5)
    parser.add_argument("--user_temperature", type=float, default=0.0)
    parser.add_argument(
        "--n_train_per_domain",
        type=int,
        default=None,
        help="Cap proposal tasks per ID domain; default uses the full train split",
    )
    parser.add_argument("--n_val_per_domain", type=int, default=4)
    parser.add_argument("--train_repeats", type=int, default=1)
    parser.add_argument("--val_repeats", type=int, default=1)
    parser.add_argument(
        "--max_rollouts",
        type=int,
        default=None,
        help="Budget in TTL sessions, including task repeats",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="Outer-loop proposal-iteration budget (default: 2)",
    )
    parser.add_argument("--accept_margin", type=float, default=0.0)
    parser.add_argument(
        "--train_sampler",
        choices=("random", "different_domain"),
        default="different_domain",
        help="Proposal-task sampler: uniform random or domain-aware",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_concurrent", type=int, default=16)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--run_dir", default="outputs/train/tau2")
    args = parser.parse_args()

    if not API_CONFIG["api_key"]:
        parser.error("set OPENROUTER_API_KEY or OPENAI_API_KEY before training")

    trainset, valset, id_evalset = create_datasets(
        n_val_per_domain=args.n_val_per_domain,
        n_train_per_domain=args.n_train_per_domain,
        train_repeats=args.train_repeats,
        val_repeats=args.val_repeats,
    )

    adapter = Tau2Adapter(
        meta_model_name=args.meta_model,
        api_config=API_CONFIG,
        actor_model=args.actor_model,
        user_model=args.user_model,
        max_episodes=args.max_episodes,
        env_step_limit=args.env_step_limit,
        actor_temperature=args.actor_temperature,
        user_temperature=args.user_temperature,
        max_concurrent=args.max_concurrent,
    )

    # Only the selected current expert's proposal rollout may stop after a
    # successful episode 0. Both current/proposal validation sweeps are full
    # horizon, including runs whose episode 0 happens to succeed.
    train_env_config = dict(
        adapter.meta_env_config,
        early_stop_on_initial_success=True,
    )
    val_env_config = dict(
        adapter.meta_env_config,
        early_stop_on_initial_success=False,
    )

    if args.train_sampler == "different_domain":
        train_sampler = DifferentDomainTaskSampler()
        train_sampler_description = "different_domain: all train tasks"
    else:
        train_sampler = RandomTaskSampler()
        train_sampler_description = "random: all train tasks"

    val_sessions = sum(int(task.get("n_repeats", 1)) for task in valset)
    print("=" * 60)
    print("TAU2 META-AGENT META-LEARNER CONFIGURATION")
    print("=" * 60)
    print(f"  Meta model (teacher): {args.meta_model}")
    print(f"  Reflection LM:        {args.reflection_model}")
    print(f"  Actor LM (student):   {args.actor_model}  (temp={args.actor_temperature})")
    print(f"  User-sim LM:          {args.user_model or args.actor_model}  (temp={args.user_temperature})")
    print(f"  Episodes/traj:        {args.max_episodes + 1} (episode 0 + {args.max_episodes} guided)")
    print(f"  Env step limit:       {args.env_step_limit}")
    print("  Score:                time-weighted W-AUC over episodes")
    print(f"  Train sampler:        {train_sampler_description}")
    print("  Proposal early-stop:  episode 0 success only (then skip reflection)")
    print("  Validation early-stop: disabled (full current + proposal rollouts)")
    print(f"  Budget:               {args.max_rollouts or '-'} rollouts / {args.iterations or '-'} iterations")
    print(f"  Full rollouts/iter:   1 + 2 x {val_sessions} = {1 + 2 * val_sessions}")
    print(f"  Max concurrent:       {args.max_concurrent}")
    print(f"  Seed:                 {args.seed}")
    print(f"  ID domains:           {sorted({task['domain'] for task in trainset})}")
    print(f"  Val tasks (curated):  {[(task['domain'], task['task_id']) for task in valset]}")
    print(f"  Train / Val / ID eval:{len(trainset)} / {len(valset)} / {len(id_evalset)}")
    print(f"  API base URL:         {API_CONFIG['base_url']}")
    print(f"  Run dir:              {args.run_dir}")
    print(f"  Use wandb:            {args.use_wandb}")
    print("=" * 60)

    optimizer = MetaPromptOptimizer(
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        reflection_lm=make_reflection_lm(args.reflection_model),
        seed_candidate={"strategy_section": INITIAL_STRATEGY},
        max_rollouts=args.max_rollouts,
        max_iterations=args.iterations,
        run_dir=args.run_dir,
        seed=args.seed,
        train_meta_env_config=train_env_config,
        val_meta_env_config=val_env_config,
        accept_margin=args.accept_margin,
        domain_context=DOMAIN_CONTEXT,
        train_sampler=train_sampler,
        skip_perfect_train_rollouts=True,
        use_wandb=args.use_wandb,
        wandb_init_kwargs={"project": "meta-ttl-tau2", "dir": args.run_dir},
    )
    result = optimizer.run()

    print("\n" + "=" * 50 + "\nMeta-learning complete")
    print(
        f"Accepted {result.n_accepted}/{len(result.iterations)} iterations; "
        f"spent {result.total_rollouts} rollouts."
    )
    print("Best strategy_section:\n" + "-" * 20)
    print(result.best_candidate["strategy_section"])


if __name__ == "__main__":
    main()
