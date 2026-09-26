"""Train a transferable WebArena meta-prompt with the Meta-TTL outer loop."""

import warnings

warnings.filterwarnings("ignore", message="The pynvml package is deprecated")

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import litellm

from meta_learner import (
    DifferentDomainTaskSampler,
    MetaPromptOptimizer,
    RandomTaskSampler,
)
from webarena.prompts import INITIAL_STRATEGY
from webarena_meta.dataset import create_webarena_datasets
from webarena_meta.adapter import WebArenaAdapter

os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
if "OPENAI_API_KEY" not in os.environ and "OPENROUTER_API_KEY" in os.environ:
    os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]

API_CONFIG = {
    "base_url": os.environ["OPENAI_API_BASE"],
    "api_key": os.environ.get("OPENAI_API_KEY", ""),
}

DOMAIN_CONTEXT = """Domain: WebArena. The ACTOR drives a real browser to complete a task on a web
application, and scores 1 if the task's checker passes and 0 otherwise. Tasks
come from different sites (shopping, gitlab, maps, ...) with different layouts,
data and interaction patterns, so nothing about a particular page, element id,
URL or record transfers between tasks. A task's score is a time-weighted AUC of
the per-episode successes in the session."""

def build_reflection_lm(model: str):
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
                drop_params=True,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Reflection LM Error: {e}")
            return ""

    return reflection_lm_func


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WebArena meta-agent training (meta_learner)")
    parser.add_argument("--meta_model", type=str, default="google/gemini-3-flash-preview")
    parser.add_argument("--actor_model", type=str, default="google/gemini-3-flash-preview")
    parser.add_argument("--reflection_model", type=str, default="openai/gpt-5.2")

    parser.add_argument(
        "--n_val_per_domain",
        type=int,
        default=4,
        help="Validation tasks per domain (fixed at 4 by the v2 split)",
    )
    parser.add_argument(
        "--n_id_eval_per_domain",
        type=int,
        default=10,
        help="ID eval tasks per domain (fixed at 10 by the v2 split)",
    )
    parser.add_argument("--val_repeat", type=int, default=1)

    parser.add_argument("--train_episodes", type=int, default=4,
                        help="Meta-guidance rounds during the proposal rollout")
    parser.add_argument("--val_episodes", type=int, default=3,
                        help="Meta-guidance rounds during validation (lower = cheaper)")
    parser.add_argument("--env_step_limit", type=int, default=15)
    parser.add_argument("--max_concurrent", type=int, default=4)

    parser.add_argument("--max_rollouts", type=int, default=None,
                        help="Budget in TTL sessions (n_repeats included). One iteration costs "
                             "1 proposal + 2 x (val tasks x val_repeat)")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Optional cap on proposal iterations; give this and/or --max_rollouts. "
                             "Drop a file named 'stop' in run_dir to end early")
    parser.add_argument("--accept_margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run_dir", type=str, default="outputs/train/webarena")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument(
        "--train_sampler",
        choices=("random", "different_domain"),
        default="different_domain",
        help="Proposal-task sampler: uniform random or domain-aware",
    )
    args = parser.parse_args()

    if not API_CONFIG["api_key"]:
        parser.error("set OPENROUTER_API_KEY or OPENAI_API_KEY before training")

    trainset, valset, id_evalset = create_webarena_datasets(
        n_val_per_domain=args.n_val_per_domain,
        n_id_eval_per_domain=args.n_id_eval_per_domain,
        val_repeats=args.val_repeat,
    )

    train_env_config = {
        "max_episodes": args.train_episodes,
        "env_step_limit": args.env_step_limit,
        "initial_prompt": "You are a helpful web agent. Complete the task carefully.",
    }
    val_env_config = dict(train_env_config, max_episodes=args.val_episodes)

    if args.train_sampler == "different_domain":
        train_sampler = DifferentDomainTaskSampler()
        train_sampler_description = "different_domain: all train tasks"
    else:
        train_sampler = RandomTaskSampler()
        train_sampler_description = "random: all train tasks"

    adapter = WebArenaAdapter(
        meta_model_name=args.meta_model,
        api_config=API_CONFIG,
        max_concurrent=args.max_concurrent,
        meta_env_config=train_env_config,
        reset_after_val=True,
        actor_config={
            "llm_model": args.actor_model,
            "llm_temperature": 0.5,
            "max_memory": 0,
        },
    )

    print("=" * 60)
    print("WebArena meta-learning configuration")
    print("=" * 60)
    print(f"  Meta model:        {args.meta_model}")
    print(f"  Actor model:       {args.actor_model}")
    print(f"  Reflection LM:     {args.reflection_model}")
    print(f"  Train / Val tasks: {len(trainset)} / {len(valset)}  (ID eval held out: {len(id_evalset)})")
    print(f"  Val repeats:       {args.val_repeat}")
    print(f"  Episodes:          train {args.train_episodes}, val {args.val_episodes}")
    print("  Reset policy:      after each validation-set evaluation (2/full iteration)")
    print(f"  Budget:            {args.max_rollouts or '-'} rollouts / {args.iterations or '-'} iterations")
    print(f"  Full rollouts/iter: 1 + 2 x {sum(t['n_repeats'] for t in valset)}")
    print("  Zero-shot proposal: skip reflection/validation; cost 1 rollout")
    print(f"  Train sampler:     {train_sampler_description}")
    print(f"  Run dir:           {args.run_dir}")
    print("=" * 60)

    optimizer = MetaPromptOptimizer(
        adapter=adapter,
        trainset=trainset,
        valset=valset,
        reflection_lm=build_reflection_lm(args.reflection_model),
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
        wandb_init_kwargs={"project": "meta-ttl-webarena", "dir": args.run_dir},
    )
    result = optimizer.run()

    print("\n" + "=" * 40)
    print(f"Done. {result.n_accepted}/{len(result.iterations)} iterations accepted, "
          f"{result.total_rollouts} rollouts spent.")
    print("Best meta-prompt:")
    print("-" * 20)
    print(result.best_candidate["strategy_section"])
    print("-" * 20)
