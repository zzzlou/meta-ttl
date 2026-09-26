"""Train a transferable Jericho meta-prompt with the Meta-TTL outer loop."""

import warnings

warnings.filterwarnings("ignore", message="The pynvml package is deprecated")

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import litellm

from jericho_agent.prompts import INITIAL_STRATEGY
from jericho_meta.adapter import JerichoAdapter
from jericho_meta.dataset import create_datasets_multigame
from meta_learner import MetaPromptOptimizer
from metattl_core.environments.jericho.openai_helpers import describe_content_filter

os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
if "OPENAI_API_KEY" not in os.environ and "OPENROUTER_API_KEY" in os.environ:
    os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]

API_CONFIG = {
    "base_url": os.environ["OPENAI_API_BASE"],
    "api_key": os.environ.get("OPENAI_API_KEY", ""),
}

DOMAIN_CONTEXT = """Domain: Jericho text-adventure games. The ACTOR plays a parser-based interactive
fiction game for a limited number of steps and earns the game's own score.
Different tasks are different games and different random seeds -- a detective
story, a dungeon crawl, a temple puzzle -- so nothing about a particular map,
item or puzzle transfers. A task's score is a time-weighted AUC over the
episodes of the session, normalised by that game's maximum score."""


def setup_run_directory(run_dir: str) -> str:
    """Create one training directory and route this process tree to train.log."""
    run_dir = os.path.abspath(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "train.log")

    # Redirect the OS file descriptors, not only Python's sys.stdout object, so
    # multiprocessing workers inherit the same destination under spawn.
    sys.stdout.flush()
    sys.stderr.flush()
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    if log_fd not in (1, 2):
        os.close(log_fd)
    return log_path


def build_reflection_lm(model: str):
    # OpenRouter's OpenAI provider is blocked for this account, so openai/* models
    # are pinned to Azure -- same as chat_completion_with_retries does for the
    # actor/meta calls.
    extra_body = ({"provider": {"order": ["azure"], "allow_fallbacks": False}}
                  if model.startswith("openai/openai/") else None)

    def reflection_lm_func(prompt: str, system_prompt: str | None = None) -> str:
        stage = "Stage-1 fact attribution" if "You are auditing one test-time-learning session" in prompt else "Stage-2 meta-strategy"
        call_context = f"Reflection-LM {stage}"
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
                extra_body=extra_body,
            )
            verdict = describe_content_filter(
                response,
                model,
                call_context,
                messages=messages,
                request_kwargs={"temperature": 1.0, "extra_body": extra_body},
            )
            if verdict is not None:
                blocked, full_line, short_msg = verdict
                # Always log the full request; only retry/abort when the filter
                # actually emptied the generation.
                print(full_line, flush=True)
                if blocked:
                    raise RuntimeError(short_msg)
            return response.choices[0].message.content
        except Exception as e:
            if "content_filter" in str(e).lower() or "safety filter" in str(e).lower():
                message = (
                    str(e) if str(e).startswith("CONTENT_FILTER_BLOCKED") else
                    f"CONTENT_FILTER_BLOCKED | caller={call_context} | model={model} | "
                    f"provider_error={e}"
                )
                if message != str(e):
                    print(message, flush=True)
                raise RuntimeError(message) from e
            print(f"Reflection LM Error: {e}")
            return ""

    return reflection_lm_func


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jericho meta-agent training (meta_learner)")
    parser.add_argument("--meta_model", type=str, default="openai/gpt-5", help="Meta agent (the prompt being optimised)")
    parser.add_argument("--meta_base_url", type=str, default="",
                        help="Dedicated meta-agent endpoint (e.g. a local vLLM); empty reuses the actor endpoint")
    parser.add_argument(
        "--meta_api_key",
        type=str,
        default=os.environ.get("META_API_KEY", "EMPTY"),
    )
    parser.add_argument(
        "--meta_reasoning_effort",
        type=str,
        default=None,
        help="Optional reasoning_effort sent to the Meta model; omitted when unspecified",
    )
    parser.add_argument("--actor_model", type=str, default="google/gemini-3-flash-preview")
    parser.add_argument("--reflection_model", type=str, default="openai/openai/gpt-5.6-sol")

    parser.add_argument("--games", nargs="+", default=["detective", "zork1", "temple"])
    parser.add_argument("--n_train", type=int, default=1, help="Train tasks (seeds) per game")
    parser.add_argument("--n_val", type=int, default=1, help="Validation tasks (seeds) per game")
    parser.add_argument("--val_repeat", type=int, default=3)

    parser.add_argument("--train_episodes", type=int, default=2,
                        help="Meta-guidance rounds during the proposal rollout (game episodes = this + 1)")
    parser.add_argument("--val_episodes", type=int, default=2,
                        help="Meta-guidance rounds during validation (lower = cheaper)")
    parser.add_argument("--env_step_limit", type=int, default=50)
    parser.add_argument("--max_concurrent", type=int, default=32)

    parser.add_argument("--max_rollouts", type=int, default=None,
                        help="Budget in TTL sessions (n_repeats included). One iteration costs "
                             "1 proposal + 2 x (val tasks x val_repeat)")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Optional cap on proposal iterations; give this and/or --max_rollouts. "
                             "Drop a file named 'stop' in run_dir to end early")
    parser.add_argument("--accept_margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--run_dir",
        type=str,
        default="outputs/train/jericho",
        help="Per-training directory; created automatically and logs to <run_dir>/train.log",
    )
    parser.add_argument("--use_wandb", action="store_true")
    args = parser.parse_args()

    if not API_CONFIG["api_key"]:
        parser.error("set OPENROUTER_API_KEY or OPENAI_API_KEY before training")

    run_log_path = setup_run_directory(args.run_dir)
    print(f"Logging stdout/stderr to: {run_log_path}", flush=True)

    game_configs = [{"name": g, "n_train": args.n_train, "n_val": args.n_val} for g in args.games]
    trainset, valset = create_datasets_multigame(
        game_configs=game_configs,
        # The proposal rollout is a single TTL session by definition -- it is not
        # scored, it only produces the trajectory the reflection LM reads.
        train_repeat=1,
        val_repeat=args.val_repeat,
    )

    train_env_config = {
        "max_episodes": args.train_episodes,
        "env_step_limit": args.env_step_limit,
        "initial_prompt": "You are a helpful game player. Explore systematically.",
    }
    val_env_config = dict(train_env_config, max_episodes=args.val_episodes)
    actor_config = {
        "llm_model": args.actor_model,
        "llm_temperature": 0.5,
        "max_memory": 5,
    }

    adapter = JerichoAdapter(
        meta_model_name=args.meta_model,
        api_config=API_CONFIG,
        meta_api_config=({"base_url": args.meta_base_url, "api_key": args.meta_api_key}
                         if args.meta_base_url else None),
        meta_env_config=train_env_config,
        actor_config=actor_config,
        max_concurrent=args.max_concurrent,
        meta_reasoning_effort=args.meta_reasoning_effort,
    )

    print("=" * 60)
    print("Jericho meta-learning configuration")
    print("=" * 60)
    print(f"  Meta model:        {args.meta_model} @ {args.meta_base_url or API_CONFIG['base_url']}")
    print(f"  Meta reasoning:    {args.meta_reasoning_effort or '(provider default)'}")
    print("  Meta temperature:  (provider default; request field omitted)")
    print(f"  Actor model:       {args.actor_model}")
    print(f"  Actor temperature: {actor_config['llm_temperature']}")
    print(f"  Reflection LM:     {args.reflection_model}")
    print(f"  Games:             {args.games}")
    print(f"  Train / Val tasks: {len(trainset)} / {len(valset)}")
    print(f"  Val repeats:       {args.val_repeat}")
    print(f"  Episodes:          train {args.train_episodes}, val {args.val_episodes}")
    print(f"  Max steps/episode: train {train_env_config['env_step_limit']}, val {val_env_config['env_step_limit']}")
    print(f"  Budget:            {args.max_rollouts or '-'} rollouts / {args.iterations or '-'} iterations")
    print(f"  Rollouts / iter:   1 proposal + 2 x {sum(t['n_repeats'] for t in valset)} validation")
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
        use_wandb=args.use_wandb,
        wandb_init_kwargs={"project": "meta-ttl-jericho", "dir": args.run_dir},
    )
    result = optimizer.run()

    print("\n" + "=" * 40)
    print(f"Done. {result.n_accepted}/{len(result.iterations)} iterations accepted, "
          f"{result.total_rollouts} rollouts spent.")
    print("Best meta-prompt:")
    print("-" * 20)
    print(result.best_candidate["strategy_section"])
    print("-" * 20)
