import warnings
warnings.filterwarnings("ignore", message="The pynvml package is deprecated")
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import datetime
import pickle
import copy
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

from metattl_core.engine.mp_simple_runner import SimpleRunnerMP
from metattl_core.agents.ttl_cum_agent import TTLCumulativeAgent
from metattl_core.agents.ttl_cum_agent_sw import TTLSlidingWindowAgent
from metattl_core.environments.jericho.meta_jericho_env import JerichoMetaEnv
from metattl_core.environments.jericho.actor_agent import MemoryAgent
from metattl_core.environments.jericho.openai_helpers import init_global_client

from jericho_agent.prepare_jericho_data import prepare_jericho_data
from jericho_agent.eval_utils import extract_score_trajectories,report_hierarchical_text,plot_learning_curve_internal,str2bool

from jericho_agent.prompts import DEFAULT_META_SYSTEM_PROMPT, build_meta_system_prompt



DEFAULT_API_CONFIG = {
    # Actor (and Meta, when no dedicated --meta_base_url) endpoint. Override to a
    # local vLLM via env: ACTOR_BASE_URL=http://localhost:8000/v1 ACTOR_API_KEY=EMPTY
    "base_url": os.environ.get("ACTOR_BASE_URL", "https://openrouter.ai/api/v1"),
    "api_key": (
        os.environ.get("ACTOR_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY", "")
    ),
}

# ==============================================================================
# 🚀 Core Evaluation Logic
# ==============================================================================

def run_evaluation_batch(
    tasks: List[Dict],
    meta_llm_config: Dict[str, Any],
    meta_system_prompt: str,
    api_config: Dict[str, str],
    meta_env_config: Dict[str, Any],
    actor_config: Dict[str, Any],
    max_concurrent: int = 32,
    actor_cls = MemoryAgent,
    meta_agent_cls = TTLCumulativeAgent,
    meta_agent_args: Optional[Dict[str, Any]] = None,
):
    """
    """
    IS_LOG = False 

    runner = SimpleRunnerMP(
        agent_class=meta_agent_cls,
        env_class=JerichoMetaEnv,
        agent_args={"system_prompt": meta_system_prompt, **(meta_agent_args or {})},
        meta_llm_config=meta_llm_config,
        env_args={
            "meta_cfg": meta_env_config,
            "actor_cls": actor_cls,
            "actor_args": actor_config,
            "log": IS_LOG,
        },
        log=IS_LOG,
    )

    print(f"🚀 Submitting {len(tasks)} tasks to MP Runner (Max Concurrent: {max_concurrent})...")
    results = runner.execute_tasks(tasks, max_concurrent=max_concurrent, api_cfg=api_config)
    results.sort(key=lambda x: x.task['uid'])
    return results

def evaluate(
    meta_llm_config: Dict[str, Any],
    system_prompt: str,
    api_config: Dict,
    game_list: List[str] = ["detective"],
    num_seeds: int = 3,
    num_repeats: int = 5,
    meta_env_config: Optional[Dict] = None,   
    actor_config: Optional[Dict] = None,
    max_concurrent: int = 32,
    save_dir: str = "outputs/eval/jericho",
    run_name_suffix: str = "",
    prompt_label: str = "default",
    save_and_plot: bool = True,
    meta_agent_cls = TTLCumulativeAgent,
    meta_agent_args: Optional[Dict[str, Any]] = None,
):
    """
    """

    model_name_for_log = meta_llm_config.get("model", "unknown_model")
    
    print(f"\n🔥 STARTING EVALUATION | Meta LLM: {model_name_for_log}")
    print(f"   Meta Config: {meta_llm_config}") 
    print(f"   Actor Config: {actor_config}")
    print(f"   Env Config: {meta_env_config}")
    print(f"   Games: {game_list} | Seeds: {num_seeds} | Repeats: {num_repeats}")
    
    start_time = time.perf_counter()
    
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    all_tasks = []
    
    for game in game_list:
        dataset = prepare_jericho_data(test_size=num_seeds, game_name=game) 
        raw_tasks = dataset.get_data()
        
        if not raw_tasks:
            print(f"⚠️ Warning: No data found for game {game}")
            continue

        seed_tasks = raw_tasks[:num_seeds]
        
        for seed_idx, task in enumerate(seed_tasks):
            for run_i in range(num_repeats):
                new_task = copy.deepcopy(task)
                new_task['game_name'] = game 
                new_task['uid'] = f"{game}_s{seed_idx}_r{run_i}"
                new_task['run_id'] = run_i
                new_task['seed_idx'] = seed_idx
                new_task['valid_actions_provided'] = game in set(
                    (meta_env_config or {}).get("valid_actions_games", [])
                )
                all_tasks.append(new_task)

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    results = run_evaluation_batch(
        tasks=all_tasks,
        meta_llm_config=meta_llm_config,
        meta_system_prompt=system_prompt,
        api_config=api_config,
        meta_env_config=meta_env_config,
        actor_config=actor_config,
        max_concurrent=max_concurrent,
        meta_agent_cls=meta_agent_cls,
        meta_agent_args=meta_agent_args,
    )

    elapsed_time = time.perf_counter() - start_time

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    meta_full = meta_llm_config.get("model", "unknown")
    actor_full = actor_config.get("llm_model", "unknown")

    meta_short = meta_full.split("/")[-1]
    actor_short = actor_full.split("/")[-1]

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    meta_short = meta_llm_config.get("model", "unknown").split("/")[-1]
    actor_short = actor_config.get("llm_model", "unknown").split("/")[-1]
    filename = f"eval_{meta_short}_{actor_short}_{prompt_label}_{timestamp}.pkl"
    
    if save_and_plot:
        os.makedirs(save_dir, exist_ok=True)
        save_path = f"{save_dir}/{filename}"
        
        print(f"\n💾 Saving raw results to {save_path}")
        with open(save_path, "wb") as f:
            pickle.dump(results, f)
        print(f"\n💾 Raw pkl saved to {save_dir}/{filename}")

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    data_map = extract_score_trajectories(results)
    metadata = {
        "meta_model": meta_short,
        "actor_model": actor_short,
        "steps": meta_env_config["env_step_limit"],
        "prompt_tag": prompt_label,
        "max_episodes": meta_env_config["max_episodes"],
    }
    for game in data_map.keys():
        single_game_map = {game: data_map[game]}
        
        report_hierarchical_text(single_game_map, metadata)
        
        if save_and_plot:
            plot_learning_curve_internal(
                single_game_map,
                metadata,
                save_dir=os.path.join(save_dir, "plots"),
            )

    formatted_time = str(datetime.timedelta(seconds=int(elapsed_time)))
    print("-" * 50)
    print(f"✅ Evaluation Complete. Total Time: {formatted_time}")
    print("-" * 50)


# ==============================================================================
# Main Entry Point
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Jericho Evaluation Experiments")
    
    parser.add_argument("--meta_model", type=str, required=True, help="Meta Agent (Teacher) Model Name")
    parser.add_argument("--actor_model", type=str, required=True, help="Actor Agent (Student) Model Name")
    parser.add_argument("--meta_base_url", type=str, default=None, help="Optional meta-model endpoint (e.g. local vLLM http://localhost:8000/v1). If set, Meta uses its own client.")
    parser.add_argument(
        "--meta_api_key",
        type=str,
        default=os.environ.get("META_API_KEY", "EMPTY"),
        help="Dedicated meta-endpoint key; defaults to META_API_KEY",
    )
    
    parser.add_argument("--games", nargs="+", default=["detective"], help="List of games to run")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds (Test size)")
    parser.add_argument("--repeats", type=int, default=5, help="Number of repeats per seed")
    
    parser.add_argument("--env_step_limit", type=int, default=30, help="Max steps per episode in Jericho env")
    parser.add_argument("--max_episodes", type=int, default=3, help="Max episodes (trials) of guidance for Meta Agent") 
    parser.add_argument("--max_concurrent", type=int, default=32, help="Maximum concurrent task workers")
    parser.add_argument(
        "--valid_actions_games",
        nargs="*",
        default=[],
        help="Games whose actor prompt receives Jericho valid actions (default: none)",
    )
    parser.add_argument("--disable_actor_thinking", type=str2bool, default="True", help="Whether to disable actor reasoning")
    parser.add_argument("--actor_max_tokens", type=int, default=400, help="Max tokens per actor generation. Keep 400 for reasoning-off; raise (e.g. 16384) when reasoning is ON so <think> isn't truncated.")
    parser.add_argument("--blocked_providers", nargs="+", default=[], help="List of OpenRouter providers to block (e.g., friendli)")
    parser.add_argument(
        "--meta_agent_type",
        choices=["cumulative", "sliding"],
        default="cumulative",
        help="Meta-Agent history policy",
    )
    parser.add_argument(
        "--meta_window_size",
        type=int,
        default=3,
        help="Trajectory rounds retained, including the current round, when --meta_agent_type=sliding",
    )


    parser.add_argument(
        "--strategy_file",
        type=Path,
        default=None,
        help="Outer-loop strategy_section file; default uses the empty seed strategy",
    )
    parser.add_argument("--save_and_plot", type=str2bool, default="True")
    
    args = parser.parse_args()

    if not DEFAULT_API_CONFIG["api_key"]:
        parser.error(
            "set ACTOR_API_KEY, OPENROUTER_API_KEY, or OPENAI_API_KEY before evaluation"
        )
    init_global_client(
        base_url=DEFAULT_API_CONFIG["base_url"],
        api_key=DEFAULT_API_CONFIG["api_key"],
    )

    if args.strategy_file:
        strategy = args.strategy_file.read_text(encoding="utf-8")
        system_prompt_text = build_meta_system_prompt(strategy)
        prompt_label = args.strategy_file.stem
    else:
        system_prompt_text = DEFAULT_META_SYSTEM_PROMPT
        prompt_label = "default"

    
    # --- Meta LLM Config ---
    meta_llm_config = {
        "model": args.meta_model,
    }
    # If a dedicated meta endpoint is given (e.g. local vLLM Qwen3-4B), route Meta there.
    # Otherwise the Meta Agent reuses the SAME endpoint/credentials as the Actor
    # (the global client built from api_config); only the model name differs.
    if args.meta_base_url:
        meta_llm_config["base_url"] = args.meta_base_url
        meta_llm_config["api_key"] = args.meta_api_key
        print(f"Meta routed to dedicated endpoint: {args.meta_base_url}")
    else:
        print(f"Meta uses the Actor's endpoint (api_config base_url: {DEFAULT_API_CONFIG['base_url']})")
    
    provider_config = {}
    if args.blocked_providers:
        provider_config = {"provider": {"ignore": args.blocked_providers}}
        meta_llm_config["extra_body"] = provider_config.copy()

    
    # --- Actor Config ---
    # NO_THINK_PAYLOAD = {"chat_template_kwargs": {"enable_thinking": False}}
    # if "qwen" in args.actor_model.lower() or "glm" in args.actor_model.lower():
    actor_config = {
        "llm_model": args.actor_model,
        "llm_temperature": 0.5,
        "max_memory": 5,
        "max_tokens": args.actor_max_tokens,
        # "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
        # "extra_body":{"reasoning": {
        #     "effort": "none"
        # }}
    }
    if args.disable_actor_thinking:
        print("Actor Thinking Disabled (injecting extra_body)")
        # vLLM (local Qwen3) disables thinking via chat_template_kwargs; OpenRouter
        # uses reasoning.effort. Send both — each backend honours its own and
        # ignores the other (set ACTOR_NOTHINK_BACKEND=vllm|openrouter to pin one).
        backend = os.environ.get("ACTOR_NOTHINK_BACKEND", "vllm")
        if backend == "openrouter":
            actor_config["extra_body"] = {"reasoning": {"effort": "none"}}
        else:
            actor_config["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if provider_config:
            actor_config["extra_body"].update(provider_config)
    else:
        print("Actor Thinking Enabled (Default Behavior)")
        if provider_config:
            actor_config["extra_body"] = provider_config.copy()


    # --- Meta Environment Config ---
    meta_env_config = {
        "max_episodes": args.max_episodes,
        "env_step_limit": args.env_step_limit,
        "initial_prompt": "You are a helpful game player. Explore systematically.",
        "valid_actions_games": args.valid_actions_games,
    }

    if args.meta_agent_type == "sliding":
        if args.meta_window_size < 1:
            parser.error("--meta_window_size must be at least 1")
        meta_agent_cls = TTLSlidingWindowAgent
        # TTLSlidingWindowAgent counts completed history pairs before the current
        # pending trajectory. CLI window size counts total trajectory rounds.
        meta_agent_args = {"window_size": args.meta_window_size - 1}
    else:
        meta_agent_cls = TTLCumulativeAgent
        meta_agent_args = {}

    print(f"\n🚀 Launching Experiment Group:")
    print(f"   Meta: {args.meta_model}")
    print(f"   Actor: {args.actor_model}")
    print(f"   Games: {args.games}")
    print(f"   Settings: Seeds={args.seeds}, Repeats={args.repeats}, Steps={args.env_step_limit}, Prompt={prompt_label}, MetaAgent={args.meta_agent_type}, Window={args.meta_window_size if args.meta_agent_type == 'sliding' else 'all'}, ValidActionsGames={args.valid_actions_games or 'none'}, Save&Plot={args.save_and_plot}, MaxConcurrent={args.max_concurrent}")

    evaluate(
        meta_llm_config=meta_llm_config,
        system_prompt=system_prompt_text,
        api_config=DEFAULT_API_CONFIG,
        meta_env_config=meta_env_config,  
        actor_config=actor_config,       
        game_list=args.games,
        num_seeds=args.seeds,
        num_repeats=args.repeats,
        max_concurrent=args.max_concurrent,
        prompt_label=prompt_label,
        save_and_plot=args.save_and_plot,
        meta_agent_cls=meta_agent_cls,
        meta_agent_args=meta_agent_args,
    )
