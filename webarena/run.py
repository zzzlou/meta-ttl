"""Run one WebArena episode with the Meta-TTL memory actor."""

import os
import json
import shutil
import sys, subprocess
import argparse
from pathlib import Path
import logging
from datetime import datetime
import re

# Suppress browsergym warnings and info logs
logging.getLogger('browsergym.core.env').setLevel(logging.ERROR)
logging.getLogger('browsergym.experiments.loop').setLevel(logging.WARNING)

# NOTE: Configuration is managed by switch_config.sh script
# Use ./switch_config.sh <config_dir> to switch between config_files and config_files_lite
# This avoids conflicts and ensures consistent configuration across runs
#
# The code below is DISABLED to prevent automatic config switching
# If you want to use --config_dir parameter, uncomment the code below
# But be aware that it may override your switch_config.sh settings

from browsergym.experiments import ExpArgs, EnvArgs
from browsergym.core.env import BrowserEnv

from memory_agents.memory_agent import MemoryAgentArgs
from metattl_core.environments.jericho.openai_helpers import TokenLimitExceededError, init_global_client
from webarena.utils import format_actor_episode_log


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def _save_actor_trajectory(agent, task_name, run_number, success, trajectory_log_dir):
    """Persist full and runtime-summarized actor trajectories."""
    if not trajectory_log_dir:
        return None

    try:
        task_id = task_name.rsplit(".", 1)[-1]
        task_dir = Path(trajectory_log_dir) / f"task_{task_id}"
        task_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = task_dir / f"run_{run_number}.txt"
        summarized_path = task_dir / f"run_{run_number}_summarized.txt"

        format_kwargs = dict(
            agent=agent,
            episode_idx=max(0, run_number - 1),
            guiding_prompt=getattr(agent, "guiding_prompt", ""),
            score=getattr(agent, "eval_score", 1 if success else 0),
            success=success,
            max_obs_chars=None,
            actor_or_env_error=getattr(agent, "actor_or_env_error", ""),
        )
        trajectory_path.write_text(
            format_actor_episode_log(**format_kwargs), encoding="utf-8"
        )
        summarized_path.write_text(
            format_actor_episode_log(
                **format_kwargs, use_runtime_summaries=True
            ),
            encoding="utf-8",
        )
        print(f"[INFO] Saved actor trajectory to {trajectory_path}")
        print(f"[INFO] Saved summarized actor trajectory to {summarized_path}")
        return trajectory_path
    except Exception as exc:
        # Human-readable logging must never invalidate an otherwise completed run.
        print(f"[WARNING] Could not save actor trajectory for {task_name} run {run_number}: {exc}")
        return None


def parse_args():
    parser = argparse.ArgumentParser(description="Run experiment with hyperparameters.")
    # Environment settings
    parser.add_argument(
        "--task_name",
        type=str, default="webarena.0", help="Name of the Browsergym task to run. If 'openended', you need to specify a 'start_url'"
    )
    
    parser.add_argument(
        "--start_url",
        type=str, default="https://www.google.com", help="Starting URL (only for the openended task)."
    )
    
    parser.add_argument(
        "--slow_mo", 
        type=int, default=30, help="Slow motion delay for the playwright actions."
    )
    
    parser.add_argument(
        "--headless",
        type=str2bool, default=True, help="Run the experiment in headless mode (hides the browser windows)."
    )
    
    parser.add_argument(
        "--demo_mode",
        type=str2bool, default=True, help="Add visual effects when the agents performs actions."
    )
    
    parser.add_argument(
        "--use_html", 
        type=str2bool, default=False, help="Use HTML in the agent's observation space."
    )
    
    parser.add_argument(
        "--use_ax_tree",
        type=str2bool, default=True, help="Use AX tree in the agent's observation space."
    )
    
    parser.add_argument(
        "--use_screenshot",
        type=str2bool, default=True, help="Use screenshot in the agent's observation space."
    )
    
    parser.add_argument(
        "--multi_actions", 
        type=str2bool, default=True, help="Allow multi-actions in the agent."
    )
    
    parser.add_argument(
        "--action_space",
        type=str, default="bid", choices=["python", "bid", "coord", "bid+coord", "bid+nav", "coord+nav", "bid+coord+nav"], help=""
    )
    
    parser.add_argument(
        "--use_history",
        type=str2bool, default=True, help="Use history in the agent's observation space."
    )
    
    parser.add_argument(
        "--use_thinking",
        type=str2bool, default=True, help="Use thinking in the agent (chain-of-thought prompting)."
    )
    
    parser.add_argument(
        "--max_steps",
        type=int, default=10, help="Maximum number of steps to take for each task.",
    )
    
    parser.add_argument(
        "--workflow_path",
        type=str, default=None, help="Path to the memory file to load for the agent.",
    )
    
    parser.add_argument(
        '--seed',
        default=0, type=int, help="Random seed for reproducibility. If None, a random seed is used."
    )

    # LLM settings
    parser.add_argument(
        "--llm_model",
        type=str, default="gpt-4o", help="LLM model for web agent",
    )

    parser.add_argument(
        "--llm_eval",
        type=str, default=None, help="LLM model for evaluation (if not specified, uses llm_model)",
    )

    parser.add_argument(
        "--use_screenshot_eval",
        type=str2bool, default=False, help="Use screenshots for visual evaluation of steps (requires vision-capable model like gpt-4o)",
    )

    parser.add_argument(
        "--use_screenshot_action",
        type=str2bool, default=False, help="Use screenshots when generating actions (requires vision-capable model like gpt-4o)",
    )

    parser.add_argument(
        "--disable_memory",
        type=str2bool, default=False, help="Disable memory functionality (no retrieval, storage, or step evaluation). Agent relies purely on model capabilities.",
    )

    parser.add_argument(
        '--top_actions',
        default=3, type=int, help="Number of potential action."
    )
    
    parser.add_argument(
        '--llm_temperature',
        default=0.8, type=float, help="Temperature for the agent's LLM."
    )

    parser.add_argument(
        '--logit_mode',
        type=str, default="verbalized", choices=["token", "verbalized"],
        help="Method to extract action probabilities: 'token' uses token logits (GPT), 'verbalized' uses model-provided confidence scores (Gemini)."
    )

    parser.add_argument(
        '--max_memory',
        default=30, type=int, help="Maximum number of past states to keep in memory for the agent."
    )
    
    parser.add_argument(
        '--gamma',
        default=0.1, type=float, help="Discount factor for computing returns in cross-episode memory."
    )

    parser.add_argument(
        '--max_trajectory_window',
        default=5, type=int, help="Maximum window size for trajectory comparison (uses sliding window for longer trajectories)."
    )

    # Debug options
    parser.add_argument(
        '--debug_info',
        default=False, action=argparse.BooleanOptionalAction, help='Print detailed info updates during game episodes.'
    )
    
    parser.add_argument(
        '--track_valid_changes',
        default=False, action=argparse.BooleanOptionalAction, help='Track valid action changes (if applicable).'
    )
    
    # Evaluation parameters
    parser.add_argument(
        '--eval_runs',
        type=int, default=50, help='Number of episodes to run for statistical evaluation.'
    )
    
    parser.add_argument(
        '--test_case_start',
        type=int, default=None, help='Starting test case index (e.g., 0). If specified, will run test cases from start to end.'
    )
    
    parser.add_argument(
        '--test_case_end',
        type=int, default=None, help='Ending test case index (e.g., 10). If specified, will run test cases from start to end.'
    )
    
    parser.add_argument(
        '--repeat_runs',
        type=int, default=1, help='Number of times to repeat the test cases (for computing cumulative accuracy).'
    )
    
    parser.add_argument(
        '--evol_temperature',
        default=0.7, type=float, help="Temperature for the evolutionary's LLM."
    )
    
    # Summary agent parameters
    parser.add_argument(
        '--summary_temperature',
        type=float, default=0.8, help='Temperature for the summarization LLM.'
    )
    
    parser.add_argument(
        '--summary_max_tokens',
        type=int, default=300, help='Maximum tokens for summarization response.'
    )
    
    # RAG agent parameters
    parser.add_argument(
        '--retrieval_top_k',
        type=int, default=3, help='Number of top-k most relevant history entries to retrieve.'
    )
    
    parser.add_argument(
        '--retrieval_threshold',
        type=float, default=0.1, help='Similarity threshold for retrieving relevant history entries.'
    )

    parser.add_argument(
        '--embedding_api_key',
        type=str, default='None', help='API key for embedding API (if different from main LLM API key).'
    )
    
    parser.add_argument(
        '--rag_temperature',
        type=float, default=0.4, help='Temperature for the RAG enhancement LLM.'
    )
    
    parser.add_argument(
        '--rag_max_tokens',
        type=int, default=400, help='Maximum tokens for RAG enhancement response.'
    )
    
    parser.add_argument(
        '--initial_prompts_file',
        default='initial_prompts.json', type=str, help='JSON file with initial prompts to seed the pool (relative to project root or absolute).'
    )
    
    parser.add_argument(
        '--exploration_constant',
        default=1.0, type=float, help='Exploration constant for UCB calculation in tree-based agent.'
    )

    parser.add_argument(
        '--depth_constant',
        default=0.8, type=float, help='Decay factor of exploration term in tree-based agent.'
    )

    parser.add_argument(
        '--freeze_on_win',
        default=True, action=argparse.BooleanOptionalAction, help='Once any node reaches win_freeze_threshold, stop exploration and reuse the best prompt thereafter.'
    )
    parser.add_argument(
        '--win_freeze_threshold',
        type=int, default=0, help='Score threshold to freeze on win (e.g., 310 for detective). 0 disables freezing.'
    )
    
    parser.add_argument(
        '--force_best_after_drop',
        default=True, action=argparse.BooleanOptionalAction, help='If the last episode score drops far below best, force exploiting the best prompt next episode.'
    )
    
    parser.add_argument(
        '--drop_threshold',
        type=int, default=50, help='Score drop margin vs best to trigger forced exploit.'
    )

    # Cross-episode memory toggle (few-shot positives + negative contrast during evolution)
    parser.add_argument(
        '--enable_cross_mem',
        default=True, action=argparse.BooleanOptionalAction, help='Enable cross-episode memory: store successful/failed snippets across episodes, few-shot retrieval, and negative-contrast evolution.'
    )

    # Config directory selection
    parser.add_argument(
        '--config_dir',
        type=str, default='config_files_lite',
        choices=['config_files_lite'],
        help='WebArena-Lite task configuration directory.'
    )

    parser.add_argument(
        '--use_llm_success_eval',
        type=str2bool, default=False,
        help='Use LLM to evaluate task success instead of config-based ground truth evaluation. When enabled, the LLM will judge whether the task was completed successfully based on the trajectory and task goal.'
    )

    parser.add_argument(
        '--guiding_prompt_file',
        type=str, default=None,
        help='Path to JSON file containing {"guiding_prompt": "..."} to pass to the agent.'
    )

    parser.add_argument(
        '--output_dir',
        type=str, default=None,
        help='Override the results directory (default: results/{task_name}). Lets each episode write to a separate directory.'
    )

    parser.add_argument(
        '--trajectory_log_dir',
        type=str, default=None,
        help='Optional persistent directory for standard actor trajectory logs. Does not change evaluator result paths.'
    )

    parser.add_argument(
        '--early_stop_on_success',
        action='store_true',
        help='For repeat_runs, stop after the first success and pad remaining runs as successful.'
    )

    return parser.parse_args()


# Pickleable wrapper class for make_agent (must be at module level, not inside function)
class MakeAgentWrapper:
    """Wrapper class to make agent and save reference to exp_args."""
    def __init__(self, original_make_agent, exp_args_ref):
        self.original_make_agent = original_make_agent
        self.exp_args_ref = exp_args_ref
    
    def __call__(self, *args_inner, **kwargs):
        agent = self.original_make_agent(*args_inner, **kwargs)
        if self.exp_args_ref is not None:
            self.exp_args_ref.agent = agent
            # Store exp_dir reference in agent for screenshot access during inference
            # This will be used to pass screenshots_dir to retrieve_similar
            agent._exp_args = self.exp_args_ref
        return agent
    
    def __getstate__(self):
        """Custom pickle state - exclude exp_args_ref to avoid RLock pickle errors."""
        state = self.__dict__.copy()
        # Don't pickle exp_args_ref as it may contain unpickleable objects (like RLock)
        state['exp_args_ref'] = None
        return state
    
    def __setstate__(self, state):
        """Restore state after unpickling."""
        self.__dict__.update(state)
        # exp_args_ref will be None after unpickling, but that's okay
        # The agent will still be created correctly


_browser_env_patched = False

# Native WebArena scoring is dead weight in this pipeline: the final verdict for
# program_html tasks comes from our live evaluator, and for everything else from
# post-hoc autoeval. The native evaluator still ran on EVERY actor step, and it
# is not cheap:
#   - HTMLContentEvaluator opens a new tab, page.goto()s the target and sleeps a
#     hard-coded 3s (webarena/evaluation_harness/evaluators.py:272) -- measured
#     7.88s/step vs 2.77s baseline across 47 archived runs.
#   - StringEvaluator's fuzzy_match calls a hard-coded gpt-4-1106-preview
#     (helper_functions.py:162) -- measured 5.30s/step vs 2.91s baseline.
# 86 of the 165 WebArena-Lite tasks pay one of those on every step, for a score
# nothing reads. For program_html tasks it is also a straight duplicate: our own
# autoeval/enhanced_evaluator.py runs the same checks and that is the copy whose
# verdict we use.
#
# Flip this to False to let the native evaluator score again (e.g. to compare
# native scores against ours).
DISABLE_NATIVE_SCORING = True


def _disabled_native_evaluator(*args, **kwargs):
    """Stand-in for task.evaluator: always 'not solved', never calls anything.

    0.0 rather than None because task.validate() tests `score > 0`; 0.0 keeps
    the native score neutral without ever marking the task done on its own.
    """
    return 0.0



def _extract_final_answer(agent):
    """The last send_msg_to_user payload the actor submitted, or '' if none."""
    for entry in reversed(getattr(agent, "game_history", []) or []):
        if entry.get("action_type") in ("send_msg_to_user", "send_message_to_user"):
            params = entry.get("action_params") or []
            if params:
                return str(params[0])
            return ""
    return ""


def _build_public_reason(eval_types, success, final_answer, agent):
    """A leak-free explanation of the evaluation outcome.

    The raw evaluator rationale must NOT reach the meta-agent: autoeval's
    eval prompt is handed the reference answer verbatim
    (autoeval/evaluator.py: "Reference Answer: {ground_truth}"), so its
    `thoughts` routinely quote it. A meta-agent that reads that can simply
    copy the gold answer into its guidance and the evaluation stops meaning
    anything. This reason is derived only from things the actor itself could
    have observed.

    Takes the FULL eval_types list. Collapsing a combined evaluator to one
    component (as this used to) makes the reason assert a cause that may be
    the wrong one -- e.g. blaming the page contents on a program_html+url_match
    task when it was actually the URL. The evaluator only ever hands back a
    combined verdict, so for multi-component tasks we say what was checked and
    admit we cannot attribute the failure, rather than guessing.
    """
    if success:
        return "task completed successfully"

    types = sorted(set(eval_types or []))
    if not types:
        return "the task was not completed"

    if types == ["llm_success_eval"]:
        return "the judge model did not consider the task complete"

    checks = "+".join(types)

    # The one component attributable with certainty and no extra plumbing:
    # an answer check cannot pass when no answer was ever submitted.
    if "string_match" in types and not final_answer:
        return ("no final answer was submitted (the actor never called "
                f"send_msg_to_user), so the {checks} check could not pass")

    if len(types) == 1:
        only = types[0]
        if only == "string_match":
            return "a final answer was submitted, but it did not satisfy the answer check"
        if only == "url_match":
            final_url = getattr(agent, "final_url", "") or ""
            return f"the final page ({final_url or 'unknown URL'}) was not the expected destination"
        if only == "program_html":
            return "the required change was not present in the final page state"
        return "the task was not completed"

    return (f"the task was checked on {checks} and was not verified as complete "
            "(the evaluator reports a combined verdict, so which part failed is not known)")


def run_single_episode(args, task_name, guiding_prompt=None):
    """Run a single episode and return the success status."""
    global _browser_env_patched

    if (args.workflow_path is not None) and (not os.path.exists(args.workflow_path)):
        open(args.workflow_path, "w").close()

    # Keep BrowserGym's control semantics, but evaluate program_html only at an
    # episode boundary while the live page still exists.
    _original_step = BrowserEnv.step

    def patched_step(self, action: str):
        """Modified step with terminal-time evaluation on the live page."""
        # Call original step to preserve all validation and page checks
        obs, reward, terminated, truncated, info = _original_step(self, action)
        self._meta_ttl_episode_step = getattr(self, "_meta_ttl_episode_step", 0) + 1

        # Check if agent explicitly requested to stop
        # This happens when last chat message is from "assistant" or "infeasible" role
        agent_requested_stop = False
        sent_final_message = False
        last_message = ""
        if self.chat.messages:
            last_msg_role = self.chat.messages[-1].get("role", "")
            if last_msg_role in ["assistant", "infeasible"]:
                agent_requested_stop = True
                sent_final_message = last_msg_role == "assistant"
                # Extract message for string_match evaluation.
                # browsergym stores chat entries as {"role", "timestamp",
                # "message"} (core/chat.py:63) -- there is no "content" key, so
                # reading that yielded "" on every step.
                _last = self.chat.messages[-1]
                last_message = _last.get("message", _last.get("content", "")) or ""

        # TimeLimit adds truncation outside BrowserEnv.step(), so explicitly
        # count steps here to recognize the final max_steps transition.
        max_steps = getattr(args, "max_steps", None)
        max_steps_reached = (
            max_steps is not None
            and self._meta_ttl_episode_step >= max_steps
        )
        infeasible_requested_stop = bool(
            self.terminate_on_infeasible and self.infeasible_message_received
        )

        # Do not use BrowserGym's raw `terminated` here.  Below we deliberately
        # void native terminal signals other than an explicit final answer or
        # infeasible report (matching JitRL).  In particular, an
        # unauthorized-URL signal is not our episode boundary and must not make
        # the terminal-only HTML evaluator run in the middle of acting.
        episode_ending = (
            agent_requested_stop
            or truncated
            or max_steps_reached
        )

        # Evaluate program_html once, on the final live page. This avoids both
        # per-step evaluator cost and target-page navigation during acting.
        try:
            from autoeval.live_evaluator import evaluate_on_live_page

            # Get current URL
            current_url = obs.get("url", "")
            if not current_url and hasattr(self, 'page') and self.page:
                try:
                    current_url = self.page.url
                except:
                    current_url = ""

            # Load task config for evaluation
            config_path = None
            if hasattr(self, 'task') and isinstance(self.task, dict):
                eval_config = self.task.get('eval', {})
            elif hasattr(self, 'task') and hasattr(self.task, 'config_file'):
                # task is a Task object with config_file attribute
                config_path = self.task.config_file
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                        eval_config = config.get('eval', {})
                else:
                    eval_config = {}
            elif hasattr(self, 'task_name'):
                # Load config from file
                import re
                task_id = re.search(r'\.(\d+)$', self.task_name)
                if task_id:
                    config_path = os.path.join(args.config_dir, f"{task_id.group(1)}.json")
                    if os.path.exists(config_path):
                        with open(config_path, 'r') as f:
                            config = json.load(f)
                            eval_config = config.get('eval', {})
                    else:
                        eval_config = {}
                else:
                    eval_config = {}
            else:
                eval_config = {}

            # Other evaluation types (string_match, url_match, etc.) use
            # post-hoc evaluation.
            eval_types = eval_config.get('eval_types', [])
            if (
                'program_html' in eval_types
                and episode_ending
                and eval_config
                and hasattr(self, 'page')
                and self.page
            ):
                print(
                    f"[Live Eval] Episode boundary at step "
                    f"{self._meta_ttl_episode_step}; evaluating final page."
                )
                live_score = evaluate_on_live_page(
                    page=self.page,
                    eval_config=eval_config,
                    current_url=current_url,
                    last_message=last_message,
                    action_history=[],
                    config_file=config_path
                )

                # live_score is None when the evaluator never produced a verdict
                # (missing config, or the HTML evaluator raised). That is neither
                # success nor failure, and must not be scored as either.
                # Only task_info survives into StepInfo (browsergym loop.py:193),
                # so the flag has to live there to be readable after the run.
                if not isinstance(info.get("task_info"), dict):
                    info["task_info"] = {}

                if live_score is None:
                    info["task_info"]["live_eval_valid"] = False
                    reward = 0.0
                    print("\n[Live Eval] No valid verdict for this step.")
                else:
                    info["task_info"]["live_eval_valid"] = True

                    # Update reward with live evaluation result
                    reward = live_score
                    info['live_evaluation'] = True
                    info['live_eval_score'] = live_score

                    # If task is complete (score = 1.0), mark as terminated
                    if live_score >= 1.0:
                        print(f"\n{'='*80}")
                        print(f"✅ LIVE EVALUATION: TASK COMPLETED SUCCESSFULLY (score={live_score})")
                        print(f"{'='*80}\n")
                        terminated = True
                        info['success'] = True
                        # Force agent stop by adding assistant message
                        agent_requested_stop = True
                    elif live_score > 0.0:
                        print(f"\n[Live Eval] Partial progress: score={live_score}")
        except Exception as e:
            print(f"\n[Live Eval] Error during live evaluation: {e}")
            import traceback
            traceback.print_exc()
            # Same meaning as live_score is None: no verdict was produced.
            if not isinstance(info.get("task_info"), dict):
                info["task_info"] = {}
            info["task_info"]["live_eval_valid"] = False

        # Match JitRL's control policy: void BrowserGym's other native terminal
        # signals.  Keep only an explicit final answer, infeasible report,
        # or a successful live evaluation (`agent_requested_stop` is set above).
        if not agent_requested_stop and not infeasible_requested_stop:
            terminated = False

        # Natively, send_msg_to_user makes task.validate() return done=True.
        # Retain this narrow safety net in case native validation itself raises.
        if sent_final_message and not terminated:
            print("[patched_step] Agent sent a final message -> forcing terminated=True")
            terminated = True

        return obs, reward, terminated, truncated, info

    # Also patch _task_validate to be crash-proof — native eval (llm_fuzzy_match etc.)
    # can crash from network errors, assert failures, etc. We don't use this signal;
    # real evaluation comes from post-hoc autoeval.
    _original_task_validate = BrowserEnv._task_validate

    def _safe_task_validate(self):
        # Replace the task's combined evaluator with a no-op the first time we
        # see this env. task.validate() keeps doing the parts we DO rely on --
        # the unauthorized-URL safeguard, send_msg_to_user (STOP) detection and
        # infeasible detection -- and only its scoring call is neutered.
        # Done once per env rather than per step so the log line means something.
        if DISABLE_NATIVE_SCORING and not getattr(self, "_native_scoring_disabled", False):
            task = getattr(self, "task", None)
            if task is not None and hasattr(task, "evaluator"):
                task.evaluator = _disabled_native_evaluator
                self._native_scoring_disabled = True
                print("[_task_validate] Native WebArena scoring disabled "
                      "(control logic kept; scoring comes from live/post-hoc evaluators)")

        try:
            return _original_task_validate(self)
        except Exception as e:
            print(f"[_task_validate] Native eval error (non-fatal): {e}")
            return 0.0, False, "", {}

    if not _browser_env_patched:
        BrowserEnv.step = patched_step
        BrowserEnv._task_validate = _safe_task_validate
        _browser_env_patched = True
        print("Patched BrowserEnv.step() with terminal-time evaluation "
              "(program_html tasks only)")

    env_args = EnvArgs(
        task_name=task_name,
        task_seed=42,
        max_steps=args.max_steps,
        headless=args.headless,
        viewport={"width": 1500, "height": 1280},
        slow_mo=args.slow_mo,
    )

    selected_agent_args = MemoryAgentArgs(args=args)

    # Inject guiding prompt if provided (requires the AgentArgs to support guiding_prompt)
    if guiding_prompt is not None and hasattr(selected_agent_args, 'guiding_prompt'):
        selected_agent_args.guiding_prompt = guiding_prompt
    elif guiding_prompt is not None:
        # For MemoryAgentArgs we have to override the make_agent behavior if it doesn't store guiding_prompt
        # Actually it's better to patch the make_agent method
        original_make = selected_agent_args.make_agent
        def new_make_agent():
            agent = original_make()
            if hasattr(agent, 'guiding_prompt'):
                agent.guiding_prompt = guiding_prompt
            return agent
        selected_agent_args.make_agent = new_make_agent

    exp_args = ExpArgs(
        env_args=env_args,
        agent_args=selected_agent_args,
    )

    # Use episode-indexed subdirectory so prior episode results are preserved
    
    results_dir = Path(args.output_dir) if hasattr(args, 'output_dir') and args.output_dir else Path("results") / task_name
    if results_dir.exists():
        shutil.rmtree(results_dir)
        print(f"[INFO] Removed old results directory: {results_dir}")

    # Create the results directory
    results_dir.mkdir(parents=True, exist_ok=True)

    # Prepare exp_args but skip pickle to avoid RLock errors
    # We'll manually do the preparation steps without pickle
    if exp_args.env_args.task_seed is None:
        import numpy as np
        SEED_MAX = 2**31 - 1
        exp_args.env_args.task_seed = np.random.randint(0, SEED_MAX)

    if exp_args.exp_name is None:
        task_name = exp_args.env_args.task_name
        exp_args.exp_name = f"{exp_args.agent_args.agent_name}_on_{task_name}_{exp_args.env_args.task_seed}"

    # Generate exp_dir manually (simplified version)
    exp_args.make_id()
    exp_args.exp_date = datetime.now()
    
    # Use our custom results_dir directly
    exp_args.exp_dir = results_dir
    exp_args.exp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Using exp_dir: {exp_args.exp_dir}")
    
    # Skip pickle.save to avoid RLock errors - we don't need to save exp_args.pkl
    # The important data (states, results) will be saved separately

    # Wrap make_agent to save agent reference
    _original_make_agent = exp_args.agent_args.make_agent
    exp_args.agent_args.make_agent = MakeAgentWrapper(_original_make_agent, exp_args)

    exp_args.run()

    # === Enrich agent with final observation (post-last-action state) ===
    # game_history[i+1]['state'] already contains the obs after action_i,
    # but the obs after the LAST action has no subsequent get_action call,
    # so it's not in game_history. Read it from browsergym's last step file.
    agent = exp_args.agent
    if hasattr(agent, 'game_history') and agent.game_history:
        import pickle as _pkl, gzip as _gz
        n_agent_steps = len(agent.game_history)
        last_step_file = results_dir / f"step_{n_agent_steps}.pkl.gz"
        if last_step_file.exists():
            try:
                with _gz.open(last_step_file, 'rb') as f:
                    step_data = _pkl.load(f)
                if hasattr(step_data, 'obs') and isinstance(step_data.obs, dict):
                    agent.final_obs = step_data.obs.get('axtree_txt', step_data.obs.get('dom_txt', ''))
                    agent.final_url = step_data.obs.get('url', '')
                    # Error of the LAST action: no further get_action() call ever
                    # sees this obs, so record it here or it is lost entirely.
                    final_err = (step_data.obs.get('last_action_error') or '').strip()
                    agent.final_action_error = ' '.join(final_err.split())
                    if final_err and agent.game_history:
                        agent.game_history[-1]['action_error'] = agent.final_action_error
                agent.final_terminated = getattr(step_data, 'terminated', False) or False
                agent.final_truncated = getattr(step_data, 'truncated', False) or False
                # Whether the live evaluator actually produced a verdict on the
                # final state. None => it never ran / we could not tell.
                _task_info = getattr(step_data, 'task_info', None) or {}
                agent.live_eval_valid = _task_info.get('live_eval_valid')
            except Exception as e:
                print(f"[WARNING] Could not read final obs from {last_step_file}: {e}")

    # Save state information to results folder
    if hasattr(agent, 'game_history') and agent.game_history:
        states_data = []
        for idx, entry in enumerate(agent.game_history):
            state_info = {
                'step': idx,
                'state': entry.get('state', ''),
                'action': entry.get('action', ''),
                'action_semantic': entry.get('action_semantic', ''),
                'action_type': entry.get('action_type'),
                'action_target': entry.get('action_target'),
                'action_params': entry.get('action_params', []),
                'action_error': entry.get('action_error', ''),
                'action_generation_error': entry.get('action_generation_error', ''),
                'reward': entry.get('reward', 0),
                'score': entry.get('score', 0),
                'full_response': entry.get('full_response', ''),
                'url': entry.get('url', '')
            }
            states_data.append(state_info)

        # Extract the final URL from the last step's observation
        # This is critical for program_html evaluation which needs to check the final page state
        # The game_history stores URLs BEFORE actions, but we need the URL AFTER the last action
        final_url = states_data[-1]['url'] if states_data else 'about:blank'

        # Try to get the final URL from the last step pickle file
        # The pickle contains the observation after the action was executed
        import pickle, gzip
        last_step_num = len(states_data)  # steps are 0-indexed, but we want the observation after the last action
        last_step_file = results_dir / f"step_{last_step_num}.pkl.gz"

        if last_step_file.exists():
            try:
                with gzip.open(last_step_file, 'rb') as f:
                    step_data = pickle.load(f)
                    # step_data is a StepInfo object with 'obs' field containing observation dict
                    if hasattr(step_data, 'obs') and isinstance(step_data.obs, dict):
                        if 'url' in step_data.obs:
                            final_url = step_data.obs['url']
                            print(f"✓ Extracted final URL from {last_step_file.name}: {final_url}")
                        else:
                            print(f"⚠ No URL found in observation from {last_step_file.name}")
                    else:
                        print(f"⚠ Unexpected step data structure in {last_step_file.name}")
            except Exception as e:
                print(f"⚠ Warning: Could not extract final URL from {last_step_file.name}: {e}")
                print(f"  Will use URL from last game_history entry: {final_url}")
        else:
            print(f"⚠ Last step file not found: {last_step_file}")
            print(f"  Will use URL from last game_history entry: {final_url}")

        # Update the last state's URL to be the final URL (after the last action)
        if states_data:
            states_data[-1]['url'] = final_url
            print(f"✓ Updated last state (step {len(states_data)-1}) URL to: {final_url}")

        # Save to states.json
        states_file = results_dir / "states.json"
        with open(states_file, 'w', encoding='utf-8') as f:
            json.dump(states_data, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(states_data)} states to {states_file}")
    
    # Evaluate the task success/failure
    agent = exp_args.agent

    # Defaults. `evaluation_valid` distinguishes "the actor genuinely failed"
    # from "we never got a trustworthy verdict"; conflating the two teaches the
    # meta-agent from failures that never happened.
    agent.evaluation_valid = False
    # Full list from the task config; evaluator_type is its display form.
    # Keep both: logic reads the list, logs read the string.
    agent.eval_types = []
    agent.evaluator_type = "unknown"
    agent.eval_success = False
    agent.eval_score = 0
    agent.eval_public_reason = ""
    agent.eval_raw_reason = ""        # may quote the reference answer - debug only
    agent.eval_error = ""
    agent.actor_or_env_error = ""
    if not hasattr(agent, "live_eval_valid"):
        agent.live_eval_valid = None

    # browsergym records actor/browser crashes in summary_info rather than
    # raising, so read them instead of silently scoring the episode 0.
    try:
        with open(results_dir / "summary_info.json", 'r') as _f:
            _summary = json.load(_f)
        if _summary.get("err_msg"):
            agent.actor_or_env_error = str(_summary.get("err_msg"))
            print(f"[eval] actor/env error recorded by browsergym: {agent.actor_or_env_error}")
    except Exception:
        pass

    try:
        # Load the task configuration
        task_id = task_name.split('.')[-1]
        config_path = os.path.join(args.config_dir, f"{task_id}.json")
        with open(config_path, 'r') as f:
            config = json.load(f)
        task_goal = config.get('intent', 'Unknown task')

        # Check the evaluation type
        eval_types = config.get('eval', {}).get('eval_types', [])
        agent.eval_types = sorted(set(eval_types))
        if agent.eval_types:
            agent.evaluator_type = "+".join(agent.eval_types)

        # If contains program_html, use the Live Evaluation result
        if 'program_html' in eval_types:
            print(f"\n{'='*80}")
            print(f"Detected program_html evaluation type")
            print(f"Use Live Evaluation result (skip Post-hoc Evaluation)")
            print(f"{'='*80}\n")

            # cum_reward is only meaningful if the live evaluator actually ran
            # on the final state. Without that, a skipped or crashed evaluator
            # reads back as a full-score success.
            if getattr(agent, "live_eval_valid", None) is not True:
                raise RuntimeError(
                    "live evaluation did not produce a valid verdict "
                    f"(live_eval_valid={getattr(agent, 'live_eval_valid', None)!r})"
                )

            # Read the Live Evaluation result from summary_info.json
            summary_path = results_dir / "summary_info.json"
            with open(summary_path, 'r') as f:
                summary_info = json.load(f)

            # cum_reward from Live Evaluation
            live_reward = summary_info.get('cum_reward', 0.0)
            success = live_reward >= 1.0

            print(f"📊 Live Evaluation result:")
            print(f"   - cum_reward: {live_reward}")
            print(f"   - success: {success}")
            print(f"   - threshold: 1.0\n")

            analysis = f"Live evaluation reward: {live_reward}, success: {success}"
            agent.eval_score = live_reward

            # Save the evaluation result to autoeval.json file (for compatibility)
            result_dir = results_dir
            # The file name is named after the evaluation model (if not specified, it falls back to the generation model)
            safe_model_name = (args.llm_eval if args.llm_eval else args.llm_model).replace('/', '_')
            eval_file = result_dir / f"{safe_model_name}_autoeval.json"

            eval_info = [{
                "idx": task_id,
                "gt": live_reward,
                "rm": success,
                "thoughts": analysis,
                "uid": task_name,
            }]

            with open(eval_file, 'w') as f:
                json.dump(eval_info, f, indent=4)
            print(f"💾 Evaluation result saved to: {eval_file}\n")

        elif args.use_llm_success_eval:
            # Use LLM to directly evaluate the task success/failure (based on the trajectory and task goal)
            print(f"\n{'='*80}")
            print(f"Use LLM to evaluate the task success/failure")
            print(f"{'='*80}\n")

            # Call evaluate_step_scores_with_llm to get the LLM's success judgment
            # Note: Here we need to call end_episode first to trigger the evaluation, but don't pass success yet
            # Actually we need to have a complete game_history before calling evaluate_step_scores_with_llm
            from memory_agents.utils.utils import evaluate_step_scores_with_llm

            # Call the evaluation function to get the LLM judgment
            result = evaluate_step_scores_with_llm(
                game_history=agent.game_history,
                state=agent.game_history[-1].get('state', '') if agent.game_history else '',
                final_score=0,  # Temporarily not used
                success=False,  # This value will be overwritten by the LLM judgment
                llm_analysis='',
                llm_model=args.llm_eval if args.llm_eval else args.llm_model,
                temperature=0.3,
                task_goal=task_goal,
                evaluate_success=True  # Key: Enable LLM success evaluation
            )

            # Unpack the result
            if len(result) == 3:
                scores, reasonings, llm_success = result
            else:
                print(f"[Warning] evaluate_step_scores_with_llm returned unexpected format, using default failure")
                scores, reasonings = result
                llm_success = False

            success = llm_success
            analysis = f"LLM evaluated task as: {'SUCCESS' if success else 'FAILURE'}"
            agent.eval_types = ["llm_success_eval"]
            agent.evaluator_type = "llm_success_eval"

            print(f"\n✅ LLM evaluation completed: success = {success}\n")

            result_dir = results_dir
            safe_model_name = (args.llm_eval if args.llm_eval else args.llm_model).replace('/', '_')
            eval_file = result_dir / f"{safe_model_name}_autoeval.json"

            eval_info = [{
                "idx": task_id,
                "gt": None,  # LLM evaluation does not have ground truth
                "rm": success,
                "thoughts": analysis,
                "uid": task_name,
            }]

            with open(eval_file, 'w') as f:
                json.dump(eval_info, f, indent=4)
            print(f"💾 Save evaluation result to: {eval_file}\n")

        else:
            # Use the original evaluation method based on the config file ground truth (Post-hoc Evaluation)
            from autoeval.evaluate_trajectory import evaluate_trajectory_direct

            # Use llm_model as the saved file name, so that test_webarena_lite.py can find it
            # And use llm_eval (if specified) for actual evaluation
            llm_eval_model = args.llm_eval if args.llm_eval is not None else args.llm_model
            eval_prompt = "text"

            print(f"\n{'='*80}")
            print(f"Use config file Ground Truth to evaluate the task success/failure (Post-hoc Evaluation)")
            print(f"{'='*80}")
            print(f"   - result_dir: {results_dir}")
            print(f"   - llm_eval: {llm_eval_model}")
            print(f"   - prompt: {eval_prompt}")
            print(f"   - config_dir: {args.config_dir}\n")

            # Directly call the evaluation function
            eval_info, success = evaluate_trajectory_direct(
                result_dir=str(results_dir),
                llm_eval=llm_eval_model,  # Use the specified evaluation model name, the file name is the same
                prompt=eval_prompt,
                config_dir=args.config_dir
            )

            print(f"\n✅ Config file evaluation completed: success = {success}\n")

            # Extract the analysis information
            if isinstance(eval_info, list) and len(eval_info) > 0:
                analysis = eval_info[0].get('thoughts', 'No analysis available')
            else:
                analysis = eval_info.get('thoughts', 'No analysis available')

        # process_sample_fallback() swallows its own exceptions and returns
        # {"rm": None}, which never reaches the except below. bool(None) is
        # False, so an evaluator crash would otherwise be recorded as a
        # trustworthy actor failure. Demand a real verdict.
        if not isinstance(success, bool):
            raise RuntimeError(f"evaluator returned invalid verdict: {success!r}")

        # The verdict is trustworthy: record it in structured form.
        agent.evaluation_valid = True
        agent.eval_success = bool(success)
        if "program_html" not in agent.eval_types:
            agent.eval_score = 1 if success else 0
        agent.eval_raw_reason = str(analysis or "")
        agent.eval_public_reason = _build_public_reason(
            agent.eval_types, bool(success), _extract_final_answer(agent), agent
        )
        print(f"[eval] evaluator={agent.evaluator_type} success={agent.eval_success} "
              f"public_reason={agent.eval_public_reason}")

        # Notify the agent that the task has ended
        exp_args.agent.end_episode(
            state=agent.game_history[-1].get('state', '') if agent.game_history else '',
            score=10 if success else 0,
            success=success,
            llm_analysis=agent.eval_public_reason,
            task_goal=task_goal,
            user_instruction=None
        )

    except Exception as e:
        # An evaluator crash is NOT an actor failure. Mark the verdict invalid
        # so downstream code can classify this as EVALUATOR_ERROR instead of
        # reporting a fabricated score=0 / TRUNCATION.
        print(f"❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        success = False
        agent.evaluation_valid = False
        agent.eval_error = f"{type(e).__name__}: {e}"
        agent.eval_public_reason = "evaluation could not be completed"

    # Persist the raw evaluator rationale for debugging. It can quote the
    # reference answer, so it lives here and never in the meta trajectory.
    try:
        with open(results_dir / "evaluation_debug.json", 'w', encoding='utf-8') as _f:
            json.dump({
                "task_name": task_name,
                "evaluation_valid": agent.evaluation_valid,
                "evaluator_type": agent.evaluator_type,
                "eval_types": agent.eval_types,
                "success": agent.eval_success,
                "score": agent.eval_score,
                "public_reason": agent.eval_public_reason,
                "raw_reason": agent.eval_raw_reason,
                "eval_error": agent.eval_error,
                "actor_or_env_error": agent.actor_or_env_error,
                "live_eval_valid": getattr(agent, "live_eval_valid", None),
                "final_answer": _extract_final_answer(agent),
            }, _f, indent=2, ensure_ascii=False)
    except Exception as _e:
        print(f"[WARNING] Could not write evaluation_debug.json: {_e}")

    # Output the URL and action summary for each step (using the normalized action)
    print("\n" + "="*80)
    print("Step-by-Step URL and Action Summary")
    print("="*80)

    agent = exp_args.agent

    for idx, entry in enumerate(agent.game_history):
        url = entry.get('url', 'N/A')
        raw_action = entry.get('action', 'N/A')
        # Already computed at write time by build_action_record().
        action_display = entry.get('action_semantic') or raw_action

        print(f"Step {idx}:")
        print(f"  URL: {url}")
        print(f"  Action: {action_display}")
        if entry.get('action_error'):
            print(f"  Action error: {entry['action_error']}")
        print()

    print("="*80 + "\n")

    return success, exp_args.agent


def main():
    args = parse_args()

    # Initialize the global OpenAI client (required by openai_helpers after refactoring)
    _api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY", "EMPTY")
    _base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    init_global_client(base_url=_base_url, api_key=_api_key)

    # Check if we're running multiple test cases
    if args.test_case_start is not None and args.test_case_end is not None:
        # Extract base task name (e.g., "webarena" from "webarena.0")
        if '.' in args.task_name:
            base_task_name = args.task_name.rsplit('.', 1)[0]
        else:
            base_task_name = args.task_name
        
        # Initialize statistics
        all_results = []
        cumulative_success = 0
        total_runs = 0
        
        print(f"\n{'='*80}")
        print(f"Running test cases {args.test_case_start} to {args.test_case_end}, repeating {args.repeat_runs} times")
        print(f"{'='*80}\n")
        
        # Repeat runs
        for run_idx in range(args.repeat_runs):
            print(f"\n{'='*80}")
            print(f"Run {run_idx + 1}/{args.repeat_runs}")
            print(f"{'='*80}\n")
            
            run_results = []
            
            # Run each test case
            for test_case_idx in range(args.test_case_start, args.test_case_end + 1):
                task_name = f"{base_task_name}.{test_case_idx}"
                print(f"\n[Run {run_idx + 1}/{args.repeat_runs}] Test case {test_case_idx}: {task_name}")
                
                try:
                    success, agent = run_single_episode(args, task_name)

                    _save_actor_trajectory(
                        agent, task_name, run_idx + 1, success, args.trajectory_log_dir
                    )

                    run_results.append({
                        'run': run_idx + 1,
                        'test_case': test_case_idx,
                        'task_name': task_name,
                        'success': success
                    })

                    cumulative_success += (1 if success else 0)
                    total_runs += 1
                    cumulative_accuracy = cumulative_success / total_runs

                    print(f"  Result: {'Success' if success else 'Failed'}")
                    print(f"  Cumulative Accuracy: {cumulative_accuracy:.2%} ({cumulative_success}/{total_runs})")

                except TokenLimitExceededError as e:
                    # Token limit exceeded - terminate immediately
                    print(f"\n{'='*80}")
                    print(f"  FATAL ERROR: Token limit exceeded!")
                    print(f"  Terminating run.py immediately...")
                    print(f"  Error details: {e}")
                    print(f"{'='*80}\n")
                    # Exit with specific code to signal token limit error
                    sys.exit(2)
                except Exception as e:
                    print(f"  Error: {e}")
                    run_results.append({
                        'run': run_idx + 1,
                        'test_case': test_case_idx,
                        'task_name': task_name,
                        'success': False,
                        'error': str(e)
                    })
                    total_runs += 1
            
            all_results.extend(run_results)
        
        # Calculate and display final statistics
        print(f"\n\n{'='*80}")
        print(f"Execution Complete - Final Statistics")
        print(f"{'='*80}")
        print(f"Test Case Range: {args.test_case_start} - {args.test_case_end}")
        print(f"Repeat Runs: {args.repeat_runs}")
        print(f"Total Runs: {total_runs}")
        print(f"Successful Runs: {cumulative_success}")
        print(f"Cumulative Accuracy: {cumulative_accuracy:.2%}")
        print(f"{'='*80}\n")
        
        # Calculate accuracy by test case
        print(f"{'='*80}")
        print(f"Accuracy by Test Case:")
        print(f"{'='*80}")
        
        test_case_stats = {}
        for result in all_results:
            test_case = result['test_case']
            if test_case not in test_case_stats:
                test_case_stats[test_case] = {'success': 0, 'total': 0}
            test_case_stats[test_case]['total'] += 1
            if result['success']:
                test_case_stats[test_case]['success'] += 1
        
        for test_case in sorted(test_case_stats.keys()):
            stats = test_case_stats[test_case]
            accuracy = stats['success'] / stats['total'] if stats['total'] > 0 else 0
            print(f"  Test Case {test_case}: {accuracy:.2%} ({stats['success']}/{stats['total']})")
        
        print(f"{'='*80}\n")
        
        # Save detailed results to JSON
        results_summary_path = f"./results/cumulative_results_{args.test_case_start}_{args.test_case_end}_x{args.repeat_runs}.json"
        
        # Prepare test case statistics for JSON
        test_case_accuracy = {
            str(tc): {
                'success': stats['success'],
                'total': stats['total'],
                'accuracy': stats['success'] / stats['total'] if stats['total'] > 0 else 0
            }
            for tc, stats in test_case_stats.items()
        }
        
        with open(results_summary_path, 'w') as f:
            json.dump({
                'test_case_range': [args.test_case_start, args.test_case_end],
                'repeat_runs': args.repeat_runs,
                'total_runs': total_runs,
                'cumulative_success': cumulative_success,
                'cumulative_accuracy': cumulative_accuracy,
                'test_case_accuracy': test_case_accuracy,
                'detailed_results': all_results
            }, f, indent=2)
        
        print(f"Detailed results saved to: {results_summary_path}\n")
        
    else:
        # Original single episode execution (with optional repeat_runs support)
        if args.repeat_runs > 1:
            # Repeat runs for single task
            print(f"\n{'='*80}")
            print(f"Running task {args.task_name}, repeating {args.repeat_runs} times")
            print(f"{'='*80}\n")
            
            all_results = []
            cumulative_success = 0
            total_runs = 0
            cumulative_accuracy = 0.0  # Initialize to avoid UnboundLocalError
            task_name = args.task_name  # Define task_name variable
            
            # Repeat runs
            for run_idx in range(args.repeat_runs):
                print(f"\n{'='*80}")
                print(f"Run {run_idx + 1}/{args.repeat_runs}")
                print(f"{'='*80}\n")
                
                try:
                    success, agent = run_single_episode(args, task_name)

                    _save_actor_trajectory(
                        agent, task_name, run_idx + 1, success, args.trajectory_log_dir
                    )
                    
                    all_results.append({
                        'run': run_idx + 1,
                        'task_name': args.task_name,
                        'success': success
                    })
                    
                    cumulative_success += (1 if success else 0)
                    total_runs += 1
                    cumulative_accuracy = cumulative_success / total_runs if total_runs > 0 else 0.0
                    
                    print(f"  Result: {'Success' if success else 'Failed'}")
                    print(f"  Cumulative Accuracy: {cumulative_accuracy:.2%} ({cumulative_success}/{total_runs})")

                    if success and args.early_stop_on_success:
                        remaining = args.repeat_runs - run_idx - 1
                        if remaining > 0:
                            print(
                                f"  Early stop after successful run {run_idx + 1}; "
                                f"padding {remaining} remaining run(s) with success=1."
                            )
                            for padded_idx in range(run_idx + 1, args.repeat_runs):
                                all_results.append({
                                    'run': padded_idx + 1,
                                    'task_name': args.task_name,
                                    'success': True,
                                    'padded': True,
                                })
                            cumulative_success += remaining
                            total_runs += remaining
                            cumulative_accuracy = cumulative_success / total_runs
                        break

                except TokenLimitExceededError as e:
                    # Token limit exceeded - terminate immediately
                    print(f"\n{'='*80}")
                    print(f"  FATAL ERROR: Token limit exceeded!")
                    print(f"  Terminating run.py immediately...")
                    print(f"  Error details: {e}")
                    print(f"{'='*80}\n")
                    # Exit with specific code to signal token limit error
                    sys.exit(2)
                except Exception as e:
                    print(f"  Error: {e}")
                    import traceback
                    traceback.print_exc()
                    all_results.append({
                        'run': run_idx + 1,
                        'task_name': args.task_name,
                        'success': False,
                        'error': str(e)
                    })
                    total_runs += 1
                    # Update cumulative_accuracy even on error
                    cumulative_accuracy = cumulative_success / total_runs if total_runs > 0 else 0.0
            
            # Print final statistics
            print(f"\n\n{'='*80}")
            print(f"Execution Complete - Final Statistics")
            print(f"{'='*80}")
            print(f"Task: {args.task_name}")
            print(f"Repeat Runs: {args.repeat_runs}")
            print(f"Total Runs: {total_runs}")
            print(f"Successful Runs: {cumulative_success}")
            print(f"Cumulative Accuracy: {cumulative_accuracy:.2%}")
            print(f"{'='*80}\n")
            
            # Save detailed results to JSON
            results_summary_path = f"./results/cumulative_results_{args.task_name.replace('.', '_')}_x{args.repeat_runs}.json"
            
            with open(results_summary_path, 'w') as f:
                json.dump({
                    'task_name': args.task_name,
                    'repeat_runs': args.repeat_runs,
                    'total_runs': total_runs,
                    'cumulative_success': cumulative_success,
                    'cumulative_accuracy': cumulative_accuracy,
                    'detailed_results': all_results
                }, f, indent=2)
            
            print(f"Detailed results saved to: {results_summary_path}\n")
        else:
            # Single run (original behavior)
            try:
                guiding_prompt = None
                if hasattr(args, 'guiding_prompt_file') and args.guiding_prompt_file:
                    import json as _json
                    with open(args.guiding_prompt_file) as f:
                        guiding_prompt = _json.load(f).get("guiding_prompt")
                success, agent = run_single_episode(
                    args, args.task_name, guiding_prompt=guiding_prompt
                )
                _save_actor_trajectory(
                    agent, args.task_name, 1, success, args.trajectory_log_dir
                )
                print(f"\nTask {args.task_name} {'succeeded' if success else 'failed'}")
            except TokenLimitExceededError as e:
                print(f"\n{'='*80}")
                print(f"FATAL ERROR: Token limit exceeded!")
                print(f"Terminating run.py immediately...")
                print(f"Error details: {e}")
                print(f"{'='*80}\n")
                # Exit with specific code to signal token limit error
                sys.exit(2)


if __name__ == "__main__":
    main()
