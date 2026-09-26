import os
import io
import datetime
import threading
from typing import Dict, Tuple, Any, Type
from types import SimpleNamespace

from metattl_core.environments.base.base_env import BaseEnv
from metattl_core.misc import colorful_print

# Import from webarena package directly
# Assuming we run this with PYTHONPATH including webarena, or run from inside webarena
# We will do dynamic import or standard import if paths are set up.
import sys
# Make sure we can import from webarena if we are not already in it
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../webarena')))

from run import run_single_episode
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from webarena.utils import format_actor_episode_log
from memory_agents.memory_agent import MemoryAgentArgs

class WebArenaMetaEnv(BaseEnv):
    def __init__(self, 
                 meta_cfg: Dict, 
                 actor_cls: Type, 
                 actor_args: Dict, 
                 log=True,
                 **game_cfg):
        """
        Args:
            meta_cfg: Configuration for the Meta-Loop (e.g. max_episodes, env_step_limit)
            actor_cls: Actor class (e.g. MemoryAgent) - not strictly used here as run.py handles it, but kept for interface compatibility
            actor_args: Arguments to initialize the Actor (e.g. llm_model, temperature)
            **game_cfg: Specific game configuration (e.g. task_name, start_url)
        """
        self.meta_cfg = meta_cfg
        self.game_cfg = game_cfg
        self.actor_args = actor_args
        
        # Meta settings
        self.task_name = game_cfg.get("task_name")
        self.max_episodes = meta_cfg.get("max_episodes", 3)
        self.max_obs_chars = meta_cfg.get("max_obs_chars", None)
        self.log = log
        
        self.current_episode_idx = 0
        self.best_score = -float('inf')
        self.feedback_history = []
        
        # We don't instantiate the actor here directly because run_single_episode 
        # takes care of creating the Env and the Agent internally based on arguments.
        # However, we need to prepare the standard arguments that `run.py` expects.
        
        # Set up default namespace similar to parse_args in run.py
        self.run_args_namespace = self._build_run_args(actor_args, meta_cfg, game_cfg)

    def _build_run_args(self, actor_args: Dict, meta_cfg: Dict, game_cfg: Dict) -> SimpleNamespace:
        args_dict = dict(
            task_name=self.task_name,
            start_url="https://www.google.com",
            slow_mo=30,
            headless=True,
            demo_mode=False,
            use_html=False,
            use_ax_tree=True,
            use_screenshot=True,
            multi_actions=True,
            action_space="bid",
            use_history=True,
            use_thinking=True,
            max_steps=meta_cfg.get("env_step_limit", 25),
            workflow_path=None,
            seed=game_cfg.get("seed", 0),
            llm_model=actor_args.get("llm_model", "gpt-4o"),
            llm_eval=None,
            use_screenshot_eval=False,
            use_screenshot_action=False,
            disable_memory=actor_args.get("disable_memory", False),
            top_actions=3,
            # How many trailing steps keep their full AX tree in the actor
            # prompt. 0 => current step raw, everything earlier as a summary.
            recent_window_size=actor_args.get("recent_window_size", 0),
            # LLM re-generation attempts for a schema-valid action.
            max_action_attempts=actor_args.get("max_action_attempts", 3),
            llm_temperature=actor_args.get("llm_temperature", 0.5),
            logit_mode="token",
            max_memory=actor_args.get("max_memory", 30),
            gamma=0.1,
            max_trajectory_window=5,
            debug_info=False,
            track_valid_changes=False,
            eval_runs=1,
            test_case_start=None,
            test_case_end=None,
            repeat_runs=1,
            evol_temperature=0.7,
            summary_temperature=0.8,
            summary_max_tokens=300,
            retrieval_top_k=3,
            retrieval_threshold=0.1,
            embedding_api_key="None",
            rag_temperature=0.4,
            rag_max_tokens=400,
            initial_prompts_file="initial_prompts.json",
            exploration_constant=1.0,
            depth_constant=0.8,
            freeze_on_win=True,
            win_freeze_threshold=0,
            force_best_after_drop=True,
            drop_threshold=50,
            enable_cross_mem=True,
            config_dir=actor_args.get("config_dir", "config_files_lite"),
            use_llm_success_eval=False
        )
        
        # Override with any additional configurations passed
        for k, v in meta_cfg.items():
            if k in args_dict:
                args_dict[k] = v
        for k, v in game_cfg.items():
            if k in args_dict:
                args_dict[k] = v
        for k, v in actor_args.items():
            if k in args_dict:
                args_dict[k] = v
                
        return SimpleNamespace(**args_dict)

    def reset(self) -> Tuple[str, Dict]:
        self.current_episode_idx = 0
        self.best_score = -float('inf')
        self.feedback_history = []
        
        initial_prompt = self.meta_cfg.get("initial_prompt", "Explore systematically and examine objects to make progress.")
        
        trajectory_log, score, info = self._run_full_game_episode(initial_prompt)
        
        self.best_score = max(self.best_score, score)
        return trajectory_log, {
            "score": score,
            "raw_info": info,
            "termination_reason": info.get("termination_reason", "UNKNOWN"),
            "evaluation_valid": info.get("evaluation_valid", False),
            "actor_or_env_error": info.get("actor_or_env_error", ""),
        }

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        # action is the new feedback/guiding prompt from Meta-Agent
        new_feedback = str(action).strip()
        if new_feedback:
            self.feedback_history = [new_feedback]
            
        self.current_episode_idx += 1
        
        guiding_feedbacks = ""
        for i, fb in enumerate(self.feedback_history):
            guiding_feedbacks += f"{i+1}. {fb}\n"
            
        trajectory_log, score, info = self._run_full_game_episode(guiding_feedbacks)
        
        reward = float(score)
        
        self.best_score = max(self.best_score, score)
        info["best_score"] = self.best_score
        
        # Early stopping: done if max episodes reached OR episode succeeded
        success = info.get("success", False)
        done = (self.current_episode_idx >= self.max_episodes) or success
        if success and self.log:
            from metattl_core.misc import colorful_print
            colorful_print(f"🎉 Early stopping: Episode {self.current_episode_idx} succeeded!", "green")
        
        return trajectory_log, reward, done, info

    def _run_full_game_episode(self, guiding_prompt: str) -> Tuple[str, int, Dict]:
        pid = os.getpid()
        tid = threading.get_ident()
        if self.log:
            colorful_print(f"🚀 [PID: {pid}] [Thread {tid}] START Episode {self.current_episode_idx} for WebArena", "green")

        # We need to inject guiding_prompt into the agent creation.
        # Modifying `run_single_episode` in run.py is the cleanest way.
        actor_or_env_error = ""
        try:
            success, agent = run_single_episode(self.run_args_namespace, self.task_name, guiding_prompt=guiding_prompt)
            score = 1 if success else 0
        except Exception as e:
            # An actor/browser crash is not an actor *failure*. Keep it labelled
            # so it is not fed to the meta-agent as a behavioural lesson.
            import traceback as _tb
            actor_or_env_error = f"{type(e).__name__}: {e}"
            print(f"Error during WebArena run: {e}")
            _tb.print_exc()
            score = 0
            success = False
            agent = None

        if agent is not None and getattr(agent, "actor_or_env_error", ""):
            actor_or_env_error = actor_or_env_error or agent.actor_or_env_error

        evaluation_valid = bool(getattr(agent, "evaluation_valid", False)) if agent else False
        evaluator_type = getattr(agent, "evaluator_type", "unknown") if agent else "unknown"
        public_reason = getattr(agent, "eval_public_reason", "") if agent else ""
        eval_error = getattr(agent, "eval_error", "") if agent else ""

        # Single source of truth for this format, shared with the online
        # adaptation baselines so both sides of the comparison read the same
        # trajectory shape (webarena/utils.py).
        traj_log = format_actor_episode_log(
            agent=agent,
            episode_idx=self.current_episode_idx,
            guiding_prompt=guiding_prompt,
            score=score,
            success=success,
            max_obs_chars=self.max_obs_chars,
            actor_or_env_error=actor_or_env_error,
        )
        done = bool(getattr(agent, "final_terminated", False)) if agent else False

        # ------------------------------------------------------------------
        # Termination classification. Previously every failure mode collapsed
        # into score=0 + TRUNCATION, so a browser crash and a genuine wrong
        # answer were indistinguishable to the meta-agent.
        # ------------------------------------------------------------------
        if actor_or_env_error:
            termination_reason = "ACTOR_OR_ENV_ERROR"
        elif agent is not None and not evaluation_valid:
            termination_reason = "EVALUATOR_ERROR"
        elif done:
            termination_reason = "DONE"
        else:
            termination_reason = "TRUNCATION"

        info = {
            "score": score,
            "success": success,
            "termination_reason": termination_reason,
            "evaluation_valid": evaluation_valid,
            "evaluator_type": evaluator_type,
            "public_reason": public_reason,
            # Debug-only; deliberately not written into traj_log.
            "raw_eval_reason": getattr(agent, "eval_raw_reason", "") if agent else "",
            "actor_or_env_error": actor_or_env_error,
            "eval_error": eval_error,
        }

        if self.log:
            colorful_print(f"Episode {self.current_episode_idx} termination_reason: {termination_reason} score: {score}", "green")

        return traj_log, score, info

    @staticmethod
    def from_dict(env_args: Dict):
        args = env_args.copy()
        meta_cfg = args.pop("meta_cfg")
        actor_cls = args.pop("actor_cls")
        actor_args = args.pop("actor_args")

        return WebArenaMetaEnv(
            meta_cfg=meta_cfg,
            actor_cls=actor_cls,
            actor_args=actor_args,
            **args 
        )
