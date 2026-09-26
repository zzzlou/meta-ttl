"""Tau2 Meta-TTL environment.

One meta-environment *step* runs one complete tau2 episode (a full
customer-service conversation) of a fixed ``(domain, task_id)``. The meta-agent's
action is free-text *guidance* injected into the tau2 agent's system prompt for
that episode. Across steps the same task is replayed (with a per-episode seed so
the user-simulator phrases the scenario slightly differently), and the meta-agent
adapts its guidance from the transcript + reward of the previous episode.

This mirrors the JerichoMetaEnv contract consumed by ``SimpleRunnerMP`` /
``TTLCumulativeAgent`` exactly, so the runner and meta-agent are reused unchanged.
Unlike Jericho, we do NOT step the actor turn-by-turn: tau2's own orchestrator
runs the whole episode and tau2's own evaluator scores it (Option A).

Info contract (so ``tau2_agent.eval_utils`` can reconstruct learning curves):
* ``reset()`` info carries ``raw_info.score`` = episode-0 (baseline) reward.
* ``step()`` reward / info ``score`` = that episode's reward. ``step`` info
  deliberately omits ``raw_info`` so the baseline value survives in
  ``steps[0].info`` when the runner merges per-step info.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, Tuple

from metattl_core.environments.base.base_env import BaseEnv
from metattl_core.misc import colorful_print

from tau2_agent.llm_setup import quiet_tau2_logging
from tau2_agent.tau2_episode import EpisodeResult, apply_api_config, get_task, run_episode


def _wrap_transcript(episode_idx: int, domain: str, task_id: str, guidance: str, res: EpisodeResult) -> str:
    guidance_block = guidance.strip() if guidance and guidance.strip() else "(none)"
    return (
        f"Episode: {episode_idx} | Domain: {domain} | Task: {task_id}\n"
        f"Guidance used this episode:\n{guidance_block}\n"
        f"--- CONVERSATION TRANSCRIPT ---\n"
        f"{res.transcript}\n"
    )


class Tau2MetaEnv(BaseEnv):
    def __init__(self, meta_cfg: Dict[str, Any], log: bool = True, **task_cfg):
        quiet_tau2_logging()

        self.meta_cfg = meta_cfg
        self.task_cfg = task_cfg
        self.log = log

        self.domain = str(task_cfg["domain"])
        self.task_id = str(task_cfg["task_id"])
        self.solo_mode = bool(task_cfg.get("solo_mode", meta_cfg.get("solo_mode", False)))

        self.max_episodes = int(meta_cfg.get("max_episodes", 3))
        self.max_steps = int(meta_cfg.get("env_step_limit", meta_cfg.get("max_steps", 50)))
        self.base_seed = int(task_cfg.get("seed", meta_cfg.get("seed", 42)))
        self.vary_seed = bool(meta_cfg.get("vary_seed_per_episode", True))
        self.initial_prompt = meta_cfg.get("initial_prompt", "")

        # Resolve LLM configs once. The same api_config drives actor + user.
        api_config = meta_cfg.get("api_config")
        self.actor_model = meta_cfg["actor_model"]
        self.user_model = meta_cfg.get("user_model", self.actor_model)
        self.actor_llm_args = apply_api_config(
            meta_cfg.get("actor_llm_args", {"temperature": 0.0}), api_config
        )
        self.user_llm_args = apply_api_config(
            meta_cfg.get("user_llm_args", {"temperature": 0.0}), api_config
        )
        self.max_errors = int(meta_cfg.get("max_errors", 10))

        # Cached tau2 Task object (loaded once per process).
        self.task = get_task(self.domain, self.task_id)

        self.current_episode_idx = 0
        self.best_score = -float("inf")
        self.initial_score = 0.0

    def _episode_seed(self, episode_idx: int) -> int:
        return self.base_seed + episode_idx if self.vary_seed else self.base_seed

    def _run(self, guidance: str, episode_idx: int) -> EpisodeResult:
        if self.log:
            colorful_print(
                f"[PID {os.getpid()}][T{threading.get_ident()}] tau2 episode "
                f"{episode_idx} domain={self.domain} task={self.task_id}",
                "green",
            )
        return run_episode(
            domain=self.domain,
            task=self.task,
            guidance=guidance,
            llm_agent=self.actor_model,
            llm_args_agent=self.actor_llm_args,
            llm_user=self.user_model,
            llm_args_user=self.user_llm_args,
            max_steps=self.max_steps,
            seed=self._episode_seed(episode_idx),
            max_errors=self.max_errors,
            solo_mode=self.solo_mode,
        )

    def reset(self) -> Tuple[str, Dict[str, Any]]:
        self.current_episode_idx = 0
        self.best_score = -float("inf")

        res = self._run(self.initial_prompt, episode_idx=0)
        self.initial_score = float(res.reward)
        self.best_score = res.reward

        transcript = _wrap_transcript(0, self.domain, self.task_id, self.initial_prompt, res)
        info = {
            "score": res.reward,
            "initial_score": self.initial_score,
            "termination_reason": res.termination_reason,
            "evaluation_valid": bool(res.info.get("evaluation_valid", False)),
            "reward_breakdown": res.reward_breakdown,
            "partial_action_reward": res.partial_action_reward,
            "domain": self.domain,
            "task_id": self.task_id,
            # raw_info is read by eval_utils as the episode-0 baseline; only set here.
            "raw_info": {
                "score": res.reward,
                "termination_reason": res.termination_reason,
                "evaluation_valid": bool(res.info.get("evaluation_valid", False)),
                "reward_breakdown": res.reward_breakdown,
            },
        }
        return transcript, info

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        guidance = str(action or "").strip()
        self.current_episode_idx += 1

        res = self._run(guidance, episode_idx=self.current_episode_idx)
        reward = float(res.reward)
        done = self.current_episode_idx >= self.max_episodes
        self.best_score = max(self.best_score, reward)

        transcript = _wrap_transcript(
            self.current_episode_idx, self.domain, self.task_id, guidance, res
        )
        info = {
            "score": reward,
            "termination_reason": res.termination_reason,
            "evaluation_valid": bool(res.info.get("evaluation_valid", False)),
            "reward_breakdown": res.reward_breakdown,
            "partial_action_reward": res.partial_action_reward,
            "best_score": self.best_score,
            "initial_score": self.initial_score,
            "domain": self.domain,
            "task_id": self.task_id,
        }
        return transcript, reward, done, info

    @staticmethod
    def from_dict(env_args: Dict[str, Any]) -> "Tau2MetaEnv":
        args = dict(env_args)
        meta_cfg = args.pop("meta_cfg")
        log = args.pop("log", True)
        # Tolerate (and ignore) actor_cls/actor_args if a caller passes the
        # Jericho-style env_args shape; Option A has no separate actor object.
        args.pop("actor_cls", None)
        args.pop("actor_args", None)
        return Tau2MetaEnv(meta_cfg=meta_cfg, log=log, **args)
