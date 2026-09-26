"""Meta-TTL outer-loop adapter for tau2.

Optimizes the meta-agent's ``strategy_section`` (the mutable middle of its system
prompt; the I/O header/footer are fixed). Each candidate is evaluated by running
the full meta-TTL loop on a batch of tasks and scoring each trajectory by its
time-weighted AUC over episodes (rewarding fast test-time learning).

Candidate shape: ``{"strategy_section": "<text>"}``
"""

from __future__ import annotations

import datetime
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
from meta_learner.base_adapter import BaseAdapter, EvaluationBatch

from tau2_agent.eval_utils import format_meta_trajectory, trajectory_w_auc
from tau2_agent.evaluate import run_evaluation_batch
from tau2_agent.prompts import INITIAL_GUIDANCE, build_meta_system_prompt
from tau2_agent.tau2_episode import apply_api_config

DEFAULT_ACTOR_LLM = "google/gemini-2.5-flash"

# These are failed executions, not ordinary task failures.  A clean tau2
# episode can finish because either participant stops or because max_steps is
# reached; all other TerminationReason values mean that the resulting score is
# not comparable across meta-prompts.
TAU2_ERROR_TERMINATION_REASONS = frozenset(
    {
        "timeout",
        "too_many_errors",
        "agent_error",
        "user_error",
        "infrastructure_error",
        "context_window_exceeded",
        "unexpected_error",
    }
)


def _normalise_termination_reason(reason: Any) -> str:
    value = getattr(reason, "value", reason)
    normalised = str(value or "").strip().lower()
    # ``str(TerminationReason.AGENT_ERROR)`` can be either ``agent_error`` or
    # ``TerminationReason.AGENT_ERROR`` depending on Python/enum behaviour.
    return normalised.rsplit(".", 1)[-1]


def _trajectory_invalid_reason(traj: Any, expected_meta_steps: int) -> str | None:
    """Return why a tau2 validation trajectory must be voided, if anything."""
    if getattr(traj, "error", None):
        return f"trajectory error: {traj.error}"

    steps = list(getattr(traj, "steps", None) or [])
    if len(steps) != expected_meta_steps:
        return f"incomplete trajectory ({len(steps)}/{expected_meta_steps} guided episodes)"

    episode_infos: List[Mapping[str, Any]] = []
    for step in steps:
        info = getattr(step, "info", None)
        if not isinstance(info, Mapping):
            return "missing episode info"
        raw_info = info.get("raw_info")
        if isinstance(raw_info, Mapping):
            episode_infos.append(raw_info)
        episode_infos.append(info)

    expected_episodes = expected_meta_steps + 1  # episode 0 + guided episodes
    if len(episode_infos) != expected_episodes:
        return f"incomplete episode metadata ({len(episode_infos)}/{expected_episodes})"

    for episode_idx, info in enumerate(episode_infos):
        if info.get("evaluation_valid") is not True:
            return f"episode {episode_idx} has no valid tau2 evaluation"
        reason = _normalise_termination_reason(info.get("termination_reason"))
        if reason in TAU2_ERROR_TERMINATION_REASONS:
            return f"episode {episode_idx} terminated with {reason}"
        if reason not in {"user_stop", "agent_stop", "max_steps"}:
            return f"episode {episode_idx} has unknown termination reason {reason!r}"
    return None


class Tau2Adapter(BaseAdapter):
    def __init__(
        self,
        meta_model_name: str,
        api_config: Dict[str, str],
        actor_model: str = DEFAULT_ACTOR_LLM,
        user_model: str = None,
        max_episodes: int = 2,
        env_step_limit: int = 50,
        actor_temperature: float = 0.5,  # matches jericho/webarena: stochastic student for TTL diversity
        user_temperature: float = 0.0,
        meta_temperature: float = 0.7,
        max_concurrent: int = 16,
        save_base_dir: str = "outputs",
    ):
        self.meta_model_name = meta_model_name
        self.api_config = api_config
        self.max_concurrent = max_concurrent
        self.meta_llm_config = {"model": meta_model_name, "temperature": meta_temperature}
        self.meta_env_config = {
            "max_episodes": max_episodes,
            "env_step_limit": env_step_limit,
            "actor_model": actor_model,
            "user_model": user_model or actor_model,
            "actor_llm_args": apply_api_config({"temperature": actor_temperature}, api_config),
            "user_llm_args": apply_api_config({"temperature": user_temperature}, api_config),
            "api_config": api_config,
            "vary_seed_per_episode": True,
            "initial_prompt": INITIAL_GUIDANCE,
        }
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(save_base_dir, f"tau2_meta_{ts}")
        os.makedirs(self.save_dir, exist_ok=True)

    @staticmethod
    def build_full_prompt(candidate: Mapping[str, str]) -> str:
        return build_meta_system_prompt(candidate.get("strategy_section", ""))

    def _expand_tasks(
        self,
        batch: List[Dict],
        candidates: Mapping[str, Mapping[str, str]],
        *,
        inject_prompt: bool,
    ) -> List[Dict]:
        expanded: List[Dict] = []
        for candidate_key, candidate in candidates.items():
            prompt = self.build_full_prompt(candidate)
            for i, task in enumerate(batch):
                for r in range(int(task.get("n_repeats", 1))):
                    t = dict(task)
                    t["_original_index"] = i
                    t["_candidate_key"] = candidate_key
                    t["run_id"] = r
                    t["uid"] = (
                        f"{task.get('uid', f'task_{i}')}__{candidate_key}__r{r}"
                    )
                    if inject_prompt:
                        t["_agent_args_override"] = {"system_prompt": prompt}
                    expanded.append(t)
        return expanded

    def _run(
        self,
        expanded: List[Dict],
        meta_system_prompt: str,
        meta_env_config: Mapping[str, Any],
    ):
        return run_evaluation_batch(
            tasks=expanded,
            meta_llm_config=self.meta_llm_config,
            meta_system_prompt=meta_system_prompt,
            api_config=self.api_config,
            meta_env_config=dict(meta_env_config),
            max_concurrent=self.max_concurrent,
        )

    @staticmethod
    def _aggregate(
        raw,
        batch: List[Dict],
        capture_traces: bool,
        *,
        expected_meta_steps: int,
    ) -> EvaluationBatch:
        grouped = defaultdict(list)
        for traj in raw:
            idx = traj.task.get("_original_index")
            if idx is not None:
                grouped[idx].append(traj)

        scores, outputs, payloads, validity = [], [], [], []
        for i in range(len(batch)):
            trajs = grouped[i]
            if not trajs:
                scores.append(0.0)
                outputs.append(0.0)
                validity.append(False)
                print(
                    f"Invalid tau2 evaluation for {batch[i].get('uid', f'task_{i}')}: "
                    "no trajectory returned"
                )
                if capture_traces:
                    payloads.append(
                        {"all_runs": [], "all_scores": [], "avg_score": 0.0, "n_repeats": 0}
                    )
                continue

            expected_repeats = int(batch[i].get("n_repeats", 1))
            invalid_reasons = [
                reason
                for traj in trajs
                if (reason := _trajectory_invalid_reason(traj, expected_meta_steps))
                is not None
            ]
            task_is_valid = len(trajs) == expected_repeats and not invalid_reasons
            validity.append(task_is_valid)
            if not task_is_valid:
                if len(trajs) != expected_repeats:
                    invalid_reasons.insert(
                        0, f"incomplete repeats ({len(trajs)}/{expected_repeats})"
                    )
                print(
                    f"Invalid tau2 evaluation for {batch[i].get('uid', f'task_{i}')}: "
                    + "; ".join(invalid_reasons)
                )

            run_scores = [trajectory_w_auc(t) for t in trajs]
            avg = float(np.mean(run_scores))
            scores.append(avg)
            outputs.append(avg)
            if capture_traces:
                payloads.append(
                    {
                        "all_runs": trajs,
                        "all_scores": run_scores,
                        "avg_score": avg,
                        "n_repeats": len(trajs),
                    }
                )

        result = EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=payloads if capture_traces else None,
        )
        # MetaPromptOptimizer uses this aligned mask to remove the union of
        # invalid tasks from *both* current and proposal candidates.
        result.task_validity = validity
        return result

    def evaluate(
        self,
        batch: List[Dict],
        candidate: Dict[str, str],
        capture_traces: bool = False,
        meta_env_config: Dict[str, Any] = None,
    ) -> EvaluationBatch:
        env_cfg = dict(meta_env_config) if meta_env_config else self.meta_env_config
        expanded = self._expand_tasks(batch, {"candidate": candidate}, inject_prompt=False)

        try:
            raw = self._run(expanded, self.build_full_prompt(candidate), env_cfg)
        except Exception as exc:
            print(f"Meta-TTL execution error: {exc}")
            fallback = [0.0] * len(batch)
            result = EvaluationBatch(outputs=fallback, scores=fallback, trajectories=None)
            result.task_validity = [False] * len(batch)
            return result
        return self._aggregate(
            raw,
            batch,
            capture_traces,
            expected_meta_steps=int(env_cfg.get("max_episodes", 0)),
        )

    def evaluate_many(
        self,
        batch: List[Dict],
        candidates: Mapping[str, Dict[str, str]],
        meta_env_config: Dict[str, Any] = None,
    ) -> Dict[str, EvaluationBatch]:
        """Evaluate current and proposal prompts in one parallel worker sweep."""
        env_cfg = dict(meta_env_config) if meta_env_config else self.meta_env_config
        expanded = self._expand_tasks(batch, candidates, inject_prompt=True)
        first_prompt = self.build_full_prompt(next(iter(candidates.values())))
        try:
            raw = self._run(expanded, first_prompt, env_cfg)
        except Exception as exc:
            print(f"Meta-TTL execution error: {exc}")
            fallback = [0.0] * len(batch)
            results = {}
            for key in candidates:
                result = EvaluationBatch(
                    outputs=list(fallback), scores=list(fallback), trajectories=None
                )
                result.task_validity = [False] * len(batch)
                results[key] = result
            return results

        per_candidate = defaultdict(list)
        for traj in raw:
            per_candidate[traj.task.get("_candidate_key")].append(traj)
        return {
            key: self._aggregate(
                per_candidate.get(key, []),
                batch,
                capture_traces=False,
                expected_meta_steps=int(env_cfg.get("max_episodes", 0)),
            )
            for key in candidates
        }

    def make_reflective_dataset(
        self, candidate: Dict[str, str], eval_batch: EvaluationBatch, components_to_update: List[str]
    ) -> Dict[str, Sequence[Dict[str, Any]]]:
        if not eval_batch.trajectories:
            return {}
        worst_task = int(np.argmin(eval_batch.scores))
        payload = eval_batch.trajectories[worst_task]
        if not payload["all_runs"]:
            return {}
        worst_run = int(np.argmin(payload["all_scores"]))
        traj = payload["all_runs"][worst_run]

        task_context = (
            "The Meta-Agent reads the transcript + reward of a tau2 customer-service episode "
            "and emits test-time guidance to help the agent score higher on the NEXT episode of "
            "the SAME task (the agent replays the task across episodes). Reward 1.0 = correct DB "
            "state + required communication; 0.0 = a required check failed. This is a multi-domain "
            "setup (airline, retail) so the meta-strategy must generalize. Below is a full meta "
            "session (each episode's transcript and the guidance the meta-agent gave) where its "
            "strategy underperformed. Propose an improved strategy_section."
        )
        return {"strategy_section": [{"Task Context": task_context, "Message History": format_meta_trajectory(traj)}]}
