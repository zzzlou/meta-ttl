import datetime
import os
import pickle
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
from meta_learner.base_adapter import BaseAdapter, EvaluationBatch

from jericho_agent.evaluate import run_evaluation_batch
from jericho_agent.prompts import FIXED_FOOTER, FIXED_HEADER
from jericho_agent.utils import calculate_time_weighted_auc, format_meta_trajectory

DETECTIVE_MAX_SCORE = 360
ZORK1_MAX_SCORE = 350
TEMPLE_MAX_SCORE = 35

DEFAULT_META_ENV_CONFIG = {
    "max_episodes": 1,   # 1 meta-guidance round (-> 2 game episodes: 1 initial + 1 guided)
    "env_step_limit": 30,
    "initial_prompt": "You are a helpful game player. Explore systematically."  # actor prompt before test-time learning
}

DEFAULT_ACTOR_CONFIG = {
    "llm_model": "google/gemini-3-flash-preview",
    "llm_temperature": 0.5,
    "max_memory": 5
}


class JerichoAdapter(BaseAdapter):
    def __init__(
        self,
        meta_model_name: str,
        api_config: Dict[str, str],
        max_concurrent: int = 32,
        save_base_dir: str = "outputs",
        meta_api_config: Dict[str, str] = None,
        meta_env_config: Dict[str, Any] = None,
        actor_config: Dict[str, Any] = None,
        save_pickles: bool = False,
        meta_reasoning_effort: str = None,
    ):
        """
        Args:
        """
        self.meta_model_name = meta_model_name
        self.api_config = api_config
        self.meta_api_config = meta_api_config
        self.max_concurrent = max_concurrent
        self.meta_env_config = dict(meta_env_config or DEFAULT_META_ENV_CONFIG)
        self.actor_config = dict(actor_config or DEFAULT_ACTOR_CONFIG)
        self.save_pickles = save_pickles
        self.meta_reasoning_effort = meta_reasoning_effort
        tz_cn = datetime.timezone(datetime.timedelta(hours=8))
        timestamp = datetime.datetime.now(tz_cn).strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(save_base_dir, f"jericho_meta_{timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)
        print(f"📂 All trajectories will be saved to: {self.save_dir}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def build_full_prompt(self, candidate: Mapping[str, str]) -> str:
        strategy_part = candidate.get("strategy_section", "")
        return f"{FIXED_HEADER}\n\n{strategy_part}\n\n{FIXED_FOOTER}"

    def _meta_llm_config(self) -> Dict[str, Any]:
        cfg = {
            "model": self.meta_model_name,
        }
        if self.meta_api_config:
            cfg["base_url"] = self.meta_api_config.get("base_url")
            cfg["api_key"] = self.meta_api_config.get("api_key", "EMPTY")
        if self.meta_reasoning_effort is not None:
            cfg["reasoning_effort"] = self.meta_reasoning_effort
        return cfg

    def _expand_tasks(
        self,
        batch: List[Dict],
        candidates: Mapping[str, Mapping[str, str]],
        inject_prompt: bool,
    ) -> List[Dict]:
        """Expand (task x n_repeats x candidate) into the flat list the runner takes."""
        expanded = []
        for cand_key, candidate in candidates.items():
            prompt = self.build_full_prompt(candidate)
            for i, task in enumerate(batch):
                repeats = task.get("n_repeats", 1)
                for r in range(repeats):
                    t = task.copy()
                    t["_original_index"] = i
                    t["run_id"] = r
                    t["_cand_key"] = cand_key
                    t["uid"] = f"{task.get('uid', i)}_{cand_key}_r{r}"
                    if inject_prompt:
                        t["_agent_args_override"] = {"system_prompt": prompt}
                    expanded.append(t)
        return expanded

    def _run(self, expanded_tasks: List[Dict], meta_system_prompt: str, meta_env_config: Dict[str, Any]):
        return run_evaluation_batch(
            tasks=expanded_tasks,
            meta_llm_config=self._meta_llm_config(),
            meta_system_prompt=meta_system_prompt,
            api_config=self.api_config,
            meta_env_config=meta_env_config,
            actor_config=self.actor_config,
            max_concurrent=self.max_concurrent,
        )

    def _aggregate(self, raw_results, batch: List[Dict], capture_traces: bool) -> EvaluationBatch:
        """Group runs back per original task and average their scores."""
        grouped = defaultdict(list)
        for traj in raw_results:
            orig_idx = traj.task.get("_original_index")
            if orig_idx is not None:
                grouped[orig_idx].append(traj)

        aggregated_scores = []
        aggregated_outputs = []
        all_trajectories_payload = []
        batch_ts = datetime.datetime.now().strftime("%H%M%S%f")

        for i in range(len(batch)):
            trajs = grouped[i]
            task_label = str(
                batch[i].get("uid") or batch[i].get("task_name") or batch[i].get("id") or f"task_{i}"
            )
            expected_repeats = int(batch[i].get("n_repeats", 1))

            if not trajs:
                print(
                    f"  Repeat scores | candidate=unknown | task={task_label} | "
                    f"successful=0/{expected_repeats} | scores=[] | mean=0.000000"
                )
                aggregated_scores.append(0.0)
                aggregated_outputs.append(0.0)
                if capture_traces:
                    all_trajectories_payload.append([])
                continue

            single_run_scores = [calculate_time_weighted_auc(traj) for traj in trajs]

            if self.save_pickles:
                for traj, score in zip(trajs, single_run_scores):
                    try:
                        run_id = traj.task.get("run_id", 0)
                        filename = f"score_{score:.4f}_task_{i}_run_{run_id}_{batch_ts}.pkl"
                        with open(os.path.join(self.save_dir, filename), "wb") as f:
                            pickle.dump(traj, f)
                    except Exception as e:
                        print(f"⚠️ Failed to save pickle: {e}")

            avg_score = float(np.mean(single_run_scores))
            candidate_label = str(trajs[0].task.get("_cand_key", "unknown"))
            scored_runs = sorted(
                ((traj.task.get("run_id", 0), score) for traj, score in zip(trajs, single_run_scores)),
                key=lambda item: item[0],
            )
            score_list = ", ".join(f"r{run_id}={score:.6f}" for run_id, score in scored_runs)
            print(
                f"  Repeat scores | candidate={candidate_label} | task={task_label} | "
                f"successful={len(trajs)}/{expected_repeats} | {score_list} | mean={avg_score:.6f}"
            )
            aggregated_scores.append(avg_score)
            aggregated_outputs.append(avg_score)

            if capture_traces:
                all_trajectories_payload.append({
                    "all_runs": trajs,
                    "all_scores": single_run_scores,
                    "avg_score": avg_score,
                    "n_repeats": len(trajs),
                })

        return EvaluationBatch(
            outputs=aggregated_outputs,
            scores=aggregated_scores,
            trajectories=all_trajectories_payload if capture_traces else None,
        )

    # ------------------------------------------------------------------
    # Adapter interface
    # ------------------------------------------------------------------

    def evaluate(
        self,
        batch: List[Dict],
        candidate: Dict[str, str],
        capture_traces: bool = False,
        meta_env_config: Dict[str, Any] = None,
    ) -> EvaluationBatch:
        env_cfg = dict(meta_env_config) if meta_env_config else self.meta_env_config
        expanded = self._expand_tasks(batch, {"c0": candidate}, inject_prompt=False)
        try:
            raw_results = self._run(expanded, self.build_full_prompt(candidate), env_cfg)
        except Exception as e:
            print(f"Exec Error: {e}")
            fallback_scores = [0.0] * len(batch)
            return EvaluationBatch(outputs=fallback_scores, scores=fallback_scores, trajectories=None)
        return self._aggregate(raw_results, batch, capture_traces)

    def evaluate_many(
        self,
        batch: List[Dict],
        candidates: Mapping[str, Dict[str, str]],
        meta_env_config: Dict[str, Any] = None,
    ) -> Dict[str, EvaluationBatch]:
        """Evaluate several meta-prompts on the same batch in ONE parallel sweep.

        The meta-loop optimiser scores the incumbent and the proposal on every
        validation task each iteration; submitting them together keeps the wall
        clock at one sweep whenever the runner has spare concurrency.
        """
        env_cfg = dict(meta_env_config) if meta_env_config else self.meta_env_config
        expanded = self._expand_tasks(batch, candidates, inject_prompt=True)
        first_prompt = self.build_full_prompt(next(iter(candidates.values())))
        try:
            raw_results = self._run(expanded, first_prompt, env_cfg)
        except Exception as e:
            print(f"Exec Error: {e}")
            fallback = [0.0] * len(batch)
            return {
                key: EvaluationBatch(outputs=fallback, scores=fallback, trajectories=None)
                for key in candidates
            }

        per_candidate = defaultdict(list)
        for traj in raw_results:
            per_candidate[traj.task.get("_cand_key")].append(traj)
        return {
            key: self._aggregate(per_candidate.get(key, []), batch, capture_traces=False)
            for key in candidates
        }

    def make_reflective_dataset(
        self,
        candidate: Dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: List[str],
    ) -> Dict[str, Sequence[Dict[str, Any]]]:

        if not eval_batch.trajectories:
            return {}

        task_avg_scores = eval_batch.scores
        task_payloads = eval_batch.trajectories
        reflection_records = []

        worst_task_idx = int(np.argmin(task_avg_scores))
        worst_payload = task_payloads[worst_task_idx]
        if not worst_payload:
            return {}

        all_run_scores = worst_payload["all_scores"]
        all_runs = worst_payload["all_runs"]

        worst_run_idx = int(np.argmin(all_run_scores))
        worst_traj = all_runs[worst_run_idx]

        log_str = format_meta_trajectory(worst_traj)

        task_context = (
            "The Meta-Agent's job is to read game logs from an Actor Agent and provide Test-time guidance to help the Actor Agent get a higher score in the next episode. The Actor agent interacts with the game for multiple episodes per task. This is a multi-game training setup where the specific game varies across different Tasks."
        )
        reflection_records.append({
            "Task Context": task_context,
            "Message History": log_str,
        })

        return {"strategy_section": reflection_records}
