"""Meta-TTL outer-loop adapter for WebArena."""

import os
import datetime
import hashlib
import pickle
import shutil
import subprocess
import numpy as np
from typing import List, Dict, Any, Sequence
from collections import defaultdict

from meta_learner.base_adapter import BaseAdapter, EvaluationBatch
from webarena.prompts import FIXED_FOOTER, FIXED_HEADER

import sys
from webarena.evaluate_webarena import run_evaluation_batch

from webarena.utils import (
    calculate_binary_auc,
    format_meta_trajectory_webarena,
    webarena_trajectory_evaluation_is_valid,
    webarena_trajectory_is_usable,
)

# ---------------------------------------------------------------------------
# Default configs (override via constructor args or task-level fields)
# ---------------------------------------------------------------------------

DEFAULT_META_ENV_CONFIG = {
    "max_episodes": 4,
    "env_step_limit": 15,
    "initial_prompt": "You are a helpful web agent. Complete the task carefully.",
}

DEFAULT_ACTOR_CONFIG = {
    "llm_model": "google/gemini-3-flash-preview",
    "llm_temperature": 0.5,
    "max_memory": 0,
}

class WebArenaAdapter(BaseAdapter):
    """Adapter between WebArena rollouts and the Meta-TTL outer loop.

    The optimizer calls:
      1. evaluate(batch, candidate) -> EvaluationBatch
      2. make_reflective_dataset(candidate, eval_batch, components) -> records

    Args:
        meta_model_name: Model used as the meta-agent (e.g. 'gpt-4o').
        api_config: {'base_url': ..., 'api_key': ...}
        max_concurrent: Max parallel site-group workers in WebArenaRunnerMP.
        save_base_dir: Directory for saving trajectory pickles.
        meta_env_config: Override for DEFAULT_META_ENV_CONFIG.
        actor_config: Override for DEFAULT_ACTOR_CONFIG.
        reset_after_val: Run the global WebArena reset after each validation batch.
    """

    def __init__(
        self,
        meta_model_name: str,
        api_config: Dict[str, str],
        max_concurrent: int = 4,
        save_base_dir: str = "outputs",
        meta_env_config: Dict = None,
        actor_config: Dict = None,
        max_reflect_tasks: int = 1,
        reset_after_val: bool = False,
    ):
        self.meta_model_name = meta_model_name
        self.api_config = api_config
        self.max_concurrent = max_concurrent
        self.meta_env_config = meta_env_config or DEFAULT_META_ENV_CONFIG.copy()
        self.actor_config = actor_config or DEFAULT_ACTOR_CONFIG.copy()
        self.max_reflect_tasks = max_reflect_tasks
        self.reset_after_val = reset_after_val
        self._batch_counter = 0
        self._next_evaluation_label = None

        tz_cn = datetime.timezone(datetime.timedelta(hours=8))
        timestamp = datetime.datetime.now(tz_cn).strftime("%Y%m%d_%H%M%S")
        # Task subprocesses chdir into webarena/.  An absolute path keeps their
        # logs beside the adapter's pickles instead of creating a second,
        # hidden webarena/results/... tree.
        self.save_dir = os.path.abspath(
            os.path.join(save_base_dir, f"webarena_meta_{timestamp}")
        )
        self.task_log_root = os.path.join(self.save_dir, "task_logs")
        self.error_log_root = os.path.join(self.save_dir, "error_logs")
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.task_log_root, exist_ok=True)
        os.makedirs(self.error_log_root, exist_ok=True)
        print(f"Trajectories will be saved to: {self.save_dir}")
        print(f"Per-task logs will be saved to: {self.task_log_root}")
        print(f"Invalid-task logs will be copied to: {self.error_log_root}")

    # ------------------------------------------------------------------
    # Adapter interface — evaluate()
    # ------------------------------------------------------------------

    def build_full_prompt(self, candidate: Dict[str, str]) -> str:
        strategy_part = candidate.get("strategy_section", "")
        return (
            f"{FIXED_HEADER}\n\n"
            f"{strategy_part}\n\n"
            f"{FIXED_FOOTER}"
        )

    def set_evaluation_label(self, label: str) -> None:
        """Label the next validation batch for human-readable log paths."""
        self._next_evaluation_label = str(label)

    def evaluate(
        self,
        batch: List[Dict],
        candidate: Dict[str, str],
        capture_traces: bool = False,
        meta_env_config: Dict = None,
    ) -> EvaluationBatch:
        """Run all tasks and return scores.

        batch: list of task dicts, each with 'task_name' (e.g. 'webarena.42').
               Optionally include 'n_repeats' to run a task multiple times.
        candidate: dict with key 'strategy_section' — the optimisable prompt part.
        meta_env_config: optional per-call override of the meta-loop config, e.g.
               fewer episodes during validation than during the proposal rollout.
        """
        is_val_batch = bool(batch) and all(
            task.get("split") == "val" for task in batch
        )
        self._batch_counter += 1
        split_name = "val" if is_val_batch else "train"
        evaluation_label = self._next_evaluation_label if is_val_batch else None
        self._next_evaluation_label = None
        prompt_hash = hashlib.sha256(
            candidate.get("strategy_section", "").encode("utf-8")
        ).hexdigest()[:8]
        label_part = f"_{evaluation_label}" if evaluation_label else ""
        batch_tag = (
            f"batch_{self._batch_counter:04d}_{split_name}{label_part}_{prompt_hash}"
        )
        task_log_dir = os.path.join(self.task_log_root, batch_tag)
        error_log_dir = os.path.join(self.error_log_root, batch_tag)
        os.makedirs(task_log_dir, exist_ok=True)
        print(f"[WebArena Logs] {batch_tag}: {task_log_dir}", flush=True)
        try:
            return self._evaluate_batch(
                batch,
                candidate,
                capture_traces=capture_traces,
                meta_env_config=meta_env_config,
                task_log_dir=task_log_dir,
                error_log_dir=error_log_dir,
            )
        finally:
            if self.reset_after_val and is_val_batch:
                self._reset_webarena()

    def _reset_webarena(self) -> None:
        """Run the global reset synchronously, streaming output to our log."""
        reset_script = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "webarena", "reset_webarena.py")
        )
        print(
            "\n[WebArena Reset] Validation evaluation finished; "
            "resetting all sites before continuing.",
            flush=True,
        )
        # Do not capture stdout/stderr: the reset script inherits the training
        # process streams, so its progress is visible in the meta-training log.
        completed = subprocess.run(
            [sys.executable, "-u", reset_script],
            check=False,
            timeout=660,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"WebArena reset failed with exit code {completed.returncode}"
            )
        print("[WebArena Reset] Validation reset completed.\n", flush=True)

    def _evaluate_batch(
        self,
        batch: List[Dict],
        candidate: Dict[str, str],
        capture_traces: bool = False,
        meta_env_config: Dict = None,
        task_log_dir: str = None,
        error_log_dir: str = None,
    ) -> EvaluationBatch:
        full_meta_prompt = self.build_full_prompt(candidate)
        env_cfg = dict(meta_env_config) if meta_env_config else self.meta_env_config

        # Expand tasks by n_repeats
        expanded_tasks = []
        for i, task in enumerate(batch):
            repeats = task.get('n_repeats', 1)
            for r in range(repeats):
                t_copy = task.copy()
                t_copy['_original_index'] = i
                t_copy['run_id'] = r
                t_copy['uid'] = f"{task.get('task_name', i)}_r{r}"
                expanded_tasks.append(t_copy)

        meta_llm_config = {
            "model": self.meta_model_name,
            "temperature": 0.7,
        }

        try:
            raw_results = run_evaluation_batch(
                tasks=expanded_tasks,
                meta_llm_config=meta_llm_config,
                meta_system_prompt=full_meta_prompt,
                api_config=self.api_config,
                meta_env_config=env_cfg,
                actor_config=self.actor_config,
                max_concurrent=self.max_concurrent,
                task_log_dir=task_log_dir,
            )
        except Exception as e:
            print(f"Evaluation error: {e}")
            if task_log_dir and error_log_dir and os.path.isdir(task_log_dir):
                shutil.copytree(task_log_dir, error_log_dir, dirs_exist_ok=True)
            fallback = [0.0] * len(batch)
            result = EvaluationBatch(outputs=fallback, scores=fallback, trajectories=None)
            result.task_validity = [False] * len(batch)
            return result

        # Group results by original task index
        grouped = defaultdict(list)
        for traj in raw_results:
            orig_idx = traj.task.get('_original_index')
            if orig_idx is not None:
                grouped[orig_idx].append(traj)

        aggregated_scores = []
        aggregated_outputs = []
        aggregated_validity = []
        all_trajectories_payload = []
        batch_ts = datetime.datetime.now().strftime("%H%M%S%f")

        for i in range(len(batch)):
            trajs = grouped[i]
            if not trajs:
                aggregated_scores.append(0.0)
                aggregated_outputs.append(0.0)
                aggregated_validity.append(False)
                self._archive_invalid_task_logs(
                    batch[i], [], task_log_dir, error_log_dir
                )
                if capture_traces:
                    all_trajectories_payload.append([])
                continue

            single_run_scores = [calculate_binary_auc(t) for t in trajs]
            expected_repeats = int(batch[i].get("n_repeats", 1))
            task_is_valid = (
                len(trajs) == expected_repeats
                and all(webarena_trajectory_evaluation_is_valid(t) for t in trajs)
            )
            aggregated_validity.append(task_is_valid)
            if not task_is_valid:
                self._archive_invalid_task_logs(
                    batch[i], trajs, task_log_dir, error_log_dir
                )

            # Optionally save pickles
            for traj, score in zip(trajs, single_run_scores):
                try:
                    run_id = traj.task.get('run_id')
                    filename = f"score_{score:.4f}_task_{i}_run_{run_id}_{batch_ts}.pkl"
                    save_path = os.path.join(self.save_dir, filename)
                    with open(save_path, "wb") as f:
                        pickle.dump(traj, f)
                except Exception as e:
                    print(f"Failed to save pickle: {e}")

            avg_score = float(np.mean(single_run_scores))
            aggregated_scores.append(avg_score)
            aggregated_outputs.append(avg_score)

            if capture_traces:
                all_trajectories_payload.append({
                    "all_runs": trajs,
                    "all_scores": single_run_scores,
                    "avg_score": avg_score,
                    "n_repeats": len(trajs),
                })

        result = EvaluationBatch(
            outputs=aggregated_outputs,
            scores=aggregated_scores,
            trajectories=all_trajectories_payload if capture_traces else None,
        )
        # The aligned validity mask lets the optimizer exclude infrastructure
        # failures from both sides of a paired candidate comparison.
        result.task_validity = aggregated_validity
        return result

    @staticmethod
    def _archive_invalid_task_logs(
        task: Dict,
        trajectories: Sequence,
        task_log_dir: str,
        error_log_dir: str,
    ) -> None:
        """Copy an invalid task's full subprocess logs into error_logs."""
        if not error_log_dir:
            return

        os.makedirs(error_log_dir, exist_ok=True)
        task_id = task.get("task_id", "unknown")
        copied = 0
        errors = []
        for trajectory in trajectories:
            if webarena_trajectory_evaluation_is_valid(trajectory):
                continue
            trajectory_task = getattr(trajectory, "task", {}) or {}
            run_id = trajectory_task.get("run_id", 0)
            filename = f"task_{task_id}_r{run_id}.log"
            source = os.path.join(task_log_dir, filename) if task_log_dir else ""
            if source and os.path.isfile(source):
                shutil.copy2(source, os.path.join(error_log_dir, filename))
                copied += 1
            errors.append(
                str(getattr(trajectory, "error", "") or "invalid episode evaluation")
            )

        if not errors:
            errors.append("missing task result")
        summary_path = os.path.join(error_log_dir, f"task_{task_id}_error.txt")
        with open(summary_path, "w", encoding="utf-8") as handle:
            handle.write(f"task: {task.get('task_name', task_id)}\n")
            handle.write(f"reason: {'; '.join(errors)}\n")
            handle.write(f"full_logs_copied: {copied}\n")

    # ------------------------------------------------------------------
    # Adapter interface — make_reflective_dataset()
    # ------------------------------------------------------------------

    def make_reflective_dataset(
        self,
        candidate: Dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: List[str],
    ) -> Dict[str, Sequence[Dict[str, Any]]]:
        """Build reflection records from the worst-performing run per task."""

        if not eval_batch.trajectories:
            return {}

        task_payloads = eval_batch.trajectories

        # Step 1: Find worst run per task
        worst_per_task = []
        for task_idx, payload in enumerate(task_payloads):
            if not payload:
                continue

            all_run_scores = payload["all_scores"]
            all_runs = payload["all_runs"]

            sorted_run_idxs = np.argsort(all_run_scores)  # ascending: worst first
            worst_traj = None
            worst_score = float('inf')
            fallback_traj = None
            fallback_score = float('inf')
            for idx in sorted_run_idxs:
                cand = all_runs[idx]
                if not (hasattr(cand, 'full_history') and cand.full_history):
                    continue
                # A run whose every episode died of a browser crash or an
                # evaluator crash scored 0 for reasons that have nothing to do
                # with the agent's behaviour. Reflecting on it teaches the
                # meta-agent from a failure that never happened, so prefer the
                # next-worst run that actually ran.
                if not webarena_trajectory_is_usable(cand):
                    if fallback_traj is None:
                        fallback_traj = cand
                        fallback_score = all_run_scores[idx]
                    continue
                worst_traj = cand
                worst_score = all_run_scores[idx]
                break

            if worst_traj is None and fallback_traj is not None:
                print("[reflect] every run for this task ended in an infrastructure "
                      "error; skipping it rather than reflecting on it.")

            if worst_traj is not None:
                worst_per_task.append((worst_score, task_idx, worst_traj))

        # Step 2: Sort by worst run score (ascending) and take N worst tasks
        worst_per_task.sort(key=lambda x: x[0])
        selected = worst_per_task[:self.max_reflect_tasks]

        all_logs_str = ""
        for _, task_idx, worst_traj in selected:
            task_name = worst_traj.task.get('task_name', f"Task_{task_idx}")
            log_str = format_meta_trajectory_webarena(worst_traj)
            all_logs_str += f"=== Logs for Task: {task_name} ===\n"
            all_logs_str += log_str + "\n\n"

        if not all_logs_str.strip():
            return {}  # No usable traces: skip this proposal iteration.

        task_context = (
            "The Meta-Agent's job is to read web-agent trajectories and provide "
            "test-time guidance to help the agent succeed in the next episode. "
            "The agent interacts with a web browser to complete tasks across "
            "multiple episodes per task."
        )
        record = {
            "Task Context": task_context,
            "Message History": all_logs_str.strip(),
        }
        print(record)

        return {"strategy_section": [record]}
