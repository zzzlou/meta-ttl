from __future__ import annotations

import csv
import json
import os
import random
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Sequence

from meta_learner.normalizer import TaskScoreHistory
from meta_learner.reflection import Proposal, TwoStageReflector
from meta_learner.samplers import RandomTaskSampler, TaskSampler

STAR = "current"
CANDIDATE = "proposal"
STOP_FILE = "stop"


def _task_id(task: Mapping[str, Any], fallback: int) -> str:
    for key in ("uid", "task_name", "id"):
        if task.get(key):
            return str(task[key])
    return f"task_{fallback}"


@dataclass
class IterationRecord:
    iteration: int
    train_task: str
    accepted: bool
    mean_z_current: float | None = None
    mean_z_proposal: float | None = None
    raw_mean_current: float | None = None
    raw_mean_proposal: float | None = None
    val_scores_current: Dict[str, float] = field(default_factory=dict)
    val_scores_proposal: Dict[str, float] = field(default_factory=dict)
    z_current: Dict[str, float] = field(default_factory=dict)
    z_proposal: Dict[str, float] = field(default_factory=dict)
    train_score: float | None = None
    rollouts: int = 0
    rollouts_total: int = 0
    n_facts: int = 0
    facts: List[str] = field(default_factory=list)
    diagnosis: str = ""
    proposal_prompt: str = ""
    skipped_reason: str | None = None
    elapsed_sec: float = 0.0


@dataclass
class MetaOptResult:
    best_candidate: Dict[str, str]
    iterations: List[IterationRecord]
    score_history: Dict[str, List[float]]
    n_accepted: int
    total_rollouts: int = 0


class MetaPromptOptimizer:
    """Hill-climbing search over a single global meta-prompt."""

    def __init__(
        self,
        adapter: Any,
        trainset: Sequence[Mapping[str, Any]],
        valset: Sequence[Mapping[str, Any]],
        reflection_lm: Callable[..., str],
        seed_candidate: Mapping[str, str],
        component_name: str = "strategy_section",
        max_rollouts: int | None = None,
        max_iterations: int | None = None,
        run_dir: str | None = None,
        seed: int = 0,
        train_meta_env_config: Mapping[str, Any] | None = None,
        val_meta_env_config: Mapping[str, Any] | None = None,
        accept_margin: float = 0.0,
        domain_context: str = "",
        train_sampler: TaskSampler | None = None,
        skip_perfect_train_rollouts: bool = False,
        use_wandb: bool = False,
        wandb_init_kwargs: Mapping[str, Any] | None = None,
        logger: Callable[[str], None] = print,
        raise_on_exception: bool = False,
    ):
        self.adapter = adapter
        self.trainset = list(trainset)
        self.valset = list(valset)
        self.component = component_name
        self.max_rollouts = max_rollouts
        self.max_iterations = max_iterations
        self.run_dir = run_dir
        self.train_meta_env_config = dict(train_meta_env_config) if train_meta_env_config else None
        self.val_meta_env_config = dict(val_meta_env_config) if val_meta_env_config else None
        self.accept_margin = accept_margin
        self.train_sampler = train_sampler or RandomTaskSampler()
        self.skip_perfect_train_rollouts = skip_perfect_train_rollouts
        self.raise_on_exception = raise_on_exception
        self.log = logger

        if not self.trainset:
            raise ValueError("trainset is empty")
        if not self.valset:
            raise ValueError("valset is empty")
        if component_name not in seed_candidate:
            raise ValueError(f"seed_candidate has no component '{component_name}'")
        if max_rollouts is None and max_iterations is None:
            raise ValueError("give a budget: max_rollouts (preferred) and/or max_iterations")

        self.candidate: Dict[str, str] = dict(seed_candidate)
        self.history = TaskScoreHistory()
        self.records: List[IterationRecord] = []
        self.start_iteration = 0
        self.n_accepted = 0
        self.total_rollouts = 0

        self._rng = random.Random(seed)
        self._val_ids = [_task_id(t, i) for i, t in enumerate(self.valset)]
        self._pending_proposal: Proposal | None = None

        self.reflector = TwoStageReflector(
            lm=reflection_lm,
            domain_context=domain_context,
            logger=self.log,
        )

        self._wandb = None
        if use_wandb:
            import wandb

            wandb.init(**(dict(wandb_init_kwargs) if wandb_init_kwargs else {}))
            self._wandb = wandb

        if self.run_dir:
            for sub in ("", "prompts", "reflection"):
                os.makedirs(os.path.join(self.run_dir, sub), exist_ok=True)
            self._load_state()

    # ------------------------------------------------------------ sampling
    def _next_train_task(self) -> Mapping[str, Any]:
        return self.train_sampler.sample(self.trainset, self._rng)

    # ---------------------------------------------------------- evaluation
    @staticmethod
    def _rollout_cost(batch: Sequence[Mapping[str, Any]], n_candidates: int = 1) -> int:
        """TTL sessions a batch actually costs -- n_repeats expanded, per candidate.

        This is the budget unit. Counting expanded repeats keeps the configured
        budget aligned with the number of real sessions.
        """
        return n_candidates * sum(int(t.get("n_repeats", 1)) for t in batch)

    def _evaluate(self, batch, candidate, capture_traces=False, meta_env_config=None):
        kwargs = {"capture_traces": capture_traces}
        if meta_env_config is not None:
            kwargs["meta_env_config"] = meta_env_config
        result = self.adapter.evaluate(batch, candidate, **kwargs)
        self.total_rollouts += self._rollout_cost(batch)
        return result

    def _score_on_valset(self, candidates: Mapping[str, Mapping[str, str]]) -> Dict[str, Dict[str, float]]:
        """Score each candidate on every validation task.

        If the adapter exposes ``evaluate_many`` all candidates go out in a
        single parallel batch (halves wall clock when the runner has spare
        concurrency); otherwise they are evaluated one after another.
        """
        if len(candidates) > 1 and hasattr(self.adapter, "evaluate_many"):
            batches = self.adapter.evaluate_many(
                self.valset, dict(candidates), meta_env_config=self.val_meta_env_config
            )
            self.total_rollouts += self._rollout_cost(self.valset, len(candidates))
        else:
            batches = {}
            for name, cand in candidates.items():
                started = time.monotonic()
                set_label = getattr(self.adapter, "set_evaluation_label", None)
                if callable(set_label):
                    set_label(name)
                self.log(
                    f"Validation rollout [{name}] started "
                    f"({len(self.valset)} tasks)..."
                )
                try:
                    batches[name] = self._evaluate(
                        self.valset,
                        cand,
                        meta_env_config=self.val_meta_env_config,
                    )
                except Exception:
                    elapsed = time.monotonic() - started
                    self.log(
                        f"Validation rollout [{name}] failed after {elapsed:.1f}s"
                    )
                    raise
                elapsed = time.monotonic() - started
                self.log(
                    f"Validation rollout [{name}] finished in {elapsed:.1f}s"
                )
        scores: Dict[str, Dict[str, float]] = {}
        validity: Dict[str, Dict[str, bool]] = {}
        for name, batch in batches.items():
            if len(batch.scores) != len(self._val_ids):
                raise ValueError(
                    f"validation adapter returned {len(batch.scores)} scores for "
                    f"{len(self._val_ids)} tasks ({name})"
                )
            flags = getattr(batch, "task_validity", None)
            if flags is None:
                flags = [True] * len(batch.scores)
            if len(flags) != len(batch.scores):
                raise ValueError(
                    f"validation adapter returned {len(flags)} validity flags for "
                    f"{len(batch.scores)} scores ({name})"
                )
            scores[name] = {
                self._val_ids[i]: float(score)
                for i, score in enumerate(batch.scores)
            }
            validity[name] = {
                self._val_ids[i]: bool(flag)
                for i, flag in enumerate(flags)
            }

        invalid = {
            task_id: [name for name in candidates if not validity[name][task_id]]
            for task_id in self._val_ids
            if any(not validity[name][task_id] for name in candidates)
        }
        if invalid:
            details = ", ".join(
                f"{task_id} ({'/'.join(names)})"
                for task_id, names in invalid.items()
            )
            self.log(
                "Excluding validation tasks from both candidates due to invalid "
                f"evaluation: {details}"
            )
            invalid_ids = set(invalid)
            scores = {
                name: {
                    task_id: score
                    for task_id, score in candidate_scores.items()
                    if task_id not in invalid_ids
                }
                for name, candidate_scores in scores.items()
            }
        return scores

    # --------------------------------------------------------------- loop
    def run(self) -> MetaOptResult:
        it = self.start_iteration
        last_it = self.start_iteration + self.max_iterations if self.max_iterations is not None else None
        while True:
            if last_it is not None and it >= last_it:
                break
            if self.max_rollouts is not None and self.total_rollouts >= self.max_rollouts:
                self.log(f"Rollout budget spent ({self.total_rollouts}/{self.max_rollouts}); stopping.")
                break
            if self._stop_requested():
                self.log(f"Found '{STOP_FILE}' in {self.run_dir}; stopping gracefully.")
                break
            t0 = time.time()
            self.log("=" * 72)
            budget = f" | rollouts {self.total_rollouts}" + (f"/{self.max_rollouts}" if self.max_rollouts else "")
            self.log(f"Iteration {it + 1}" + (f"/{last_it}" if last_it else "") + budget)
            self._pending_proposal = None
            try:
                record = self._run_iteration(it)
            except Exception as e:  # noqa: BLE001
                self.log(f"Iteration {it + 1}: exception: {e}")
                self.log(traceback.format_exc())
                if self.raise_on_exception:
                    raise
                record = IterationRecord(
                    iteration=it + 1, train_task="?", accepted=False, skipped_reason=f"exception: {e}"
                )
            record.elapsed_sec = time.time() - t0
            record.rollouts_total = self.total_rollouts
            self.records.append(record)
            self._log_record(record)
            self._save_state(it + 1)
            self._write_artifacts(record)
            it += 1

        return MetaOptResult(
            best_candidate=dict(self.candidate),
            iterations=self.records,
            score_history=self.history.to_dict(),
            n_accepted=self.n_accepted,
            total_rollouts=self.total_rollouts,
        )

    def _stop_requested(self) -> bool:
        return bool(self.run_dir) and os.path.exists(os.path.join(self.run_dir, STOP_FILE))

    def _run_iteration(self, it: int) -> IterationRecord:
        rollouts_before = self.total_rollouts
        task = self._next_train_task()
        tid = _task_id(task, 0)
        self.log(f"Proposal task: {tid}")

        # 1-2. Full TTL session with phi* on the proposal task.
        eval_train = self._evaluate(
            [task], self.candidate, capture_traces=True, meta_env_config=self.train_meta_env_config
        )
        train_score = float(eval_train.scores[0]) if eval_train.scores else None
        self.log(f"Train score under current meta-prompt: {train_score}")

        if not eval_train.trajectories:
            return IterationRecord(
                iteration=it + 1, train_task=tid, accepted=False, train_score=train_score,
                skipped_reason="no trajectories captured",
                rollouts=self.total_rollouts - rollouts_before,
            )

        # Adapters that enable zero-shot early stopping pad an episode-0 success
        # to the fixed score horizon [1, ..., 1]. The meta-agent never acted, so
        # reflection cannot teach us anything about its guidance. Skip the
        # expensive reflection and validation stages and sample another task.
        if (
            self.skip_perfect_train_rollouts
            and train_score is not None
            and train_score >= 1.0
        ):
            self.log(
                "Proposal task succeeded zero-shot (padded perfect trajectory); "
                "skipping reflection and validation."
            )
            return IterationRecord(
                iteration=it + 1,
                train_task=tid,
                accepted=False,
                train_score=train_score,
                skipped_reason="zero-shot success (padded perfect trajectory)",
                rollouts=self.total_rollouts - rollouts_before,
            )

        # 3-4. Two-stage reflection.
        reflective = self.adapter.make_reflective_dataset(self.candidate, eval_train, [self.component])
        records = reflective.get(self.component) if reflective else None
        if not records:
            return IterationRecord(
                iteration=it + 1, train_task=tid, accepted=False, train_score=train_score,
                skipped_reason="empty reflective dataset",
                rollouts=self.total_rollouts - rollouts_before,
            )

        proposal: Proposal = self.reflector.propose(self.candidate[self.component], records)
        self._pending_proposal = proposal
        base = IterationRecord(
            iteration=it + 1, train_task=tid, accepted=False, train_score=train_score,
            n_facts=len(proposal.facts), facts=proposal.facts, diagnosis=proposal.diagnosis,
        )
        base.rollouts = self.total_rollouts - rollouts_before
        if not proposal.is_valid:
            self.log(f"Proposal dropped: {proposal.rejected_reason}")
            base.skipped_reason = proposal.rejected_reason
            return base
        if proposal.new_prompt.strip() == self.candidate[self.component].strip():
            base.skipped_reason = "proposal identical to current meta-prompt"
            return base

        new_candidate = dict(self.candidate)
        new_candidate[self.component] = proposal.new_prompt
        base.proposal_prompt = proposal.new_prompt

        # 5. Single validation stage: both meta-prompts on every validation task.
        self.log(f"Validating both meta-prompts on {len(self.valset)} validation tasks...")
        scores = self._score_on_valset({STAR: self.candidate, CANDIDATE: new_candidate})

        if not scores[STAR]:
            base.skipped_reason = "no validation tasks with valid paired evaluations"
            return base

        # 6. Compare on per-task z-scores, then fold this round into the history.
        mean_z, per_task_z = self.history.normalize(scores)
        self.history.observe_many(scores[STAR])
        self.history.observe_many(scores[CANDIDATE])

        base.val_scores_current = scores[STAR]
        base.val_scores_proposal = scores[CANDIDATE]
        base.z_current = per_task_z[STAR]
        base.z_proposal = per_task_z[CANDIDATE]
        base.mean_z_current = mean_z[STAR]
        base.mean_z_proposal = mean_z[CANDIDATE]
        base.raw_mean_current = _mean(scores[STAR].values())
        base.raw_mean_proposal = _mean(scores[CANDIDATE].values())

        accepted = mean_z[CANDIDATE] > mean_z[STAR] + self.accept_margin
        base.accepted = accepted
        base.rollouts = self.total_rollouts - rollouts_before
        if accepted:
            self.candidate = new_candidate
            self.n_accepted += 1
        return base

    # ------------------------------------------------------------- logging
    def _log_record(self, r: IterationRecord) -> None:
        """Console summary. Deliberately does NOT print what the reflection LM
        was shown -- that goes to reflection/iter_*.md."""
        if r.diagnosis:
            first_line = " ".join(r.diagnosis.split())[:200]
            self.log(f"  diagnosis: {first_line}{'...' if len(r.diagnosis) > 200 else ''}")
        if r.val_scores_current:
            self.log(f"  {'task':<28} {'current':>9} {'proposal':>9} {'z_cur':>7} {'z_prop':>7}")
            for task_id in sorted(r.val_scores_current):
                self.log(
                    f"  {task_id:<28} {r.val_scores_current[task_id]:>9.4f} "
                    f"{r.val_scores_proposal.get(task_id, float('nan')):>9.4f} "
                    f"{r.z_current.get(task_id, 0.0):>+7.3f} {r.z_proposal.get(task_id, 0.0):>+7.3f}"
                )
        if r.skipped_reason:
            self.log(f"Iteration {r.iteration}: skipped ({r.skipped_reason}) [{r.elapsed_sec:.0f}s]")
        else:
            verdict = "ACCEPTED -- meta-prompt updated" if r.accepted else "rejected"
            self.log(
                f"Iteration {r.iteration}: mean-z current={r.mean_z_current:+.4f} "
                f"proposal={r.mean_z_proposal:+.4f} | raw mean current={r.raw_mean_current:.4f} "
                f"proposal={r.raw_mean_proposal:.4f} -> {verdict} "
                f"[{r.elapsed_sec:.0f}s, {r.rollouts} rollouts, {r.rollouts_total} total]"
            )
        if self._wandb is not None:
            metrics = {
                "iteration": r.iteration,
                "accepted": int(r.accepted),
                "n_accepted": self.n_accepted,
                "train_score": r.train_score,
                "mean_z_current": r.mean_z_current,
                "mean_z_proposal": r.mean_z_proposal,
                "raw_mean_current": r.raw_mean_current,
                "raw_mean_proposal": r.raw_mean_proposal,
                "n_facts": r.n_facts,
                "rollouts": r.rollouts,
                "rollouts_total": r.rollouts_total,
                "prompt_chars": len(self.candidate[self.component]),
                "skipped": int(bool(r.skipped_reason)),
                "elapsed_sec": r.elapsed_sec,
            }
            for task_id, score in r.val_scores_current.items():
                metrics[f"val_raw/current/{task_id}"] = score
            for task_id, score in r.val_scores_proposal.items():
                metrics[f"val_raw/proposal/{task_id}"] = score
            self._wandb.log({k: v for k, v in metrics.items() if v is not None}, step=r.iteration)

    # ----------------------------------------------------------- persistence
    def _save_state(self, next_iteration: int) -> None:
        if not self.run_dir:
            return
        state = {
            "next_iteration": next_iteration,
            "candidate": self.candidate,
            "component": self.component,
            "score_history": self.history.to_dict(),
            "n_accepted": self.n_accepted,
            "total_rollouts": self.total_rollouts,
            "val_task_ids": self._val_ids,
        }
        with open(os.path.join(self.run_dir, "meta_state.json"), "w") as f:
            json.dump(state, f, indent=2)
        with open(os.path.join(self.run_dir, "best_prompt.txt"), "w") as f:
            f.write(self.candidate[self.component])
        with open(os.path.join(self.run_dir, "iterations.jsonl"), "a") as f:
            f.write(json.dumps(asdict(self.records[-1]), ensure_ascii=False) + "\n")

    def _write_artifacts(self, r: IterationRecord) -> None:
        """Write the detailed per-iteration log: everything the reflection LM saw
        and returned, the proposed prompt, and the per-task validation scores."""
        if not self.run_dir:
            return
        tag = f"iter_{r.iteration:04d}"
        p = self._pending_proposal

        if p is not None:
            sections = [
                f"# Iteration {r.iteration}",
                f"Proposal task: `{r.train_task}` | train score: {r.train_score}",
                f"Verdict: {'ACCEPTED' if r.accepted else (r.skipped_reason or 'rejected')}",
                "## Session shown to the reflection LM\n```\n" + p.session + "\n```",
                "## Stage 1 prompt (fact attribution)\n```\n" + p.stage1_prompt + "\n```",
                "## Stage 1 raw output\n```\n" + p.stage1_raw + "\n```",
                "## Stage 2 system prompt (meta-strategy abstraction)\n```\n"
                + p.stage2_system_prompt + "\n```",
                "## Stage 2 user prompt (iteration data)\n```\n" + p.stage2_prompt + "\n```",
                "## Stage 2 raw output\n```\n" + p.stage2_raw + "\n```",
                "## Proposed meta-prompt\n```\n" + p.new_prompt + "\n```",
            ]
            with open(os.path.join(self.run_dir, "reflection", f"{tag}.md"), "w") as f:
                f.write("\n\n".join(sections))

        if r.proposal_prompt:
            with open(os.path.join(self.run_dir, "prompts", f"{tag}_proposal.txt"), "w") as f:
                f.write(r.proposal_prompt)
            if r.accepted:
                with open(os.path.join(self.run_dir, "prompts", f"{tag}_accepted.txt"), "w") as f:
                    f.write(r.proposal_prompt)

        if r.val_scores_current:
            path = os.path.join(self.run_dir, "val_scores.csv")
            new_file = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["iteration", "candidate", "task", "raw_score", "z_score", "accepted"])
                for name, raw, z in ((STAR, r.val_scores_current, r.z_current),
                                     (CANDIDATE, r.val_scores_proposal, r.z_proposal)):
                    for task_id in sorted(raw):
                        w.writerow([r.iteration, name, task_id, f"{raw[task_id]:.6f}",
                                    f"{z.get(task_id, 0.0):.6f}", int(r.accepted)])

    def _load_state(self) -> None:
        path = os.path.join(self.run_dir, "meta_state.json")
        if not os.path.exists(path):
            return
        with open(path) as f:
            state = json.load(f)
        if state.get("val_task_ids") and state["val_task_ids"] != self._val_ids:
            self.log("Validation set changed since the saved run; ignoring saved state.")
            return
        self.candidate = dict(state["candidate"])
        self.history = TaskScoreHistory.from_dict(state.get("score_history", {}))
        self.n_accepted = state.get("n_accepted", 0)
        self.total_rollouts = state.get("total_rollouts", 0)
        self.start_iteration = state.get("next_iteration", 0)
        # Restore from the task IDs that were *actually* proposed. This matters
        # when a resumed run switches to a filtered sampler: blindly consuming
        # ``start_iteration`` random draws from the new pool would discard
        # unrelated eligible tasks and would recover the wrong last domain.
        sampled_task_ids = []
        iterations_path = os.path.join(self.run_dir, "iterations.jsonl")
        if os.path.exists(iterations_path):
            with open(iterations_path) as f:
                for line in f:
                    try:
                        record = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    task_id = record.get("train_task")
                    if task_id:
                        sampled_task_ids.append(str(task_id))
        sampled_task_ids = sampled_task_ids[: self.start_iteration]

        restore_sampler = getattr(self.train_sampler, "restore", None)
        if callable(restore_sampler) and len(sampled_task_ids) == self.start_iteration:
            restore_sampler(self.trainset, self._rng, sampled_task_ids)
            self.log(
                f"Restored proposal sampler from {len(sampled_task_ids)} actual "
                "prior task(s)"
            )
        else:
            # Backward-compatible fallback for stateless/legacy samplers or
            # checkpoints without a complete iterations.jsonl.
            for _ in range(self.start_iteration):
                self._next_train_task()
        self.log(f"Resumed from {path} at iteration {self.start_iteration}")


def _mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None
