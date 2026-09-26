"""Metrics and reporting for the tau2 Meta-TTL harness.

Ported from ``jericho_agent.eval_utils`` and adapted to tau2:
* the per-episode "score" is the tau2 reward in [0, 1] (max score is always 1.0);
* trajectories are grouped by ``domain`` -> ``task_id`` (instead of game -> seed),
  with one list entry per repeat ("run").

The trajectory reconstruction matches the runner/agent contract: a learning
curve is ``[episode_0_baseline] + [step.reward for step in steps]`` where the
baseline comes from ``steps[0].info['raw_info']['score']`` (set by the meta-env's
``reset``) and each ``step.reward`` is that episode's tau2 reward.
"""

from __future__ import annotations

import argparse
import collections
import os

import numpy as np

from metattl_core.agents.agent import Step, Trajectory

MAX_SCORE = 1.0  # tau2 reward is normalised to [0, 1]


def get_max_score(domain: str | None = None) -> float:
    return MAX_SCORE


def calculate_w_auc(scores, max_score: float = MAX_SCORE) -> float:
    """Time-weighted AUC of a learning curve (later episodes weighted more)."""
    if not scores:
        return 0.0
    K = len(scores)
    weights = np.arange(1, K + 1)
    weighted_sum = float(np.sum(weights * np.array(scores, dtype=float)))
    max_weighted_sum = float(np.sum(weights * max_score))
    return weighted_sum / max_weighted_sum if max_weighted_sum > 0 else 0.0


def trajectory_curve(traj) -> list:
    """Reconstruct one learning curve ``[ep0, ep1, ...]`` from a Trajectory.

    Proposal rollouts may opt into episode-0-only early stopping.  In that one
    case the unexecuted suffix is scored as successful, without fabricating
    trajectory steps that could later be shown to the reflection model.
    """
    if hasattr(traj, "ep0_score"):
        ep0 = float(traj.ep0_score)
    elif traj.steps:
        try:
            ep0 = float(traj.steps[0].info["raw_info"]["score"])
        except (KeyError, TypeError):
            ep0 = 0.0
    else:
        ep0 = 0.0

    curve = [ep0] + [float(s.reward or 0.0) for s in traj.steps]
    if getattr(traj, "early_stopped_on_initial_success", False) and ep0 >= 1.0:
        try:
            planned_horizon = int(traj.planned_score_horizon)
        except (AttributeError, TypeError, ValueError):
            planned_horizon = len(curve)
        if planned_horizon > len(curve):
            curve.extend([1.0] * (planned_horizon - len(curve)))
    return curve


def trajectory_w_auc(traj, max_score: float = MAX_SCORE) -> float:
    """Time-weighted AUC for one outer-loop rollout."""
    return calculate_w_auc(trajectory_curve(traj), max_score)


def format_meta_trajectory(traj) -> str:
    """Render a meta-TTL trajectory as raw per-episode logs + meta feedback.

    Mirrors ``jericho_agent.utils.format_meta_trajectory``: the meta-agent's
    ``full_history`` alternates user messages (each episode's transcript/outcome,
    the observation it read) and assistant messages (the guidance it produced),
    so we label them ``[EPISODE i LOG]`` / ``[META-AGENT FEEDBACK (After Episode i)]``
    and append the reward trend used by the reflective dataset.
    """
    report = "=== HISTORY FOR TASK ===\n"
    episode_idx = 0
    for msg in (traj.full_history or []):
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            report += f"\n[EPISODE {episode_idx} LOG]\n{content.strip()}\n"
        elif role == "assistant":
            report += f"\n[META-AGENT FEEDBACK (After Episode {episode_idx})]\n{content}\n"
            episode_idx += 1
        # system message (the meta system prompt) is intentionally skipped
    report += "\n" + "=" * 40 + "\n"
    curve = trajectory_curve(traj)
    report += "Reward Trend: " + " -> ".join(f"{s:.2f}" for s in curve) + "\n"
    report += f"Max Possible Reward: {MAX_SCORE}\n" + "=" * 40 + "\n"
    return report


def extract_score_trajectories(results):
    """Return ``dict[domain][task_id] = list[list[float]]`` (one list per run)."""
    hierarchical = collections.defaultdict(lambda: collections.defaultdict(list))
    for traj in results:
        if not traj.steps and not hasattr(traj, "ep0_score"):
            continue
        task = traj.task or {}
        domain = task.get("domain", "unknown")
        task_id = str(task.get("task_id", "0"))
        hierarchical[domain][task_id].append(trajectory_curve(traj))
    return hierarchical


def include_missing_tasks_as_zero(results, expected_tasks, score_horizon: int):
    """Fill worker-dropped evaluation tasks with all-zero trajectories.

    ``SimpleRunnerMP`` intentionally keeps its shared behavior: a failed worker
    returns no trajectory.  The tau2 *evaluation/reporting* layer owns the fixed
    denominator, so it compares submitted task UIDs with returned task UIDs and
    synthesizes zeros only for the missing evaluation rows.
    """
    horizon = max(1, int(score_horizon))

    def task_key(task, fallback_index=None):
        task = task or {}
        uid = task.get("uid")
        if uid is not None:
            return ("uid", str(uid))
        return (
            "fields",
            str(task.get("domain", "unknown")),
            str(task.get("task_id", fallback_index)),
            str(task.get("run_id", 0)),
        )

    returned_counts = collections.Counter(
        task_key(getattr(traj, "task", None)) for traj in results
    )
    completed = list(results)

    for index, task in enumerate(expected_tasks):
        key = task_key(task, index)
        if returned_counts[key] > 0:
            returned_counts[key] -= 1
            continue

        error_text = "worker returned no trajectory"
        invalid_info = {
            "score": 0.0,
            "termination_reason": "WORKER_ERROR",
            "evaluation_valid": False,
            "worker_error": error_text,
        }
        traj = Trajectory(task=dict(task), reward=0.0)
        traj.ep0_score = 0.0
        traj.ep0_info = {
            **invalid_info,
            "initial_score": 0.0,
            "raw_info": dict(invalid_info),
        }
        traj.planned_score_horizon = horizon
        traj.early_stopped_on_initial_success = False
        traj.worker_failed = True
        traj.error = error_text

        for episode_index in range(1, horizon):
            step_info = {**invalid_info, "episode_index": episode_index}
            if episode_index == 1:
                step_info["raw_info"] = dict(invalid_info)
            traj.steps.append(
                Step(
                    reward=0.0,
                    done=episode_index == horizon - 1,
                    info=step_info,
                )
            )

        traj.full_history = [
            {
                "role": "user",
                "content": (
                    "=== TASK WORKER FAILED ===\n"
                    f"Recorded by tau2 evaluation as {horizon} zero-score episode(s).\n"
                    f"Reason: {error_text}"
                ),
            }
        ]
        completed.append(traj)

    completed.sort(key=lambda traj: str((traj.task or {}).get("uid", "")))
    return completed


def report_worker_failures(results) -> dict[str, int]:
    """Print failed workers that are retained as all-zero trajectories.

    Returns per-domain failure counts for inclusion in each report header.
    """
    failures_by_domain = collections.Counter()
    failures = []
    for traj in results:
        error = getattr(traj, "error", None)
        if not getattr(traj, "worker_failed", False) and not error:
            continue
        task = traj.task or {}
        domain = str(task.get("domain", "unknown"))
        uid = task.get("uid", task.get("task_id", "unknown"))
        failures_by_domain[domain] += 1
        failures.append((uid, trajectory_curve(traj), error or "unknown worker error"))

    if failures:
        print(
            f"\n⚠️ WORKER FAILURES: {len(failures)} task(s); each is retained "
            "in the denominator as a full-horizon zero trajectory."
        )
        for uid, curve, error in failures:
            print(f"   - {uid}: {curve} | {error}")
    return dict(failures_by_domain)


def report_hierarchical_text(data_map, metadata):
    """Print a per-task / per-domain learning-curve report for one domain."""
    domain = list(data_map.keys())[0]
    tasks_data = data_map[domain]
    sorted_tasks = sorted(tasks_data.keys(), key=lambda x: (len(x), x))
    max_score = get_max_score(domain)

    print("\n" + "=" * 100)
    print(
        f"📊 TAU2 REPORT | Domain: {domain.upper()} | Tasks: {len(sorted_tasks)} | Max: {max_score}"
    )
    print(
        f"META: {metadata.get('meta_model')} | ACTOR: {metadata.get('actor_model')} "
        f"| STEPS: {metadata.get('steps')} | PROMPT: {metadata.get('prompt_tag')}"
    )
    worker_failure_count = int(
        (metadata.get("worker_failures_by_domain") or {}).get(domain, 0)
    )
    if worker_failure_count:
        print(
            f"WORKER FAILURES: {worker_failure_count} "
            "(included in Tasks and metrics as all-zero trajectories)"
        )
    print("=" * 100)
    print(
        f"{'Task':<10} {'Run':<6} {'Trajectory':<34} {'W-AUC':<10} {'Avg':<10} {'Final':<8} {'Best':<8}"
    )
    print("-" * 100)

    g_wauc, g_avg, g_final, g_best = [], [], [], []
    for task_id in sorted_tasks:
        runs = tasks_data[task_id]
        t_wauc, t_avg, t_final, t_best = [], [], [], []
        for run_idx, traj in enumerate(runs):
            w_auc = calculate_w_auc(traj, max_score)
            avg = float(np.mean(traj))
            final = float(traj[-1])
            best = float(max(traj))
            traj_str = str([round(s, 2) for s in traj])
            if len(traj_str) > 34:
                traj_str = traj_str[:31] + "..."
            print(
                f"{task_id:<10} {run_idx:<6} {traj_str:<34} {w_auc:<10.4f} "
                f"{avg:<10.4f} {final:<8.3f} {best:<8.3f}"
            )
            for acc, val in ((t_wauc, w_auc), (t_avg, avg), (t_final, final), (t_best, best)):
                acc.append(val)
        print(
            f"{task_id:<10} {'AVG':<6} {'.':<34} {np.mean(t_wauc):<10.4f} "
            f"{np.mean(t_avg):<10.4f} {np.mean(t_final):<8.3f} {np.mean(t_best):<8.3f}"
        )
        print("-" * 100)
        g_wauc.extend(t_wauc); g_avg.extend(t_avg); g_final.extend(t_final); g_best.extend(t_best)

    if g_wauc:
        print(
            f"{'ALL':<10} {'GLOBAL':<6} {'=':<34} {np.mean(g_wauc):<10.4f} "
            f"{np.mean(g_avg):<10.4f} {np.mean(g_final):<8.3f} {np.mean(g_best):<8.3f}"
        )
    print("=" * 100 + "\n")


def summarize(data_map):
    """Return a flat dict of headline metrics across all domains/tasks."""
    out = {}
    all_wauc, all_final, all_init = [], [], []
    for domain, tasks_data in data_map.items():
        d_wauc, d_final, d_init = [], [], []
        for task_id, runs in tasks_data.items():
            for traj in runs:
                d_wauc.append(calculate_w_auc(traj))
                d_final.append(float(traj[-1]))
                d_init.append(float(traj[0]))
        out[domain] = {
            "w_auc": float(np.mean(d_wauc)) if d_wauc else 0.0,
            "final_reward": float(np.mean(d_final)) if d_final else 0.0,
            "initial_reward": float(np.mean(d_init)) if d_init else 0.0,
            "n_runs": len(d_wauc),
        }
        all_wauc.extend(d_wauc); all_final.extend(d_final); all_init.extend(d_init)
    out["__overall__"] = {
        "w_auc": float(np.mean(all_wauc)) if all_wauc else 0.0,
        "final_reward": float(np.mean(all_final)) if all_final else 0.0,
        "initial_reward": float(np.mean(all_init)) if all_init else 0.0,
        "n_runs": len(all_wauc),
    }
    return out


def plot_learning_curve_internal(data_map, metadata, save_dir="results/plots"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domain = list(data_map.keys())[0]
    tasks_data = data_map[domain]
    all_runs = []
    for runs in tasks_data.values():
        all_runs.extend(runs)
    if not all_runs:
        return

    try:
        data_np = np.array(all_runs, dtype=float)
    except ValueError:
        min_len = min(len(r) for r in all_runs)
        data_np = np.array([r[:min_len] for r in all_runs], dtype=float)

    means = np.mean(data_np, axis=0)
    sems = np.std(data_np, axis=0) / np.sqrt(len(all_runs))
    x_axis = range(len(means))

    plt.figure(figsize=(10, 6))
    label = f"{str(metadata.get('meta_model','')).split('/')[-1]} (Prompt: {metadata.get('prompt_tag')})"
    plt.plot(x_axis, means, marker="o", linewidth=2, label=label)
    plt.fill_between(x_axis, means - sems, means + sems, alpha=0.2)
    plt.title(
        f"{domain.upper()} Learning Curve\n"
        f"Meta: {metadata.get('meta_model')} | Actor: {metadata.get('actor_model')}"
    )
    plt.xlabel("Meta Episodes (0=Baseline)")
    plt.ylabel("Reward")
    plt.ylim(-0.02, 1.02)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    os.makedirs(save_dir, exist_ok=True)
    m = str(metadata.get("meta_model", "m")).split("/")[-1]
    a = str(metadata.get("actor_model", "a")).split("/")[-1]
    fname = f"{domain}_{m}_{a}_{metadata.get('prompt_tag')}_{metadata.get('steps')}steps.png"
    path = os.path.join(save_dir, fname)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"🖼️  Plot saved: {path}")


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")
