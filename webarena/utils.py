import io
import re
from typing import List
import numpy as np


def extract_scores_from_webarena_trajectory(trajectory) -> List[float]:
    """Get list of scores [ep0_score, ep1_score, ...] from a WebArena trajectory.

    ep0 comes from trajectory.ep0_score (set by runner after reset),
    falling back to raw_info in the first step for old pkl files.
    ep1+ come from step.reward set by the runner after each env.step().

    A success makes the task absorbing: if execution stopped early, the
    unexecuted suffix is padded with 1.0 up to planned_score_horizon.  Padding
    happens only in score extraction; no fake Steps or episode logs are added.
    """
    scores = []
    # 1. Baseline (Ep0) score
    if hasattr(trajectory, 'ep0_score'):
        scores.append(float(trajectory.ep0_score))
    elif trajectory.steps:
        try:
            scores.append(float(trajectory.steps[0].info['raw_info']['score']))
        except (KeyError, TypeError, IndexError):
            scores.append(0.0)
    else:
        scores.append(0.0)

    # 2. Subsequent episode scores (Ep1..N)
    for step in trajectory.steps:
        scores.append(float(step.reward))

    # 3. Fixed-horizon padding after a real early success.  Older trajectories
    # do not carry these attributes and retain their original behaviour.
    if getattr(trajectory, 'early_stopped_on_success', False) and scores:
        try:
            planned_horizon = int(getattr(trajectory, 'planned_score_horizon'))
        except (AttributeError, TypeError, ValueError):
            planned_horizon = len(scores)
        if scores[-1] >= 1.0 and planned_horizon > len(scores):
            scores.extend([1.0] * (planned_horizon - len(scores)))
    return scores


# Episodes that ended this way tell us nothing about the agent's behaviour --
# the browser or the evaluator broke, not the policy.
INFRA_TERMINATION_REASONS = frozenset({"ACTOR_OR_ENV_ERROR", "EVALUATOR_ERROR"})


def _episode_infos(trajectory) -> List[dict]:
    """All per-episode info dicts on a trajectory, episode 0 first."""
    infos = []
    for step in getattr(trajectory, "steps", []) or []:
        info = getattr(step, "info", None)
        if isinstance(info, dict):
            # Episode 0's info is nested under raw_info on the first step.
            raw = info.get("raw_info")
            if isinstance(raw, dict):
                infos.append(raw)
            infos.append(info)
    return infos


def webarena_trajectory_is_usable(trajectory) -> bool:
    """True if at least one episode produced a trustworthy verdict.

    A trajectory whose every episode died of an infrastructure error is still
    worth keeping for diagnosis, but must not be handed to the reflection LM as
    the "worst behaviour" to learn from -- there is no behaviour in it.
    """
    infos = _episode_infos(trajectory)
    if not infos:
        # No structured info (e.g. older pickles): assume usable rather than
        # silently discarding every trajectory.
        return True
    saw_reason = False
    for info in infos:
        reason = info.get("termination_reason")
        if reason is None:
            continue
        saw_reason = True
        if reason not in INFRA_TERMINATION_REASONS:
            return True
    return not saw_reason


def webarena_trajectory_evaluation_is_valid(trajectory) -> bool:
    """True only when every episode in a validation rollout was evaluated.

    Unlike ``webarena_trajectory_is_usable``, which only asks whether a trace
    contains anything useful for reflection, validation must be strict: one
    subprocess/actor/evaluator failure invalidates the task score for this
    candidate comparison.
    """
    if getattr(trajectory, "error", None):
        return False

    infos = _episode_infos(trajectory)
    if not infos:
        # A zero-shot success stops before trajectory.steps is populated.  Its
        # episode-0 verdict is nevertheless valid and its score is deliberately
        # padded to the fixed horizon by extract_scores_from_webarena_trajectory.
        return bool(
            getattr(trajectory, "early_stopped_on_success", False)
            and getattr(trajectory, "early_stop_episode", None) == 0
            and float(getattr(trajectory, "ep0_score", 0.0)) >= 1.0
        )
    return all(
        bool(info.get("evaluation_valid", False))
        and info.get("termination_reason") not in INFRA_TERMINATION_REASONS
        for info in infos
    )


def calculate_binary_auc(trajectory) -> float:
    """Weighted AUC for WebArena (max_score=1).

    Formula: sum(w_i * s_i) / sum(w_i) where w_i = i+1.
    Same as _calculate_w_auc() in evaluate_webarena.py.
    """
    scores = extract_scores_from_webarena_trajectory(trajectory)
    if not scores:
        return 0.0
    K = len(scores)
    weights = np.arange(1, K + 1)
    return float(np.sum(weights * np.array(scores)) / np.sum(weights))


def format_actor_episode_log(
    agent,
    episode_idx,
    guiding_prompt,
    score,
    success,
    max_obs_chars=None,
    actor_or_env_error="",
    adaptation_log="",
    use_runtime_summaries=False,
) -> str:
    """Render one actor episode as the trajectory log its reader consumes.

    Single source of truth for this format. WebArenaMetaEnv feeds it to the
    meta-agent/reflection LM; the online-adaptation baselines feed it to their
    adaptation LLM. They used to be two copies that drifted apart, which
    quietly gave one side of the comparison more information than the other.

    `agent` is a BrowserGymMemoryAgent after run_single_episode() has enriched
    it (final_obs, final_terminated, eval_* fields). When
    `use_runtime_summaries` is true, each step uses the exact cached summary
    generated during acting; the post-action FINAL_OBS remains raw because the
    actor never generated a summary for that state.
    """
    buf = io.StringIO()
    buf.write(f"Episode: {episode_idx}\n")
    buf.write(f"Guiding Prompt: {guiding_prompt}\n")
    if use_runtime_summaries:
        buf.write("Observation Mode: runtime step summaries "
                  "(FINAL_OBS remains raw)\n")
    buf.write("--- START GAME ---\n")

    history = getattr(agent, "game_history", None) if agent is not None else None
    done = False

    if history:
        task_goal = history[0].get("task_goal", "")
        if task_goal:
            buf.write(f"Task Goal: {task_goal}\n")

        prev_obs = None
        for step, entry in enumerate(history):
            runtime_summary = entry.get("summary", "") or ""
            if use_runtime_summaries and runtime_summary:
                obs = runtime_summary
                obs_label = "OBS_SUMMARY"
            else:
                obs = entry.get("state", "") or ""
                obs_label = "OBS"
            raw_action = entry.get("action", "")
            semantic_action = entry.get("action_semantic") or raw_action

            current_obs_str = obs.strip()
            if prev_obs and current_obs_str == prev_obs:
                display_obs = "(Same as previous step)"
            else:
                display_obs = current_obs_str
                if max_obs_chars and len(display_obs) > max_obs_chars:
                    display_obs = display_obs[:max_obs_chars] + "\n... [truncated]"
            prev_obs = current_obs_str

            buf.write(f"\n[STEP {step}]\n[{obs_label}]: {display_obs}\n")
            # Semantic first: BIDs are re-assigned every episode, so raw bid
            # actions do not generalise across attempts. Raw is kept because
            # "clicked a bid that was not in the tree" is itself a signal.
            buf.write(f"[ACTION]: {semantic_action}")
            if raw_action and raw_action != semantic_action:
                buf.write(f"   [raw: {raw_action}]")
            buf.write("\n")

            # The error of this action is not visible anywhere in the next
            # observation -- the AX tree never contains "bid 481 not found".
            if entry.get("action_error"):
                buf.write(f"[ACTION_ERROR]: {entry['action_error']}\n")
            if entry.get("action_generation_error"):
                buf.write(f"[ACTION_GENERATION_ERROR]: {entry['action_generation_error']}\n")

        # Final observation: post-last-action state (aligned with Jericho)
        final_obs_text = (getattr(agent, "final_obs", "") or "").strip()
        done = bool(getattr(agent, "final_terminated", False))
        if max_obs_chars and len(final_obs_text) > max_obs_chars:
            final_obs_text = final_obs_text[:max_obs_chars] + "\n... [truncated]"
        buf.write(f"\n[FINAL_OBS]: {final_obs_text}\n")
        if done:
            buf.write(f"\nGame finished at step {len(history) - 1}. Final score: {score}\n")
        else:
            buf.write(f"\nStep limit reached. Final score: {score}\n")
    else:
        buf.write("\nNo game history available (Agent failed or not returned).\n")

    # Episode evaluation block.
    # Only the *sanitised* reason goes in here. The raw evaluator rationale
    # quotes the reference answer (autoeval feeds it the ground truth), and this
    # log is read by the next meta-agent round and by the reflection LM -- a
    # meta-agent that sees the gold answer can just copy it. The raw reason is
    # written to evaluation_debug.json instead.
    evaluation_valid = bool(getattr(agent, "evaluation_valid", False)) if agent else False
    evaluator_type = getattr(agent, "evaluator_type", "unknown") if agent else "unknown"
    public_reason = getattr(agent, "eval_public_reason", "") if agent else ""
    eval_error = getattr(agent, "eval_error", "") if agent else ""

    buf.write("\n[EPISODE_EVALUATION]\n")
    buf.write(f"evaluation_valid: {str(evaluation_valid).lower()}\n")
    buf.write(f"evaluator_type: {evaluator_type}\n")
    buf.write(f"success: {str(bool(success)).lower()}\n")
    buf.write(f"score: {score}\n")
    if public_reason:
        buf.write(f"reason: {public_reason}\n")
    if actor_or_env_error:
        buf.write("note: the episode was cut short by an infrastructure error, "
                  "not by the agent's choices\n")
    elif eval_error:
        buf.write("note: the outcome of this episode could not be verified\n")

    if adaptation_log:
        buf.write("\n--- ADAPTATION LOG ---\n")
        buf.write(adaptation_log)
        buf.write("\n")

    return buf.getvalue()


def format_meta_trajectory_webarena(trajectory) -> str:
    """Format a WebArena meta-agent trajectory for the reflection LM.

    Mirrors format_meta_trajectory() from jericho_agent/utils.py.
    Iterates trajectory.full_history where:
      - 'user' messages -> [EPISODE N LOG]
      - 'assistant' messages -> [META-AGENT FEEDBACK (After Episode N)]
    """
    history_report = ""
    history_report += "=== HISTORY FOR TASK ===\n"
    episode_idx = 0

    for msg in trajectory.full_history:
        role = msg['role']
        content = msg['content']

        if role == 'user':
            history_report += f"\n[EPISODE {episode_idx} LOG]\n"
            clean_content = content.replace("Result: ", "")
            # # Strip TTL wrapper prefixes
            # clean_content = clean_content.replace("Here is the trajectory of the first task attempt:\n", "")
            # clean_content = re.sub(r"Here is the result of the next task attempt \(Round \d+\):\n", "", clean_content)
            # Strip TTL wrapper suffixes
            clean_content = clean_content.replace("Please reflect on it and give a feedback on how to improve.", "")
            clean_content = clean_content.replace("Please continue to reflect and provide updated feedback.", "")
            clean_content = clean_content.strip()
            history_report += f"{clean_content}\n"

        elif role == 'assistant':
            history_report += f"\n[META-AGENT FEEDBACK (After Episode {episode_idx})]\n"
            history_report += f"{content}\n"
            episode_idx += 1

    history_report += "\n" + "=" * 40 + "\n"

    # Score analysis
    scores = extract_scores_from_webarena_trajectory(trajectory)
    score_trend = " -> ".join([str(int(s)) for s in scores])
    history_report += f"Score Trend: {score_trend}"
    if getattr(trajectory, 'early_stopped_on_success', False):
        stop_ep = getattr(trajectory, 'early_stop_episode', '?')
        history_report += (
            f" (early stop after episode {stop_ep}; later 1s are score-only padding)"
        )
    history_report += "\n"
    history_report += f"Max Possible Score: 1\n"
    history_report += "=" * 40 + "\n"

    return history_report
