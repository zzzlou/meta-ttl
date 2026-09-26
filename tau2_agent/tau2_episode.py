"""Run one full tau2 episode with injected guidance.

This is the single rollout primitive the whole harness is built on. One call =
one complete customer-service conversation (agent <-> user-simulator <->
environment), driven entirely by tau2's own orchestrator and scored by tau2's
own evaluator. We only inject the meta-guidance into the agent's system prompt
(see ``guided_agent``) and read back the reward + a rendered transcript.

The transcript string is what the meta-agent / baseline learners observe between
episodes, so it is formatted to be human/LLM-readable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from tau2.data_model.simulation import SimulationRun, TextRunConfig
from tau2.data_model.tasks import Task
from tau2.evaluator.evaluator import EvaluationType
from tau2.run import get_tasks, run_single_task

from tau2_agent.guided_agent import GUIDED_AGENT_NAME, ensure_registered, set_guidance

# tau2's train/test ids are subsets of each domain's "base" split, so loading
# base once per domain gives us every task we ever need to look up by id.
_TASK_CACHE: Dict[str, Dict[str, Task]] = {}


def get_task(domain: str, task_id: str) -> Task:
    """Return the tau2 Task object for (domain, task_id), cached per process."""
    domain = str(domain)
    task_id = str(task_id)
    if domain not in _TASK_CACHE:
        tasks = get_tasks(task_set_name=domain, task_split_name="base")
        _TASK_CACHE[domain] = {str(t.id): t for t in tasks}
    by_id = _TASK_CACHE[domain]
    if task_id not in by_id:
        raise KeyError(
            f"Task id {task_id!r} not found in domain {domain!r} "
            f"(base split has {len(by_id)} tasks)."
        )
    return by_id[task_id]


def list_split_task_ids(domain: str, split: str) -> List[str]:
    """Return the ordered task ids for a domain's named split (e.g. 'train')."""
    tasks = get_tasks(task_set_name=domain, task_split_name=split)
    return [str(t.id) for t in tasks]


def apply_api_config(llm_args: Optional[dict], api_config: Optional[dict]) -> dict:
    """Merge OpenAI-compatible routing (e.g. OpenRouter) into litellm llm_args.

    tau2 forwards ``llm_args`` straight to ``litellm.completion``, so passing
    ``api_base`` / ``api_key`` / ``custom_llm_provider`` here lets us reuse the
    exact OpenRouter model names used elsewhere in the project without touching
    environment variables.
    """
    merged = dict(llm_args or {})
    if api_config:
        base_url = api_config.get("base_url")
        api_key = api_config.get("api_key")
        if base_url:
            merged.setdefault("api_base", base_url)
            # Treat the endpoint as an OpenAI-compatible server (OpenRouter,
            # vLLM, ...) so model names pass through verbatim.
            merged.setdefault("custom_llm_provider", "openai")
        if api_key:
            merged.setdefault("api_key", api_key)
    return merged


@dataclass
class EpisodeResult:
    reward: float
    transcript: str
    termination_reason: str
    sim_run: SimulationRun
    partial_action_reward: Optional[dict] = None
    reward_breakdown: Optional[dict] = None
    info: Dict[str, Any] = field(default_factory=dict)


def _render_message(msg: Any) -> Optional[str]:
    role = getattr(msg, "role", "?")
    content = getattr(msg, "content", None)
    tool_calls = getattr(msg, "tool_calls", None)
    requestor = getattr(msg, "requestor", None)

    lines: List[str] = []
    if role == "assistant":
        header = "AGENT"
    elif role == "user":
        header = "USER"
    elif role == "tool":
        header = f"TOOL_RESULT(for {requestor})" if requestor else "TOOL_RESULT"
    elif role == "system":
        return None  # the policy/guidance prompt is not useful in the transcript
    else:
        header = str(role).upper()

    if content:
        lines.append(f"[{header}]: {content}")
    if tool_calls:
        for tc in tool_calls:
            name = getattr(tc, "name", "?")
            args = getattr(tc, "arguments", {})
            who = getattr(tc, "requestor", "assistant")
            tag = "AGENT_TOOL_CALL" if who == "assistant" else "USER_TOOL_CALL"
            lines.append(f"[{tag}]: {name}({args})")
    if not lines and role == "tool":
        lines.append(f"[{header}]: (no output)")
    return "\n".join(lines) if lines else None


def render_transcript(sim: SimulationRun) -> str:
    """Render a SimulationRun into a readable transcript + reward summary."""
    buf: List[str] = []
    messages = sim.messages or []
    for msg in messages:
        rendered = _render_message(msg)
        if rendered:
            buf.append(rendered)

    ri = sim.reward_info
    buf.append("\n--- OUTCOME ---")
    buf.append(f"[TERMINATION]: {sim.termination_reason}")
    if ri is not None:
        buf.append(f"[REWARD]: {ri.reward}")
        if ri.reward_breakdown:
            breakdown = {str(k): v for k, v in ri.reward_breakdown.items()}
            buf.append(f"[REWARD_BREAKDOWN]: {breakdown}")
        if ri.db_check is not None:
            buf.append(
                f"[DB_CHECK]: match={ri.db_check.db_match} reward={ri.db_check.db_reward}"
            )
        par = ri.partial_action_reward
        if par:
            buf.append(f"[ACTION_CHECKS]: {par}")
        if ri.communicate_checks:
            comm = [
                f"{c.info!r}->{c.met}" for c in ri.communicate_checks
            ]
            buf.append(f"[COMMUNICATE_CHECKS]: {comm}")
    return "\n".join(buf)


def run_episode(
    domain: str,
    task: Task,
    guidance: str,
    *,
    llm_agent: str,
    llm_args_agent: dict,
    llm_user: str,
    llm_args_user: dict,
    max_steps: int,
    seed: int,
    max_errors: int = 10,
    evaluation_type: EvaluationType = EvaluationType.ALL,
    solo_mode: bool = False,
) -> EpisodeResult:
    """Run one full tau2 episode with the given guidance and return the result."""
    agent_name = ensure_registered()
    set_guidance(guidance or "")

    # tau2's internal NL-assertion judge call carries no credentials; point it at
    # OpenRouter (most retail tasks have NL_ASSERTION in their reward_basis).
    import os as _os

    from tau2_agent.llm_setup import configure_tau2_internal_llms

    configure_tau2_internal_llms(
        api_base=llm_args_agent.get("api_base"),
        api_key=llm_args_agent.get("api_key"),
        nl_model=_os.environ.get("TAU2_NL_ASSERTION_MODEL", "openai/gpt-5.4-nano"),
    )

    config = TextRunConfig(
        domain=str(domain),
        agent=agent_name,
        llm_agent=llm_agent,
        llm_args_agent=dict(llm_args_agent),
        user="dummy_user" if solo_mode else "user_simulator",
        llm_user=llm_user,
        llm_args_user=dict(llm_args_user),
        max_steps=max_steps,
        max_errors=max_errors,
        seed=seed,
        log_level="ERROR",
    )

    sim = run_single_task(config, task, seed=seed, evaluation_type=evaluation_type)

    ri = sim.reward_info
    reward = float(ri.reward) if ri is not None and ri.reward is not None else 0.0
    return EpisodeResult(
        reward=reward,
        transcript=render_transcript(sim),
        termination_reason=str(sim.termination_reason),
        sim_run=sim,
        partial_action_reward=(ri.partial_action_reward if ri is not None else None),
        reward_breakdown=(
            {str(k): v for k, v in ri.reward_breakdown.items()}
            if ri is not None and ri.reward_breakdown
            else None
        ),
        info={
            "agent_cost": sim.agent_cost,
            "user_cost": sim.user_cost,
            "seed": seed,
            # A numeric zero is a legitimate task verdict, whereas a missing
            # RewardInfo means that tau2 never produced an evaluation.  Keep
            # the distinction so paired meta-prompt validation can void the
            # task instead of treating an evaluator failure as score 0.
            "evaluation_valid": ri is not None and ri.reward is not None,
        },
    )
