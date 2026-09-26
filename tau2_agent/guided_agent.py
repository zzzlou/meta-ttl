"""Guidance-injecting tau2 agent.

The whole meta/test-time-learning machinery operates through a single lever: a
free-text *guidance* string that the meta-agent (or a baseline learner) produces
between episodes. Rather than reimplement tau2's tool-calling agent, we subclass
the benchmark's own ``LLMAgent`` and splice the guidance into its system prompt,
right after the domain ``<policy>``. tau2 keeps doing the (well-tuned) structured
tool-calling; we only steer it.

Because tau2 builds the agent from a *registry* (by name, inside
``build_orchestrator``), and the guidance changes every episode, we keep the
current guidance in a module-level slot and set it immediately before launching
each episode. This is safe: each task runs in its own spawned worker process and
its episodes run strictly sequentially, so there is never concurrent access to
the slot within a process.
"""

from __future__ import annotations

from typing import List, Optional

from tau2.agent.llm_agent import LLMAgent
from tau2.environment.tool import Tool
from tau2.registry import registry

GUIDED_AGENT_NAME = "llm_agent_guided"

# Module-level guidance slot (see module docstring for why this is safe).
_GUIDANCE = {"text": ""}

GUIDANCE_TEMPLATE = """
<guidance>
The following guidance was distilled from previous attempts at this kind of task.
Treat it as helpful advice to improve your success rate. If anything in this
guidance ever conflicts with the <policy> above, the <policy> always wins.
{guidance}
</guidance>
""".strip()


def set_guidance(text: Optional[str]) -> None:
    """Set the guidance used by the next-built GuidedLLMAgent in this process."""
    _GUIDANCE["text"] = (text or "").strip()


def get_guidance() -> str:
    return _GUIDANCE["text"]


class GuidedLLMAgent(LLMAgent):
    """tau2 LLMAgent whose system prompt carries an extra <guidance> block."""

    @property
    def system_prompt(self) -> str:
        base = super().system_prompt
        guidance = get_guidance()
        if not guidance:
            return base
        return base + "\n" + GUIDANCE_TEMPLATE.format(guidance=guidance)


def _guided_factory(
    tools: List[Tool],
    domain_policy: str,
    llm: Optional[str] = None,
    llm_args: Optional[dict] = None,
    task=None,
    **kwargs,
) -> GuidedLLMAgent:
    # build_agent calls the factory with tools/domain_policy/llm/llm_args/task/
    # audio_native_config/audio_taps_dir. We only need the first four.
    return GuidedLLMAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=llm,
        llm_args=llm_args,
    )


_registered = False


def ensure_registered() -> str:
    """Idempotently register the guided agent factory in tau2's registry.

    Returns the registered agent name so callers can wire it into a RunConfig.
    """
    global _registered
    if not _registered and registry.get_agent_factory(GUIDED_AGENT_NAME) is None:
        registry.register_agent_factory(_guided_factory, GUIDED_AGENT_NAME)
    _registered = True
    return GUIDED_AGENT_NAME
