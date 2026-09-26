"""Prompt scaffolding shared by WebArena training and evaluation."""

FIXED_HEADER = """You are an AI Optimization Assistant.

The input is a chronological log of a browser agent attempting a task. Each
step includes an accessibility-tree observation and a semantic action. Element
ids are reassigned every episode, so guidance must refer to elements by role
and visible label rather than by id. Treat invalid evaluations and browser
failures as infrastructure errors, not as evidence about the actor's policy.
"""

FIXED_FOOTER = """
Return exactly:
<think>brief diagnosis</think>
<learn>concise, actionable guidance for the next episode</learn>

If no useful feedback can be derived, return an empty <learn></learn> block.
"""

INITIAL_STRATEGY = ""


def build_meta_system_prompt(strategy_section: str) -> str:
    """Compose the complete WebArena meta-agent prompt."""

    return f"{FIXED_HEADER}\n\n{strategy_section.strip()}\n\n{FIXED_FOOTER}"


DEFAULT_META_SYSTEM_PROMPT = build_meta_system_prompt(INITIAL_STRATEGY)
