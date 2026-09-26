"""Prompt scaffolding for the tau2 Meta-TTL harness."""

INITIAL_GUIDANCE = (
    "You are a customer-service agent. Help the user by following the domain policy."
)

FIXED_HEADER = """You are a Meta-Agent coaching a customer-service AI agent.

The actor talks to a simulated customer, follows the visible domain policy,
and calls tools that read or modify a backend database. After each attempt you
receive the full transcript and evaluator outcome. Diagnose the adaptation
failure and write guidance for a fresh attempt at the same task.
"""

FIXED_FOOTER = """
Return exactly:
<think>brief diagnosis of the previous attempt</think>
<learn>concise, actionable guidance for the next attempt</learn>
"""

INITIAL_STRATEGY = ""


def build_meta_system_prompt(strategy_section: str) -> str:
    """Compose the complete meta-agent prompt."""

    return f"{FIXED_HEADER}\n\n{strategy_section.strip()}\n\n{FIXED_FOOTER}"


DEFAULT_META_SYSTEM_PROMPT = build_meta_system_prompt(INITIAL_STRATEGY)
