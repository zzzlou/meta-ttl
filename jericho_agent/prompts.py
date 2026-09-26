"""Prompt scaffolding shared by Jericho training and evaluation."""

FIXED_HEADER = """You are an AI Optimization Assistant.

The input is a chronological log of a parser-based interactive-fiction
episode. Each step contains the observation, action, immediate reward, and
cumulative reward. Diagnose how the actor can improve on its next attempt.
"""

FIXED_FOOTER = """
Return exactly:
<think>brief diagnosis</think>
<learn>concise, actionable guidance for the next episode</learn>

If no useful feedback can be derived, return an empty <learn></learn> block.
"""

# The outer loop learns the transferable strategy between this fixed I/O
# contract. Starting empty avoids seeding it with task-specific knowledge.
INITIAL_STRATEGY = ""


def build_meta_system_prompt(strategy_section: str) -> str:
    """Compose a complete meta-agent prompt from its trainable strategy."""

    return f"{FIXED_HEADER}\n\n{strategy_section.strip()}\n\n{FIXED_FOOTER}"


DEFAULT_META_SYSTEM_PROMPT = build_meta_system_prompt(INITIAL_STRATEGY)
