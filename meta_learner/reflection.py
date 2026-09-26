from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, List, Mapping, Sequence

# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

TTL_LOOP_EXPLAINER = """A test-time-learning (TTL) session: an ACTOR agent attempts the
same task for several episodes. After each episode a META agent reads the episode
log and writes guidance, and that guidance *replaces* the actor's instructions for
the next episode. The actor starts every episode fresh, so that guidance is the
only thing carried from one episode to the next. The META agent is itself driven by a meta-prompt, and that
meta-prompt is what we are optimising. The same meta-prompt is reused on related but different tasks,
and therefore should capture meta strategies rather than task-specific knowledge."""


FACT_ATTRIBUTION_PROMPT = """You are auditing one test-time-learning session.

{domain_context}

{loop_explainer}

## Session
{session}

## Your job
Name every piece of TASK-SPECIFIC knowledge that shows up in this session --
knowledge that is only true of this particular task instance and that would be
useless, or actively misleading, on a different task. Typical examples: map
layouts and room names, item/character names, puzzle solutions, winning action
sequences, which action scored points, URLs, element ids, product or account
names, exact UI labels, and any "do X then Y" recipe tied to this task.

Output a single block and nothing else:

<facts>
- one short statement per piece of task-specific knowledge, quoting the concrete
  names, commands or labels it involves
</facts>"""


META_STRATEGY_SYSTEM_PROMPT = """You are improving the meta-prompt of a META agent in a test-time-learning loop.

{domain_context}

{loop_explainer}

The meta-prompt is a *meta-level* object that should transfer to unseen tasks:
it says how to diagnose a log and how to write guidance. It must never say what
the answer to a particular task is.

# Your job
1. Diagnose the meta-level ADAPTATION failure, not the task failure. The question is not
   "which move was wrong", it is "why did the guidance the META agent wrote fail
   to make the ACTOR better in the next episode?".
2. Rewrite the meta-prompt so it would have produced better guidance here without including any task-specific knowledge.
   Keep the parts that already work, change what your diagnosis implicates.
   State rules so their trigger is something the meta agent can actually see in any log. Be concise and straight to the point, do not get the meta-prompt overly verbose. (No more than 350 lines)
3. Do not prescribe the META agent's output format; focus on the meta strategy only.

Output format: a diagnosis block, then the full new meta-prompt inside a fenced
code block:

<diagnosis>
your reasoning about the adaptation failure
</diagnosis>

```
the complete new meta-prompt
```"""


META_STRATEGY_USER_PROMPT = """## Current meta-prompt
```
{current_prompt}
```

## One session produced by the current meta-prompt
{session}

## Task-specific knowledge: keep ALL of this out of the meta-prompt
The following was extracted from the session above. It is true only of this one
task. DO NOT include this, or anything equivalent, in the meta-prompt you write.

{facts_block}

Now output:

<diagnosis>
your reasoning about the adaptation failure
</diagnosis>

```
the complete new meta-prompt
```"""


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------

def extract_tag(text: str, tag: str) -> str:
    """Return the content of the last <tag>...</tag> block, or ''."""
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", text or "", flags=re.DOTALL)
    return matches[-1].strip() if matches else ""


def parse_bullet_list(block: str) -> List[str]:
    items = []
    for line in (block or "").splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*•]\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line).strip()
        if line:
            items.append(line)
    return items


def extract_fenced_block(text: str) -> str:
    """Return the content of the largest fenced code block, else the raw text.

    <diagnosis> is stripped first so a fenced block quoted inside the reasoning
    cannot be mistaken for the proposed prompt.
    """
    body = re.sub(r"<diagnosis>.*?</diagnosis>", "", text or "", flags=re.DOTALL).strip()
    blocks = re.findall(r"```[^\n]*\n(.*?)```", body, flags=re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    # Unterminated fence, e.g. the model ran out of tokens.
    m = re.search(r"```[^\n]*\n(.*)", body, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return body.strip()


def render_records(records: Sequence[Mapping[str, Any]]) -> str:
    """Render an adapter's reflective records into the text the LM reads."""
    chunks = []
    for i, record in enumerate(records):
        parts = [f"### Session {i + 1}"] if len(records) > 1 else []
        for key, value in record.items():
            parts.append(f"**{key}**\n{str(value).strip()}")
        chunks.append("\n\n".join(parts))
    return "\n\n".join(chunks).strip()


# --------------------------------------------------------------------------
# Reflector
# --------------------------------------------------------------------------

@dataclass
class Proposal:
    new_prompt: str
    facts: List[str] = field(default_factory=list)
    diagnosis: str = ""
    rejected_reason: str | None = None
    # Full LM traffic, kept for the on-disk reflection log (never printed).
    session: str = ""
    stage1_prompt: str = ""
    stage1_raw: str = ""
    stage2_system_prompt: str = ""
    stage2_prompt: str = ""
    stage2_raw: str = ""

    @property
    def is_valid(self) -> bool:
        return self.rejected_reason is None and bool(self.new_prompt.strip())


class TwoStageReflector:
    """Fact attribution -> meta-strategy abstraction."""

    def __init__(
        self,
        lm: Callable[..., str],
        domain_context: str = "",
        logger: Callable[[str], None] = print,
    ):
        self.lm = lm
        self.domain_context = domain_context.strip()
        self.log = logger

    # -------------------------------------------------------------- stage 1
    def attribute_facts(self, session: str) -> tuple[List[str], str, str]:
        prompt = FACT_ATTRIBUTION_PROMPT.format(
            domain_context=self.domain_context,
            loop_explainer=TTL_LOOP_EXPLAINER,
            session=session,
        )
        raw = self.lm(prompt) or ""
        return parse_bullet_list(extract_tag(raw, "facts")), prompt, raw

    # -------------------------------------------------------------- stage 2
    def abstract_strategy(
        self,
        current_prompt: str,
        session: str,
        facts: Sequence[str],
    ) -> tuple[str, str, str, str, str]:
        facts_block = "\n".join(f"- {f}" for f in facts) if facts else "(none identified)"
        system_prompt = META_STRATEGY_SYSTEM_PROMPT.format(
            domain_context=self.domain_context,
            loop_explainer=TTL_LOOP_EXPLAINER,
        )
        user_prompt = META_STRATEGY_USER_PROMPT.format(
            current_prompt=current_prompt if current_prompt.strip() else "(empty)",
            session=session,
            facts_block=facts_block,
        )
        raw = self.lm(user_prompt, system_prompt=system_prompt) or ""
        return (
            extract_fenced_block(raw),
            extract_tag(raw, "diagnosis"),
            system_prompt,
            user_prompt,
            raw,
        )

    # ---------------------------------------------------------------- entry
    def propose(self, current_prompt: str, records: Sequence[Mapping[str, Any]]) -> Proposal:
        session = render_records(records)
        if not session:
            return Proposal(new_prompt="", rejected_reason="empty reflective dataset")

        facts, s1_prompt, s1_raw = self.attribute_facts(session)
        self.log(f"  [stage 1] {len(facts)} task-specific facts identified")

        draft, diagnosis, s2_system, s2_prompt, s2_raw = self.abstract_strategy(
            current_prompt, session, facts
        )
        proposal = Proposal(
            new_prompt=draft, facts=facts, diagnosis=diagnosis, session=session,
            stage1_prompt=s1_prompt, stage1_raw=s1_raw,
            stage2_system_prompt=s2_system, stage2_prompt=s2_prompt, stage2_raw=s2_raw,
        )
        if not draft.strip():
            proposal.rejected_reason = "reflection LM returned an empty meta-prompt"
        return proposal
