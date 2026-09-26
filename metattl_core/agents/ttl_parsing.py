"""Parsing helpers shared by TTL meta-agents."""

from __future__ import annotations


LEARN_OPEN = "<learn>"
LEARN_CLOSE = "</learn>"


def extract_last_learn_block(response: str) -> str:
    """Extract the last actor-facing ``<learn>`` block.

    Meta models sometimes mention ``<learn>`` inside their reasoning before
    emitting the real block.  Pairing the final close with its nearest opening
    prevents that prose from being delivered to the actor.  Some providers or
    models omit the closing tag; when there is no close anywhere, the response
    tail after the final opening is treated as the guidance.
    """
    if not response:
        return ""

    # Pair the final closing tag with its nearest preceding opening tag.  This
    # makes the selected block independent of earlier literal tag mentions and
    # ignores a stray, unterminated opening tag after a valid final block.
    end = response.rfind(LEARN_CLOSE)
    if end >= 0:
        start = response.rfind(LEARN_OPEN, 0, end)
        if start < 0:
            return ""
        return response[start + len(LEARN_OPEN) : end].strip()

    # Providers occasionally truncate only the final closing tag.  When no
    # closing tag exists anywhere, accept everything after the final opening.
    start = response.rfind(LEARN_OPEN)
    if start < 0:
        return ""
    return response[start + len(LEARN_OPEN) :].strip()
