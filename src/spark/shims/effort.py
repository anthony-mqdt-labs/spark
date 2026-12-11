"""Step an unsupported ``reasoning_effort`` down to the next level a model accepts.

Clients send one effort to every model (Hermes: ``medium``), but a chat template
may accept only some levels; llama.cpp then refuses with HTTP 400::

    reasoning_effort "medium" is not supported by the chat template,
    supported levels: low, high, xhigh

The tap parses that refusal, picks the highest supported level *below* the
requested one (the lowest supported one if none is below), retries once, and
remembers the mapping so later requests are rewritten before they are sent.
Stdlib only: imported by the filter-proxy shim.
"""

from __future__ import annotations

import re

#: Effort levels, weakest first, across OpenAI and llama.cpp chat templates.
ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

_REFUSAL = re.compile(
    rb'reasoning_effort \\?"([a-z]+)\\?" is not supported[^:]*:\s*([a-z, ]+)', re.IGNORECASE
)


def step_down(requested: str, supported: list[str]) -> str | None:
    """The highest supported level below ``requested``; else the lowest supported."""
    known = [s for s in supported if s in ORDER]
    if not known or requested not in ORDER:
        return None
    rank = ORDER.index(requested)
    below = [s for s in known if ORDER.index(s) < rank]
    if below:
        return max(below, key=ORDER.index)
    return min(known, key=ORDER.index)


def from_refusal(body: bytes) -> tuple[str, str] | None:
    """``(requested, replacement)`` from an upstream refusal body, else None."""
    m = _REFUSAL.search(body)
    if not m:
        return None
    requested = m.group(1).decode().lower()
    supported = [s.strip().lower() for s in m.group(2).decode().split(",") if s.strip()]
    replacement = step_down(requested, supported)
    if replacement is None or replacement == requested:
        return None
    return requested, replacement
