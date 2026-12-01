"""The Claude model catalog in one place: the current family, the defaults, and what Anthropic has retired.

Verified 2026-11-30 against Anthropic's models overview, deprecations and pricing pages. Every other site that
names a Claude model as a default (the provider, the registry, the /claude preset, setup) imports it from here, and
tests/test_catalog_retired_models.py holds the pickers and defaults to :data:`CLAUDE_RETIRED`.

It defines constants and one function and imports nothing itself (importing it still runs the
``prometheus.providers`` package's ``__init__``).
"""

from __future__ import annotations

# ── The current family ─────────────────────────────────────────────────────────────────────────────────────────
CLAUDE_HAIKU = "claude-haiku-5-5"
CLAUDE_SONNET = "claude-sonnet-5-5"
CLAUDE_OPUS = "claude-opus-5-5"
CLAUDE_CURRENT: tuple[str, ...] = (CLAUDE_HAIKU, CLAUDE_SONNET, CLAUDE_OPUS)

# ── Defaults ───────────────────────────────────────────────────────────────────────────────────────────────────
# What a run gets when nothing names a model: the provider's own default, the registry's anthropic entry and the
# /claude preset. Haiku 4.5 is still served (not deprecated). Moving this to Haiku 5.5 changes what every
# unconfigured install runs (5.5 thinks by default) and the recorded parity exchanges, so it is its own change.
CLAUDE_RUNTIME_DEFAULT = "claude-haiku-4-5-20251001"
# What setup recommends when the owner picks Anthropic.
CLAUDE_SETUP_DEFAULT = CLAUDE_SONNET

# ── Retired and retiring ───────────────────────────────────────────────────────────────────────────────────────
# Retired: a request naming one fails. Never offered and never a default; the price and alias tables keep them,
# labelled, so old usage rows still cost out and old configs still resolve to a name the logs can show.
CLAUDE_RETIRED: frozenset[str] = frozenset({
    "claude-sonnet-4-5-20250929", "claude-sonnet-4-5",
    "claude-sonnet-4-20250514", "claude-sonnet-4-0",
    "claude-opus-4-20250514", "claude-opus-4-0",
    "claude-opus-4-1-20250805", "claude-opus-4-1",
})
# Deprecated, with the date Anthropic stops serving it. Not offered.
CLAUDE_RETIRING: dict[str, str] = {
    "claude-opus-4-5-20251101": "2027-01-22",
    "claude-opus-4-5": "2027-01-22",
}

# ── Request shapes some models refuse ──────────────────────────────────────────────────────────────────────────
# A forced tool_choice ({"type": "any"} or {"type": "tool", ...}) is a 400 on these. Matched within the id, so a
# provider-prefixed or cloud-region name (``anthropic/claude-opus-5-5``, ``us.anthropic.claude-opus-5-5``) and any
# later dated snapshot match too. Fable 5 itself accepts a forced choice; 5.1 onward does not, so the whole Fable and
# Mythos line from 5.1 is matched by pattern rather than listed release by release.
_NO_FORCED_TOOL_CHOICE: tuple[str, ...] = ("claude-opus-5-5", "claude-sonnet-5-5")
_NO_FORCED_TOOL_CHOICE_LINES: tuple[str, ...] = ("claude-fable-5-", "claude-mythos-5-")


def forced_tool_choice_supported(model: str) -> bool:
    """False when ``model`` answers a forced tool_choice with a 400."""
    name = (model or "").lower()
    if any(m in name for m in _NO_FORCED_TOOL_CHOICE):
        return False
    for line in _NO_FORCED_TOOL_CHOICE_LINES:
        at = name.find(line)
        if at >= 0:
            minor = name[at + len(line):].split("-", 1)[0]
            # claude-fable-5-1, -5-2, ... refuse; claude-fable-5 (no minor) and a dated claude-fable-5-2026...
            # snapshot of Fable 5 itself (an 8-digit date, not a minor version) accept.
            if minor.isdigit() and len(minor) < 8 and int(minor) >= 1:
                return False
    return True
