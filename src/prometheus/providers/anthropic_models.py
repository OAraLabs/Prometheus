"""The Claude model catalog in one place: the current family, the defaults, and what Anthropic has retired.

Verified 2026-11-30 against Anthropic's models overview, deprecations and pricing pages, and again on 2027-01-01
for the 5.6 models and the retiring dates. Every other site that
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
# The 5.6 models (models overview and the per-model pages, read 2027-01-01): 1M window, 128K output, thinking
# adaptive and always on. Opus 5.6 needs 30-day data retention on the account: without it, every request is a 400.
CLAUDE_SONNET_5_6 = "claude-sonnet-5-6"
CLAUDE_OPUS_5_6 = "claude-opus-5-6"
CLAUDE_CURRENT: tuple[str, ...] = (CLAUDE_HAIKU, CLAUDE_SONNET, CLAUDE_OPUS, CLAUDE_SONNET_5_6, CLAUDE_OPUS_5_6)

# ── Defaults ───────────────────────────────────────────────────────────────────────────────────────────────────
# What a run gets when nothing names a model: the provider's own default, the registry's anthropic entry and the
# /claude preset (and the shipped config's slash_commands.claude, held to it by tests/test_model_catalog_consistency).
# Haiku 5.5 since 2027-01-01, the owner's choice. Against Haiku 4.5, which is still served and still offered: it thinks
# by default, refuses temperature, top_p and top_k (none is ever sent: see the note on _NO_FORCED_TOOL_CHOICE), its
# tokenizer counts about 30% more tokens for the same text, and its price rises past a 100K-token prompt
# (telemetry/cost.LONG_PROMPT_PRICING). The recorded parity traces are unchanged: each carries its own config, which
# names claude-haiku-4-5, so a replay never reads this value.
CLAUDE_RUNTIME_DEFAULT = CLAUDE_HAIKU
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
# Mythos line from 5.1 is matched by pattern rather than listed release by release. Opus 5.6 and Sonnet 5.6 take only
# tool_choice auto or none (their model pages, read 2027-01-01).
#
# Haiku 5.5 and the 5.6 models refuse temperature, top_p and top_k; the 5.6 models also refuse an assistant prefill
# and cannot turn thinking off (model pages, read 2027-01-01). The provider sends none of these to any model
# (providers/anthropic.py ``_call_once``: no sampling field, no ``thinking`` field, and the messages as the
# conversation holds them), so no list is kept for them; tests/test_cloud_model_refresh.py holds the request to that.
_NO_FORCED_TOOL_CHOICE: tuple[str, ...] = (
    "claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5-6", "claude-sonnet-5-6",
)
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
