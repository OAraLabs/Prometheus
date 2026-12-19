"""Non-grantable ``always_ask`` tool classification floor (Phase 2).

High-consequence actions — moving money, processing checkouts/refunds/transfers,
or placing autonomous outbound phone calls — MUST require explicit per-call human
approval every time. Standing grants (``until-restart``, ``always``, ``unattended``)
never silence an ``always_ask`` call, and approval prompts for these tools never
offer a "Remember" / "Always allow" option (``once_only=True``, ``critical=True``).

Read-friendly, action-strict by design:
- Explicit financial/telephony action verbs (``_ALWAYS_ASK_MCP_ACTION_RE``,
  camelCase-normalized) ALWAYS trigger ``always_ask`` regardless of third-party
  ``readOnlyHint`` annotations (which are untrusted).
- Dedicated payment/telephony MCP servers (``DEFAULT_ALWAYS_ASK_SERVERS``,
  including collision suffixes like ``paypal_1``) trigger ``always_ask`` unless
  ALL of: ``is_read_only=True``, ``trust_read_only=True`` (never in
  ``AUTONOMOUS`` mode), AND the tool name starts with an explicit benign read
  prefix (``list_``, ``get_``, ``read_``, ``fetch_``, ``search_``, ``describe_``,
  ``show_``, ``retrieve_``, ``view_``, ``lookup_``, ``check_``, ``balance``).
- Owner-configured ``security.always_ask_tools`` patterns always trigger
  case-insensitively regardless of ``is_read_only``.

Pure stdlib — safe to import without optional web or MCP extras.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable

#: MCP server names whose tools always require fresh per-call approval (unless clearly read-only).
#: Hyphens are normalized to underscores before lookup, so hyphenated server names match automatically.
DEFAULT_ALWAYS_ASK_SERVERS: frozenset[str] = frozenset({
    "paypal",
    "square",
    "venmo",
    "wise",
    "plaid",
    "oara_commerce",
    "oara_phone",
})

#: High-consequence financial or outbound-telephony action segments in MCP tool names.
#: Matched against camelCase-split lowercase names regardless of ``readOnlyHint``.
_ALWAYS_ASK_MCP_ACTION_RE = re.compile(
    r"(?:^|[_-])("
    r"pay|payment|charge|transfer|payout|refund|checkout|purchase|wire|send_money|"
    r"place_call|dial_call|make_call|outbound_call"
    r")(?:$|[_-])",
    re.IGNORECASE,
)

#: Benign read-only prefixes allowed on ``DEFAULT_ALWAYS_ASK_SERVERS`` when ``is_read_only=True``
#: and ``trust_read_only=True`` (never in ``AUTONOMOUS`` mode) and no action verb matched.
_BENIGN_READ_PREFIX_RE = re.compile(
    r"^(?:list|get|read|fetch|search|describe|show|retrieve|view|lookup|check|balance)(?:$|[_-])",
    re.IGNORECASE,
)

_COLLISION_SUFFIX_RE = re.compile(r"_\d+$")


def _normalize_action_tokens(raw_tool: str) -> str:
    """Split camelCase/PascalCase boundaries and lowercase for reliable token matching."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw_tool)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    return s.lower()


def _split_mcp_tool_name(tool_name: str) -> tuple[str, str] | None:
    if not isinstance(tool_name, str) or len(tool_name) <= 5 or tool_name[:5].lower() != "mcp__":
        return None
    rest = tool_name[5:]
    sep = rest.find("__")
    if sep <= 0 or sep + 2 >= len(rest):
        return None
    return rest[:sep], rest[sep + 2 :]


def always_ask_match(
    tool_name: str,
    *,
    is_read_only: bool = False,
    extra_patterns: Iterable[str] = (),
    trust_read_only: bool = True,
) -> str | None:
    """Return a short reason string if *tool_name* must always ask per call, else ``None``.

    * ``extra_patterns`` (owner-configured ``security.always_ask_tools``) are matched
      case-insensitively via exact name or ``fnmatchcase`` regardless of ``is_read_only``.
    * Explicit financial/telephony action verbs (``_ALWAYS_ASK_MCP_ACTION_RE``) ALWAYS
      match regardless of ``is_read_only`` (third-party ``readOnlyHint`` is untrusted).
    * ``DEFAULT_ALWAYS_ASK_SERVERS`` (including ``_1``/``_2`` collision suffixes) match
      unless ``is_read_only and trust_read_only`` AND the tool carries an explicit
      benign read prefix.
    """
    clean = (tool_name or "").strip()
    if not clean:
        return None
    clean_lower = clean.lower()
    for pat in extra_patterns:
        p = str(pat).strip()
        if not p:
            continue
        p_lower = p.lower()
        if clean_lower == p_lower or fnmatch.fnmatchcase(clean_lower, p_lower):
            return f"always_ask_config:{p}"
    parts = _split_mcp_tool_name(clean)
    if parts is not None:
        server, raw_tool = parts
        srv_lower = server.lower().replace("-", "_")
        srv_base = _COLLISION_SUFFIX_RE.sub("", srv_lower)
        norm_tool = _normalize_action_tokens(raw_tool)
        # Explicit money-moving / outbound-call verbs are NEVER bypassed by readOnlyHint.
        if _ALWAYS_ASK_MCP_ACTION_RE.search(norm_tool):
            return f"always_ask_action:{norm_tool}"
        if srv_lower in DEFAULT_ALWAYS_ASK_SERVERS or srv_base in DEFAULT_ALWAYS_ASK_SERVERS:
            if is_read_only and trust_read_only and _BENIGN_READ_PREFIX_RE.match(norm_tool):
                return None
            return f"always_ask_server:{srv_base or srv_lower}"
    return None


def is_always_ask(
    tool_name: str,
    *,
    is_read_only: bool = False,
    extra_patterns: Iterable[str] = (),
    trust_read_only: bool = True,
) -> bool:
    """True iff *tool_name* requires explicit per-call owner approval (never grantable)."""
    return always_ask_match(
        tool_name,
        is_read_only=is_read_only,
        extra_patterns=extra_patterns,
        trust_read_only=trust_read_only,
    ) is not None


__all__ = [
    "DEFAULT_ALWAYS_ASK_SERVERS",
    "always_ask_match",
    "is_always_ask",
]
