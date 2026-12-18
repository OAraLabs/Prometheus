"""Dedicated internal profile and deterministic fallback for compaction summarizers.

Internal compaction calls (``ContextCompactor``, ``LCMSummarizer``,
``HistoryCompressor``) must NOT inherit the interactive session's thinking mode,
output token ceiling, or HTTP timeout: when a session enables chain-of-thought
reasoning, inheriting unbounded thinking on every compaction chunk stalls the
turn for minutes and can trip the client timeout.

The ``summarizer_thinking`` default is intentionally left undecided (``""``,
inheriting provider defaults) until the empirical ``off`` / ``low`` / ``on``
fact-retention and latency sweep completes. Callers and configs can already
select ``"off"``, ``"low"``, or ``"on"`` explicitly.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from prometheus.context.token_estimation import estimate_tokens

log = logging.getLogger(__name__)

#: Undecided until the empirical off / low / on retention + latency sweep runs.
#: Explicit values: ``"off"`` (force thinking suppressed), ``"low"`` (thinking
#: enabled with a tight reasoning token budget), ``"on"`` (thinking enabled).
DEFAULT_SUMMARIZER_THINKING: str = ""
DEFAULT_SUMMARIZER_MAX_TOKENS: int = 1024
DEFAULT_SUMMARIZER_TIMEOUT_SECONDS: float = 45.0
DEFAULT_SUMMARIZER_LOW_REASONING_BUDGET: int = 256

VALID_SUMMARIZER_THINKING = frozenset({"", "off", "low", "on"})

EXTRACTIVE_FALLBACK_TAG = "[Extractive fallback summary"

# Signals that a line carries high-value factual details (identifiers, paths,
# numbers, assignments, commands, decisions, errors) worth preserving in an
# extractive fallback when the LLM summarizer times out or fails.
_HIGH_SIGNAL_RE = re.compile(
    r"(/[A-Za-z0-9_.-]+|"
    r"\b[A-Za-z_][A-Za-z0-9_]*\s*[:=]\s*\S+|"
    r"\b\d+(?:\.\d+)+\b|"
    r"\b(?:ERROR|FAIL|PASS|TODO|FIXME|DECISION|RESULT|PORT|HOST|KEY|TOKEN|ID)\b|"
    r"\b[A-Z]{2,}[_-][A-Z0-9_-]+\b)",
    re.IGNORECASE,
)


def normalize_summarizer_thinking(value: object) -> str:
    """Validate ``compaction.summarizer_thinking``; invalid values warn and fall back."""
    if value is None:
        return DEFAULT_SUMMARIZER_THINKING
    text = str(value).strip().lower()
    if text in VALID_SUMMARIZER_THINKING:
        return text
    log.warning(
        "compaction.summarizer_thinking = %r is invalid (expected '', 'off', 'low', or 'on'); "
        "using %r",
        value,
        DEFAULT_SUMMARIZER_THINKING,
    )
    return DEFAULT_SUMMARIZER_THINKING


@dataclass(frozen=True)
class SummarizerProfile:
    """Internal LLM call profile for compaction and summary engines."""

    thinking: str = DEFAULT_SUMMARIZER_THINKING
    max_tokens: int = DEFAULT_SUMMARIZER_MAX_TOKENS
    timeout_seconds: float = DEFAULT_SUMMARIZER_TIMEOUT_SECONDS
    low_reasoning_budget: int = DEFAULT_SUMMARIZER_LOW_REASONING_BUDGET

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "SummarizerProfile":
        comp = (config or {}).get("compaction") or {}
        thinking = normalize_summarizer_thinking(
            comp.get("summarizer_thinking", DEFAULT_SUMMARIZER_THINKING)
        )
        raw_max = comp.get("summarizer_max_tokens", DEFAULT_SUMMARIZER_MAX_TOKENS)
        try:
            max_tokens = max(64, int(raw_max))
        except (TypeError, ValueError):
            log.warning(
                "compaction.summarizer_max_tokens = %r is invalid; using %d",
                raw_max,
                DEFAULT_SUMMARIZER_MAX_TOKENS,
            )
            max_tokens = DEFAULT_SUMMARIZER_MAX_TOKENS

        raw_timeout = comp.get(
            "summarizer_timeout_seconds", DEFAULT_SUMMARIZER_TIMEOUT_SECONDS
        )
        try:
            timeout_seconds = max(1.0, float(raw_timeout))
        except (TypeError, ValueError):
            log.warning(
                "compaction.summarizer_timeout_seconds = %r is invalid; using %.1f",
                raw_timeout,
                DEFAULT_SUMMARIZER_TIMEOUT_SECONDS,
            )
            timeout_seconds = DEFAULT_SUMMARIZER_TIMEOUT_SECONDS

        return cls(
            thinking=thinking,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    def request_overrides(
        self, max_tokens: int | None = None
    ) -> tuple[bool | None, int | None]:
        """Return ``(suppress_thinking, reasoning_budget)`` for an internal call.

        - ``"off"`` -> ``(True, None)`` (suppress thinking regardless of session)
        - ``"low"`` -> ``(False, bounded_budget)`` (enable thinking with tight cap)
        - ``"on"``  -> ``(False, None)`` (enable thinking)
        - ``""``    -> ``(None, None)`` (undecided; inherit provider default)
        """
        mode = normalize_summarizer_thinking(self.thinking)
        if mode == "off":
            return True, None
        if mode == "low":
            cap = max(128, int(max_tokens or self.max_tokens))
            budget = min(self.low_reasoning_budget, max(64, cap // 2))
            return False, budget
        if mode == "on":
            return False, None
        return None, None


def extractive_fallback_summary(
    lines: Sequence[str],
    *,
    max_tokens: int,
    reason: str,
) -> str:
    """Fast, deterministic zero-LLM fallback summary bounded by ``max_tokens``.

    Preserves the opening goal, high-signal factual lines (file paths,
    identifiers, key-value pairs, numbers, errors), and the latest context in
    chronological order so a slow or failed summary call compacts safely
    instead of stalling or overflowing the active turn.
    """
    budget = max(32, int(max_tokens))
    header = (
        f"{EXTRACTIVE_FALLBACK_TAG} — LLM summarizer {reason}; "
        "exact messages remain searchable via lcm_grep]"
    )
    cleaned: list[str] = []
    for raw in lines:
        compact = " ".join(str(raw).split())
        if compact:
            cleaned.append(compact)

    if not cleaned:
        return header

    header_tokens = estimate_tokens(header) + 2
    remaining = max(16, budget - header_tokens)

    # Select candidate indices in priority order: first line (goal), high-signal
    # lines, and trailing lines (recent state), then emit in chronological order.
    selected_indices: list[int] = []
    seen: set[int] = set()

    def _pick(idx: int) -> None:
        if 0 <= idx < len(cleaned) and idx not in seen:
            seen.add(idx)
            selected_indices.append(idx)

    _pick(0)
    if len(cleaned) > 1:
        _pick(len(cleaned) - 1)
    for idx, line in enumerate(cleaned):
        if _HIGH_SIGNAL_RE.search(line):
            _pick(idx)
    for idx in range(len(cleaned) - 2, 0, -1):
        _pick(idx)

    # Trim each chosen line so many distinct facts survive inside the budget.
    max_line_chars = max(60, min(240, remaining * 2))
    chosen: list[tuple[int, str]] = []
    used = 0
    for idx in selected_indices:
        snippet = cleaned[idx]
        if len(snippet) > max_line_chars:
            snippet = snippet[: max_line_chars - 1].rstrip() + "…"
        entry = f"- {snippet}"
        tok = estimate_tokens(entry) + 1
        if chosen and used + tok > remaining:
            continue
        if tok > remaining:
            # First entry still exceeds tight budget: hard-truncate to fit.
            hard_chars = max(24, remaining * 3)
            entry = f"- {snippet[:hard_chars].rstrip()}…"
            tok = estimate_tokens(entry) + 1
        chosen.append((idx, entry))
        used += tok
        if used >= remaining:
            break

    chosen.sort(key=lambda pair: pair[0])
    body = "\n".join(entry for _, entry in chosen)
    return f"{header}\n{body}"
