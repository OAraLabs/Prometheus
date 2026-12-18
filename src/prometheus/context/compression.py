"""ContextCompressor — two-tier context compression.

⚠️ NOT WIRED INTO THE LIVE LOOP (audit H1, 2026-06). This class has no call site
outside tests + the ``context`` package re-export; ``maybe_compress`` never runs
in production. The active context-bounding layers are ``ToolResultTruncator``
(wired in agent_loop) and the cross-result turn budget. The live-config keys
``context.compression_trigger`` / ``context.fresh_tail_count`` therefore tune
nothing here (``fresh_tail_count`` is also an independent LCM field). Wiring this
in is a real hot-path behaviour change (it alters what context the model sees) —
do not assume it is active; the wire-vs-delete call is deliberately left to the
owner. Tests exercise it directly, so "tested" must not be read as "wired".

Tier 1 (pruning): strip tool_result content from old messages. Free, no LLM call.
Tier 2 (summarization): summarize old message batches via ModelProvider when
    pruning alone isn't enough. Added in Sprint 15b GRAFT.

Usage (if ever wired):
    compressor = ContextCompressor(budget, fresh_tail_count=32)
    messages = compressor.maybe_compress(messages)
    # or with Tier 2:
    messages = await compressor.maybe_compress_async(messages, provider=provider)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from prometheus.context.budget import TokenBudget

if TYPE_CHECKING:
    from prometheus.engine.messages import ConversationMessage
    from prometheus.providers.base import ModelProvider

log = logging.getLogger(__name__)

_PRUNED_MARKER = "[content pruned — context compression]"
_SUMMARY_MARKER = "[summarized — context compression]"
_SUMMARY_BATCH_SIZE = 8  # messages per summary batch
_SUMMARY_PROMPT = (
    "Summarize the following conversation excerpt in 3-5 sentences. "
    "Capture: what was discussed, what was decided, what tools were called "
    "and their key results. Be concise and factual.\n\n{text}"
)


class ContextCompressor:
    """Prune old tool results when the context budget is approaching its limit.

    Args:
        budget:           TokenBudget to check before deciding to compress.
        fresh_tail_count: Number of most-recent *user* messages to preserve intact.
                          Tool results in older messages are pruned.
    """

    def __init__(
        self,
        budget: TokenBudget,
        fresh_tail_count: int = 32,
    ) -> None:
        self._budget = budget
        self._fresh_tail_count = fresh_tail_count

    @classmethod
    def from_config(
        cls,
        budget: TokenBudget,
        config_path: str | None = None,
    ) -> ContextCompressor:
        """Build from prometheus.yaml context.fresh_tail_count."""
        from prometheus.config.load import load_config_file

        # The shipped constant, not a bare 32 — the documented default and the
        # code fallback must be the same object or they drift (config-absence
        # ruling C, tests/test_config_absence_rulings.py).
        from prometheus.config.defaults import DEFAULT_FRESH_TAIL_COUNT

        explicit = config_path is not None
        if config_path is None:
            from prometheus.config.defaults import resolve_config_path
            config_path = str(resolve_config_path())

        load = load_config_file(
            config_path,
            subsystem="context_compressor",
            substituting=f"fresh_tail_count={DEFAULT_FRESH_TAIL_COUNT}",
            explicit=explicit,
        )
        fresh_tail_count = load.value(
            "context", "fresh_tail_count", DEFAULT_FRESH_TAIL_COUNT
        )

        return cls(budget=budget, fresh_tail_count=fresh_tail_count)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def maybe_compress(
        self,
        messages: list[ConversationMessage],
    ) -> list[ConversationMessage]:
        """Compress *messages* if budget is approaching limit (Tier 1 only).

        Returns the (possibly pruned) message list.  Modifies nothing in place;
        returns a new list with pruned message objects.
        """
        if not self._budget.is_approaching_limit():
            return messages

        compressed, pruned_count = self._prune_old_tool_results(messages)
        if pruned_count:
            log.info(
                "ContextCompressor: pruned %d tool_result blocks from older turns "
                "(fresh_tail_count=%d, budget_used=%d/%d)",
                pruned_count,
                self._fresh_tail_count,
                self._budget.used,
                self._budget.effective_limit,
            )
        return compressed

    async def maybe_compress_async(
        self,
        messages: list[ConversationMessage],
        provider: ModelProvider | None = None,
    ) -> list[ConversationMessage]:
        """Compress with Tier 1 (pruning) + Tier 2 (summarization) if needed.

        Tier 1 runs first. If the budget is still over threshold after pruning
        and a provider is available, Tier 2 summarizes older message batches.
        """
        # Tier 1: pruning
        compressed = self.maybe_compress(messages)

        # Check if still over budget after pruning
        if not self._budget.is_approaching_limit(threshold=0.90):
            return compressed
        if provider is None:
            return compressed

        # Tier 2: summarization of old messages
        summarized, summary_count = await self._summarize_old_messages(
            compressed, provider
        )
        if summary_count:
            log.info(
                "ContextCompressor Tier 2: summarized %d message batches",
                summary_count,
            )
        return summarized

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _prune_old_tool_results(
        self,
        messages: list[ConversationMessage],
    ) -> tuple[list[ConversationMessage], int]:
        """Return (pruned_messages, count_of_pruned_blocks).

        Identifies the most-recent `fresh_tail_count` user-role messages and
        prunes tool_result content from all earlier user messages.
        """
        from prometheus.engine.messages import ConversationMessage, ToolResultBlock

        # Collect indices of user messages (tool results come in user turns)
        user_indices = [i for i, m in enumerate(messages) if m.role == "user"]

        # The last fresh_tail_count user messages are protected
        protected = set(user_indices[-self._fresh_tail_count :])

        pruned_count = 0
        result: list[ConversationMessage] = []

        for idx, msg in enumerate(messages):
            if idx in protected or msg.role != "user":
                result.append(msg)
                continue

            # Check if any content block is a ToolResultBlock
            has_tool_results = any(
                isinstance(block, ToolResultBlock) for block in msg.content
            )
            if not has_tool_results:
                result.append(msg)
                continue

            # Rebuild message with pruned ToolResultBlocks
            new_content = []
            for block in msg.content:
                if isinstance(block, ToolResultBlock):
                    pruned_count += 1
                    new_content.append(
                        ToolResultBlock(
                            tool_use_id=block.tool_use_id,
                            content=_PRUNED_MARKER,
                            is_error=block.is_error,
                        )
                    )
                else:
                    new_content.append(block)

            result.append(
                ConversationMessage(role=msg.role, content=new_content)
            )

        return result, pruned_count

    async def _summarize_old_messages(
        self,
        messages: list[ConversationMessage],
        provider: ModelProvider,
    ) -> tuple[list[ConversationMessage], int]:
        """Summarize batches of older messages into compact summaries (Tier 2).

        Protected messages (last fresh_tail_count user turns) are never summarized.
        Returns (compressed_messages, number_of_batches_summarized).
        """
        from prometheus.engine.messages import ConversationMessage, TextBlock

        user_indices = [i for i, m in enumerate(messages) if m.role == "user"]
        protected = set(user_indices[-self._fresh_tail_count:])

        # Collect compressible (unprotected) message indices
        compressible = [
            i for i in range(len(messages))
            if i not in protected and messages[i].role != "system"
        ]
        if len(compressible) < _SUMMARY_BATCH_SIZE:
            return messages, 0

        # Batch compressible messages
        batches: list[list[int]] = []
        for start in range(0, len(compressible), _SUMMARY_BATCH_SIZE):
            batch = compressible[start : start + _SUMMARY_BATCH_SIZE]
            if len(batch) >= 2:
                batches.append(batch)

        if not batches:
            return messages, 0

        # Summarize each batch
        summaries: dict[int, str] = {}  # first_index_of_batch -> summary text
        indices_to_remove: set[int] = set()

        for batch_indices in batches:
            text_parts = []
            for idx in batch_indices:
                msg = messages[idx]
                text_parts.append(f"[{msg.role}]: {msg.text or ''}")
            batch_text = "\n".join(text_parts)

            try:
                summary = await self._call_summarize(provider, batch_text)
            except Exception as exc:
                log.debug("Tier 2 summarization failed for batch: %s", exc)
                continue

            summaries[batch_indices[0]] = summary
            indices_to_remove.update(batch_indices[1:])

        if not summaries:
            return messages, 0

        # Rebuild message list
        result: list[ConversationMessage] = []
        for idx, msg in enumerate(messages):
            if idx in indices_to_remove:
                continue
            if idx in summaries:
                result.append(
                    ConversationMessage(
                        role="assistant",
                        content=[TextBlock(text=f"{_SUMMARY_MARKER}\n{summaries[idx]}")],
                    )
                )
            else:
                result.append(msg)

        return result, len(summaries)

    @staticmethod
    async def _call_summarize(
        provider: ModelProvider,
        text: str,
        *,
        profile: object | None = None,
    ) -> str:
        """Call the provider to summarize a batch of messages."""
        import asyncio

        from prometheus.context.summarizer_profile import SummarizerProfile
        from prometheus.engine.messages import ConversationMessage
        from prometheus.providers.base import (
            ApiMessageCompleteEvent,
            ApiMessageRequest,
        )

        active_profile = (
            profile if isinstance(profile, SummarizerProfile) else SummarizerProfile()
        )
        max_tokens = min(300, active_profile.max_tokens)
        suppress_thinking, reasoning_budget = active_profile.request_overrides(max_tokens)

        request = ApiMessageRequest(
            model="",
            messages=[ConversationMessage.from_user_text(_SUMMARY_PROMPT.format(text=text))],
            system_prompt="You are a concise summarizer.",
            max_tokens=max_tokens,
            suppress_thinking=suppress_thinking,
            suppress_tools=True,
            tool_choice="none",
            reasoning_budget=reasoning_budget,
        )

        parts: list[str] = []

        async def _consume() -> None:
            async for event in provider.stream_message(request):
                if isinstance(event, ApiMessageCompleteEvent) and event.message.text:
                    parts.append(event.message.text)
                elif hasattr(event, "text"):
                    parts.append(event.text)

        await asyncio.wait_for(_consume(), timeout=active_profile.timeout_seconds)
        return "".join(parts).strip()
