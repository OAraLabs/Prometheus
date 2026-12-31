"""LCM Engine -- the top-level orchestrator.

Provides the single interface that the agent loop uses to ingest messages,
assemble context, and trigger compaction.  All internal stores, the compactor,
assembler, and summarizer are wired up automatically.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from prometheus.config.paths import get_lcm_db_path
from prometheus.context.token_estimation import estimate_tokens
from prometheus.memory.lcm_assembler import LCMAssembler
from prometheus.memory.lcm_compaction import LCMCompactor
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_summarize import LCMSummarizer
from prometheus.memory.lcm_summary_store import LCMSummaryStore
from prometheus.memory.lcm_types import (
    AssemblyResult,
    CompactionConfig,
    CompactionResult,
    LCMStats,
    MessagePart,
)
from prometheus.providers.base import ModelProvider
from prometheus.providers.main_model import ModelSource, named_model

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default config file path
# ---------------------------------------------------------------------------

#: Resolved through the SHARED search order, not a parent count.
#:
#: This was ``Path(__file__).resolve().parents[4] / "config" /
#: "prometheus.yaml"``, which on the deploy clone resolves to
#: ``~/config/prometheus.yaml`` — one level ABOVE the repo — a path that has
#: never existed. So compaction has run on hard-coded defaults since it was
#: written, and the miss was logged at DEBUG. Today's live values happen to
#: equal the defaults, which is exactly why nobody noticed.
#:
#: A parent count cannot be made right here in any case: a wheel ships only
#: ``src/prometheus``, so no ``config/`` exists at ANY level above this
#: module. ``config_search_paths`` is the one answer the CLI, the daemon and
#: doctor already use, and it knows about ``$PROMETHEUS_CONFIG_DIR``.
def _prometheus_yaml() -> "Path | None":
    """The config file this process would actually load, or None."""
    from prometheus.config.defaults import config_search_paths

    for candidate in config_search_paths(None):
        if candidate.is_file():
            return candidate
    return None


def _load_config_from_yaml() -> CompactionConfig:
    """Read compaction-related settings from ``prometheus.yaml``.

    Falls back to :class:`CompactionConfig` defaults if the file is missing
    or the relevant keys are absent.
    """
    cfg = CompactionConfig()
    yaml_path = _prometheus_yaml()
    if yaml_path is None:
        # INFO, not DEBUG. "Compaction is running on defaults" is a fact about
        # the running system, and at DEBUG it was invisible for the entire
        # life of the feature.
        logger.info(
            "compaction: no prometheus.yaml on the search path — using "
            "CompactionConfig defaults (context_threshold=%s, fresh_tail=%s)",
            cfg.context_threshold, cfg.fresh_tail_count,
        )
        return cfg

    try:
        with open(yaml_path, "r") as fh:
            data = yaml.safe_load(fh) or {}
        ctx = data.get("context", {})
        if "effective_limit" in ctx:
            cfg.context_threshold = int(ctx["effective_limit"])
        if "fresh_tail_count" in ctx:
            cfg.fresh_tail_count = int(ctx["fresh_tail_count"])
        # These may be added to prometheus.yaml in the future; honour them if
        # present, otherwise keep dataclass defaults.
        if "compaction_batch_size" in ctx:
            cfg.compaction_batch_size = int(ctx["compaction_batch_size"])
        if "max_summary_depth" in ctx:
            cfg.max_summary_depth = int(ctx["max_summary_depth"])
        if "summary_model" in ctx:
            cfg.summary_model = str(ctx["summary_model"] or "")
    except Exception:
        logger.warning("Failed to parse prometheus.yaml -- using default CompactionConfig", exc_info=True)
    else:
        logger.info(
            "compaction: loaded from %s (context_threshold=%s, fresh_tail=%s)",
            yaml_path, cfg.context_threshold, cfg.fresh_tail_count,
        )

    return cfg


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class LCMEngine:
    """Top-level orchestrator for the Lossless Context Management system.

    Usage::

        engine = LCMEngine(provider, main_model=model_name)
        msg_id = await engine.ingest(session, "user", "Hello!")
        ctx = engine.assemble(session, token_budget=16000)
        result = await engine.maybe_compact(session)
        engine.close()

    Or as a context manager::

        with LCMEngine(provider) as engine:
            ...
    """

    def __init__(
        self,
        provider: ModelProvider,
        *,
        config: CompactionConfig | None = None,
        db_path: Path | None = None,
        main_model: ModelSource | None = None,
    ) -> None:
        """*main_model* is the model a primary chat turn is sent with, or a
        callable that gives it (``providers.main_model.live_main_model``): the
        summaries go to the same provider. ``context.summary_model`` wins when
        it names a model. With neither, no name is sent and the provider uses
        its own."""
        self._config = config or _load_config_from_yaml()
        self._db_path = db_path or get_lcm_db_path()

        # Internal stores.
        self._conv_store = LCMConversationStore(self._db_path)
        self._sum_store = LCMSummaryStore(self._db_path)

        # Summarizer and sub-engines. The summary model is the configured one
        # when it names a model, else the main one, asked at each call: the
        # name the chat sends at that moment (providers.main_model).
        self._summarizer = LCMSummarizer(
            provider,
            model=named_model(self._config.summary_model) or main_model or "",
        )
        self._compactor = LCMCompactor(
            self._conv_store,
            self._sum_store,
            self._summarizer,
            self._config,
        )
        self._assembler = LCMAssembler(
            self._conv_store,
            self._sum_store,
            self._config,
        )

        # The durable rowid the most recent ingest wrote — the wire cursor id
        # (GRAFT-MOBILE-BRIDGE 3b). insert_message stamps it onto its own
        # MessagePart in place, but ingest_sync/ingest return the message_id
        # (uuid) and rebuild the part, so the rowid would otherwise be lost at
        # the persist boundary. Kept here rather than changing those methods'
        # return type, which several call sites and test fakes rely on.
        #
        # SHARED-SLOT INVARIANT: one slot on a shared engine is safe ONLY
        # because writer and reader run in one synchronous frame — ingest_sync
        # contains no await (the async ingest is async in signature only), and
        # _persist_to_lcm reads the slot on the statement after the write, so
        # under asyncio nothing can interleave. If either side ever grows a
        # real await, this must become a value threaded through the call chain
        # (tests/test_chat_done_row_id.py pins the no-coroutine property).
        self._last_ingested_row_id: int | None = None
        # The turn_index the most recent ingest really stored: the requested one,
        # or, when the store had to move the row (it appended it, or the index was
        # taken), the one it chose. Same shared-slot invariant as the rowid above.
        self._last_ingested_turn_index: int | None = None

        # Stats tracking.
        self._total_compactions: int = 0
        self._last_compaction_at: float | None = None

    # ------------------------------------------------------------------
    # Public store accessors
    # ------------------------------------------------------------------
    #
    # The LCM tools (lcm_grep, lcm_expand, lcm_expand_query, lcm_describe)
    # live in a different module and need to reach the stores to run FTS5
    # queries and fetch summary nodes. These properties are the documented
    # public contract — read-only views of the internal stores.
    #
    # Historical note: the tools were written against `engine.summary_store`
    # / `engine.conversation_store` long before these properties existed,
    # but the implementation only ever had `_sum_store` / `_conv_store` as
    # private attributes (note: `_sum_store`, not `_summary_store` — the
    # abbreviation is the private name). Four separate tools raised
    # AttributeError against a bare LCMEngine, but `lcm_grep`'s try/except
    # hid the failure as a silent "zero results" error string, masking the
    # bug in production until Claude Haiku picked `lcm_expand_query`
    # (unguarded) in the Phase 4 pilot.

    @property
    def summary_store(self) -> LCMSummaryStore:
        """Public accessor for the summary store.

        Used by LCM tools (lcm_grep, lcm_expand, lcm_expand_query,
        lcm_describe). Do not access _sum_store directly from outside
        this module.
        """
        return self._sum_store

    @property
    def conversation_store(self) -> LCMConversationStore:
        """Public accessor for the conversation store.

        Used by LCM tools (lcm_grep, lcm_expand, lcm_expand_query,
        lcm_describe). Do not access _conv_store directly from outside
        this module.
        """
        return self._conv_store

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    async def ingest(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        turn_index: int | None = None,
        content_json: str | None = None,
        provenance: str = "user",
        is_trusted: bool = True,
        author: str | None = None,
    ) -> str:
        """Persist a new message and return its ID.

        Args:
            session_id: Conversation session identifier.
            role: Message role (``"user"``, ``"assistant"``, ``"system"``).
            content: The message text.
            turn_index: The message's prompt position in the session, unique
                within it. ``None`` (the default) appends: the store numbers
                the row after every row the session already has.
            content_json: Optional lossless JSON of the structured content blocks
                (additive — defaults to ``None``, i.e. legacy flat-text behaviour).
            provenance: Turn origin (``"user"`` / ``"task_supervisor"`` / ...).
            is_trusted: Whether the content may be trusted. Defaults are the SAFE
                values ``("user", True)`` so an omitting caller is never tagged
                untrusted; injected turns pass their real values explicitly.

        Returns:
            The generated message ID.
        """
        msg = MessagePart(
            role=role,
            content=content,
            session_id=session_id,
            turn_index=turn_index if turn_index is not None else 0,
            token_count=estimate_tokens(content),
            content_json=content_json,
            author=author,
            provenance=provenance,
            is_trusted=is_trusted,
        )
        self._conv_store.add_message(session_id, msg, append=turn_index is None)
        self._last_ingested_row_id = msg.row_id or None
        self._last_ingested_turn_index = msg.turn_index
        return msg.message_id

    def ingest_sync(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        turn_index: int | None = None,
        content_json: str | None = None,
        provenance: str = "user",
        is_trusted: bool = True,
        author: str | None = None,
    ) -> str:
        """Synchronous sibling of :meth:`ingest` for sync call sites.

        SQLite writes are synchronous anyway — ``ingest`` is ``async``
        only because it shares the public ingest surface with future
        consumers that may want to await downstream signal emission.
        ``ChatSession.add_result_messages`` is a synchronous method
        (per its module's "no thread crossing, append is atomic against
        await checkpoints" contract); calling an async method from there
        would require ``asyncio.create_task`` and lose the
        ``record_silent_failure`` surfacing on write errors.

        ``content_json`` (additive, optional) carries the lossless JSON of the
        structured content blocks alongside the flat ``content`` text.
        ``provenance`` / ``is_trusted`` carry the turn's trust tag (safe defaults
        ``("user", True)``; the caller passes a message's real values).

        Same return semantics as :meth:`ingest`.
        """
        msg = MessagePart(
            role=role,
            content=content,
            session_id=session_id,
            turn_index=turn_index if turn_index is not None else 0,
            token_count=estimate_tokens(content),
            content_json=content_json,
            author=author,
            provenance=provenance,
            is_trusted=is_trusted,
        )
        self._conv_store.add_message(session_id, msg, append=turn_index is None)
        self._last_ingested_row_id = msg.row_id or None
        self._last_ingested_turn_index = msg.turn_index
        return msg.message_id

    @property
    def last_ingested_row_id(self) -> int | None:
        """The durable rowid of the most recent ingest, or None before any.

        Additive read-only surface for the row-cursor contract: a caller that
        just ingested a row can learn its wire id without a read-back. Reset by
        nothing — it always reflects the last write this engine performed.
        """
        return self._last_ingested_row_id

    @property
    def last_ingested_turn_index(self) -> int | None:
        """The ``turn_index`` the most recent ingest stored, or None before any.

        ``ChatSession`` compares it with the index it asked for: when the store had
        to move a row, the session moves its numbering with it.
        """
        return self._last_ingested_turn_index

    def is_ingested(self, message_id: str) -> bool:
        """Return ``True`` iff this message_id is durably persisted.

        Delegates to :meth:`LCMConversationStore.has_message`. Used by
        the agent loop's microcompactor to decide whether to keep more
        of a tool-result inline (LCM doesn't have it; need to keep
        context locally) vs. less (LCM has it; safe to trim aggressively
        because the loop can re-fetch).

        Caveat: the agent_loop currently passes a tool_use_id here,
        but LCM message_ids are per-message, not per-block. Until a
        follow-up redesigns tool_result persistence to one row per block
        keyed by tool_use_id, this returns ``False`` for every
        tool_use_id — matching the conservative branch that the
        previous ``hasattr`` guard fell through to anyway.
        """
        return self._conv_store.has_message(message_id)

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------

    def assemble(self, session_id: str, token_budget: int) -> AssemblyResult:
        """Build the context window for the LLM.

        Args:
            session_id: Conversation session identifier.
            token_budget: Maximum token count for the assembled context.

        Returns:
            An :class:`AssemblyResult` with summaries and fresh messages.
        """
        return self._assembler.assemble(session_id, token_budget)

    # ------------------------------------------------------------------
    # Compaction
    # ------------------------------------------------------------------

    async def compact(self, session_id: str) -> CompactionResult:
        """Force a compaction pass regardless of thresholds.

        Calls :meth:`pre_compaction_flush` before compaction to give the
        memory extractor a chance to persist important facts.

        Returns:
            A :class:`CompactionResult` with statistics.
        """
        await self.pre_compaction_flush(session_id)
        result = await self._compactor.compact(session_id)
        self._total_compactions += 1
        self._last_compaction_at = time.time()
        return result

    async def maybe_compact(self, session_id: str) -> CompactionResult | None:
        """Compact only if the uncompacted message count exceeds the threshold.

        Returns:
            A :class:`CompactionResult` if compaction ran, otherwise ``None``.
        """
        if not self._compactor.should_compact(session_id):
            return None
        return await self.compact(session_id)

    def set_memory_extractor(self, extractor: object) -> None:
        """Register a :class:`MemoryExtractor` for pre-compaction flush.

        When set, :meth:`pre_compaction_flush` will call
        ``extractor.run_once(session_id)`` before compaction begins,
        ensuring important facts are persisted to long-term memory
        before messages are compressed.
        """
        self._memory_extractor = extractor

    async def pre_compaction_flush(self, session_id: str) -> None:
        """Flush the memory extractor before compaction begins.

        If a memory extractor has been registered via
        :meth:`set_memory_extractor`, runs one extraction pass against the
        current session so that important facts from about-to-be-compacted
        messages are persisted to long-term memory.

        Does nothing if no extractor is registered.
        """
        extractor = getattr(self, "_memory_extractor", None)
        if extractor is None:
            return
        try:
            persisted, _extracted_facts = await extractor.run_once(session_id=session_id)
            if persisted:
                logger.info(
                    "Pre-compaction flush: persisted %d memories for session %s",
                    persisted,
                    session_id,
                )
        except Exception:
            logger.warning(
                "Pre-compaction memory flush failed for session %s",
                session_id,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self, session_id: str) -> LCMStats:
        """Return runtime statistics for the given session.

        Args:
            session_id: Conversation session identifier.

        Returns:
            An :class:`LCMStats` snapshot.
        """
        return LCMStats(
            total_messages=self._conv_store.count_all(session_id),
            total_summaries=self._sum_store.count_all(session_id),
            max_depth=self._sum_store.get_max_depth(session_id),
            total_compactions=self._total_compactions,
            last_compaction_at=self._last_compaction_at,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close underlying database connections."""
        self._conv_store.close()
        self._sum_store.close()

    def __enter__(self) -> LCMEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
