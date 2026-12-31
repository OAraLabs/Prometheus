"""Tests for the LCM (Lossless Context Management) subsystem.

Covers types, FTS5 sanitisation, conversation store, summary store,
assembler, compactor, and the top-level LCMEngine.
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

# Import engine.messages first to avoid circular import in providers
from prometheus.engine.messages import ConversationMessage  # noqa: F401
from prometheus.memory.lcm_types import (
    AssemblyResult,
    CompactionConfig,
    CompactionResult,
    MessagePart,
    SummaryNode,
)
from prometheus.memory.lcm_fts5 import sanitize_fts5_query
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_summary_store import LCMSummaryStore
from prometheus.providers.base import ApiTextDeltaEvent
from tests.support.doubles import register_double


# ---------------------------------------------------------------------------
# Mock ModelProvider (for engine / compactor tests)
# ---------------------------------------------------------------------------


@register_double("lcm.MockProvider", replaces="prometheus.providers.base.ModelProvider")
class MockProvider:
    """Minimal provider that yields a single text delta with the canned response."""

    def __init__(self, response: str = "Summary of the conversation.") -> None:
        self._response = response

    async def stream_message(self, request):  # noqa: ANN001
        yield ApiTextDeltaEvent(text=self._response)


@register_double("lcm.MockSummarizer", replaces="prometheus.memory.lcm_summarize.LCMSummarizer")
class MockSummarizer:
    """Mock summarizer that bypasses the real model call."""

    def __init__(self, summary_text: str = "This is a mock summary.") -> None:
        self._text = summary_text
        self._consecutive_failures = 0

    async def summarize_messages(self, messages, *, session_id=None):
        return self._text

    async def summarize_summaries(self, summaries, *, session_id=None):
        return self._text

    def reset(self) -> None:
        self._consecutive_failures = 0

    @property
    def circuit_open(self) -> bool:
        return False


@register_double("lcm.RecordingProvider", replaces="prometheus.providers.base.ModelProvider")
class RecordingProvider(MockProvider):
    """MockProvider that also records every request it receives."""

    def __init__(self, response: str = "Summary of the conversation.") -> None:
        super().__init__(response)
        self.requests: list = []

    async def stream_message(self, request):  # noqa: ANN001
        self.requests.append(request)
        yield ApiTextDeltaEvent(text=self._response)


# ---------------------------------------------------------------------------
# LCM types
# ---------------------------------------------------------------------------


class TestLCMTypes:
    def test_message_part_defaults(self) -> None:
        msg = MessagePart(role="user", content="hello")
        assert msg.message_id  # non-empty UUID hex
        assert len(msg.message_id) == 32  # uuid4().hex length
        assert msg.timestamp > 0
        assert msg.role == "user"
        assert msg.content == "hello"
        assert msg.session_id == ""
        assert msg.turn_index == 0
        assert msg.token_count == 0

    def test_summary_node_defaults(self) -> None:
        node = SummaryNode(summary_text="A summary")
        assert node.id
        assert len(node.id) == 32
        assert node.parent_ids == []
        assert node.source_message_ids == []
        assert node.summary_text == "A summary"
        assert node.depth == 0
        assert node.token_count == 0
        assert node.is_leaf is True
        assert node.created_at > 0

    def test_compaction_config_defaults(self) -> None:
        cfg = CompactionConfig()
        assert cfg.context_threshold == 18_000
        assert cfg.fresh_tail_count == 32
        assert cfg.summary_model == ""  # the main model
        assert cfg.max_summary_depth == 5
        assert cfg.compaction_batch_size == 10


# ---------------------------------------------------------------------------
# FTS5 sanitisation
# ---------------------------------------------------------------------------


class TestFTS5Sanitize:
    def test_fts5_sanitize_basic(self) -> None:
        # Whitelist-tokenize-and-quote: every word survives as a quoted
        # literal token; operator characters become separators.
        result = sanitize_fts5_query('hello "world" AND (test*)')
        assert '"hello"' in result
        assert '"world"' in result
        assert '"test"' in result
        assert "(" not in result
        assert "*" not in result

    def test_fts5_sanitize_empty(self) -> None:
        assert sanitize_fts5_query("") == ""
        # All-punctuation yields empty after stripping
        assert sanitize_fts5_query('***""()') == ""
        assert sanitize_fts5_query("   ") == ""
        assert sanitize_fts5_query("...??!") == ""

    def test_fts5_sanitize_never_syntax_errors_against_real_fts5(self) -> None:
        """Property the old blocklist lacked: ANY sanitized non-empty query
        executes against a real FTS5 table. The live failure was
        'fts5: syntax error near "."' from a query containing a filename."""
        import sqlite3

        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
        conn.execute(
            "INSERT INTO t (body) VALUES "
            "('the daily briefing job lives in daily_briefing.py')"
        )
        nasty = [
            "what is wrong with daily_briefing.py?",   # the live failure shape
            "did we fix the scheduler...maybe?",
            "node.js vs python3.12",
            "what's the plan, exactly?",
            'a "quoted" phrase AND NOT (operators) OR NEAR/2 col:val ^boost',
            "semi;colons/slashes\\backslashes`ticks'",
        ]
        for q in nasty:
            safe = sanitize_fts5_query(q)
            if not safe:
                continue
            # must not raise
            conn.execute("SELECT rowid FROM t WHERE t MATCH ?", (safe,)).fetchall()

        # and the filename query actually FINDS the row (tokens match)
        safe = sanitize_fts5_query("daily_briefing.py")
        rows = conn.execute("SELECT rowid FROM t WHERE t MATCH ?", (safe,)).fetchall()
        assert rows, "sanitized filename query should match the indexed row"
        conn.close()


# ---------------------------------------------------------------------------
# LCMConversationStore
# ---------------------------------------------------------------------------


class TestConversationStore:
    @pytest.fixture()
    def store(self, tmp_path: Path) -> LCMConversationStore:
        db = tmp_path / "test_lcm.db"
        s = LCMConversationStore(db_path=db)
        yield s
        s.close()

    def _make_msg(
        self, role: str, content: str, session: str = "s1", turn: int = 0
    ) -> MessagePart:
        return MessagePart(
            role=role,
            content=content,
            session_id=session,
            turn_index=turn,
            token_count=len(content) // 4,
        )

    def test_conversation_store_insert_and_get(self, store: LCMConversationStore) -> None:
        m1 = self._make_msg("user", "hello world", turn=1)
        m2 = self._make_msg("assistant", "hi there", turn=2)
        store.insert_message(m1)
        store.insert_message(m2)

        messages = store.get_messages("s1")
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"

    def test_conversation_store_fresh_tail(self, store: LCMConversationStore) -> None:
        for i in range(10):
            store.insert_message(self._make_msg("user", f"msg {i}", turn=i))

        tail = store.get_fresh_tail("s1", count=3)
        assert len(tail) == 3
        # Should be the last 3, in chronological order
        assert tail[0].content == "msg 7"
        assert tail[1].content == "msg 8"
        assert tail[2].content == "msg 9"

    def test_conversation_store_mark_compacted(self, store: LCMConversationStore) -> None:
        msgs = []
        for i in range(5):
            m = self._make_msg("user", f"msg {i}", turn=i)
            store.insert_message(m)
            msgs.append(m)

        # Mark first 3 as compacted
        ids_to_compact = [m.message_id for m in msgs[:3]]
        affected = store.mark_compacted(ids_to_compact)
        assert affected == 3

        # Fresh tail (uncompacted) should now be only the last 2
        uncompacted_count = store.count_uncompacted("s1")
        assert uncompacted_count == 2

    def test_conversation_store_search(self, store: LCMConversationStore) -> None:
        store.insert_message(self._make_msg("user", "the quick brown fox", turn=1))
        store.insert_message(self._make_msg("user", "lazy dog sleeps", turn=2))
        store.insert_message(self._make_msg("user", "hello world", turn=3))

        results = store.search("fox")
        assert len(results) >= 1
        assert any("fox" in r.content for r in results)

        # Search for something that doesn't exist
        results = store.search("nonexistenttermxyz")
        assert len(results) == 0

    # ----------------------------------------------------------------
    # PR fix/memory-lcm-full-rewire (2026-05-26): tests for the five
    # methods that closed the LCMEngine ⇄ LCMConversationStore contract
    # gap.  Pre-PR-#21, these methods only existed as monkey-patches
    # in tests; the production paths AttributeError'd.
    # ----------------------------------------------------------------

    def test_add_message_uses_arg_session_id(self, store: LCMConversationStore) -> None:
        """``add_message(session_id, msg)`` overwrites ``msg.session_id``."""
        msg = MessagePart(role="user", content="hello", session_id="WRONG", turn_index=0)
        mid = store.add_message("right-session", msg)
        assert mid
        rows = store.get_messages("right-session")
        assert len(rows) == 1
        assert rows[0].content == "hello"
        # And the wrong session_id should have nothing.
        assert store.get_messages("WRONG") == []

    def test_count_all_includes_compacted(self, store: LCMConversationStore) -> None:
        for i in range(5):
            store.insert_message(
                MessagePart(role="user", content=f"m{i}", session_id="s1", turn_index=i)
            )
        # Mark two as compacted
        rows = store.get_messages("s1")
        store.mark_compacted([rows[0].message_id, rows[1].message_id])
        assert store.count_all("s1") == 5
        assert store.count_uncompacted("s1") == 3

    def test_count_all_empty(self, store: LCMConversationStore) -> None:
        assert store.count_all("never-existed") == 0

    def test_get_all_messages_includes_compacted_ordered_by_turn(
        self, store: LCMConversationStore
    ) -> None:
        for i in range(4):
            store.insert_message(
                MessagePart(role="user", content=f"m{i}", session_id="s1", turn_index=i)
            )
        rows = store.get_messages("s1")
        store.mark_compacted([rows[1].message_id])  # m1 compacted
        all_msgs = store.get_all_messages("s1")
        assert [m.content for m in all_msgs] == ["m0", "m1", "m2", "m3"]

    def test_get_uncompacted_messages_filters_and_orders(
        self, store: LCMConversationStore
    ) -> None:
        for i in range(4):
            store.insert_message(
                MessagePart(role="user", content=f"m{i}", session_id="s1", turn_index=i)
            )
        rows = store.get_messages("s1")
        store.mark_compacted([rows[0].message_id, rows[2].message_id])
        uncompacted = store.get_uncompacted_messages("s1")
        assert [m.content for m in uncompacted] == ["m1", "m3"]

    def test_messages_since_strictly_greater(self, store: LCMConversationStore) -> None:
        """``messages_since`` uses ``>`` not ``>=`` — boundary excluded."""
        t0 = 1000.0
        # Three messages at t0, t0+1, t0+2
        for i in range(3):
            store.insert_message(
                MessagePart(
                    role="user", content=f"m{i}",
                    session_id="s1", turn_index=i,
                    timestamp=t0 + i,
                )
            )
        # watermark = t0 → should return m1, m2 (NOT m0)
        result = store.messages_since(t0)
        assert [m.content for m in result] == ["m1", "m2"]
        # watermark = t0 + 2 → returns nothing (boundary excluded)
        assert store.messages_since(t0 + 2) == []
        # watermark = 0 → returns all
        assert len(store.messages_since(0.0)) == 3

    def test_messages_since_session_filter(self, store: LCMConversationStore) -> None:
        store.insert_message(MessagePart(role="user", content="a", session_id="s1",
                                          timestamp=1.0))
        store.insert_message(MessagePart(role="user", content="b", session_id="s2",
                                          timestamp=2.0))
        store.insert_message(MessagePart(role="user", content="c", session_id="s1",
                                          timestamp=3.0))
        # No session_id: all sessions
        all_msgs = store.messages_since(0.0)
        assert len(all_msgs) == 3
        # session_id="s1": just s1
        s1 = store.messages_since(0.0, session_id="s1")
        assert [m.content for m in s1] == ["a", "c"]

    def test_messages_since_compacted_filter(self, store: LCMConversationStore) -> None:
        """Default ``include_compacted=False`` — compacted rows skipped."""
        store.insert_message(MessagePart(role="user", content="a", session_id="s1",
                                          timestamp=1.0))
        store.insert_message(MessagePart(role="user", content="b", session_id="s1",
                                          timestamp=2.0))
        rows = store.get_messages("s1")
        store.mark_compacted([rows[0].message_id])
        # Default skips compacted
        default = store.messages_since(0.0)
        assert [m.content for m in default] == ["b"]
        # Override includes them
        with_compacted = store.messages_since(0.0, include_compacted=True)
        assert [m.content for m in with_compacted] == ["a", "b"]

    def test_messages_since_limit_honored(self, store: LCMConversationStore) -> None:
        for i in range(10):
            store.insert_message(
                MessagePart(role="user", content=f"m{i}", session_id="s1",
                            timestamp=float(i + 1))
            )
        result = store.messages_since(0.0, limit=3)
        assert len(result) == 3
        # Ordered ASC, so we get the earliest three
        assert [m.content for m in result] == ["m0", "m1", "m2"]

    def test_has_message(self, store: LCMConversationStore) -> None:
        msg = MessagePart(role="user", content="x", session_id="s1", turn_index=0)
        mid = store.insert_message(msg)
        assert store.has_message(mid) is True
        assert store.has_message("no-such-id") is False
        assert store.has_message("") is False


# ---------------------------------------------------------------------------
# LCMSummaryStore
# ---------------------------------------------------------------------------


class TestSummaryStore:
    @pytest.fixture()
    def store(self, tmp_path: Path) -> LCMSummaryStore:
        db = tmp_path / "test_lcm.db"
        s = LCMSummaryStore(db_path=db)
        yield s
        s.close()

    def test_summary_store_insert_and_get(self, store: LCMSummaryStore) -> None:
        node = SummaryNode(
            summary_text="User discussed deployment strategy",
            depth=0,
            token_count=10,
        )
        nid = store.insert_summary(node)
        assert nid == node.id

        retrieved = store.get_by_id(nid)
        assert retrieved is not None
        assert retrieved.summary_text == "User discussed deployment strategy"
        assert retrieved.is_leaf is True

    def test_summary_store_leaf_tracking(self, store: LCMSummaryStore) -> None:
        parent = SummaryNode(summary_text="Parent summary", depth=0)
        store.insert_summary(parent)

        # Parent should be a leaf initially
        assert store.get_by_id(parent.id).is_leaf is True

        # Insert child that references parent
        child = SummaryNode(
            summary_text="Child summary",
            parent_ids=[parent.id],
            depth=1,
        )
        store.insert_summary(child)

        # Parent should no longer be a leaf
        assert store.get_by_id(parent.id).is_leaf is False
        # Child should be a leaf
        assert store.get_by_id(child.id).is_leaf is True

    def test_summary_store_get_by_depth(self, store: LCMSummaryStore) -> None:
        for depth in (0, 0, 1, 1, 2):
            store.insert_summary(SummaryNode(summary_text=f"depth-{depth}", depth=depth))

        depth_0 = store.get_by_depth(0)
        assert len(depth_0) == 2
        depth_1 = store.get_by_depth(1)
        assert len(depth_1) == 2
        depth_2 = store.get_by_depth(2)
        assert len(depth_2) == 1

    def test_summary_store_search(self, store: LCMSummaryStore) -> None:
        store.insert_summary(SummaryNode(summary_text="deployment pipeline configuration"))
        store.insert_summary(SummaryNode(summary_text="user authentication flow"))
        store.insert_summary(SummaryNode(summary_text="database migration steps"))

        results = store.search("deployment")
        assert len(results) >= 1
        assert any("deployment" in r.summary_text for r in results)

        results = store.search("nonexistenttermxyz")
        assert len(results) == 0

    def test_summary_store_search_accepts_session_id_kwarg(
        self, store: LCMSummaryStore
    ) -> None:
        """Regression: `lcm_expand_query` and `lcm_grep` call search() with
        session_id=. Before this fix, that raised TypeError: "search() got
        an unexpected keyword argument 'session_id'". The kwarg is now
        accepted, and when None it behaves exactly like the unfiltered
        form."""
        store.insert_summary(SummaryNode(summary_text="deployment pipeline"))
        # No session_id given → legacy behavior preserved.
        results = store.search("deployment", session_id=None)
        assert len(results) >= 1
        assert any("deployment" in r.summary_text for r in results)

    def test_summary_store_search_filters_by_session_id(
        self, tmp_path: Path
    ) -> None:
        """With session_id set, only summaries whose source_message_ids
        include at least one message in that session are returned. Uses a
        real conversation store on the same db so the JOIN works."""
        db = tmp_path / "test_session_filter.db"
        conv = LCMConversationStore(db_path=db)
        sums = LCMSummaryStore(db_path=db)
        try:
            # Session s1: two messages about deployment.
            m1 = MessagePart(
                role="user",
                content="deploy to prod",
                timestamp=time.time(),
                message_id=uuid4().hex,
                session_id="s1",
                turn_index=1,
            )
            m2 = MessagePart(
                role="assistant",
                content="rolling out deployment",
                timestamp=time.time(),
                message_id=uuid4().hex,
                session_id="s1",
                turn_index=2,
            )
            # Session s2: one message, also about deployment.
            m3 = MessagePart(
                role="user",
                content="deploy staging env",
                timestamp=time.time(),
                message_id=uuid4().hex,
                session_id="s2",
                turn_index=1,
            )
            for m in (m1, m2, m3):
                conv.insert_message(m)

            # Two summary nodes: one references s1 messages, the other
            # references s2 message. Both match "deployment" via FTS.
            s1_summary = SummaryNode(
                summary_text="deployment to prod — discussion",
                source_message_ids=[m1.message_id, m2.message_id],
                depth=0,
            )
            s2_summary = SummaryNode(
                summary_text="deployment to staging — notes",
                source_message_ids=[m3.message_id],
                depth=0,
            )
            sums.insert_summary(s1_summary)
            sums.insert_summary(s2_summary)

            # Unfiltered: both returned.
            all_matches = sums.search("deployment")
            all_ids = {n.id for n in all_matches}
            assert s1_summary.id in all_ids
            assert s2_summary.id in all_ids

            # Session s1: only the s1-linked summary.
            s1_matches = sums.search("deployment", session_id="s1")
            s1_ids = {n.id for n in s1_matches}
            assert s1_summary.id in s1_ids
            assert s2_summary.id not in s1_ids

            # Session s2: only the s2-linked summary.
            s2_matches = sums.search("deployment", session_id="s2")
            s2_ids = {n.id for n in s2_matches}
            assert s2_summary.id in s2_ids
            assert s1_summary.id not in s2_ids

            # Unknown session → empty.
            unknown = sums.search("deployment", session_id="does-not-exist")
            assert unknown == []
        finally:
            sums.close()
            conv.close()


# ---------------------------------------------------------------------------
# LCMAssembler (fresh-only and with-summaries)
# ---------------------------------------------------------------------------


class TestAssembler:
    """Test the assembler using the real conversation and summary stores.

    The assembler calls methods on the stores that may differ from the raw
    LCMConversationStore/LCMSummaryStore API (get_uncompacted_messages,
    count_all, get_all_messages, get_leaf_summaries).  We patch those on
    the store instances so the assembler can run against the real SQLite
    stores.
    """

    @pytest.fixture()
    def stores(self, tmp_path: Path):
        db = tmp_path / "asm.db"
        conv = LCMConversationStore(db_path=db)
        sums = LCMSummaryStore(db_path=db)
        yield conv, sums
        conv.close()
        sums.close()

    def _insert_messages(self, conv: LCMConversationStore, count: int, session: str = "s1"):
        msgs = []
        for i in range(count):
            m = MessagePart(
                role="user" if i % 2 == 0 else "assistant",
                content=f"message number {i} with some text for tokens",
                session_id=session,
                turn_index=i,
                token_count=10,
            )
            conv.insert_message(m)
            msgs.append(m)
        return msgs

    def test_assembler_fresh_only(self, stores) -> None:
        conv, sums = stores
        msgs = self._insert_messages(conv, 5)

        # Patch the store methods that the assembler expects
        conv.get_uncompacted_messages = lambda sid: conv.get_messages(sid)
        conv.count_all = lambda sid: len(conv.get_messages(sid))
        conv.get_all_messages = lambda sid: conv.get_messages(sid)
        sums.get_leaf_summaries = lambda sid: []

        from prometheus.memory.lcm_assembler import LCMAssembler

        config = CompactionConfig(fresh_tail_count=32)
        assembler = LCMAssembler(conv, sums, config)
        result = assembler.assemble("s1", token_budget=50000)

        assert isinstance(result, AssemblyResult)
        assert len(result.fresh_messages) == 5
        assert len(result.summaries) == 0

    def test_assembler_with_summaries(self, stores) -> None:
        conv, sums = stores
        self._insert_messages(conv, 5)

        summary_node = SummaryNode(
            summary_text="Earlier the user discussed architecture",
            depth=0,
            token_count=10,
            is_leaf=True,
        )
        sums.insert_summary(summary_node)

        # Patch store methods
        conv.get_uncompacted_messages = lambda sid: conv.get_messages(sid)
        conv.count_all = lambda sid: len(conv.get_messages(sid))
        conv.get_all_messages = lambda sid: conv.get_messages(sid)
        sums.get_leaf_summaries = lambda sid: [summary_node]

        from prometheus.memory.lcm_assembler import LCMAssembler

        config = CompactionConfig(fresh_tail_count=32)
        assembler = LCMAssembler(conv, sums, config)
        result = assembler.assemble("s1", token_budget=50000)

        assert len(result.summaries) == 1
        assert result.summaries[0].summary_text == "Earlier the user discussed architecture"
        assert len(result.fresh_messages) == 5

        # Verify preamble formatting
        preamble = assembler.format_summary_preamble(result.summaries)
        assert "[Earlier conversation context (compressed)]" in preamble
        assert "architecture" in preamble

    def test_summary_store_session_scoped_accessors(self, stores) -> None:
        # Regression + session-scoping: the assembler/compactor call
        # get_leaf_summaries(session_id), add_summary(session_id, node), get_max_depth,
        # get_leaf_summaries_at_depth, mark_non_leaf — none existed, so assemble raised
        # AttributeError → /api/lcm reported 0. They must exist AND isolate sessions.
        _, sums = stores
        sums.add_summary("s1", SummaryNode(summary_text="s1 leaf", depth=0))
        sums.add_summary("s2", SummaryNode(summary_text="s2 leaf", depth=0))
        s1 = sums.get_leaf_summaries("s1")
        assert len(s1) == 1 and s1[0].summary_text == "s1 leaf"
        assert sums.get_leaf_summaries("s2")[0].summary_text == "s2 leaf"  # isolated
        assert sums.get_leaf_summaries("nope") == []
        assert sums.get_max_depth("s1") == 0 and sums.get_max_depth("nope") == 0
        assert len(sums.get_leaf_summaries_at_depth("s1", 0)) == 1
        assert sums.get_leaf_summaries_at_depth("s1", 1) == []
        sums.mark_non_leaf([s1[0].id])
        assert sums.get_leaf_summaries("s1") == []  # no longer a leaf

    def test_assemble_real_stores_no_patch(self, stores) -> None:
        # The PRODUCTION path: assemble against the real stores with NO monkeypatching
        # of get_leaf_summaries. This is exactly what GET /api/lcm does; it used to
        # raise AttributeError and report 0 tokens.
        conv, sums = stores
        self._insert_messages(conv, 5)
        from prometheus.memory.lcm_assembler import LCMAssembler

        config = CompactionConfig(fresh_tail_count=32)
        assembler = LCMAssembler(conv, sums, config)
        result = assembler.assemble("s1", token_budget=50000)  # must NOT raise
        assert isinstance(result, AssemblyResult)
        assert len(result.fresh_messages) == 5
        assert result.total_tokens > 0  # the number the Status card shows — now non-zero
        assert result.summaries == []  # no summaries for s1 yet

    async def test_compaction_runs_and_is_session_scoped(self, stores) -> None:
        # End-to-end: compaction was dead (AttributeError on add_summary /
        # get_leaf_summaries / get_max_depth / get_leaf_summaries_at_depth). It must now
        # run, create session-scoped leaf summaries, mark sources compacted, and leave
        # other sessions untouched.
        conv, sums = stores
        self._insert_messages(conv, 10, session="s1")
        self._insert_messages(conv, 3, session="s2")
        from prometheus.memory.lcm_compaction import LCMCompactor

        class _FakeSummarizer:
            async def summarize_messages(self, messages, *, session_id=None):
                return f"summary of {len(messages)} messages"

            async def summarize_summaries(self, nodes, *, session_id=None):
                return f"meta-summary of {len(nodes)} nodes"

        config = CompactionConfig(fresh_tail_count=2, compaction_batch_size=3)
        compactor = LCMCompactor(conv, sums, _FakeSummarizer(), config)
        result = await compactor.compact("s1")  # must NOT raise (was AttributeError)

        assert result.summaries_created >= 1
        assert result.messages_compacted >= 1
        assert len(sums.get_leaf_summaries("s1")) >= 1  # s1 got summaries
        assert sums.get_leaf_summaries("s2") == []  # session isolation
        assert conv.count_uncompacted("s1") <= config.fresh_tail_count + config.compaction_batch_size


# ---------------------------------------------------------------------------
# LCMCompactor.should_compact
# ---------------------------------------------------------------------------


class TestCompactor:
    def test_compactor_should_compact(self, tmp_path: Path) -> None:
        db = tmp_path / "compact.db"
        conv = LCMConversationStore(db_path=db)
        sums = LCMSummaryStore(db_path=db)

        config = CompactionConfig(fresh_tail_count=5, compaction_batch_size=3)

        # Insert messages -- need more than fresh_tail_count + compaction_batch_size
        for i in range(10):
            conv.insert_message(
                MessagePart(
                    role="user",
                    content=f"message {i}",
                    session_id="s1",
                    turn_index=i,
                    token_count=5,
                )
            )

        from prometheus.memory.lcm_compaction import LCMCompactor
        from prometheus.memory.lcm_summarize import LCMSummarizer

        summarizer = LCMSummarizer(MockProvider())
        compactor = LCMCompactor(conv, sums, summarizer, config)

        # 10 uncompacted > 5 (tail) + 3 (batch) = 8, so should compact
        assert compactor.should_compact("s1") is True

        conv.close()
        sums.close()

    def test_compactor_should_not_compact_below_threshold(self, tmp_path: Path) -> None:
        db = tmp_path / "compact2.db"
        conv = LCMConversationStore(db_path=db)
        sums = LCMSummaryStore(db_path=db)

        config = CompactionConfig(fresh_tail_count=5, compaction_batch_size=3)

        # Only 5 messages -- not enough to exceed threshold
        for i in range(5):
            conv.insert_message(
                MessagePart(
                    role="user",
                    content=f"message {i}",
                    session_id="s1",
                    turn_index=i,
                    token_count=5,
                )
            )

        from prometheus.memory.lcm_compaction import LCMCompactor
        from prometheus.memory.lcm_summarize import LCMSummarizer

        summarizer = LCMSummarizer(MockProvider())
        compactor = LCMCompactor(conv, sums, summarizer, config)

        # 5 uncompacted <= 5 + 3 = 8, so should NOT compact
        assert compactor.should_compact("s1") is False

        conv.close()
        sums.close()


# ---------------------------------------------------------------------------
# LCMSummarizer — REAL model-call path
# ---------------------------------------------------------------------------


class TestRealSummarizerCallPath:
    """Drive the real LCMSummarizer._call_model through a scripted provider.

    Regression guard (2026-06 audit C1): _call_model built
    ``ConversationMessage(role="user", content=<str>)`` — content is typed
    ``list[ContentBlock]``, so every summarization call raised ValidationError
    and compaction never produced a single summary row in production. No prior
    test caught it because compaction tests used MockSummarizer/_FakeSummarizer
    (bypassing _call_model) and the only real-LCMSummarizer tests stopped at
    should_compact(). These tests assert produced OUTPUT, not just that a call
    happened.
    """

    async def test_summarize_messages_real_call_path(self) -> None:
        from prometheus.memory.lcm_summarize import LCMSummarizer

        provider = RecordingProvider("Scripted message summary.")
        summarizer = LCMSummarizer(provider)
        messages = [
            MessagePart(role="user", content="hello", session_id="s1", turn_index=0),
            MessagePart(role="assistant", content="hi!", session_id="s1", turn_index=1),
        ]
        result = await summarizer.summarize_messages(messages)
        assert result == "Scripted message summary."
        assert summarizer.circuit_open is False

        # Pin the exact bug shape: the request must carry the prompt as
        # content BLOCKS (list), never a raw str.
        [request] = provider.requests
        content = request.messages[0].content
        assert isinstance(content, list)
        assert "hello" in content[0].text and "hi!" in content[0].text

    async def test_summarize_summaries_real_call_path(self) -> None:
        from prometheus.memory.lcm_summarize import LCMSummarizer

        provider = RecordingProvider("Scripted merged summary.")
        summarizer = LCMSummarizer(provider)
        nodes = [
            SummaryNode(summary_text="first leaf", depth=0),
            SummaryNode(summary_text="second leaf", depth=0),
        ]
        result = await summarizer.summarize_summaries(nodes)
        assert result == "Scripted merged summary."

        [request] = provider.requests
        content = request.messages[0].content
        assert isinstance(content, list)
        assert "first leaf" in content[0].text and "second leaf" in content[0].text

    async def test_compaction_e2e_real_summarizer_creates_summary_rows(
        self, tmp_path: Path
    ) -> None:
        """Real LCMCompactor + real LCMSummarizer + scripted provider: summary
        node rows must actually land in the summary store and sources must be
        marked compacted (in production this had never happened — 0 rows)."""
        from prometheus.memory.lcm_compaction import LCMCompactor
        from prometheus.memory.lcm_summarize import LCMSummarizer

        db = tmp_path / "real_e2e.db"
        conv = LCMConversationStore(db_path=db)
        sums = LCMSummaryStore(db_path=db)
        config = CompactionConfig(fresh_tail_count=2, compaction_batch_size=3)
        summarizer = LCMSummarizer(MockProvider("Real-path e2e summary."))
        compactor = LCMCompactor(conv, sums, summarizer, config)

        for i in range(10):
            conv.insert_message(
                MessagePart(
                    role="user",
                    content=f"message {i}",
                    session_id="s1",
                    turn_index=i,
                    token_count=5,
                )
            )
        assert compactor.should_compact("s1") is True

        result = await compactor.compact("s1")

        assert result.summaries_created >= 1
        assert result.messages_compacted >= 1
        leaves = sums.get_leaf_summaries("s1")
        assert len(leaves) >= 1
        # The stored row carries the REAL model-path output, verbatim.
        assert leaves[0].summary_text == "Real-path e2e summary."
        assert summarizer.circuit_open is False
        conv.close()
        sums.close()


# ---------------------------------------------------------------------------
# LCMEngine (integration)
# ---------------------------------------------------------------------------


class TestLCMEngine:
    async def test_engine_ingest_and_assemble(self, tmp_path: Path) -> None:
        db = tmp_path / "engine.db"
        provider = MockProvider("Summary of conversation so far.")
        config = CompactionConfig(fresh_tail_count=5, compaction_batch_size=3)

        from prometheus.memory.lcm_engine import LCMEngine

        engine = LCMEngine(provider, config=config, db_path=db)

        # PR fix/memory-lcm-full-rewire (2026-05-26): the four
        # _conv_store.* monkey-patches that used to live here are gone —
        # the methods (add_message, count_all, get_all_messages,
        # get_uncompacted_messages) are now part of the real
        # LCMConversationStore contract.
        #
        # TODO (separate PR): _sum_store.get_leaf_summaries and
        # .get_leaf_summaries_at_depth are still missing on
        # LCMSummaryStore. Stubbed here so this test (which exercises
        # the assembler path) keeps passing. Remove this shim once
        # LCMSummaryStore implements the methods properly.
        engine._sum_store.get_leaf_summaries = lambda sid: []

        try:
            mid = await engine.ingest("s1", "user", "Hello!", turn_index=0)
            assert mid  # non-empty id
            mid2 = await engine.ingest("s1", "assistant", "Hi there!", turn_index=1)
            assert mid2

            result = engine.assemble("s1", token_budget=50000)
            assert isinstance(result, AssemblyResult)
            assert len(result.fresh_messages) == 2
        finally:
            engine.close()

    async def test_engine_is_ingested(self, tmp_path: Path) -> None:
        """PR fix/memory-lcm-full-rewire — LCMEngine.is_ingested
        returns True for persisted message_ids, False otherwise."""
        from prometheus.memory.lcm_engine import LCMEngine
        engine = LCMEngine(MockProvider("ok"), db_path=tmp_path / "isin.db")
        try:
            assert engine.is_ingested("not-a-real-id") is False
            assert engine.is_ingested("") is False
            mid = await engine.ingest("s1", "user", "hello", turn_index=0)
            assert engine.is_ingested(mid) is True
        finally:
            engine.close()

    def test_engine_ingest_sync(self, tmp_path: Path) -> None:
        """PR fix/memory-lcm-full-rewire — ingest_sync is the sync
        sibling used by ChatSession.add_result_messages (which can't
        await)."""
        from prometheus.memory.lcm_engine import LCMEngine
        engine = LCMEngine(MockProvider("ok"), db_path=tmp_path / "isync.db")
        try:
            mid = engine.ingest_sync(
                session_id="s-sync", role="user",
                content="written via sync path", turn_index=0,
            )
            assert mid
            assert engine.is_ingested(mid) is True
            rows = engine._conv_store.get_messages("s-sync")
            assert len(rows) == 1
            assert rows[0].content == "written via sync path"
        finally:
            engine.close()

    async def test_engine_compact(self, tmp_path: Path) -> None:
        db = tmp_path / "engine_compact.db"
        provider = MockProvider("This is a summary of the batch.")
        config = CompactionConfig(
            fresh_tail_count=3,
            compaction_batch_size=2,
        )

        from prometheus.memory.lcm_engine import LCMEngine

        engine = LCMEngine(provider, config=config, db_path=db)

        # Replace the summarizer with a mock that bypasses ConversationMessage validation
        engine._summarizer = MockSummarizer("Mock summary of compacted messages.")
        engine._compactor._summarizer = engine._summarizer

        # PR fix/memory-lcm-full-rewire (2026-05-26): the four
        # _conv_store.* monkey-patches that used to live here are gone —
        # the real LCMConversationStore now implements add_message,
        # count_all, get_all_messages, and get_uncompacted_messages with
        # the same behaviour the shims provided.

        # Track summaries per session
        _session_summaries: dict[str, list] = {}

        original_sum_insert = engine._sum_store.insert_summary

        def add_summary_shim(session_id, node):
            _session_summaries.setdefault(session_id, []).append(node)
            return original_sum_insert(node)

        engine._sum_store.add_summary = add_summary_shim
        engine._sum_store.get_leaf_summaries = lambda sid: [
            n for n in _session_summaries.get(sid, []) if n.is_leaf
        ]
        engine._sum_store.get_leaf_summaries_at_depth = (
            lambda sid, d: [n for n in _session_summaries.get(sid, []) if n.depth == d and n.is_leaf]
        )
        engine._sum_store.get_max_depth = lambda sid: max(
            (n.depth for n in _session_summaries.get(sid, [])), default=0
        )
        engine._sum_store.mark_non_leaf = lambda ids: None
        engine._sum_store.count_all = lambda sid: len(_session_summaries.get(sid, []))

        try:
            # Ingest enough messages to trigger compaction
            for i in range(10):
                await engine.ingest("s1", "user" if i % 2 == 0 else "assistant", f"msg {i}", turn_index=i)

            result = await engine.compact("s1")
            assert isinstance(result, CompactionResult)
            # With 10 msgs, fresh_tail=3, batch_size=2, we compact 7 msgs in ~3-4 batches
            assert result.summaries_created > 0
            assert result.messages_compacted > 0
        finally:
            engine.close()
