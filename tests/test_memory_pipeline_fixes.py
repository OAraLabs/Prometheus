"""Regression tests for the memory pipeline plumbing fixes:

1. Side calls send ``tool_choice="none"`` and ``suppress_tools=True`` so
   ``LlamaCppProvider`` never attaches the boot tool-calling GBNF grammar.
2. ``MemoryExtractor`` holds ``extractor_cursors`` AND records a telemetry
   failure when the model emits JSON-shaped garbage (e.g. a forced tool call),
   while consuming genuine empty replies.
3. ``MemoryConsolidator`` exempts ``manual=1`` (``/note``) facts from decay,
   tombstoning, and ambient-duplicate deletion.
4. ``doctor`` alarms when memory extraction runs N+ times with 0 facts persisted
   (or records JSON parse failures).
5. The junk filter blocks empty-conversation chatter and test/eval/probe
   artifacts from becoming facts or wiki pages.
6. ``oara memory-repair`` runs dry-run by default and, under ``--apply``, takes
   a WAL-safe backup, archives (never deletes) junk facts and wiki pages,
   recomputes decayed confidence, restores ``/note`` confidence, and rewinds
   ``extractor_cursors``.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from prometheus.adapter.enforcer import StructuredOutputEnforcer
from prometheus.cli.doctor import check_memory_extraction_yield
from prometheus.cli.memory_repair import add_memory_repair_subparser, run_memory_repair
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.learning.llm_envelope import LLMCallEnvelope
from prometheus.memory.entity_validation import (
    archive_dropped_fact,
    classify_entity,
    classify_fact,
    count_archived_junk_facts,
)
from prometheus.memory.extractor import MemoryExtractor
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_types import MessagePart
from prometheus.memory.repair import apply_memory_repair, plan_memory_repair
from prometheus.memory.store import EXTRACTOR_GLOBAL_SCOPE, MemoryStore
from prometheus.memory.wiki_compiler import WikiCompiler
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
)
from prometheus.providers.llama_cpp import LlamaCppProvider
from prometheus.sentinel import memory_consolidator as mc
from prometheus.sentinel.memory_consolidator import MemoryConsolidator
from prometheus.telemetry.tracker import ToolCallTelemetry

DAY = 86400.0
T0 = 1_800_000_000.0

_SAMPLE_TOOLS = [
    {
        "name": "memory",
        "input_schema": {
            "type": "object",
            "properties": {"operation": {"type": "string"}},
            "required": ["operation"],
        },
    },
    {
        "name": "tool_search",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]


class _CapturingProvider:
    provider_name = "llama_cpp"

    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply
        self.requests: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        yield ApiTextDeltaEvent(text=self.reply)
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=[TextBlock(text=self.reply)]),
            usage=UsageSnapshot(input_tokens=10, output_tokens=5),
        )


# ---------------------------------------------------------------------------
# 1. Side calls drop boot GBNF grammar via tool_choice="none"
# ---------------------------------------------------------------------------

def test_llm_envelope_side_call_drops_llama_cpp_tool_grammar():
    capturing = _CapturingProvider(reply='{"entity_name": "Workshop", "fact": "local-first"}')
    envelope = LLMCallEnvelope(subsystem="memory_extractor", on_failure="raise")

    out = asyncio.run(
        envelope.call(
            provider=capturing,
            model="local-9b",
            prompt="Extract facts as JSON.",
            operation="extract_memory_batch",
        )
    )
    assert "Workshop" in out
    assert len(capturing.requests) == 1
    req = capturing.requests[0]
    assert req.suppress_tools is True
    assert req.tool_choice == "none"
    assert req.tools == []

    enforcer = StructuredOutputEnforcer()
    boot_grammar = enforcer.generate_grammar(_SAMPLE_TOOLS)
    provider = LlamaCppProvider(base_url="http://127.0.0.1:8092", grammar=boot_grammar)
    payload = provider._build_request_payload(req)

    assert "grammar" not in payload
    assert "tools" not in payload
    assert "tool_choice" not in payload


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/prometheus/learning/llm_envelope.py",
        "src/prometheus/tools/builtin/vision.py",
        "src/prometheus/context/compression.py",
        "src/prometheus/memory/lcm_summarize.py",
        "src/prometheus/learning/gepa.py",
        "src/prometheus/learning/video_ingest/vision_digest.py",
        "src/prometheus/hooks/executor.py",
        "src/prometheus/documents/ai.py",
        "src/prometheus/jobs/daily_briefing.py",
        "src/prometheus/engine/session_titles.py",
        "src/prometheus/symbiote/scout.py",
        "src/prometheus/symbiote/harvest.py",
    ],
)
def test_every_side_call_module_sets_tool_choice_none(rel_path):
    root = Path(__file__).resolve().parents[1]
    src = (root / rel_path).read_text(encoding="utf-8")
    assert 'tool_choice="none"' in src, f"{rel_path} must set tool_choice='none' on side calls"


# ---------------------------------------------------------------------------
# 2. Parse failure holds cursor AND records a telemetry failure
# ---------------------------------------------------------------------------

def test_extractor_holds_cursor_and_records_failure_on_json_parse_failure(tmp_path):
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    telemetry = ToolCallTelemetry(db_path=tmp_path / "telemetry.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    msg = MessagePart(role="user", content="Prometheus runs on workshop-box", session_id="telegram:1")
    conv.insert_message(msg)

    responses = iter([
        '{"name": "memory", "arguments": {"operation": "extract", "target": "structured_facts"}}',
        '{"entity_type": "place", "entity_name": "workshop-box", "fact": "Prometheus runs on workshop-box", "confidence": 0.9}',
    ])

    ext = MemoryExtractor(
        store=store,
        provider=object(),
        lcm_conversation_store=conv,
        telemetry=telemetry,
    )

    async def _fake_call(prompt: str) -> str:
        return next(responses)

    ext._call_model = _fake_call  # type: ignore[method-assign]

    # First pass: forced tool-call JSON -> 0 facts, cursor held, failure recorded.
    count1, facts1 = asyncio.run(ext.run_once())
    assert count1 == 0
    assert facts1 == []
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == 0
    assert store.get_extractor_cursor("telegram:1") == 0

    conn = sqlite3.connect(str(tmp_path / "telemetry.db"))
    try:
        sf = conn.execute(
            "SELECT subsystem, operation, exception_type FROM silent_failures"
        ).fetchall()
        runs = conn.execute(
            "SELECT subsystem, operation, outcome FROM subsystem_runs"
        ).fetchall()
    finally:
        conn.close()
    assert ("memory_extractor", "parse_memory_batch", "ValueError") in sf
    assert ("memory_extractor", "parse_memory_batch", "failed") in runs

    # Second pass: valid JSON fact -> persisted, cursor advances.
    count2, facts2 = asyncio.run(ext.run_once())
    assert count2 == 1
    assert len(facts2) == 1
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == msg.row_id
    assert store.get_extractor_cursor("telegram:1") == msg.row_id


@pytest.mark.parametrize("empty_reply", ["", "Nothing worth remembering.", "[]", '{"facts": []}'])
def test_extractor_still_consumes_valid_empty_replies(tmp_path, empty_reply):
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    msg = MessagePart(role="user", content="hello", session_id="telegram:1")
    conv.insert_message(msg)

    ext = MemoryExtractor(store=store, provider=object(), lcm_conversation_store=conv)

    async def _fake_call(prompt: str) -> str:
        return empty_reply

    ext._call_model = _fake_call  # type: ignore[method-assign]

    count, facts = asyncio.run(ext.run_once())
    assert count == 0
    assert facts == []
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == msg.row_id


# ---------------------------------------------------------------------------
# 3. /note (manual=1) exempt from decay, tombstoning, and ambient dedup
# ---------------------------------------------------------------------------

def test_consolidator_protects_manual_notes_from_decay_tombstone_and_dedup(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "time", SimpleNamespace(time=lambda: T0))
    store = MemoryStore(db_path=tmp_path / "memory.db")

    manual_id = store.persist_memory(
        "note", "Notes", "Prefer concise technical updates", 1.0,
        source_event_ids=["manual"], manual=True,
    )
    store.update_memory(manual_id, last_mentioned=T0 - 365 * DAY)

    ambient_id = store.persist_memory(
        "person", "Bob", "Bob works in Seattle", 0.8,
        source_event_ids=["e1"], manual=False,
    )
    store.update_memory(ambient_id, last_mentioned=T0 - 365 * DAY)

    legacy_manual_id = store.persist_memory(
        "note", "Legacy", "Keep local-first defaults", 0.05,
        source_event_ids=["manual"], manual=True,
    )

    manual_dup_id = store.persist_memory(
        "project", "Prometheus", "Prometheus uses SQLite for local memory", 0.5,
        source_event_ids=["manual"], manual=True,
    )
    ambient_dup_id = store.persist_memory(
        "project", "Prometheus", "Prometheus uses SQLite for local memory store", 0.95,
        source_event_ids=["e2"], manual=False,
    )
    assert manual_dup_id != ambient_dup_id

    con = MemoryConsolidator(store, stale_days=90, decay_rate=0.05, min_confidence=0.1)
    result = con.consolidate()

    assert store.get_memory(manual_id)["confidence"] == pytest.approx(1.0)
    assert store.get_memory(ambient_id)["confidence"] < 0.8
    assert store.get_memory(legacy_manual_id) is not None
    assert store.get_memory(manual_dup_id) is not None
    assert store.get_memory(ambient_dup_id) is None
    assert result.duplicates_merged == 1
    assert result.tombstoned == 0


# ---------------------------------------------------------------------------
# 4. Doctor alarm for 0 facts in N runs
# ---------------------------------------------------------------------------

def test_doctor_alarms_on_zero_facts_in_n_runs_and_clears_when_healthy(tmp_path):
    tdb = tmp_path / "telemetry.db"
    mdb = tmp_path / "memory.db"
    ToolCallTelemetry(db_path=tdb)
    store = MemoryStore(db_path=mdb)

    # Seed an old fact at T0 - 10 days
    old_id = store.persist_memory("project", "Atlas", "Atlas runs on Linux", 0.9, source_event_ids=["e0"])
    conn = sqlite3.connect(str(mdb))
    with conn:
        conn.execute("UPDATE memories SET timestamp = ? WHERE id = ?", (T0 - 10 * DAY, old_id))
    conn.close()

    # Record 5 extraction runs at T0 - 5..1 hours (all newer than latest fact)
    tconn = sqlite3.connect(str(tdb))
    with tconn:
        for i in range(5):
            tconn.execute(
                "INSERT INTO subsystem_runs (id, timestamp, subsystem, operation, outcome, duration_ms) "
                "VALUES (?, ?, 'memory_extractor', 'extract_memory_batch', 'success', 100.0)",
                (f"r{i}", T0 - (5 - i) * 3600),
            )
    tconn.close()

    # Alarm fires as warning when 0 facts persisted across last 5 runs,
    # and reports archived junk count.
    jarch = tmp_path / "memory-quarantine-archive.jsonl"
    archive_dropped_fact(
        {"entity_name": "s4 re-key probe", "fact": "probe run"},
        "test_or_eval_artifact",
        context="extractor",
        path=jarch,
    )
    archive_dropped_fact(
        {"entity_name": "user", "fact": "The user provided empty messages."},
        "empty_conversation",
        context="extractor",
        path=jarch,
    )
    assert count_archived_junk_facts(jarch) == 2

    chk = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, junk_archive=jarch,
    )
    assert chk.status == "warning"
    assert "0 facts persisted" in chk.message
    assert "2 dropped fact(s) archived" in chk.message

    # Escalates to error when a parse failure is recorded in the same window
    tconn = sqlite3.connect(str(tdb))
    with tconn:
        tconn.execute(
            "INSERT INTO subsystem_runs (id, timestamp, subsystem, operation, outcome, duration_ms) "
            "VALUES ('pf1', ?, 'memory_extractor', 'parse_memory_batch', 'failed', 0.0)",
            (T0 - 1800,),
        )
    tconn.close()
    chk_err = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, junk_archive=jarch,
    )
    assert chk_err.status == "error"
    assert "parse failure" in chk_err.message
    assert "2 dropped fact(s) archived" in chk_err.message

    # Disabled extraction skips the yield check
    chk_off = check_memory_extraction_yield(
        {"memory": {"extraction": {"enabled": False}}},
        min_runs=5, telemetry_db=tdb, memory_db=mdb, junk_archive=jarch,
    )
    assert chk_off.status == "info"

    # Clear parse failure and persist a fresh fact inside the window -> ok (still shows archive count)
    tconn = sqlite3.connect(str(tdb))
    with tconn:
        tconn.execute("DELETE FROM subsystem_runs WHERE id = 'pf1'")
    tconn.close()
    new_id = store.persist_memory("project", "Atlas", "Atlas uses Python 3.12", 0.9, source_event_ids=["e1"])
    conn = sqlite3.connect(str(mdb))
    with conn:
        conn.execute("UPDATE memories SET timestamp = ? WHERE id = ?", (T0 - 600, new_id))
    conn.close()
    chk_ok = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, junk_archive=jarch,
    )
    assert chk_ok.status == "ok"
    assert "2 dropped fact(s) archived" in chk_ok.message


# ---------------------------------------------------------------------------
# 5. Junk filter blocks empty-convo & test/eval artifacts from facts and pages
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "entity,reason",
    [
        (".doc", "filename"),
        (".srt file", "filename"),
        ("100.64.0.1", "ip_address"),
        ("1861770.1781106000724", "numeric_id"),
        ("s4 re-key probe", "test_or_eval_artifact"),
        ("Full suite must pass", "test_or_eval_artifact"),
        ("Run full test suite", "test_or_eval_artifact"),
        ("Fix validation regressions", "test_or_eval_artifact"),
        ("desktop step-2 smoke", "test_or_eval_artifact"),
        ("1178 tests", "test_or_eval_artifact"),
    ],
)
def test_junk_entity_filter_rejects_test_eval_and_noise(entity, reason):
    assert classify_entity(entity, allowlist=set()) == reason


@pytest.mark.parametrize("entity", ["4090", "3090 Ti", "Atlas", "Dr. Pham", "claude.ai"])
def test_junk_entity_filter_keeps_legitimate_entities(entity):
    assert classify_entity(entity, allowlist=set()) is None


@pytest.mark.parametrize(
    "fact,reason",
    [
        ("The user provided no conversational content in the messages provided.", "empty_conversation"),
        ("The user provided a series of empty messages.", "empty_conversation"),
        ("the user is interacting with the memory extraction system", "empty_conversation"),
        ("The user has not provided any specific information to extract.", "empty_conversation"),
        ("The user is running a synthetic probe for bakeoff scoring.", "test_or_eval_artifact"),
        ("The user requested mimicking a bash tool call without actually executing it.", "test_or_eval_artifact"),
    ],
)
def test_junk_fact_filter_rejects_empty_convo_and_eval_chatter(fact, reason):
    assert classify_fact("user", fact, allowlist=set()) == reason
    # Manual /note facts are never dropped by the junk filter.
    assert classify_fact("user", fact, manual=True, allowlist=set()) is None


def test_extractor_and_wiki_compiler_block_junk_facts_and_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)
    conv.insert_message(MessagePart(role="user", content="Atlas deploys with Docker", session_id="web:1"))

    ext = MemoryExtractor(store=store, provider=object(), lcm_conversation_store=conv)

    async def _fake_call(prompt: str) -> str:
        return "\n".join([
            '{"entity_type":"person","entity_name":"user","fact":"The user provided no conversational content in the messages provided.","confidence":0.9}',
            '{"entity_type":"concept","entity_name":"s4 re-key probe","fact":"probe run ok","confidence":0.9}',
            '{"entity_type":"project","entity_name":"Atlas","fact":"Atlas deploys with Docker.","confidence":0.9}',
        ])

    ext._call_model = _fake_call  # type: ignore[method-assign]
    count, facts = asyncio.run(ext.run_once())
    assert count == 1
    assert [f["entity_name"] for f in facts] == ["Atlas"]

    # Dropped facts were archived losslessly (never discarded).
    jarch = tmp_path / "memory-quarantine-archive.jsonl"
    assert jarch.exists()
    archived = [json.loads(line) for line in jarch.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(archived) == 2
    assert {r["reason"] for r in archived} == {"empty_conversation", "test_or_eval_artifact"}
    assert any("no conversational content" in (r["fact"] or "") for r in archived)
    assert any(r["entity_name"] == "s4 re-key probe" for r in archived)

    # Even if legacy junk already sits in memory.db, WikiCompiler excludes it from pages.
    store.persist_memory("person", "user", "The user provided empty messages.", 0.9, source_event_ids=["x1"])
    store.persist_memory("person", "user", "The user prefers concise technical updates.", 0.9, source_event_ids=["x2"])
    store.persist_memory("person", "user", "The user works on Atlas.", 0.9, source_event_ids=["x3"])
    store.persist_memory("concept", "s4 re-key probe", "probe 1", 0.9, source_event_ids=["x4"])
    store.persist_memory("concept", "s4 re-key probe", "probe 2", 0.9, source_event_ids=["x5"])

    wiki_root = tmp_path / "wiki"
    compiler = WikiCompiler(store=store, wiki_root=wiki_root)
    compiler.regenerate_all()

    assert not (wiki_root / "topics" / "s4 re-key probe.md").exists()
    user_page = (wiki_root / "people" / "user.md").read_text(encoding="utf-8")
    assert "concise technical updates" in user_page
    assert "empty messages" not in user_page


# ---------------------------------------------------------------------------
# 6. One-time repair command: backup, archive (not delete), recompute, rewind
# ---------------------------------------------------------------------------

def test_memory_repair_dry_run_and_apply_archives_recomputes_and_rewinds(tmp_path):
    mdb = tmp_path / "memory.db"
    ldb = tmp_path / "lcm.db"
    wiki_root = tmp_path / "wiki"
    archive_root = tmp_path / "memory-archive"

    store = MemoryStore(db_path=mdb)
    conv = LCMConversationStore(ldb)

    # Seed LCM messages: row 1 at T0 - 40d, row 2 at T0 - 20d, row 3 at T0 - 2d
    m1 = MessagePart(role="user", content="older msg", session_id="web:1", timestamp=T0 - 40 * DAY)
    m2 = MessagePart(role="user", content="missed msg 1", session_id="web:1", timestamp=T0 - 20 * DAY)
    m3 = MessagePart(role="user", content="missed msg 2", session_id="web:2", timestamp=T0 - 2 * DAY)
    conv.insert_message(m1)
    conv.insert_message(m2)
    conv.insert_message(m3)

    # Cursors are ahead at row 3 (as if failed extraction skipped rows 2-3)
    store.set_extractor_cursor("*", m3.row_id)
    store.set_extractor_cursor("web:1", m2.row_id)
    store.set_extractor_cursor("web:2", m3.row_id)

    # Seed facts:
    # - 1 manual /note decayed to 0.1
    manual_id = store.persist_memory("note", "Notes", "Prefer concise answers", 0.1, source_event_ids=["m"], manual=True)
    # - 2 valid facts for Atlas crushed to 0.1 (100 days old -> 10 days stale -> 0.8 - 0.05*10/30 ≈ 0.7833)
    f1 = store.persist_memory("tool", "Atlas", "Atlas runs on Linux.", 0.1, source_event_ids=["e1"])
    f2 = store.persist_memory("tool", "Atlas", "Atlas uses SQLite.", 0.1, source_event_ids=["e2"])
    # - 1 recent valid fact at T0 - 30d (so auto-rewind targets row before T0 - 30d => row 1!)
    f3 = store.persist_memory("tool", "Atlas", "Atlas ships weekly.", 0.9, source_event_ids=["e3"])
    # - 2 junk facts (empty-convo + probe entity)
    junk1 = store.persist_memory("person", "user", "The user provided no conversational content in the messages provided.", 0.1, source_event_ids=["j1"])
    junk2 = store.persist_memory("concept", "s4 re-key probe", "probe marker", 0.1, source_event_ids=["j2"])

    conn = sqlite3.connect(str(mdb))
    with conn:
        for fid in (f1, f2, junk1, junk2):
            conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 100 * DAY, T0 - 100 * DAY, fid))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 30 * DAY, T0 - 30 * DAY, f3))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 120 * DAY, T0 - 120 * DAY, manual_id))
    conn.close()

    # Seed wiki with one good page, one junk entity page, and one noisy insight page
    (wiki_root / "projects").mkdir(parents=True)
    (wiki_root / "topics").mkdir(parents=True)
    (wiki_root / "queries").mkdir(parents=True)
    (wiki_root / "projects" / "Atlas.md").write_text("# Atlas\n", encoding="utf-8")
    (wiki_root / "topics" / "s4 re-key probe.md").write_text("# s4 re-key probe\n", encoding="utf-8")
    noisy_entities = [f"entity_{i}" for i in range(60)]
    (wiki_root / "queries" / "insight-noisy.md").write_text(
        f"---\ntype: insight\nentities: {json.dumps(noisy_entities)}\n---\n# Insight\n",
        encoding="utf-8",
    )

    # DRY RUN: builds accurate plan and touches NOTHING
    plan = plan_memory_repair(
        memory_db=mdb, lcm_db=ldb, wiki_root=wiki_root, archive_root=archive_root, now=T0,
    )
    assert len(plan.junk_fact_ids) == 2
    assert len(plan.junk_wiki_pages) == 2
    assert plan.manual_restore_count == 1
    assert plan.confidence_recompute_count == 2
    assert plan.rewind_target_rowid == m2.row_id - 1  # row before first msg >= T0-30d (m2 at T0-20d)
    assert plan.cursors_to_rewind == 3
    assert not archive_root.exists()

    # APPLY: backup + archive (not delete) + recompute + rewind
    res = apply_memory_repair(plan, now=T0)
    assert res.backup_path.exists()
    assert (res.archive_dir / "manifest.json").exists()
    archived_lines = (res.archive_dir / "archived_facts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(archived_lines) == 2
    assert res.archived_facts == 2
    assert res.archived_wiki_pages == 2
    assert (res.archive_dir / "wiki" / "topics" / "s4 re-key probe.md").exists()
    assert (res.archive_dir / "wiki" / "queries" / "insight-noisy.md").exists()
    assert not (wiki_root / "topics" / "s4 re-key probe.md").exists()
    assert not (wiki_root / "queries" / "insight-noisy.md").exists()
    assert (wiki_root / "projects" / "Atlas.md").exists()

    # Verify DB state after apply
    reopened = MemoryStore(db_path=mdb)
    assert reopened.get_memory(junk1) is None
    assert reopened.get_memory(junk2) is None
    assert reopened.get_memory(manual_id)["confidence"] == pytest.approx(1.0)
    assert reopened.get_memory(f1)["confidence"] == pytest.approx(0.8 - 0.05 * 10 / 30, abs=1e-3)
    assert reopened.get_memory(f2)["confidence"] == pytest.approx(0.8 - 0.05 * 10 / 30, abs=1e-3)
    assert reopened.get_memory(f3)["confidence"] == pytest.approx(0.9)
    assert reopened.get_extractor_cursor("*") == m2.row_id - 1
    assert reopened.get_extractor_cursor("web:1") == m2.row_id - 1
    assert reopened.get_extractor_cursor("web:2") == m2.row_id - 1


def test_memory_repair_cli_subparser_dry_run(tmp_path, capsys):
    import argparse

    mdb = tmp_path / "memory.db"
    MemoryStore(db_path=mdb)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_memory_repair_subparser(sub)
    args = parser.parse_args([
        "memory-repair",
        "--memory-db", str(mdb),
        "--lcm-db", str(tmp_path / "absent-lcm.db"),
        "--wiki-root", str(tmp_path / "wiki"),
        "--archive-root", str(tmp_path / "archive"),
    ])
    rc = run_memory_repair(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert not (tmp_path / "archive").exists()
