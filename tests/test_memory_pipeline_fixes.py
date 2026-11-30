"""Regression tests for the memory pipeline plumbing fixes (PR #983):

1. Side calls send ``tool_choice="none"`` and ``suppress_tools=True`` so
   ``LlamaCppProvider`` and ``OllamaProvider`` never attach the boot GBNF grammar.
2. ``MemoryExtractor`` states ``[]`` in its prompt, treats ``{}`` / ``{"facts": null}``
   / ``{"entities": []}`` / fenced empties / brace-containing prose as empty,
   holds ``extractor_cursors`` with redacted failure telemetry on JSON parse
   failures, and skips a poisoned batch after K consecutive failures so
   extraction can never wedge forever.
3. ``MemoryConsolidator`` exempts ``manual=1`` (``/note``) facts from decay,
   tombstoning, and ambient-duplicate deletion.
4. ``doctor`` accounts for ``last_mentioned`` dedup refreshes, stays quiet on
   legitimately quiet stretches and single transient parse hiccups, alarms on
   zero yield or repeated/skipped parse failures, and reports archived junk count.
5. Loosened junk filter accepts ``.NET``, model bakeoffs, eval harness facts,
   voice preferences, reported speech, and ``llama.cpp`` / ``Node.js`` /
   ``Vue.js`` facts while archiving dropped junk losslessly (both JSONL archive
   and full fact text in the quarantine log).
6. ``oara memory-repair`` refuses ``--apply`` while the daemon is running,
   respects ``wiki.root`` from config, protects forgotten sessions and deleted
   facts, refuses automatic rewind to rowid 0 without ``--allow-full-rewind``,
   is idempotent on a second ``--apply``, never exceeds original confidence,
   and charges owed decay on other non-floored facts.
"""

from __future__ import annotations

import ast
import asyncio
import http.server
import json
import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from prometheus.adapter.enforcer import StructuredOutputEnforcer
from prometheus.cli.doctor import check_memory_extraction_yield
from prometheus.cli.memory_repair import add_memory_repair_subparser, run_memory_repair
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.gateway.status import _process_start_time, _process_started_epoch
from prometheus.learning.llm_envelope import LLMCallEnvelope
from prometheus.memory.entity_validation import (
    archive_dropped_fact,
    classify_entity,
    classify_fact,
    count_archived_junk_facts,
)
from prometheus.memory.extractor import _EXTRACTION_PROMPT, MemoryExtractor
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_types import MessagePart
from prometheus.memory.repair import (
    apply_memory_repair,
    check_daemon_running,
    plan_memory_repair,
)
from prometheus.memory.store import EXTRACTOR_GLOBAL_SCOPE, MemoryStore
from prometheus.memory.wiki_compiler import WikiCompiler
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
)
from prometheus.providers.llama_cpp import LlamaCppProvider
from prometheus.providers.ollama import OllamaProvider
from prometheus.sentinel import memory_consolidator as mc
from prometheus.sentinel.memory_consolidator import DECAY_MARK, MemoryConsolidator
from prometheus.telemetry.tracker import ToolCallTelemetry

DAY = 86400.0
T0 = 1_790_000_000.0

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

_SIDE_CALL_MODULES = [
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
# 1. Side calls drop boot GBNF grammar (llama.cpp + Ollama) — payload-level
# ---------------------------------------------------------------------------

def test_llm_envelope_side_call_drops_llama_cpp_and_ollama_grammar():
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
    req = capturing.requests[0]
    assert req.suppress_tools is True
    assert req.tool_choice == "none"

    enforcer = StructuredOutputEnforcer()
    boot_grammar = enforcer.generate_grammar(_SAMPLE_TOOLS)
    llama = LlamaCppProvider(base_url="http://127.0.0.1:8092", grammar=boot_grammar)
    payload = llama._build_request_payload(req)
    assert "grammar" not in payload
    assert "tools" not in payload
    assert "tool_choice" not in payload

    # OllamaProvider must also honor suppress_tools / tool_choice="none".
    ollama = OllamaProvider(base_url="http://127.0.0.1:11434")
    ollama.set_grammar(boot_grammar)
    captured_ollama: list[dict] = []

    class _FakeResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        async def aiter_lines(self):
            yield json.dumps({"message": {"content": "ok"}, "done": True})

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, method, url, json=None, **kw):
            captured_ollama.append(json or {})
            return _FakeResp()

    async def _run_ollama():
        import httpx
        orig = httpx.AsyncClient
        httpx.AsyncClient = lambda *a, **kw: _FakeClient()  # type: ignore[assignment]
        try:
            async def _no_think(model):
                return None

            async def _no_ctx(r):
                return None

            ollama._thinking_support = _no_think  # type: ignore[method-assign]
            ollama._num_ctx = _no_ctx  # type: ignore[method-assign]
            async for _ in ollama.stream_message(req):
                pass
        finally:
            httpx.AsyncClient = orig  # type: ignore[assignment]

    asyncio.run(_run_ollama())
    assert len(captured_ollama) == 1
    assert "grammar" not in captured_ollama[0]
    assert "tools" not in captured_ollama[0]


@pytest.mark.parametrize("rel_path", _SIDE_CALL_MODULES)
def test_every_side_call_site_builds_tool_free_request_dropping_grammar(rel_path):
    """AST-verify every ApiMessageRequest call in each side-call module sets
    suppress_tools=True and tool_choice='none', and verify the resulting
    request drops the boot GBNF grammar in LlamaCppProvider._build_request_payload."""
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / rel_path).read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "ApiMessageRequest")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "ApiMessageRequest")
        )
    ]
    assert calls, f"expected at least one ApiMessageRequest call in {rel_path}"

    enforcer = StructuredOutputEnforcer()
    llama = LlamaCppProvider(
        base_url="http://127.0.0.1:8092",
        grammar=enforcer.generate_grammar(_SAMPLE_TOOLS),
    )
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        assert isinstance(kw.get("suppress_tools"), ast.Constant) and kw["suppress_tools"].value is True, (
            f"{rel_path}:{call.lineno} must pass suppress_tools=True"
        )
        assert isinstance(kw.get("tool_choice"), ast.Constant) and kw["tool_choice"].value == "none", (
            f"{rel_path}:{call.lineno} must pass tool_choice='none'"
        )
        req = ApiMessageRequest(
            model="local-9b",
            messages=[ConversationMessage(role="user", content=[TextBlock(text="ping")])],
            suppress_tools=kw["suppress_tools"].value,
            tool_choice=kw["tool_choice"].value,
        )
        payload = llama._build_request_payload(req)
        assert "grammar" not in payload and "tools" not in payload


def test_every_side_call_site_runtime_payload_drops_grammar(tmp_path):
    """Invoke EVERY side-call site for real with a capturing provider and verify
    the actual LlamaCppProvider._build_request_payload wire JSON drops grammar/tools."""
    import base64

    from prometheus.context.compression import ContextCompressor
    from prometheus.documents.ai import generate_suggestions
    from prometheus.engine.session_titles import generate_title
    from prometheus.hooks.executor import HookExecutionContext, HookExecutor
    from prometheus.hooks.registry import HookRegistry
    from prometheus.hooks.schemas import PromptHookDefinition
    from prometheus.jobs.daily_briefing import _summarize as briefing_summarize
    from prometheus.learning.gepa import GEPAOptimizer
    from prometheus.learning.video_ingest.vision_digest import _call_vision
    from prometheus.memory.lcm_summarize import LCMSummarizer
    from prometheus.symbiote.harvest import HarvestEngine
    from prometheus.symbiote.scout import ScoutEngine
    from prometheus.tools.base import ToolExecutionContext
    from prometheus.tools.builtin.vision import VisionInput, VisionTool

    boot_grammar = StructuredOutputEnforcer().generate_grammar(_SAMPLE_TOOLS)
    llama = LlamaCppProvider(base_url="http://127.0.0.1:8092", grammar=boot_grammar)

    # 1x1 transparent PNG for VisionTool
    tiny_png = tmp_path / "pixel.png"
    tiny_png.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNg"
            "YGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="
        )
    )

    async def _invoke_all() -> dict[str, ApiMessageRequest]:
        captured: dict[str, ApiMessageRequest] = {}

        async def _run_site(name: str, coro_fn, reply: str = "ok"):
            prov = _CapturingProvider(reply=reply)
            await coro_fn(prov)
            assert prov.requests, f"{name} made no provider request"
            captured[name] = prov.requests[0]

        await _run_site(
            "llm_envelope",
            lambda p: LLMCallEnvelope(subsystem="memory_extractor", on_failure="raise").call(
                provider=p, model="local-9b", prompt="Extract", operation="extract",
            ),
        )
        await _run_site(
            "compression",
            lambda p: ContextCompressor._call_summarize(p, "conversation text"),
        )
        await _run_site(
            "lcm_summarize",
            lambda p: LCMSummarizer(provider=p, model="local-9b")._call_model("summarize"),
        )

        def _gepa(p):
            obj = GEPAOptimizer.__new__(GEPAOptimizer)
            obj._provider = p
            obj._model = "local-9b"
            return obj._call_provider("refine skill")

        await _run_site("gepa", _gepa)
        await _run_site(
            "vision_digest",
            lambda p: _call_vision(p, "local-9b", [{"type": "text", "text": "frame"}], 256),
        )
        await _run_site(
            "hooks_executor",
            lambda p: HookExecutor(
                HookRegistry(),
                HookExecutionContext(cwd=tmp_path, provider=p, default_model="local-9b"),
            )._ask_prompt_like_hook(
                PromptHookDefinition(type="prompt", prompt="check"),
                {},
                agent_mode=False,
            ),
            reply='{"ok": true}',
        )
        await _run_site(
            "documents_ai",
            lambda p: generate_suggestions(p, "local-9b", "hello world", "tighten"),
            reply="[]",
        )
        await _run_site(
            "daily_briefing",
            lambda p: briefing_summarize(p, "local-9b", "top headlines"),
        )
        await _run_site(
            "session_titles",
            lambda p: generate_title(p, "local-9b", "hi", "hello"),
            reply="Greeting",
        )

        def _scout(p):
            obj = ScoutEngine.__new__(ScoutEngine)
            obj._provider = p
            obj._model = "local-9b"
            return obj._call_provider("evaluate repo")

        await _run_site("symbiote_scout", _scout)

        def _harvest(p):
            obj = HarvestEngine.__new__(HarvestEngine)
            obj._provider = p
            obj._model = "local-9b"
            return obj._call_provider("harvest repo")

        await _run_site("symbiote_harvest", _harvest)
        await _run_site(
            "vision_tool",
            lambda p: VisionTool().execute(
                VisionInput(image_path=str(tiny_png), question="describe"),
                ToolExecutionContext(cwd=tmp_path, metadata={"provider": p}),
            ),
        )
        return captured

    reqs = asyncio.run(_invoke_all())
    assert len(reqs) == 12
    for site_name, req in reqs.items():
        assert req.suppress_tools is True, f"{site_name} missing suppress_tools=True"
        assert req.tool_choice == "none", f"{site_name} missing tool_choice='none'"
        payload = llama._build_request_payload(req)
        assert "grammar" not in payload, f"{site_name} leaked boot GBNF grammar!"
        assert "tools" not in payload, f"{site_name} leaked tools!"
        assert "tool_choice" not in payload, f"{site_name} leaked tool_choice!"


# ---------------------------------------------------------------------------
# 2. Empty JSON shapes, prompt contract, bounded retry (no wedging), redaction
# ---------------------------------------------------------------------------

def test_extraction_prompt_states_empty_answer_shape():
    assert "[]" in _EXTRACTION_PROMPT


@pytest.mark.parametrize(
    "empty_reply",
    [
        "",
        "Nothing worth remembering.",
        "Nothing about {user} here.",
        "[]",
        "{}",
        '{"facts": []}',
        '{"facts": null}',
        '{"entities": []}',
        '{"entities": null}',
        '{"memories": []}',
        "```json\n{}\n```",
        '```json\n{"facts": null}\n```',
    ],
)
def test_extractor_treats_empty_json_and_brace_prose_as_empty_and_advances(tmp_path, empty_reply):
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


def test_extractor_holds_then_skips_poisoned_batch_and_redacts_telemetry(tmp_path):
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    telemetry = ToolCallTelemetry(db_path=tmp_path / "telemetry.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    m1 = MessagePart(role="user", content="poisoned batch msg", session_id="telegram:1")
    m2 = MessagePart(role="user", content="Atlas runs on Linux", session_id="telegram:2")
    conv.insert_message(m1)
    conv.insert_message(m2)

    secret_token = "ghp_" + "a1b2c3d4e5" * 4
    bad_json = f'{{"name": "memory", "arguments": {{"token": "{secret_token}"}}}}'
    good_json = '{"entity_type": "tool", "entity_name": "Atlas", "fact": "Atlas runs on Linux.", "confidence": 0.9}'

    ext = MemoryExtractor(
        store=store,
        provider=object(),
        lcm_conversation_store=conv,
        telemetry=telemetry,
        batch_size=1,
        max_parse_failures=3,
    )

    async def _fake_call(prompt: str) -> str:
        if "poisoned batch msg" in prompt:
            return bad_json
        return good_json

    ext._call_model = _fake_call  # type: ignore[method-assign]

    # Failures 1 and 2 hold the cursor at 0 (never advancing past m1)
    asyncio.run(ext.run_once())
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == 0
    asyncio.run(ext.run_once())
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == 0

    # Failure 3 skips m1 (recording outcome=failed with rowid range + skipped=True)
    # and mines m2 in the same pass — never wedging later sessions!
    count3, facts3 = asyncio.run(ext.run_once())
    assert count3 == 1
    assert [f["entity_name"] for f in facts3] == ["Atlas"]
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == m2.row_id

    conn = sqlite3.connect(str(tmp_path / "telemetry.db"))
    try:
        sf_contexts = [r[0] for r in conn.execute("SELECT context FROM silent_failures")]
        run_summaries = [
            json.loads(r[0])
            for r in conn.execute(
                "SELECT summary_json FROM subsystem_runs "
                "WHERE operation = 'parse_memory_batch' AND outcome = 'failed'"
            )
        ]
    finally:
        conn.close()

    assert len(sf_contexts) == 3
    # Secret must be redacted from silent_failures.context!
    assert all(secret_token not in (ctx or "") for ctx in sf_contexts)
    skipped_rows = [s for s in run_summaries if s.get("skipped") is True]
    assert len(skipped_rows) == 1
    assert skipped_rows[0]["rowid_min"] == m1.row_id
    assert skipped_rows[0]["rowid_max"] == m1.row_id


def test_stuck_batch_counter_is_per_scope_and_not_reset_by_unrelated_success(tmp_path):
    """Reproduces round-2 review finding #2: a poisoned row at the head of the
    global sweep followed by a successful flush of another session must NEVER
    reset the sweep's stuck counter, and two stuck scopes must not reset each other."""
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    m_poison = MessagePart(role="user", content="poisoned head row", session_id="web:s1")
    m_other = MessagePart(role="user", content="Atlas runs locally", session_id="web:s2")
    m_s3_poison = MessagePart(role="user", content="s3 poisoned row", session_id="web:s3")
    conv.insert_message(m_poison)
    conv.insert_message(m_other)
    conv.insert_message(m_s3_poison)

    bad_json = '{"name": "memory", "arguments": {}}'
    good_json = '{"entity_type": "tool", "entity_name": "Atlas", "fact": "Atlas runs locally.", "confidence": 0.9}'

    ext = MemoryExtractor(
        store=store,
        provider=object(),
        lcm_conversation_store=conv,
        batch_size=1,
        max_parse_failures=3,
    )

    async def _fake_call(prompt: str) -> str:
        if "poisoned" in prompt:
            return bad_json
        return good_json

    ext._call_model = _fake_call  # type: ignore[method-assign]

    # Sweep 1 fails on m_poison -> count=1; then flush of web:s2 succeeds AND flush of web:s3 fails!
    asyncio.run(ext.run_once())
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == 0
    c_s2, _ = asyncio.run(ext.run_once(session_id="web:s2"))
    assert c_s2 == 1
    assert store.get_extractor_cursor("web:s2") == m_other.row_id
    asyncio.run(ext.run_once(session_id="web:s3"))
    assert store.get_extractor_cursor("web:s3") == 0

    # Sweep 2 fails on m_poison -> count=2 (NOT reset by web:s2 success or web:s3 failure!)
    asyncio.run(ext.run_once())
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == 0

    # Sweep 3 fails on m_poison -> hits cap=3 and skips m_poison!
    asyncio.run(ext.run_once())
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) >= m_poison.row_id

    # web:s3's own stuck counter stayed at 1 -> fails on pass 2 (still held), skips on pass 3.
    asyncio.run(ext.run_once(session_id="web:s3"))
    assert store.get_extractor_cursor("web:s3") == 0
    asyncio.run(ext.run_once(session_id="web:s3"))
    assert store.get_extractor_cursor("web:s3") == m_s3_poison.row_id


def test_systemic_format_failure_holds_cursor_instead_of_skipping_history(tmp_path):
    """If the very next batch after a skipped batch ALSO reaches K failures with
    no success in between, treat it as a systemic format failure and hold."""
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    telemetry = ToolCallTelemetry(db_path=tmp_path / "telemetry.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    msgs = [
        MessagePart(role="user", content=f"turn {i}", session_id="web:1")
        for i in range(4)
    ]
    for m in msgs:
        conv.insert_message(m)

    ext = MemoryExtractor(
        store=store,
        provider=object(),
        lcm_conversation_store=conv,
        telemetry=telemetry,
        batch_size=1,
        max_parse_failures=2,
    )

    broken = True

    async def _fake_call(prompt: str) -> str:
        if broken:
            return '{"name": "tool_search", "arguments": {"query": "bad"}}'
        return '{"entity_type": "tool", "entity_name": "Atlas", "fact": "Atlas recovered.", "confidence": 0.9}'

    ext._call_model = _fake_call  # type: ignore[method-assign]

    # Run 6 passes under a systemic format failure:
    # - batch 0 (msgs[0]) fails twice -> skipped on pass 2; pass 2 then hits batch 1 (fail 1 -> holds at msgs[0]).
    # - pass 3 hits batch 1 (fail 2 == cap) WITH unrecovered skip -> SYSTEMIC HOLD at msgs[0]!
    # - passes 4, 5, 6 continue holding at msgs[0] — batches 1, 2, 3 are NEVER chewed through!
    for _ in range(6):
        asyncio.run(ext.run_once())
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == msgs[0].row_id

    # Doctor must alarm with status="error" mentioning systemic hold.
    chk = check_memory_extraction_yield(
        {},
        min_runs=5,
        telemetry_db=tmp_path / "telemetry.db",
        memory_db=tmp_path / "memory.db",
        lcm_db=tmp_path / "lcm.db",
        junk_archive=tmp_path / "absent.jsonl",
    )
    assert chk.status == "error"
    assert "systemic" in chk.message

    # Once the systemic bug is fixed, the remaining batches mine cleanly!
    broken = False
    count, _ = asyncio.run(ext.run_once())
    assert count == 3
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == msgs[-1].row_id


def test_two_adjacent_bad_batches_do_not_stop_sweep_when_next_batch_is_healthy(tmp_path):
    """Reproduces round-3 finding: 30 poisoned messages (2 full batches of 15)
    followed by 20 normal messages must NOT stop the sweep for good — probing
    batch 3 proves the issue is not systemic, skips batch 2, and mines all 20
    normal messages."""
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    bad_msgs = [
        MessagePart(role="user", content=f"pasted tool json #{i}", session_id="web:1")
        for i in range(30)
    ]
    good_msgs = [
        MessagePart(role="user", content=f"normal message #{i}", session_id="web:1")
        for i in range(20)
    ]
    for m in (*bad_msgs, *good_msgs):
        conv.insert_message(m)

    ext = MemoryExtractor(
        store=store,
        provider=object(),
        lcm_conversation_store=conv,
        batch_size=15,
        max_parse_failures=3,
    )

    async def _fake_call(prompt: str) -> str:
        if "pasted tool json" in prompt:
            return '{"name": "tool_search", "arguments": {"query": "bad"}}'
        return '{"entity_type": "tool", "entity_name": "Atlas", "fact": "Atlas runs locally.", "confidence": 0.9}'

    ext._call_model = _fake_call  # type: ignore[method-assign]

    persisted_total = 0
    for _ in range(6):
        c, _ = asyncio.run(ext.run_once())
        persisted_total += c
    assert persisted_total >= 2
    assert store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE) == good_msgs[-1].row_id


def test_extractor_checks_messages_after_id_signature_not_bare_typeerror(tmp_path):
    """An unrelated TypeError inside messages_after_id must propagate, never
    silently retry without exclude_tombstoned=True."""
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 1)

    class _BuggyStore:
        def max_rowid_all(self) -> int:
            return 1

        def list_sessions(self) -> list[dict]:
            return []

        def messages_after_id(
            self,
            after_row_id: int,
            *,
            limit: int = 500,
            session_id: str | None = None,
            include_compacted: bool = False,
            exclude_tombstoned: bool = False,
        ):
            raise TypeError("unrelated internal bug")

    ext = MemoryExtractor(store=store, provider=object(), lcm_conversation_store=_BuggyStore())
    with pytest.raises(TypeError, match="unrelated internal bug"):
        asyncio.run(ext.run_once())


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
        "tool", "Prometheus", "Prometheus uses SQLite for local memory", 0.5,
        source_event_ids=["manual"], manual=True,
    )
    ambient_dup_id = store.persist_memory(
        "tool", "Prometheus", "Prometheus uses SQLite for local memory store", 0.95,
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
# 4. Doctor: quiet stretch, last_mentioned, transient vs repeated parse failures
# ---------------------------------------------------------------------------

def test_doctor_yield_handles_quiet_stretch_last_mentioned_and_transient_failures(tmp_path):
    tdb = tmp_path / "telemetry.db"
    mdb = tmp_path / "memory.db"
    ldb = tmp_path / "lcm.db"
    jarch = tmp_path / "memory-quarantine-archive.jsonl"

    ToolCallTelemetry(db_path=tdb)
    store = MemoryStore(db_path=mdb)
    conv = LCMConversationStore(ldb)

    archive_dropped_fact(
        {"entity_name": "s4 re-key probe", "fact": "probe run"},
        "test_or_eval_artifact",
        context="extractor",
        path=jarch,
    )
    assert count_archived_junk_facts(jarch) == 1

    # Seed an old fact at T0 - 10 days; NO newer user messages in lcm.db yet.
    old_id = store.persist_memory("tool", "Atlas", "Atlas runs on Linux", 0.9, source_event_ids=["e0"])
    conn = sqlite3.connect(str(mdb))
    with conn:
        conn.execute(
            "UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?",
            (T0 - 10 * DAY, T0 - 10 * DAY, old_id),
        )
    conn.close()

    tconn = sqlite3.connect(str(tdb))
    with tconn:
        for i in range(5):
            tconn.execute(
                "INSERT INTO subsystem_runs (id, timestamp, subsystem, operation, outcome, duration_ms) "
                "VALUES (?, ?, 'memory_extractor', 'extract_memory_batch', 'success', 100.0)",
                (f"r{i}", T0 - (5 - i) * 3600),
            )
    tconn.close()

    # Legitimately quiet stretch (0 new user messages since last fact) -> NO alarm!
    chk_quiet = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, lcm_db=ldb, junk_archive=jarch,
    )
    assert chk_quiet.status == "ok"
    assert "quiet stretch" in chk_quiet.message
    assert "1 dropped fact(s) archived" in chk_quiet.message

    # Now add a new user message after T0 - 10d -> genuine zero yield -> warning!
    conv.insert_message(MessagePart(role="user", content="New chat msg", session_id="web:1", timestamp=T0 - 7200))
    chk_warn = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, lcm_db=ldb, junk_archive=jarch,
    )
    assert chk_warn.status == "warning"
    assert "0 facts persisted" in chk_warn.message

    # Dedup re-mention bumps last_mentioned (not timestamp) -> healthy ok!
    conn = sqlite3.connect(str(mdb))
    with conn:
        conn.execute("UPDATE memories SET last_mentioned = ? WHERE id = ?", (T0 - 600, old_id))
    conn.close()
    chk_refreshed = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, lcm_db=ldb, junk_archive=jarch,
    )
    assert chk_refreshed.status == "ok"

    # Single transient parse failure does NOT escalate to error.
    tconn = sqlite3.connect(str(tdb))
    with tconn:
        tconn.execute(
            "INSERT INTO subsystem_runs (id, timestamp, subsystem, operation, outcome, duration_ms, summary_json) "
            "VALUES ('pf1', ?, 'memory_extractor', 'parse_memory_batch', 'failed', 0.0, '{\"skipped\": false}')",
            (T0 - 1800,),
        )
    tconn.close()
    chk_transient = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, lcm_db=ldb, junk_archive=jarch,
    )
    assert chk_transient.status == "ok"
    assert "transient" in chk_transient.message

    # Second parse failure (or skipped batch) DOES escalate to error!
    tconn = sqlite3.connect(str(tdb))
    with tconn:
        tconn.execute(
            "INSERT INTO subsystem_runs (id, timestamp, subsystem, operation, outcome, duration_ms, summary_json) "
            "VALUES ('pf2', ?, 'memory_extractor', 'parse_memory_batch', 'failed', 0.0, '{\"skipped\": true}')",
            (T0 - 1200,),
        )
    tconn.close()
    chk_err = check_memory_extraction_yield(
        {}, min_runs=5, telemetry_db=tdb, memory_db=mdb, lcm_db=ldb, junk_archive=jarch,
    )
    assert chk_err.status == "error"
    assert "skipped" in chk_err.message


# ---------------------------------------------------------------------------
# 5. Loosened junk filter + lossless archiving of full fact text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "entity,fact",
    [
        (".NET", "Backend services run on .NET 8."),
        ("Qwen", "Ran a model bakeoff between Qwen and Gemma."),
        ("OAra Gym", "OAra Gym is an eval harness for fine-tuned adapters."),
        ("user", "Owner prefers interacting with the assistant by voice."),
        ("standups", "Owner said there are no facts worth remembering in standups."),
        ("llama.cpp", "Local inference runs on llama.cpp."),
        ("Node.js", "API server uses Node.js 22."),
        ("Vue.js", "Dashboard frontend is built with Vue.js."),
    ],
)
def test_loosened_junk_filter_accepts_legitimate_tech_and_owner_facts(entity, fact):
    assert classify_fact(entity, fact, allowlist=set()) is None


def test_dotnet_passes_entity_gate():
    assert classify_entity(".NET", allowlist=set()) is None


@pytest.mark.parametrize(
    "entity,fact,reason",
    [
        ("user", "The user provided no conversational content in the messages provided.", "empty_conversation"),
        ("user", "The user provided a series of empty messages.", "empty_conversation"),
        ("user", "the user is interacting with the memory extraction system", "empty_conversation"),
        ("user", "The user has not provided any specific information to extract.", "empty_conversation"),
        ("s4 re-key probe", "probe run ok", "test_or_eval_artifact"),
        ("1861770.1781106000724", "process token", "numeric_id"),
        ("100.64.0.1", "peer ip", "ip_address"),
        ("user", "The user requested mimicking a bash tool call without actually executing it.", "test_or_eval_artifact"),
    ],
)
def test_junk_filter_rejects_actual_junk_and_exempts_manual_notes(entity, fact, reason):
    assert classify_fact(entity, fact, allowlist=set()) == reason
    assert classify_fact(entity, fact, manual=True, allowlist=set()) is None


def test_extractor_archives_full_fact_text_and_respects_tombstones_and_deletes(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    # 1. Forgotten session must NOT be mined
    conv.insert_message(MessagePart(role="user", content="Forgotten secret fact", session_id="web:forgot", timestamp=100.0))
    conv.tombstone_session("web:forgot")
    # 2. Normal session
    conv.insert_message(MessagePart(role="user", content="Atlas deploys with Docker", session_id="web:live", timestamp=200.0))

    # 3. Pre-deleted fact (explicitly opted into rewind guard at T=500) must NOT
    #    be resurrected from older messages (timestamp=200 <= 500), AND no loose
    #    sidecar file may exist on disk.
    del_id = store.persist_memory("tool", "LegacyTool", "Owner deleted this fact.", 0.9, source_event_ids=["old"])
    store.delete_memory(del_id, record_rewind_guard=True, deleted_at=500.0, max_message_rowid=50)
    assert not (tmp_path / "memory-suppressed-hashes.txt").exists()

    seen_prompts: list[str] = []
    ext = MemoryExtractor(store=store, provider=object(), lcm_conversation_store=conv)

    async def _fake_call(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "\n".join([
            '{"entity_type":"person","entity_name":"user","fact":"The user provided no conversational content in the messages provided.","confidence":0.9}',
            '{"entity_type":"tool","entity_name":"LegacyTool","fact":"Owner deleted this fact.","confidence":0.9}',
            '{"entity_type":"tool","entity_name":"Atlas","fact":"Atlas deploys with Docker.","confidence":0.9}',
        ])

    ext._call_model = _fake_call  # type: ignore[method-assign]
    count, facts = asyncio.run(ext.run_once())
    assert count == 1
    assert [f["entity_name"] for f in facts] == ["Atlas"]
    # Forgotten session never reached the model prompt
    assert all("Forgotten secret fact" not in p for p in seen_prompts)

    # 4. If the owner mentions the SAME deleted fact again in a NEW chat AFTER
    #    the deletion (timestamp=900 > 500), it MUST be re-learned normally!
    conv.insert_message(
        MessagePart(role="user", content="Actually we use LegacyTool again", session_id="web:new", timestamp=900.0)
    )

    async def _relearn_call(prompt: str) -> str:
        return '{"entity_type":"tool","entity_name":"LegacyTool","fact":"Owner deleted this fact.","confidence":0.9}'

    ext._call_model = _relearn_call  # type: ignore[method-assign]
    count_new, facts_new = asyncio.run(ext.run_once())
    assert count_new == 1
    assert [f["entity_name"] for f in facts_new] == ["LegacyTool"]
    assert not (tmp_path / "memory-suppressed-hashes.txt").exists()

    # Dropped fact text archived in owner-only (0600) JSONL archive ONLY;
    # memory-quarantine.log is also 0600 and does NOT record fact text.
    import stat

    jarch = tmp_path / "memory-quarantine-archive.jsonl"
    qlog = tmp_path / "memory-quarantine.log"
    assert stat.S_IMODE(jarch.stat().st_mode) == 0o600
    assert stat.S_IMODE(qlog.stat().st_mode) == 0o600
    archived = [json.loads(line) for line in jarch.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(archived) == 1
    assert "no conversational content" in archived[0]["fact"]
    assert "no conversational content" not in qlog.read_text(encoding="utf-8")

    # Legacy junk already in memory.db is excluded from compiled wiki pages.
    store.persist_memory("person", "user", "The user provided empty messages.", 0.9, source_event_ids=["x1"])
    store.persist_memory("person", "user", "Owner prefers voice mode.", 0.9, source_event_ids=["x2"])
    store.persist_memory("person", "user", "Owner builds local tools.", 0.9, source_event_ids=["x3"])
    wiki_root = tmp_path / "wiki"
    WikiCompiler(store=store, wiki_root=wiki_root).regenerate_all()
    user_page = (wiki_root / "people" / "user.md").read_text(encoding="utf-8")
    assert "prefers voice mode" in user_page
    assert "empty messages" not in user_page


def test_purge_retract_leaves_zero_trace_and_never_blocks_relearning(tmp_path):
    """Purge (MemoryStore.retract) must leave NO sidecar file, NO rewind guard
    in memory.db, and must NEVER block re-learning the same fact later."""
    mdb = tmp_path / "memory.db"
    store = MemoryStore(db_path=mdb)
    mid = store.persist_memory(
        "person", "Sam", "Sam likes espresso.", 0.9, source_event_ids=["m1"],
    )
    # Even if a rewind guard previously existed for this fact, retract removes it.
    store.record_rewind_guard("Sam", "Sam likes espresso.", deleted_at=T0, max_message_rowid=100)
    store.retract(delete_ids=[mid])

    assert not (tmp_path / "memory-suppressed-hashes.txt").exists()
    assert not store.is_fact_rewind_suppressed(
        "Sam", "Sam likes espresso.", batch_max_timestamp=T0 - 10, batch_max_rowid=5,
    )
    # Raw memory.db bytes must hold zero trace of the purged fact text.
    raw_bytes = mdb.read_bytes()
    assert b"espresso" not in raw_bytes

    # Re-learning the same fact in a new chat works cleanly.
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)
    conv.insert_message(MessagePart(role="user", content="Sam likes espresso", session_id="web:2", timestamp=T0 + 60))
    ext = MemoryExtractor(store=store, provider=object(), lcm_conversation_store=conv)

    async def _call(prompt: str) -> str:
        return '{"entity_type":"person","entity_name":"Sam","fact":"Sam likes espresso.","confidence":0.9}'

    ext._call_model = _call  # type: ignore[method-assign]
    count, facts = asyncio.run(ext.run_once())
    assert count == 1
    assert [f["entity_name"] for f in facts] == ["Sam"]


def test_purge_scrubs_quarantine_archive_log_and_per_scope_marks(tmp_path, monkeypatch):
    """Reproduces round-3 finding #2: a rejected path fact from a purged chat
    must leave ZERO trace in memory-quarantine-archive.jsonl, memory-quarantine.log,
    or store_marks, while keeping other chats' quarantined entries intact and
    preserving mode 0600 on both files."""
    import stat

    from prometheus.memory.purge_derived import retract_before_purge

    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    conv = LCMConversationStore(tmp_path / "lcm.db")
    store = MemoryStore(db_path=tmp_path / "memory.db")
    wiki_root = tmp_path / "wiki"
    compiler = WikiCompiler(store=store, wiki_root=wiki_root)
    store.set_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE, 0)

    m_secret = MessagePart(
        role="user", content="my settlement draft is in Documents/settlement.pdf",
        session_id="web:secret", timestamp=T0,
    )
    m_other = MessagePart(
        role="user", content="check scripts/build.py",
        session_id="web:other", timestamp=T0 + 10,
    )
    conv.insert_message(m_secret)
    conv.insert_message(m_other)

    # Also seed per-scope stuck/skip marks for web:secret to confirm purge cleans them.
    store.set_mark("extractor_stuck_rowid:web:secret", 1.0)
    store.set_mark("extractor_stuck_count:web:secret", 2.0)
    store.set_mark("extractor_last_skip_rowid:web:secret", 1.0)

    ext = MemoryExtractor(store=store, provider=object(), lcm_conversation_store=conv, batch_size=1)

    async def _fake_call(prompt: str) -> str:
        if "settlement" in prompt:
            return '{"entity_type":"tool","entity_name":"Documents/settlement.pdf","fact":"my settlement draft is in Documents/settlement.pdf","confidence":0.9}'
        return '{"entity_type":"tool","entity_name":"scripts/build.py","fact":"build script lives at scripts/build.py","confidence":0.9}'

    ext._call_model = _fake_call  # type: ignore[method-assign]
    asyncio.run(ext.run_once())

    jarch = tmp_path / "memory-quarantine-archive.jsonl"
    qlog = tmp_path / "memory-quarantine.log"
    assert "settlement" in jarch.read_text(encoding="utf-8")
    assert "my settlement draft" not in qlog.read_text(encoding="utf-8")
    assert stat.S_IMODE(jarch.stat().st_mode) == 0o600
    assert stat.S_IMODE(qlog.stat().st_mode) == 0o600

    # Purge web:secret even though it persisted 0 accepted rows in memories!
    retract_before_purge(
        "web:secret",
        conversation_store=conv,
        memory_store=store,
        wiki_compiler=compiler,
    )
    # Also ensure direct retract cleans per-scope marks.
    store.retract(cursor_scope="web:secret")

    assert "settlement" not in jarch.read_text(encoding="utf-8")
    assert "settlement" not in qlog.read_text(encoding="utf-8")
    assert "scripts/build.py" in jarch.read_text(encoding="utf-8")
    assert stat.S_IMODE(jarch.stat().st_mode) == 0o600
    assert stat.S_IMODE(qlog.stat().st_mode) == 0o600
    assert store.get_mark("extractor_stuck_rowid:web:secret") is None
    assert store.get_mark("extractor_stuck_count:web:secret") is None
    assert store.get_mark("extractor_last_skip_rowid:web:secret") is None


def test_rewind_guard_is_keyed_hmac_in_memory_db_not_plaintext_or_sidecar(tmp_path):
    mdb = tmp_path / "memory.db"
    store = MemoryStore(db_path=mdb)
    # Default delete_memory writes NO rewind guard (must opt in explicitly).
    mid_default = store.persist_memory("tool", "TempTool", "TempTool runs on 8081.", 0.9, source_event_ids=["m0"])
    store.delete_memory(mid_default)
    assert not store.is_fact_rewind_suppressed(
        "TempTool", "TempTool runs on 8081.", batch_max_timestamp=T0, batch_max_rowid=1,
    )

    mid = store.persist_memory("tool", "Cobalt", "Cobalt uses port 9443.", 0.9, source_event_ids=["m1"])
    store.set_extractor_cursor("*", 42)
    store.delete_memory(mid, record_rewind_guard=True, deleted_at=T0)
    store.close()

    assert not (tmp_path / "memory-suppressed-hashes.txt").exists()
    conn = sqlite3.connect(str(mdb))
    try:
        guards = conn.execute("SELECT digest, deleted_at, max_message_rowid FROM deleted_fact_guards").fetchall()
        keys = conn.execute("SELECT key_id, key FROM store_keys").fetchall()
    finally:
        conn.close()
    assert len(keys) == 1 and len(keys[0][1]) == 32
    assert len(guards) == 1
    assert isinstance(guards[0][0], bytes) and len(guards[0][0]) == 32
    assert guards[0][2] == 42

    # Unkeyed SHA-256 of the fact does NOT match the stored digest (keyed HMAC!).
    import hashlib
    unsalted = hashlib.sha256(b"cobalt\x00cobalt uses port 9443.").digest()
    assert guards[0][0] != unsalted

    reopened = MemoryStore(db_path=mdb)
    # Older message (ts <= T0, rowid <= 42) IS suppressed during rewind.
    assert reopened.is_fact_rewind_suppressed(
        "Cobalt", "Cobalt uses port 9443.", batch_max_timestamp=T0 - 60, batch_max_rowid=10,
    )
    # Newer message (ts > T0) is NOT suppressed.
    assert not reopened.is_fact_rewind_suppressed(
        "Cobalt", "Cobalt uses port 9443.", batch_max_timestamp=T0 + 60, batch_max_rowid=43,
    )
    # Missing timestamps/rowids never silently suppress.
    assert not reopened.is_fact_rewind_suppressed("Cobalt", "Cobalt uses port 9443.")
    reopened.close()


# ---------------------------------------------------------------------------
# 6. memory-repair: daemon refusal, forgets, row-0 guard, idempotency,
#    confidence cap <= original + owed decay, wiki.root from config
# ---------------------------------------------------------------------------

def test_memory_repair_refuses_apply_while_daemon_lock_or_health_port_is_live(tmp_path):
    mdb = tmp_path / "memory.db"
    MemoryStore(db_path=mdb)

    # Live daemon.lock with our own running PID
    lock = {
        "pid": os.getpid(),
        "start_time": _process_start_time(os.getpid()),
        "started_epoch": _process_started_epoch(os.getpid()),
        "started_at": T0,
    }
    (tmp_path / "daemon.lock").write_text(json.dumps(lock), encoding="utf-8")
    assert check_daemon_running(tmp_path) is not None

    plan = plan_memory_repair(
        memory_db=mdb, lcm_db=tmp_path / "absent.db", wiki_root=tmp_path / "wiki",
        archive_root=tmp_path / "archive", health_port=0, no_rewind=True,
    )
    assert plan.daemon_running_reason is not None
    with pytest.raises(RuntimeError, match="Stop the daemon"):
        apply_memory_repair(plan)

    # Remove lock, start a dummy health HTTP server returning 500 -> STILL treated as running!
    (tmp_path / "daemon.lock").unlink()

    class _ErrorHealthHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"internal error")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _ErrorHealthHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        reason = check_daemon_running(tmp_path, health_port=port)
        assert reason is not None and "500" in reason
        plan2 = plan_memory_repair(
            memory_db=mdb, lcm_db=tmp_path / "absent.db", wiki_root=tmp_path / "wiki",
            archive_root=tmp_path / "archive", health_port=port, no_rewind=True,
        )
        with pytest.raises(RuntimeError, match="Stop the daemon"):
            apply_memory_repair(plan2)
    finally:
        srv.shutdown()
        srv.server_close()


def test_memory_repair_reads_repo_local_config_first_and_defaults_to_port_8005(tmp_path, monkeypatch):
    """Repair reads config_search_paths (repo-local config/prometheus.yaml first)
    and probes port 8005 by default unless web.enabled is false."""
    import prometheus.memory.repair as repair_mod

    repo_cfg = tmp_path / "repo-prometheus.yaml"
    user_cfg = tmp_path / "user-prometheus.yaml"
    repo_wiki = tmp_path / "repo-wiki"
    user_wiki = tmp_path / "user-wiki"
    repo_cfg.write_text(f"wiki:\n  root: {repo_wiki}\n", encoding="utf-8")
    user_cfg.write_text(f"wiki:\n  root: {user_wiki}\n", encoding="utf-8")

    monkeypatch.setattr(repair_mod, "config_search_paths", lambda explicit=None: [repo_cfg, user_cfg])
    probed_ports: list[int | None] = []
    monkeypatch.setattr(
        repair_mod,
        "check_daemon_running",
        lambda cfg_dir=None, *, health_port=8005: probed_ports.append(health_port) or None,
    )

    mdb = tmp_path / "memory.db"
    MemoryStore(db_path=mdb)
    plan = plan_memory_repair(
        memory_db=mdb, lcm_db=tmp_path / "absent.db", archive_root=tmp_path / "archive", no_rewind=True,
    )
    assert plan.wiki_root == repo_wiki
    assert plan.health_port == 8005
    assert probed_ports == [8005]

    # When web.enabled is explicitly false, no port is probed.
    repo_cfg.write_text(f"wiki:\n  root: {repo_wiki}\nweb:\n  enabled: false\n", encoding="utf-8")
    probed_ports.clear()
    plan_noweb = plan_memory_repair(
        memory_db=mdb, lcm_db=tmp_path / "absent.db", archive_root=tmp_path / "archive", no_rewind=True,
    )
    assert plan_noweb.health_port is None
    assert probed_ports == [None]

    # Missing lcm.db (without --no-rewind) and missing --baseline-from raise clean ValueErrors.
    with pytest.raises(ValueError, match="lcm.db not found"):
        plan_memory_repair(
            memory_db=mdb, lcm_db=tmp_path / "absent.db", archive_root=tmp_path / "archive",
        )
    with pytest.raises(ValueError, match="invalid --rewind-since"):
        plan_memory_repair(
            memory_db=mdb, lcm_db=tmp_path / "absent.db", archive_root=tmp_path / "archive",
            rewind_since="bad-date",
        )
    with pytest.raises(ValueError, match="--baseline-from database not found"):
        plan_memory_repair(
            memory_db=mdb, lcm_db=tmp_path / "absent.db", archive_root=tmp_path / "archive",
            baseline_from=tmp_path / "missing-backup.db", no_rewind=True,
        )


def test_memory_repair_respects_config_wiki_root_forgets_original_conf_and_idempotency(tmp_path):
    mdb = tmp_path / "memory.db"
    orig_db = tmp_path / "memory-pre-decay.db"
    ldb = tmp_path / "lcm.db"
    custom_wiki = tmp_path / "custom-wiki"
    archive_root = tmp_path / "memory-archive"

    # Build pre-decay backup with known original confidences (including 0.35 < 0.5 default!)
    orig_store = MemoryStore(db_path=orig_db)
    store = MemoryStore(db_path=mdb)
    conv = LCMConversationStore(ldb)

    # LCM: 1 older msg, 1 forgotten session msg, 1 missed live msg
    m1 = MessagePart(role="user", content="older msg", session_id="web:1", timestamp=T0 - 40 * DAY)
    m_forgot = MessagePart(role="user", content="forgot msg", session_id="web:forgot", timestamp=T0 - 25 * DAY)
    m2 = MessagePart(role="user", content="missed live msg", session_id="web:1", timestamp=T0 - 15 * DAY)
    conv.insert_message(m1)
    conv.insert_message(m_forgot)
    conv.insert_message(m2)
    conv.tombstone_session("web:forgot")

    store.set_extractor_cursor("*", m2.row_id)
    store.set_extractor_cursor("web:1", m2.row_id)
    store.set_extractor_cursor("web:forgot", m_forgot.row_id)
    # Prior decay mark was 30 days ago
    store.set_mark(DECAY_MARK, T0 - 30 * DAY)

    # Facts:
    manual_id = store.persist_memory("note", "Notes", "Prefer concise answers", 0.1, source_event_ids=["m"], manual=True)
    # Floored fact whose original confidence was 0.35 (must NEVER exceed 0.35!)
    f_low = store.persist_memory("tool", "llama.cpp", "Local inference runs on llama.cpp.", 0.1, source_event_ids=["e1"])
    # Floored fact whose original confidence was 0.90 (must use exact 0.90 from --baseline-from, NOT clip to 0.5!)
    f_high = store.persist_memory("tool", "SQLite", "Memory uses SQLite WAL mode.", 0.1, source_event_ids=["e4"])
    # Non-floored stale fact (last mentioned 130 days ago, conf 0.8) -> owes 30 days of decay (0.05 -> 0.75)!
    f_owed = store.persist_memory("tool", "Node.js", "API server uses Node.js 22.", 0.8, source_event_ids=["e2"])
    # Recent fact at T0 - 30d
    f_recent = store.persist_memory("tool", "Vue.js", "UI uses Vue.js 3.", 0.9, source_event_ids=["e3"])
    # Actual junk fact
    junk_id = store.persist_memory("person", "user", "The user provided no conversational content in the messages provided.", 0.1, source_event_ids=["j1"])

    # Mirror original confidences (0.35 for f_low, 0.90 for f_high) into orig_db
    oconn = sqlite3.connect(str(orig_db))
    with oconn:
        oconn.execute(
            "INSERT INTO memories (id, entity_type, entity_name, relationship, fact, confidence, "
            "source_event_ids, last_mentioned, mention_count, tags, timestamp, manual) "
            "VALUES (?, 'tool', 'llama.cpp', 'fact', 'Local inference runs on llama.cpp.', 0.35, '[\"e1\"]', ?, 1, '[]', ?, 0)",
            (f_low, T0 - 100 * DAY, T0 - 100 * DAY),
        )
        oconn.execute(
            "INSERT INTO memories (id, entity_type, entity_name, relationship, fact, confidence, "
            "source_event_ids, last_mentioned, mention_count, tags, timestamp, manual) "
            "VALUES (?, 'tool', 'SQLite', 'fact', 'Memory uses SQLite WAL mode.', 0.90, '[\"e4\"]', ?, 1, '[]', ?, 0)",
            (f_high, T0 - 100 * DAY, T0 - 100 * DAY),
        )
    oconn.close()

    conn = sqlite3.connect(str(mdb))
    with conn:
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 100 * DAY, T0 - 100 * DAY, f_low))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 100 * DAY, T0 - 100 * DAY, f_high))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 130 * DAY, T0 - 130 * DAY, f_owed))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 30 * DAY, T0 - 30 * DAY, f_recent))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 100 * DAY, T0 - 100 * DAY, junk_id))
        conn.execute("UPDATE memories SET timestamp = ?, last_mentioned = ? WHERE id = ?", (T0 - 120 * DAY, T0 - 120 * DAY, manual_id))
    conn.close()

    # Plan resolves wiki.root from config dict!
    plan = plan_memory_repair(
        memory_db=mdb,
        lcm_db=ldb,
        config={"wiki": {"root": str(custom_wiki)}},
        archive_root=archive_root,
        baseline_from=orig_db,
        health_port=0,
        now=T0,
    )
    assert plan.wiki_root == custom_wiki
    # llama.cpp, Node.js, Vue.js are NOT archived as junk; only the empty-convo fact is!
    assert plan.junk_fact_ids == [junk_id]
    assert plan.tombstoned_sessions_protected == 1
    assert plan.owed_decay_count == 1
    # Auto-rewind targets m2.row_id - 1 (skipping the tombstoned web:forgot message!)
    assert plan.rewind_target_rowid == m2.row_id - 1

    res = apply_memory_repair(plan, now=T0)
    assert res.archived_facts == 1
    assert res.owed_decay_charged == 1

    reopened = MemoryStore(db_path=mdb)
    assert reopened.get_memory(junk_id) is None
    assert not (tmp_path / "memory-suppressed-hashes.txt").exists()
    # Archived junk has a DB-private keyed rewind guard scoped to older messages only.
    assert reopened.is_fact_rewind_suppressed(
        "user",
        "The user provided no conversational content in the messages provided.",
        batch_max_timestamp=T0 - 100 * DAY,
        batch_max_rowid=m2.row_id,
    )
    assert not reopened.is_fact_rewind_suppressed(
        "user",
        "The user provided no conversational content in the messages provided.",
        batch_max_timestamp=T0 + 60,
        batch_max_rowid=m2.row_id + 1,
    )
    # llama.cpp / Node.js / Vue.js / SQLite all survived!
    assert reopened.get_memory(f_low) is not None
    assert reopened.get_memory(f_high) is not None
    assert reopened.get_memory(f_owed) is not None
    assert reopened.get_memory(f_recent) is not None
    # f_low never exceeds original confidence 0.35 (10 days stale from 0.35 -> ~0.3333)
    assert reopened.get_memory(f_low)["confidence"] <= 0.35
    assert reopened.get_memory(f_low)["confidence"] == pytest.approx(0.35 - 0.05 * 10 / 30, abs=1e-3)
    # f_high uses its exact pre-decay confidence 0.90 (10 days stale from 0.90 -> ~0.8833, NOT clipped to 0.5!)
    assert reopened.get_memory(f_high)["confidence"] == pytest.approx(0.90 - 0.05 * 10 / 30, abs=1e-3)
    # f_owed was charged its 30 days of owed decay (0.8 -> 0.75) instead of skipping it!
    assert reopened.get_memory(f_owed)["confidence"] == pytest.approx(0.75, abs=1e-3)
    # manual restored to 1.0
    assert reopened.get_memory(manual_id)["confidence"] == pytest.approx(1.0)
    # Forgotten session cursor stayed pinned at >= m_forgot.row_id!
    assert reopened.get_extractor_cursor("web:forgot") >= m_forgot.row_id

    # Second automatic plan/apply must NOT rewind again (idempotent!)
    reopened.set_extractor_cursor("*", m2.row_id)
    plan_second = plan_memory_repair(
        memory_db=mdb, lcm_db=ldb, wiki_root=custom_wiki,
        archive_root=archive_root, health_port=0, now=T0 + 3600,
    )
    assert plan_second.rewind_target_rowid is None
    assert "already rewound" in plan_second.rewind_source
    orig_store._conn.close()


def test_memory_repair_refuses_auto_rewind_to_row_zero_without_explicit_flag(tmp_path):
    mdb = tmp_path / "memory.db"
    ldb = tmp_path / "lcm.db"
    MemoryStore(db_path=mdb)
    conv = LCMConversationStore(ldb)
    conv.insert_message(MessagePart(role="user", content="first msg", session_id="web:1", timestamp=T0))

    plan = plan_memory_repair(
        memory_db=mdb, lcm_db=ldb, wiki_root=tmp_path / "wiki",
        archive_root=tmp_path / "archive", health_port=0, now=T0,
    )
    assert plan.rewind_target_rowid is None
    assert plan.rewind_refused is True
    assert "--allow-full-rewind" in plan.rewind_source

    plan_explicit = plan_memory_repair(
        memory_db=mdb, lcm_db=ldb, wiki_root=tmp_path / "wiki",
        archive_root=tmp_path / "archive", health_port=0, now=T0,
        allow_full_rewind=True,
    )
    assert plan_explicit.rewind_target_rowid == 0
    assert plan_explicit.rewind_refused is False


def test_memory_repair_cli_subparser_dry_run_bad_since_and_refused_apply(tmp_path, capsys):
    import argparse

    mdb = tmp_path / "memory.db"
    ldb = tmp_path / "lcm.db"
    MemoryStore(db_path=mdb)
    conv = LCMConversationStore(ldb)
    conv.insert_message(MessagePart(role="user", content="first msg", session_id="web:1", timestamp=T0))
    cfg = tmp_path / "prometheus.yaml"
    cfg.write_text("web:\n  enabled: false\n", encoding="utf-8")

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_memory_repair_subparser(sub)

    # 1. Dry run (explicit --no-rewind when lcm.db is absent)
    args = parser.parse_args([
        "memory-repair",
        "--config", str(cfg),
        "--memory-db", str(mdb),
        "--lcm-db", str(tmp_path / "absent-lcm.db"),
        "--no-rewind",
        "--wiki-root", str(tmp_path / "wiki"),
        "--archive-root", str(tmp_path / "archive"),
    ])
    rc = run_memory_repair(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert not (tmp_path / "archive").exists()

    # 2. Bad --rewind-since prints clean error and exits non-zero (no traceback)
    args_bad = parser.parse_args([
        "memory-repair",
        "--config", str(cfg),
        "--memory-db", str(mdb),
        "--lcm-db", str(ldb),
        "--wiki-root", str(tmp_path / "wiki"),
        "--archive-root", str(tmp_path / "archive"),
        "--rewind-since", "not-a-date",
    ])
    rc_bad = run_memory_repair(args_bad)
    assert rc_bad == 1
    out_bad = capsys.readouterr().out
    assert "ERROR:" in out_bad and "not-a-date" in out_bad

    # 3. Refused rewind under --apply exits non-zero and mutates NOTHING!
    args_refused = parser.parse_args([
        "memory-repair",
        "--apply",
        "--config", str(cfg),
        "--memory-db", str(mdb),
        "--lcm-db", str(ldb),
        "--wiki-root", str(tmp_path / "wiki"),
        "--archive-root", str(tmp_path / "archive"),
    ])
    rc_refused = run_memory_repair(args_refused)
    assert rc_refused == 1
    out_refused = capsys.readouterr().out
    assert "REFUSED:" in out_refused
    assert not (tmp_path / "archive").exists()
    assert not list(tmp_path.glob("memory.db.pre-repair-*"))
