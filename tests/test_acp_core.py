"""The shared ACP core (framing, negotiation, session map).

Fixtures are the other side's real code: wire lines captured
from the TCK's conforming v2 fixture agent (tests/acp_fixtures/tck_exchanges.json,
regenerate with capture.py) and shapes read from the pinned schema itself.
Nothing here hand-writes an ACP payload.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from prometheus.acp import types
from prometheus.acp.framing import (
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    UNSUPPORTED_PROTOCOL_VERSION,
    FrameError,
    Notification,
    Request,
    Response,
    error_response,
    parse_frame,
    render,
)
from prometheus.acp.negotiation import PROTOCOL_VERSION, SCHEMA_TAG, negotiate
from prometheus.acp.sessions import SessionMap, message_update, replay_complete_update
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_types import MessagePart

from .acp_fixtures import pinned_schema, schema_def, tck_exchanges


# ── the pin ──────────────────────────────────────────────────────────────────


def test_schema_pin_is_the_committed_tag():
    import hashlib

    raw = (Path(__file__).parent.parent / "src" / "prometheus" / "acp" / "schema" / "schema.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "86dae71cce55d412b927383cb3838ea560bdbf683ea8903bede75785fc79c494"
    )
    assert SCHEMA_TAG == "schema-v2.0.0-beta.4"
    assert PROTOCOL_VERSION == 2


def test_generated_types_cover_every_object_def_in_the_pin():
    """Every concrete object in the pinned schema has a generated model whose
    required fields match. (Scalar aliases and unions are inlined by the
    generator; objects are the load-bearing shapes.)"""
    names = set(dir(types))
    for name, d in pinned_schema()["$defs"].items():
        if d.get("type") != "object" and "properties" not in d:
            continue
        cls = next((getattr(types, c) for c in (name, name + "Base", name + "2")
                    if c in names), None)
        if cls is None or not hasattr(cls, "model_fields"):
            continue  # union-wrapped objects are covered via their variants
        if "root" in cls.model_fields and len(cls.model_fields) == 1:
            continue  # a RootModel union wrapper — its variants carry the fields
        req = set(d.get("required", []))
        model_req = {(f.alias or n) for n, f in cls.model_fields.items() if f.is_required()}
        # A required field whose schema is a single const may be generated as a
        # defaulted Literal (the generator's one-literal-as-default rule): the
        # value is still pinned, omission still yields it. Accept that shape —
        # but only when the pin really is a single const.
        defs = pinned_schema()["$defs"]

        def _single_const(prop: dict) -> bool:
            node = prop
            if "allOf" in node and len(node["allOf"]) == 1:
                ref = node["allOf"][0].get("$ref", "")
                node = defs.get(ref.split("/")[-1], {})
            for kw in ("anyOf", "oneOf"):
                if kw in node:
                    return len(node[kw]) == 1 and "const" in node[kw][0]
            return "const" in node

        props = d.get("properties", {})
        defaulted_consts = {
            (f.alias or n) for n, f in cls.model_fields.items()
            if not f.is_required() and (f.alias or n) in req
            and _single_const(props.get(f.alias or n, {}))
        }
        assert model_req | defaulted_consts == req, f"{name}: required fields drifted from the pin"
        assert model_req <= req, f"{name}: model requires a field the pin does not"


# ── framing: judged against the TCK agent's real lines ──────────────────────


def test_every_captured_tck_line_parses_as_a_frame():
    for entry in tck_exchanges():
        frame = parse_frame(entry["response_raw"])
        assert isinstance(frame, (Response, Notification))


def test_captured_tck_results_validate_against_the_generated_types():
    by_method = {}
    for entry in tck_exchanges():
        msg = json.loads(entry["response_raw"])
        if "result" in msg:
            by_method.setdefault(entry["request"]["method"], msg["result"])
    types.InitializeResponse.model_validate(by_method["initialize"])
    types.NewSessionResponse.model_validate(by_method["session/new"])
    types.PromptResponse.model_validate(by_method["session/prompt"])
    types.ResumeSessionResponse.model_validate(by_method["session/resume"])
    types.ListSessionsResponse.model_validate(by_method["session/list"])


def test_captured_tck_notifications_validate_as_session_updates():
    seen_kinds = set()
    for entry in tck_exchanges():
        msg = json.loads(entry["response_raw"])
        if msg.get("method") == "session/update":
            types.UpdateSessionNotification.model_validate(msg["params"])
            seen_kinds.add(msg["params"]["update"]["sessionUpdate"])
    # The capture must actually exercise the lifecycle, not just parse.
    assert {"user_message", "agent_message", "state_update", "replay_complete"} <= seen_kinds


def test_tck_replay_ends_with_the_marker_before_the_response():
    resume_entries = [e for e in tck_exchanges() if e["request"]["method"] == "session/resume"]
    kinds = [json.loads(e["response_raw"]).get("params", {}).get("update", {}).get("sessionUpdate")
             for e in resume_entries]
    assert "replay_complete" in kinds
    marker_at = kinds.index("replay_complete")
    # every replayed message precedes the marker; the response comes last
    assert all(k in ("user_message", "agent_message", "agent_message_chunk")
               for k in kinds[:marker_at])
    assert "result" in json.loads(resume_entries[-1]["response_raw"])


def test_tck_idempotent_retry_returns_the_same_message_id():
    prompts = [json.loads(e["response_raw"]) for e in tck_exchanges()
               if e["request"]["method"] == "session/prompt" and "result" in json.loads(e["response_raw"])]
    assert len(prompts) == 2
    assert prompts[0]["result"]["messageId"] == prompts[1]["result"]["messageId"]


# ── framing: refusals (shapes from the schema's own rules) ──────────────────


def test_batching_is_refused_v2_has_no_arrays():
    with pytest.raises(FrameError) as ei:
        parse_frame("[]")
    assert ei.value.code == INVALID_REQUEST


def test_null_request_id_is_refused():
    with pytest.raises(FrameError):
        parse_frame('{"jsonrpc":"2.0","id":null,"method":"initialize"}')


def test_boolean_id_is_refused():
    with pytest.raises(FrameError):
        parse_frame('{"jsonrpc":"2.0","id":true,"method":"initialize"}')


def test_garbage_is_parse_error():
    with pytest.raises(FrameError) as ei:
        parse_frame("{not json")
    assert ei.value.code == PARSE_ERROR


def test_roundtrip_request_notification_response():
    for frame in (
        Request(id=7, method="session/prompt", params={"sessionId": "s"}),
        Notification(method="session/cancel", params={"sessionId": "s"}),
        Response(id=7, result={"messageId": "m"}),
        error_response(7, METHOD_NOT_FOUND, "no such method"),
    ):
        assert parse_frame(render(frame)) == frame


def test_error_response_may_carry_null_id():
    r = parse_frame(render(error_response(None, PARSE_ERROR, "bad json")))
    assert r.id is None and r.is_error


# ── negotiation ──────────────────────────────────────────────────────────────


def _init_params(version: int) -> dict:
    # required fields read from the pin, not guessed
    req = schema_def("InitializeRequest")
    assert set(req["required"]) == {"protocolVersion", "info"}
    return {"protocolVersion": version, "info": {"name": "test", "version": "0"}}


def test_negotiate_v2_answers_v2():
    resp = negotiate(_init_params(2), agent_name="prometheus", agent_version="0.9.24")
    assert resp.protocol_version == 2
    assert resp.info.name == "prometheus"


def test_v1_only_peer_is_refused_with_32022():
    with pytest.raises(FrameError) as ei:
        negotiate(_init_params(1), agent_name="prometheus", agent_version="0.9.24")
    assert ei.value.code == UNSUPPORTED_PROTOCOL_VERSION


def test_malformed_initialize_is_invalid_params():
    with pytest.raises(FrameError) as ei:
        negotiate({"protocolVersion": 2}, agent_name="p", agent_version="0")
    assert ei.value.code == -32602


def test_an_offer_above_every_version_selects_our_highest():
    # 65535 is in-range: our highest (2), never an echo, never -32022 (ACP-INIT-003).
    resp = negotiate(_init_params(65535), agent_name="p", agent_version="0")
    assert resp.protocol_version == 2


def test_a_v1_shaped_request_is_a_version_refusal_not_invalid_params():
    # protocolVersion 1 is well-formed; the missing v2 `info` must not turn
    # the answer into -32602 (ACP-INIT-202).
    with pytest.raises(FrameError) as ei:
        negotiate({"protocolVersion": 1, "clientCapabilities": {}}, agent_name="p", agent_version="0")
    assert ei.value.code == UNSUPPORTED_PROTOCOL_VERSION


def test_the_32022_error_carries_requested_and_supported():
    with pytest.raises(FrameError) as ei:
        negotiate(_init_params(0), agent_name="p", agent_version="0")
    assert ei.value.data == {"requested": 0, "supported": [2]}


@pytest.mark.parametrize("version", [None, "2", True, -1, 65536, 2.5])
def test_a_malformed_protocol_version_is_32602(version):
    with pytest.raises(FrameError) as ei:
        negotiate({**_init_params(2), "protocolVersion": version}, agent_name="p", agent_version="0")
    assert ei.value.code == -32602


def test_a_newer_peer_with_unparseable_capabilities_still_gets_a_result():
    # What we cannot parse under our own version we ignore (ACP-INIT-214).
    resp = negotiate({**_init_params(65535), "capabilities": 42}, agent_name="p", agent_version="0")
    assert resp.protocol_version == 2


# ── session map over a real store ────────────────────────────────────────────


@pytest.fixture()
def store(tmp_path):
    return LCMConversationStore(db_path=tmp_path / "lcm.db")


def test_new_prompt_resume_delete_roundtrip(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    assert sid.startswith("acp:")
    ins = m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "hello"}]})
    resp, replay = m.resume_session({"sessionId": sid, "cwd": "/tmp", "replayFrom": {"type": "start"}})
    assert len(replay) == 1
    assert replay[0]["messageId"] == ins.message_id
    # our replay updates validate against the same union the TCK's lines do
    for u in replay + [replay_complete_update()]:
        types.UpdateSessionNotification.model_validate({"sessionId": sid, "update": u})
    listed = m.list_sessions({}).sessions
    assert [s.session_id for s in listed] == [sid]
    assert listed[0].cwd == "/tmp"
    m.delete_session({"sessionId": sid})
    assert m.list_sessions({}).sessions == []


def test_idempotency_is_durable_across_restart(store):
    m1 = SessionMap(store)
    sid = m1.new_session({"cwd": "/tmp"}).session_id
    first = m1.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}],
                              "idempotencyKey": "k1"})
    # a NEW map over the same store = a daemon restart
    m2 = SessionMap(store)
    again = m2.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}],
                              "idempotencyKey": "k1"})
    assert again.message_id == first.message_id
    assert len(store.get_all_messages(sid)) == 1


def test_overlong_idempotency_key_refused_never_truncated(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    with pytest.raises(FrameError) as ei:
        m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "x"}],
                         "idempotencyKey": "k" * 256})
    assert ei.value.code == -32602
    assert store.get_all_messages(sid) == []


def test_foreign_session_is_not_found(store):
    m = SessionMap(store)
    with pytest.raises(FrameError) as ei:
        m.insert_prompt({"sessionId": "telegram:123", "prompt": [{"type": "text", "text": "x"}]})
    assert ei.value.code == -32002


def test_unsupported_replay_cursor_is_invalid_params(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]})
    with pytest.raises(FrameError) as ei:
        m.resume_session({"sessionId": sid, "cwd": "/tmp", "replayFrom": {"type": "_custom"}})
    assert ei.value.code == -32602


def test_message_update_uses_durable_rowid(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    ins = m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]})
    part = store.messages_after_id(0, session_id=sid)[0]
    u = message_update(part)
    assert u["messageId"] == str(part.row_id) == ins.message_id
    assert u["content"] == [{"type": "text", "text": "x"}]

# ── the off-by-default gate ──────────────────────────────────────────────────


def test_acp_gate_defaults_off():
    from prometheus.acp.gate import acp_enabled

    assert acp_enabled(None) is False
    assert acp_enabled({}) is False
    assert acp_enabled({"acp": {}}) is False
    assert acp_enabled({"acp": {"enabled": False}}) is False
    assert acp_enabled({"acp": {"enabled": "yes"}}) is False  # only literal true
    assert acp_enabled({"acp": {"enabled": True}}) is True


def test_shipped_template_keeps_acp_off():
    import yaml

    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    from prometheus.acp.gate import acp_enabled

    assert acp_enabled(cfg) is False


def _is_type_checking_guard(test: object) -> bool:
    """True for ``if TYPE_CHECKING:`` or ``if typing.TYPE_CHECKING:``."""
    import ast

    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


def _is_acp_import(node: object, package: tuple[str, ...]) -> bool:
    import ast

    if isinstance(node, ast.Import):
        return any(
            alias.name == "prometheus.acp" or alias.name.startswith("prometheus.acp.")
            for alias in node.names
        )
    if isinstance(node, ast.ImportFrom):
        if node.level > 0:
            up = node.level - 1
            base = package if up == 0 else package[:-up] if up < len(package) else ()
            mod = ".".join((*base, node.module)) if node.module else ".".join(base)
        else:
            mod = node.module or ""
        if mod == "prometheus.acp" or mod.startswith("prometheus.acp."):
            return True
        if mod == "prometheus" and any(alias.name == "acp" for alias in node.names):
            return True
    return False


def _find_eager_acp_imports(
    source: str,
    *,
    package: tuple[str, ...] = ("prometheus",),
) -> list[int]:
    """Return line numbers of every ``prometheus.acp`` import executed at module
    import time (i.e. not inside a function body and not inside an
    ``if TYPE_CHECKING:`` branch). Module-level imports nested under ``try:``,
    ``if:``, ``with:``, ``for:``, ``class:``, or the ``else:`` of
    ``if TYPE_CHECKING:`` are all flagged."""
    import ast

    tree = ast.parse(source)
    offenders: list[int] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            # Only the TYPE_CHECKING true-branch is skipped at runtime; else runs eagerly.
            for stmt in node.orelse:
                _visit(stmt)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if _is_acp_import(node, package):
                offenders.append(node.lineno)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return offenders


def test_no_daemon_module_imports_the_acp_core():
    """With ACP off, nothing on any daemon path imports the core. A wiring
    point must go through the gate; ANY import outside a function body (except
    under ``if TYPE_CHECKING:``) would put the generated types on every boot's
    import path (overhead gate) — including imports nested inside module-level
    ``try:`` or ``if:`` blocks. A deferred import inside a function is the
    sanctioned shape: it runs only when the gate is on (web/ws_server.py's
    /acp handler) or when the owner explicitly launches the shim (cli/acp.py)."""
    src = Path(__file__).parent.parent / "src" / "prometheus"
    offenders = []
    for py in sorted(src.rglob("*.py")):
        rel = py.relative_to(src)
        if "acp" in rel.parts[:1]:
            continue
        package = ("prometheus", *rel.parts[:-1])
        for lineno in _find_eager_acp_imports(py.read_text(encoding="utf-8"), package=package):
            offenders.append(f"{rel}:{lineno}")
    assert offenders == [], f"daemon modules import the ACP core eagerly: {offenders}"


def test_acp_overhead_guard_catches_conditional_module_level_imports():
    """The AST guard flags module-level imports inside try/if/class/else and
    relative imports, while allowing function-local and TYPE_CHECKING imports."""
    caught_cases = [
        ("import prometheus.acp\n", ("prometheus",)),
        ("from prometheus.acp.gateway import AcpConnection\n", ("prometheus",)),
        ("from prometheus import acp\n", ("prometheus",)),
        ("try:\n    import prometheus.acp\nexcept Exception:\n    pass\n", ("prometheus",)),
        (
            "try:\n    pass\nexcept ImportError:\n    from prometheus.acp import framing\n",
            ("prometheus",),
        ),
        ("if True:\n    from prometheus.acp.agent_gate import acp_agent_enabled\n", ("prometheus",)),
        (
            "if TYPE_CHECKING:\n    pass\nelse:\n    import prometheus.acp\n",
            ("prometheus",),
        ),
        ("class C:\n    from prometheus.acp import types\n", ("prometheus",)),
        ("from .acp import framing\n", ("prometheus",)),
        ("from ..acp import gateway\n", ("prometheus", "web")),
        ("from .. import acp\n", ("prometheus", "web")),
    ]
    for snippet, pkg in caught_cases:
        assert _find_eager_acp_imports(snippet, package=pkg), f"missed eager import: {snippet!r}"

    allowed_cases = [
        "if TYPE_CHECKING:\n    from prometheus.acp.gateway import AcpConnection\n",
        "if typing.TYPE_CHECKING:\n    import prometheus.acp\n",
        "def handler():\n    from prometheus.acp.gateway import AcpConnection\n",
        "async def handler():\n    import prometheus.acp\n",
        "class C:\n    def method(self):\n        from prometheus.acp import framing\n",
    ]
    for snippet in allowed_cases:
        assert _find_eager_acp_imports(snippet) == [], f"false positive on: {snippet!r}"


# ── review fixes: key-length boundary, atomicity, rowid survival ────────────


@pytest.mark.parametrize("n", [120, 121, 128, 255])
def test_key_length_boundary_retry_is_idempotent(store, n):
    """D15 landed: the store's writer guard caps the stored claim at 263
    (CLIENT_ID_STORAGE_MAX), so every schema-legal key (1..255) plus the
    8-char 'acp-key:' prefix fits. A retry must return the first messageId
    and the claim must really be stored — never silently dropped."""
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    key = "k" * n
    params = {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "idempotencyKey": key}
    first = m.insert_prompt(params)
    again = m.insert_prompt(params)
    assert again.message_id == first.message_id
    assert len(store.get_all_messages(sid)) == 1
    # the claim really is stored (not silently dropped)
    assert f"acp-key:{key}" in store.get_message_client_ids(sid).values()


@pytest.mark.parametrize("n", [0, 256, 300])
def test_key_outside_the_schema_range_is_refused_by_name(store, n):
    """The schema's own 1..255 range is the ONLY refusal left: over-range
    keys are refused at the edge, never truncated, never inserted."""
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    params = {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "idempotencyKey": "k" * n}
    with pytest.raises(FrameError) as ei:
        m.insert_prompt(params)
    assert ei.value.code == -32602
    assert store.get_all_messages(sid) == []


def test_concurrent_same_key_prompts_insert_once(store):
    """Two threads, one key: the lookup-insert-record unit is serialized by
    the store transaction, so exactly one row exists and both callers get the
    same messageId (review finding 2)."""
    import threading

    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    params = {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "idempotencyKey": "race"}
    results: list = []
    barrier = threading.Barrier(2)

    def send():
        barrier.wait()
        results.append(m.insert_prompt(params).message_id)

    threads = [threading.Thread(target=send) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(results) == 2
    assert results[0] == results[1]
    assert len(store.get_all_messages(sid)) == 1


def test_crash_between_insert_and_record_rolls_back(store):
    """A failure of the claim record must not leave the inserted row behind:
    the whole unit rolls back, so a retry inserts cleanly (review finding 2)."""
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    params = {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "idempotencyKey": "crash"}

    def boom(*a, **k):
        raise RuntimeError("simulated crash after insert, before record")

    orig = store.set_message_client_id
    store.set_message_client_id = boom
    try:
        with pytest.raises(RuntimeError):
            m.insert_prompt(params)
    finally:
        store.set_message_client_id = orig
    assert store.get_all_messages(sid) == []  # insert rolled back with the unit
    # the retry now inserts exactly once
    first = m.insert_prompt(params)
    again = m.insert_prompt(params)
    assert again.message_id == first.message_id
    assert len(store.get_all_messages(sid)) == 1


def test_purge_vacuum_preserves_other_sessions_rowids(store):
    """messageId is str(rowid) and lcm_messages has no INTEGER PRIMARY KEY;
    the purge path runs VACUUM. SQLite only PROMISES rowid stability across
    VACUUM for INTEGER PRIMARY KEY tables — it holds in practice, and this
    test runs the REAL purge path so a SQLite change cannot silently break
    ACP message ids (session_forks.origin_rowid and FTS rely on the same
    property) (review finding 3)."""
    m = SessionMap(store)
    keep = m.new_session({"cwd": "/tmp"}).session_id
    drop = m.new_session({"cwd": "/tmp"}).session_id
    ids = {}
    for sid in (keep, drop):
        for i in range(3):
            ins = m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": f"m{i}"}]})
            ids.setdefault(sid, []).append(ins.message_id)
    before = {p.row_id: p.content for p in store.messages_after_id(0, session_id=keep)}
    store.purge_session(drop)  # the real path: DELETE + fts cleanup + VACUUM
    after = {p.row_id: p.content for p in store.messages_after_id(0, session_id=keep)}
    assert after == before, "VACUUM renumbered surviving rows — ACP messageIds would dangle"
    assert [str(r) for r in after] == ids[keep]


# ── the unit vs a BARE writer on another thread (review finding, 8e4a69f) ────
#
# One connection means ONE transaction state. A plain store write on another
# thread used to commit into the open unit (ending it early, so the unit's
# rollback could not undo its own row) and could itself be discarded by the
# unit's rollback. The fix: every write path takes the store's write lock for
# its whole run, so a bare writer waits for the unit to end. Deterministic
# acceptance tests with threading.Event, both directions.


def _run_unit_vs_bare(store, *, bare_after_rollback: bool):
    a_inserted = threading.Event()
    b_done = threading.Event()
    a_done = threading.Event()
    failures: list = []

    def thread_a():
        try:
            with store.transaction():
                store.insert_message(
                    MessagePart(
                        session_id="acp:unit", role="user", content="A's row"),
                    append=True)
                a_inserted.set()
                if not bare_after_rollback:
                    # B cannot finish while the unit holds the lock; A must not
                    # wait for it (that would deadlock the very exclusion under
                    # test). Hold briefly so B is provably blocked, then crash.
                    time.sleep(0.2)
                    assert not b_done.is_set(), "bare writer ran INSIDE the unit"
                raise RuntimeError("crash before recording the key")
        except RuntimeError:
            pass
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)
        finally:
            a_done.set()

    def thread_b():
        try:
            assert a_inserted.wait(10)
            if bare_after_rollback:
                assert a_done.wait(10)
            store.insert_message(
                MessagePart(
                    session_id="telegram:other", role="user", content="B's row"),
                append=True)
            b_done.set()
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    ta = threading.Thread(target=thread_a)
    tb = threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    ta.join(20)
    tb.join(20)
    assert not failures, failures
    assert not ta.is_alive() and not tb.is_alive(), "a thread hung"
    a_rows = store.get_all_messages("acp:unit")
    b_rows = store.get_all_messages("telegram:other")
    return a_rows, b_rows


def test_bare_writer_during_unit_waits_and_survives_the_rollback(store):
    """B's plain insert is attempted WHILE A's unit is open: it must not run
    inside the unit (its commit would end the unit early). After A rolls back,
    A's row is absent and B's row is present."""
    a_rows, b_rows = _run_unit_vs_bare(store, bare_after_rollback=False)
    assert a_rows == [], "A's row survived the rollback — the bare writer ended the unit early"
    assert len(b_rows) == 1, "B's row was lost"


def test_bare_writer_after_rollback_is_independent(store):
    """The other order: B's INSERT executes after A's rollback. A's row is
    absent, B's row is present — neither direction leaks."""
    a_rows, b_rows = _run_unit_vs_bare(store, bare_after_rollback=True)
    assert a_rows == []
    assert len(b_rows) == 1


def test_bare_writer_during_COMMITTED_unit_lands_after_it(store):
    """The same exclusion on the success path: B waits, then both rows exist."""
    a_inserted = threading.Event()
    b_done = threading.Event()

    def thread_a():
        with store.transaction():
            store.insert_message(
                MessagePart(
                    session_id="acp:unit", role="user", content="A's row"),
                append=True)
            a_inserted.set()
            time.sleep(0.2)
            assert not b_done.is_set(), "bare writer ran INSIDE the unit"

    def thread_b():
        assert a_inserted.wait(10)
        store.insert_message(
            MessagePart(
                session_id="telegram:other", role="user", content="B's row"),
            append=True)
        b_done.set()

    ta = threading.Thread(target=thread_a)
    tb = threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    ta.join(20)
    tb.join(20)
    assert not ta.is_alive() and not tb.is_alive()
    assert len(store.get_all_messages("acp:unit")) == 1
    assert len(store.get_all_messages("telegram:other")) == 1


# ── whitespace is part of the opaque key (review finding, d2a7f34) ──────────


def test_a_key_ending_in_whitespace_still_dedups(store):
    """The claim is stored byte-exact: 'k ' retried as 'k ' returns the first
    messageId. Stripping the stored claim lost the space the lookup compares,
    so the retry inserted a second row (reproduced)."""
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    params = {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}], "idempotencyKey": "k "}
    first = m.insert_prompt(params)
    again = m.insert_prompt(params)
    assert again.message_id == first.message_id
    assert len(store.get_all_messages(sid)) == 1
    assert "acp-key:k " in store.get_message_client_ids(sid).values()


def test_keys_that_differ_only_in_whitespace_are_different_submissions(store):
    """'x ' then 'x' are TWO submissions: stripping made them collide, and the
    second prompt was silently dropped with the first's messageId (reproduced)."""
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    first = m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "one"}],
                             "idempotencyKey": "x "})
    second = m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "two"}],
                              "idempotencyKey": "x"})
    assert second.message_id != first.message_id
    rows = store.get_all_messages(sid)
    assert len(rows) == 2
    claims = set(store.get_message_client_ids(sid).values())
    assert claims == {"acp-key:x ", "acp-key:x"}


def test_leading_whitespace_and_case_are_part_of_the_key(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    ids = set()
    for key in (" k", "k", "K", "k "):
        ids.add(m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": key}],
                                 "idempotencyKey": key}).message_id)
    assert len(ids) == 4
    assert len(store.get_all_messages(sid)) == 4


# ── TCK-driven edge rules (run2 findings, 2026-11-27) ────────────────────────


def test_relative_cwd_is_refused_on_new_list_and_resume(store):
    m = SessionMap(store)
    for call in (
        lambda: m.new_session({"cwd": "relative/dir"}),
        lambda: m.list_sessions({"cwd": "relative/dir"}),
    ):
        with pytest.raises(FrameError) as ei:
            call()
        assert ei.value.code == -32602
    sid = m.new_session({"cwd": "/tmp"}).session_id
    with pytest.raises(FrameError) as ei:
        m.resume_session({"sessionId": sid, "cwd": "relative/dir"})
    assert ei.value.code == -32602


def test_list_cwd_filter_matches_only_the_same_directory(store):
    m = SessionMap(store)
    a = m.new_session({"cwd": "/tmp/here"}).session_id
    b = m.new_session({"cwd": "/tmp/here/sub"}).session_id
    # The durable index lists sessions with message rows; give both one.
    for sid in (a, b):
        m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]})
    listed = m.list_sessions({"cwd": "/tmp/here/"}).sessions  # trailing sep normalizes
    assert [s.session_id for s in listed] == [a]
    assert m.list_sessions({"cwd": "/tmp/nowhere"}).sessions == []


def test_list_never_issued_cursor_is_invalid_params(store):
    m = SessionMap(store)
    m.new_session({"cwd": "/tmp"})
    with pytest.raises(FrameError) as ei:
        m.list_sessions({"cursor": "_tck-never-issued"})
    assert ei.value.code == -32602


def test_malformed_replay_from_is_invalid_params(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]})
    for malformed in ({}, {"type": 5}, "start"):
        with pytest.raises(FrameError) as ei:
            m.resume_session({"sessionId": sid, "cwd": "/tmp", "replayFrom": malformed})
        assert ei.value.code == -32602, malformed


def test_deleted_session_stays_gone_for_resume_and_delete(store):
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    m.insert_prompt({"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]})
    m.delete_session({"sessionId": sid})
    for call in (
        lambda: m.resume_session({"sessionId": sid, "cwd": "/tmp"}),
        lambda: m.delete_session({"sessionId": sid}),
    ):
        with pytest.raises(FrameError) as ei:
            call()
        assert ei.value.code == -32002
        assert ei.value.data == {"sessionId": sid}


def test_not_found_errors_carry_session_id_data(store):
    m = SessionMap(store)
    with pytest.raises(FrameError) as ei:
        m.insert_prompt({"sessionId": "acp:never", "prompt": [{"type": "text", "text": "x"}]})
    assert ei.value.code == -32002
    assert ei.value.data == {"sessionId": "acp:never"}


def test_params_error_messages_are_single_line(store):
    m = SessionMap(store)
    with pytest.raises(FrameError) as ei:
        m.new_session({})  # missing cwd — pydantic's rendering is multi-line
    assert ei.value.code == -32602
    assert "\n" not in ei.value.message


def test_never_prompted_session_delete_then_resume_is_not_found(store):
    """TCK ACP-DELETE-205's exact shape: new -> delete -> resume, no prompt
    in between. The workspace binding makes the session exist; only the
    tombstone row marks it deleted."""
    m = SessionMap(store)
    sid = m.new_session({"cwd": "/tmp"}).session_id
    m.delete_session({"sessionId": sid})
    with pytest.raises(FrameError) as ei:
        m.resume_session({"sessionId": sid, "cwd": "/tmp"})
    assert ei.value.code == -32002
    assert ei.value.data == {"sessionId": sid}


def test_mcp_servers_are_refused_no_transport_supported(store):
    """TCK ACP-MCP-203: an unadvertised transport is -32602, never silently
    accepted. A4-1 supports none, so any non-empty list is refused."""
    m = SessionMap(store)
    with pytest.raises(FrameError) as ei:
        m.new_session({"cwd": "/tmp", "mcpServers": [{"type": "sse", "name": "x", "url": "http://127.0.0.1:1", "headers": []}]})
    assert ei.value.code == -32602
    sid = m.new_session({"cwd": "/tmp"}).session_id
    with pytest.raises(FrameError) as ei:
        m.resume_session({"sessionId": sid, "cwd": "/tmp",
                          "mcpServers": [{"type": "_x", "name": "y"}]})
    assert ei.value.code == -32602
