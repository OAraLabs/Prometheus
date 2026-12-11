"""The ACP agent gateway (A4-1): /acp on the existing bridge listener.

Real objects throughout: a real WebSocketBridge on an ephemeral port, a real
DeviceStore, a real LCM conversation store, real ``websockets`` clients. What
is pinned here is the SECURITY shape and the wire contract:

* the platform gate: ONLY ``acp``-platform devices; a phone-platform token is
  refused BY NAME (``acp_platform_required``) before any session surface;
* an unapproved client (no credential) is refused 4401 with zero frames;
* initialize is v2-only (a v1 offer gets -32022);
* session/new mints ownership for the connecting device; another device's
  session answers -32002 before any existence-leaking lookup;
* session/list is filtered to the device's own sessions;
* session/resume replays history → replay_complete → response, in that order;
* session/prompt acknowledges INSERTION only (no turn runs in A4-1);
* revocation cuts the client off: the open socket closes 4401 AND a request
  already in flight is refused by the per-request liveness check;
* gate off → no surface (4401, zero frames) and no acp import on daemon paths.
"""

from __future__ import annotations

import asyncio
import json
import secrets

import pytest

websockets = pytest.importorskip("websockets")
from websockets.exceptions import ConnectionClosed  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.memory.lcm_conversation_store import LCMConversationStore  # noqa: E402
from prometheus.web.ws_server import WS_CLOSE_UNAUTHORIZED, WebSocketBridge  # noqa: E402
from tests.support.device_world import engine_over  # noqa: E402

GLOBAL = "acp-test-global-" + secrets.token_hex(8)
ACP_ON = {"acp": {"agent": {"enabled": True}}}


class World:
    def __init__(self, tmp_path, *, config=None) -> None:
        self.devices = DeviceStore(tmp_path / "devices.db")
        self.lcm = LCMConversationStore(tmp_path / "lcm.db")
        self.mgr = SessionManager()
        self.mgr.lcm_engine = engine_over(self.lcm)
        self.bridge = WebSocketBridge(
            session_mgr=self.mgr, api_token=GLOBAL, device_store=self.devices,
            loop_context=None, config=config if config is not None else dict(ACP_ON),
        )
        self.client_a = self.devices.mint("Editor A", "acp")
        self.client_b = self.devices.mint("Editor B", "acp")
        self.phone = self.devices.mint("a phone", "ios")

    async def start(self) -> int:
        await self.bridge.start(host="127.0.0.1", port=0)
        return self.bridge._server.sockets[0].getsockname()[1]


@pytest.fixture
async def world(tmp_path):
    w = World(tmp_path)
    port = await w.start()
    w.port = port
    yield w
    await w.bridge.stop()


def uri(world) -> str:
    return f"ws://127.0.0.1:{world.port}/acp"


async def connect(world, token: str, *, initialize: bool = True):
    ws = await websockets.connect(uri(world))
    await ws.send(json.dumps({"type": "auth", "token": token}))
    if initialize:
        # The wire contract: session work needs a successful initialize first.
        # Tests of the uninitialized state pass initialize=False.
        resp = await rpc(ws, 0, "initialize", INIT)
        assert "result" in resp, resp
    return ws


async def rpc(ws, rid, method: str, params=None):
    msg = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        msg["params"] = params
    await ws.send(json.dumps(msg))
    while True:
        frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=6.0))
        if frame.get("id") == rid:
            return frame


def close_code(exc: ConnectionClosed) -> int:
    return exc.rcvd.code if exc.rcvd is not None else exc.code


INIT = {"protocolVersion": 2, "info": {"name": "test", "version": "0"}, "capabilities": {}}


# ── the platform gate ────────────────────────────────────────────────────────


async def test_a_phone_platform_token_is_refused_by_name(world):
    ws = await connect(world, world.phone["token"], initialize=False)
    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=6.0))
    assert first == {"error": "acp_platform_required"}
    with pytest.raises(ConnectionClosed) as exc:
        await asyncio.wait_for(ws.recv(), timeout=6.0)
    assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED


async def test_the_global_token_is_refused_on_acp(world):
    """An ACP client is a scoped device with its own credential — never the operator's."""
    ws = await connect(world, GLOBAL, initialize=False)
    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=6.0))
    assert first == {"error": "acp_platform_required"}


async def test_the_phone_refusal_comes_before_any_session_surface(world):
    """Even a well-formed initialize from a phone credential gets the named
    refusal, never an ACP answer: the gate is at the door, not per-method."""
    ws = await connect(world, world.phone["token"], initialize=False)
    first = json.loads(await asyncio.wait_for(ws.recv(), timeout=6.0))
    assert first["error"] == "acp_platform_required"
    # Nothing the socket sends afterwards is answered. The close may already
    # have landed (the send then raises); either way, zero ACP frames.
    with pytest.raises(ConnectionClosed):
        await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INIT}))
        await asyncio.wait_for(ws.recv(), timeout=6.0)


async def test_an_acp_credential_is_refused_on_the_bridge_path(world):
    """The mirror gate: an acp device token opens no Beacon firehose on /."""
    ws = await websockets.connect(f"ws://127.0.0.1:{world.port}")
    await ws.send(json.dumps({"type": "auth", "token": world.client_a["token"]}))
    with pytest.raises(ConnectionClosed) as exc:
        await asyncio.wait_for(ws.recv(), timeout=6.0)
    assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED


# ── unapproved / unauthenticated ─────────────────────────────────────────────


async def test_an_unapproved_client_is_refused_with_zero_frames(world):
    ws = await connect(world, "not-a-credential-" + secrets.token_hex(4), initialize=False)
    with pytest.raises(ConnectionClosed) as exc:
        await asyncio.wait_for(ws.recv(), timeout=6.0)
    assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED


async def test_no_auth_frame_is_closed_4401(world):
    ws = await websockets.connect(uri(world))
    with pytest.raises(ConnectionClosed) as exc:
        await asyncio.wait_for(ws.recv(), timeout=8.0)
    assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED


# ── initialize / negotiation ─────────────────────────────────────────────────


async def test_initialize_v2_answers_v2(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", INIT)
    assert resp["result"]["protocolVersion"] == 2
    assert resp["result"]["info"]["name"] == "prometheus"
    await ws.close()


async def test_a_v1_offer_is_refused_with_32022(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", {**INIT, "protocolVersion": 1})
    assert resp["error"]["code"] == -32022
    await ws.close()


# ── the initialize contract (the TCK's mandatory rows) ──────────────────────


async def test_an_offer_above_every_version_selects_our_highest(world):
    """65535 is in-range: the answer is OUR highest (2), never an echo, never -32022."""
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", {**INIT, "protocolVersion": 65535})
    assert resp["result"]["protocolVersion"] == 2
    await ws.close()


async def test_a_v1_shaped_request_is_a_version_refusal_not_invalid_params(world):
    """protocolVersion 1 with no info: 1 is well-formed and unsupported → -32022."""
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
    assert resp["error"]["code"] == -32022
    await ws.close()


async def test_the_32022_error_carries_requested_and_supported(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", {**INIT, "protocolVersion": 0})
    assert resp["error"]["code"] == -32022
    assert resp["error"]["data"] == {"requested": 0, "supported": [2]}
    await ws.close()


@pytest.mark.parametrize("params", [
    {"info": {"name": "t", "version": "0"}},                       # omitted
    {**INIT, "protocolVersion": "2"},                              # string
    {**INIT, "protocolVersion": None},                             # null
    {**INIT, "protocolVersion": -1},
    {**INIT, "protocolVersion": 65536},
])
async def test_a_malformed_protocol_version_is_32602(world, params):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", params)
    assert resp["error"]["code"] == -32602
    await ws.close()


async def test_no_session_work_before_initialize(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "session/new", {"cwd": "/tmp/a"})
    assert resp["error"]["code"] == -32600
    # A version-mismatch error does not initialize the connection either.
    await rpc(ws, 2, "initialize", {**INIT, "protocolVersion": 0})
    resp = await rpc(ws, 3, "session/new", {"cwd": "/tmp/a"})
    assert resp["error"]["code"] == -32600
    # A failed initialize can be retried; the corrected one initializes.
    assert "result" in await rpc(ws, 4, "initialize", INIT)
    assert "result" in await rpc(ws, 5, "session/new", {"cwd": "/tmp/a"})
    await ws.close()


async def test_initialize_may_repeat_before_other_requests_but_not_after(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    for rid in (1, 2, 3):
        assert (await rpc(ws, rid, "initialize", INIT))["result"]["protocolVersion"] == 2
    # A repeat with malformed params fails but leaves the initialization in effect.
    bad = {k: v for k, v in INIT.items() if k != "protocolVersion"}
    assert (await rpc(ws, 4, "initialize", bad))["error"]["code"] == -32602
    assert "result" in await rpc(ws, 5, "session/new", {"cwd": "/tmp/a"})
    resp = await rpc(ws, 6, "initialize", INIT)
    assert resp["error"]["code"] == -32600, "a repeat after another request is rejected"
    await ws.close()


async def test_a_newer_peer_with_unparseable_capabilities_still_gets_a_result(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "initialize", {**INIT, "protocolVersion": 65535, "capabilities": 42})
    assert resp["result"]["protocolVersion"] == 2
    await ws.close()


async def test_an_underscore_method_is_answered_even_before_initialize(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    resp = await rpc(ws, 1, "_tck/probe")
    assert resp["error"]["code"] == -32601
    await ws.close()


# ── ownership: mint, cross-device, list ──────────────────────────────────────


async def test_session_new_mints_ownership_for_the_connecting_device(world):
    ws = await connect(world, world.client_a["token"])
    resp = await rpc(ws, 1, "session/new", {"cwd": "/tmp/work"})
    sid = resp["result"]["sessionId"]
    assert sid.startswith("acp:")
    assert world.devices.session_owner(sid) == world.client_a["id"]
    await ws.close()


async def test_another_devices_session_is_32002(world):
    ws_a = await connect(world, world.client_a["token"])
    sid = (await rpc(ws_a, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    await rpc(ws_a, 2, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "secret"}]})
    ws_b = await connect(world, world.client_b["token"])
    for i, (method, params) in enumerate([
        ("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "x"}]}),
        ("session/resume", {"sessionId": sid, "cwd": "/tmp/b"}),
        ("session/delete", {"sessionId": sid}),
    ], start=1):
        resp = await rpc(ws_b, i, method, params)
        assert resp["error"]["code"] == -32002, (method, resp)
    # An id that never existed: identical -32002 for prompt/resume/delete
    # (ownership BEFORE existence — no existence oracle on delete).
    resp = await rpc(ws_b, 9, "session/prompt",
                     {"sessionId": "acp:does-not-exist", "prompt": [{"type": "text", "text": "x"}]})
    assert resp["error"]["code"] == -32002
    assert resp["error"]["data"] == {"sessionId": "acp:does-not-exist"}
    resp = await rpc(ws_b, 10, "session/delete", {"sessionId": "acp:does-not-exist"})
    assert resp["error"]["code"] == -32002
    assert resp["error"]["data"] == {"sessionId": "acp:does-not-exist"}
    await ws_a.close()
    await ws_b.close()


async def test_a_non_acp_session_id_is_32002(world):
    ws = await connect(world, world.client_a["token"])
    resp = await rpc(ws, 1, "session/prompt",
                     {"sessionId": "telegram:123", "prompt": [{"type": "text", "text": "x"}]})
    assert resp["error"]["code"] == -32002
    resp = await rpc(ws, 2, "session/delete", {"sessionId": "telegram:123"})
    assert resp["error"]["code"] == -32002
    assert resp["error"]["data"] == {"sessionId": "telegram:123"}
    # Empty sessionId is -32602 (never silent success).
    resp = await rpc(ws, 3, "session/delete", {"sessionId": ""})
    assert resp["error"]["code"] == -32602
    await ws.close()


async def test_session_list_is_filtered_to_owned_sessions(world):
    ws_a = await connect(world, world.client_a["token"])
    ws_b = await connect(world, world.client_b["token"])
    sid_a = (await rpc(ws_a, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    sid_b = (await rpc(ws_b, 1, "session/new", {"cwd": "/tmp/b"}))["result"]["sessionId"]
    # Prompts so both sessions have rows (list_sessions reads the durable index).
    await rpc(ws_a, 2, "session/prompt", {"sessionId": sid_a, "prompt": [{"type": "text", "text": "a"}]})
    await rpc(ws_b, 2, "session/prompt", {"sessionId": sid_b, "prompt": [{"type": "text", "text": "b"}]})
    listed = (await rpc(ws_a, 3, "session/list", {"cwd": "/tmp/a"}))["result"]["sessions"]
    assert [s["sessionId"] for s in listed] == [sid_a]
    await ws_a.close()
    await ws_b.close()


# ── prompt: insertion only ───────────────────────────────────────────────────


async def test_prompt_acknowledges_insertion_and_runs_no_turn(world):
    ws = await connect(world, world.client_a["token"])
    sid = (await rpc(ws, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    resp = await rpc(ws, 2, "session/prompt",
                     {"sessionId": sid, "prompt": [{"type": "text", "text": "hello"}],
                      "idempotencyKey": "k1"})
    mid = resp["result"]["messageId"]
    assert mid and mid != "0"
    rows = world.lcm.get_all_messages(sid)
    assert [r.role for r in rows] == ["user"], "A4-1 inserts; no assistant turn runs"
    # Retry with the same key: same message id, nothing new inserted.
    again = await rpc(ws, 3, "session/prompt",
                      {"sessionId": sid, "prompt": [{"type": "text", "text": "hello"}],
                       "idempotencyKey": "k1"})
    assert again["result"]["messageId"] == mid
    assert len(world.lcm.get_all_messages(sid)) == 1
    await ws.close()


async def test_session_cancel_is_accepted_as_a_noop(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    await ws.send(json.dumps({"jsonrpc": "2.0", "method": "session/cancel",
                              "params": {"sessionId": "acp:x"}}))
    # The connection stays usable: the next request is answered normally.
    resp = await rpc(ws, 1, "initialize", INIT)
    assert resp["result"]["protocolVersion"] == 2
    await ws.close()


async def test_unknown_method_is_32601(world):
    ws = await connect(world, world.client_a["token"])
    resp = await rpc(ws, 1, "session/close", {"sessionId": "acp:x"})
    assert resp["error"]["code"] == -32601
    await ws.close()


# ── resume: replay ordering ──────────────────────────────────────────────────


async def test_resume_replays_history_then_marker_then_response(world):
    ws = await connect(world, world.client_a["token"])
    sid = (await rpc(ws, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    await rpc(ws, 2, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "one"}]})
    await rpc(ws, 3, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "two"}]})
    await ws.send(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "session/resume",
                              "params": {"sessionId": sid, "cwd": "/tmp/a",
                                         "replayFrom": {"type": "start"}}}))
    frames = []
    while True:
        frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=6.0))
        frames.append(frame)
        if frame.get("id") == 4:
            break
    updates = [f for f in frames if f.get("method") == "session/update"]
    kinds = [f["params"]["update"]["sessionUpdate"] for f in updates]
    assert kinds == ["user_message", "user_message", "replay_complete"], kinds
    assert frames[-1].get("id") == 4 and "result" in frames[-1], "response must come after the marker"
    assert all(f["params"]["sessionId"] == sid for f in updates)
    await ws.close()


async def test_resume_without_cursor_sends_no_replay(world):
    ws = await connect(world, world.client_a["token"])
    sid = (await rpc(ws, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    await rpc(ws, 2, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "one"}]})
    resp = await rpc(ws, 3, "session/resume", {"sessionId": sid, "cwd": "/tmp/a"})
    assert "result" in resp  # no updates, no marker: nothing was requested
    await ws.close()


async def test_unsupported_replay_cursor_is_32602(world):
    ws = await connect(world, world.client_a["token"])
    sid = (await rpc(ws, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    await rpc(ws, 2, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "one"}]})
    resp = await rpc(ws, 3, "session/resume",
                     {"sessionId": sid, "cwd": "/tmp/a", "replayFrom": {"type": "_future"}})
    assert resp["error"]["code"] == -32602
    await ws.close()


async def test_delete_tombstones_and_hides_from_list(world):
    ws = await connect(world, world.client_a["token"])
    sid = (await rpc(ws, 1, "session/new", {"cwd": "/tmp/a"}))["result"]["sessionId"]
    await rpc(ws, 2, "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": "one"}]})
    assert "result" in await rpc(ws, 3, "session/delete", {"sessionId": sid})
    listed = (await rpc(ws, 4, "session/list", {"cwd": "/tmp/a"}))["result"]["sessions"]
    assert sid not in [s["sessionId"] for s in listed]
    await ws.close()


# ── revocation ───────────────────────────────────────────────────────────────


async def test_revocation_closes_the_open_socket(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    assert "result" in await rpc(ws, 1, "initialize", INIT)
    world.devices.revoke(world.client_a["id"])
    with pytest.raises(ConnectionClosed) as exc:
        await asyncio.wait_for(ws.recv(), timeout=6.0)
    assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED


async def test_revocation_refuses_a_request_already_in_flight(world):
    """The socket close is async; the per-request liveness check is what stops
    a frame that arrived between revoke and close from executing."""
    from prometheus.acp.gateway import AcpConnection
    from prometheus.config.api_token import DeviceIdentity
    from prometheus.web.session_scope import SessionAccess, session_exists

    identity = DeviceIdentity(id=world.client_a["id"], name="Editor A", platform="acp")
    access = SessionAccess(lambda: world.devices,
                           lambda sid: session_exists(world.mgr, world.lcm, sid))
    sent: list[str] = []

    async def send(raw: str) -> None:
        sent.append(raw)

    conn = AcpConnection(identity=identity, devices=lambda: world.devices,
                         access=access, store=world.lcm, send=send)
    world.devices.revoke(world.client_a["id"])
    await conn.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session/new",
                                       "params": {"cwd": "/tmp/a"}}))
    frame = json.loads(sent[0])
    assert frame["error"]["code"] == -32603
    assert world.devices.owned_session_ids(world.client_a["id"]) == set()


async def test_a_revoked_credential_cannot_reconnect(world):
    world.devices.revoke(world.client_a["id"])
    ws = await connect(world, world.client_a["token"], initialize=False)
    with pytest.raises(ConnectionClosed) as exc:
        await asyncio.wait_for(ws.recv(), timeout=6.0)
    assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED


# ── the gate: off = no surface ───────────────────────────────────────────────


@pytest.mark.parametrize("config", [
    {},
    {"acp": {}},
    {"acp": {"agent": {}}},
    {"acp": {"agent": {"enabled": False}}},
    {"acp": {"agent": {"enabled": "yes"}}},  # literal true only
    {"acp": {"enabled": True}},              # the core gate is not the agent gate
])
async def test_gate_off_means_no_surface(tmp_path, config):
    w = World(tmp_path, config=config)
    port = await w.start()
    w.port = port
    try:
        ws = await websockets.connect(f"ws://127.0.0.1:{port}/acp")
        # The server may close before or after the auth frame lands; either
        # way the outcome is 4401 and zero frames.
        with pytest.raises(ConnectionClosed) as exc:
            await ws.send(json.dumps({"type": "auth", "token": w.client_a["token"]}))
            await asyncio.wait_for(ws.recv(), timeout=6.0)
        assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED
    finally:
        await w.bridge.stop()


async def test_gate_off_leaves_the_bridge_path_unchanged(tmp_path):
    """The ordinary bridge still works with the agent gate off: /acp added
    nothing to the existing surface."""
    w = World(tmp_path, config={})
    port = await w.start()
    try:
        ws = await websockets.connect(f"ws://127.0.0.1:{port}")
        await ws.send(json.dumps({"type": "auth", "token": GLOBAL}))
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=6.0))
        assert first["type"] == "connected"
        await ws.close()
    finally:
        await w.bridge.stop()


def test_the_shipped_template_keeps_the_agent_gate_off():
    import yaml
    from pathlib import Path

    from prometheus.acp.agent_gate import acp_agent_enabled

    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    assert acp_agent_enabled(cfg) is False


def test_no_daemon_module_imports_the_gateway_unconditionally():
    """The import probe (same shape as the core's): every acp import outside
    the acp package must be deferred inside a function (or ``if TYPE_CHECKING:``),
    so a gate-off boot never pays for the generated types."""
    from pathlib import Path

    from tests.test_acp_core import _find_eager_acp_imports

    src = Path(__file__).parent.parent / "src" / "prometheus"
    offenders = []
    for py in sorted(src.rglob("*.py")):
        rel = py.relative_to(src)
        if rel.parts[:1] == ("acp",):
            continue
        package = ("prometheus", *rel.parts[:-1])
        for lineno in _find_eager_acp_imports(py.read_text(encoding="utf-8"), package=package):
            offenders.append(f"{rel}:{lineno}")
    assert offenders == [], f"eager acp imports outside the package: {offenders}"


async def test_acp_device_rejected_on_bridge_does_not_leak_ws_identity(world):
    async with websockets.connect(f"ws://127.0.0.1:{world.port}/") as ws:
        await ws.send(json.dumps({"type": "auth", "token": world.client_a["token"]}))
        with pytest.raises(ConnectionClosed) as exc:
            await asyncio.wait_for(ws.recv(), timeout=5.0)
        assert close_code(exc.value) == WS_CLOSE_UNAUTHORIZED
    await asyncio.sleep(0.05)
    assert len(world.bridge._ws_identity) == 0


def test_platform_allowed_refuses_operator_with_acp_platform():
    from types import SimpleNamespace

    from prometheus.acp.gateway import platform_allowed

    assert platform_allowed(SimpleNamespace(platform="acp", is_operator=False)) is True
    assert platform_allowed(SimpleNamespace(platform="acp", is_operator=True)) is False


async def test_pre_initialize_probe_does_not_poison_idempotent_initialize(world):
    ws = await connect(world, world.client_a["token"], initialize=False)
    pre = await rpc(ws, 1, "_probe", {})
    assert pre["error"]["code"] == -32601
    init1 = await rpc(ws, 2, "initialize", INIT)
    assert "result" in init1
    # Immediate repeat after first initialize is still idempotent.
    init2 = await rpc(ws, 3, "initialize", INIT)
    assert "result" in init2
    await ws.close()


async def test_malformed_replay_from_does_not_mutate_workspace(world, tmp_path):
    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    changed_dir = tmp_path / "changed"
    changed_dir.mkdir()
    ws = await connect(world, world.client_a["token"])
    sid = (await rpc(ws, 1, "session/new", {"cwd": str(orig_dir)}))["result"]["sessionId"]
    resp = await rpc(ws, 2, "session/resume",
                     {"sessionId": sid, "cwd": str(changed_dir), "replayFrom": {"type": "bogus"}})
    assert resp["error"]["code"] == -32602
    assert world.lcm.get_session_workspace(sid) == str(orig_dir.resolve())
    await ws.close()


# ── /acp refuses every web page (an Origin), listed or the daemon's own ──────────────────────────────────


async def test_acp_refuses_any_origin_listed_or_own_and_no_origin_is_unchanged(tmp_path):
    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED

    listed = "http://localhost:5173"
    w = World(tmp_path, config={**ACP_ON, "web": {"cors": {"allowed_origins": [listed]}}})
    w.port = await w.start()
    try:
        for origin in (listed, "http://localhost:8005", "http://127.0.0.1:8005", "null", "https://evil.example"):
            ws = await websockets.connect(uri(w), additional_headers={"Origin": origin})
            try:
                # refused at the handshake, before the auth frame: nothing is ever sent to the page
                with pytest.raises(ConnectionClosed) as exc:
                    await asyncio.wait_for(ws.recv(), timeout=6.0)
                assert close_code(exc.value) == WS_CLOSE_ORIGIN_REFUSED, origin
            finally:
                await ws.close()
        # the listed origin still reaches the bridge path; /acp is the only path it is refused on
        bridge = await websockets.connect(f"ws://127.0.0.1:{w.port}", additional_headers={"Origin": listed})
        try:
            await bridge.send(json.dumps({"type": "auth", "token": GLOBAL}))
            assert json.loads(await asyncio.wait_for(bridge.recv(), timeout=6.0))["type"] == "connected"
        finally:
            await bridge.close()
        # no Origin (the editor shim): unchanged
        ws = await connect(w, w.client_a["token"])
        await ws.close()
    finally:
        await w.bridge.stop()
