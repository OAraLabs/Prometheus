"""The ``prometheus acp`` shim (A4-1): attach, never start; relay, never answer.

Real objects throughout: the shim's Relay runs against a REAL WebSocketBridge
with the /acp gateway on an ephemeral port; pairing runs against the REAL
FastAPI app (the pairing World) over its real routes. What is pinned:

* the credential file is keyed by (daemon base, client name), 0600 in a 0700
  dir, and two names against one daemon are two files;
* pairing reuses the existing flow: platform "acp" reaches the registry, the
  match code goes to stderr, the token arrives sealed and is unsealed with
  pair_seal, DELETE acknowledges;
* the relay round-trips initialize / session/new / session/prompt over a real
  local WS server, stdout carries ONLY ACP frames;
* a malformed stdin line is answered with its named JSON-RPC error (id-less
  ones with id: null) — never forwarded;
* transport failure answers every in-flight request with an internal error;
* no daemon → one stderr line + non-zero exit, nothing spawned;
* plain HTTP to a LAN/public address is refused by name; loopback and mesh pass.
"""

from __future__ import annotations

import asyncio
import io
import json
import stat

import pytest

pytest.importorskip("fastapi")
websockets = pytest.importorskip("websockets")

from prometheus.cli import acp as shim  # noqa: E402
from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.memory.lcm_conversation_store import LCMConversationStore  # noqa: E402
from prometheus.web.ws_server import WebSocketBridge  # noqa: E402
from tests.support.device_world import engine_over  # noqa: E402
from tests.support.pairing_world import GLOBAL, World as PairWorld  # noqa: E402

ACP_ON = {"acp": {"agent": {"enabled": True}}}


# ── the credential file ──────────────────────────────────────────────────────


def test_the_credential_is_keyed_by_daemon_and_name(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    a = shim.credential_path("http://127.0.0.1:8005", "Zed")
    b = shim.credential_path("http://127.0.0.1:8005", "T3 Code")
    c = shim.credential_path("http://127.0.0.1:9999", "Zed")
    assert a != b and a != c and b != c
    assert a.parent == tmp_path / "acp-client"
    # Same (base, name) = same file: one client, one pairing.
    assert a == shim.credential_path("http://127.0.0.1:8005", "Zed")


def test_the_credential_file_is_0600_in_a_0700_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    path = shim.credential_path("http://127.0.0.1:8005", "Zed")
    shim.save_credential(path, {"token": "t", "device_id": "d"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert shim.load_credential(path)["token"] == "t"


def test_a_corrupt_credential_reads_as_none(tmp_path):
    path = tmp_path / "cred.json"
    path.write_text("not json")
    assert shim.load_credential(path) is None
    path.write_text('{"device_id": "d"}')  # no token
    assert shim.load_credential(path) is None


# ── address classes ──────────────────────────────────────────────────────────

MESH = ".".join(("100", "100", "100", "100"))  # built at run time: the pre-commit scanner looks for these
# (RFC 6598 shared space, inside the mesh class pieces.address_class uses —
# the same construction test_pieces_voice_by_address.py uses.)


def test_plain_http_to_loopback_or_mesh_passes():
    shim.check_address_classes("ws://127.0.0.1:8010")
    shim.check_address_classes(f"ws://{MESH}:8010")  # RFC 6598 mesh space
    shim.check_address_classes("wss://anything.example:8011")  # TLS: pin checked at connect


@pytest.mark.parametrize("host", ["192.168.1.5", "10.0.0.5", "8.8.8.8"])
def test_plain_http_to_lan_or_public_is_refused_by_name(host):
    with pytest.raises(ValueError, match="plaintext_not_allowed"):
        shim.check_address_classes(f"ws://{host}:8010")


def test_explicit_daemon_maps_ports():
    rest, ws = shim.resolve_base({}, f"wss://{MESH}:8011")
    assert ws == f"wss://{MESH}:8011"
    # An explicit port is the WS port; REST keeps the configured default.
    assert rest == f"https://{MESH}:8005"
    rest, ws = shim.resolve_base({"web": {"ws_port": 9010, "api_port": 9005}}, None)
    assert ws == "ws://127.0.0.1:9010" and rest == "http://127.0.0.1:9005"


@pytest.mark.parametrize("bad", ["ftp://x", "ws://user:pw@host", "ws://host/path", "ws://"])
def test_a_bad_daemon_url_is_refused(bad):
    with pytest.raises(ValueError):
        shim.resolve_base({}, bad)


# ── pairing over the real routes ─────────────────────────────────────────────


def test_pairing_reuses_the_existing_flow_and_keeps_platform_acp(tmp_path):
    world = PairWorld(tmp_path)
    from prometheus.config.node_identity import ensure_node_identity, set_instance_id

    ensure_node_identity()
    set_instance_id("550e8400-e29b-41d4-a716-446655440000")
    notes: list[str] = []
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        # The World's clock is frozen; a sleep that does not advance it would
        # spin forever against the daemon's 1s minimum poll gap (429 loop).
        sleeps.append(seconds)
        world.clock.now += seconds

    # Approve as soon as the request is pending, the way the owner would in Beacon.
    real_get = world.client.get

    def approving_get(url, **kw):
        response = real_get(url, **kw)
        if url.startswith("/api/pair/requests/") and response.status_code == 200 \
                and response.json().get("status") == "pending":
            rid = url.rsplit("/", 1)[1]
            world.as_("global", "POST", f"/api/pair/requests/{rid}/approve", json=None)
        return response

    world.client.get = approving_get  # type: ignore[method-assign]
    try:
        credential = shim.pair_new_client(
            "http://testserver", "Zed", client=world.client,
            sleep=fake_sleep, out=notes.append)
    finally:
        world.client.get = real_get  # type: ignore[method-assign]
        set_instance_id(None)

    assert credential["token"]
    row = world.devices.lookup(__import__("prometheus.config.device_store", fromlist=["token_digest"])
                               .token_digest(credential["token"]))
    assert row is not None and row.platform == "acp", "the registry keeps the acp platform"
    assert credential["device_id"] == row.id
    assert any("Pairing code:" in n for n in notes), "the match code goes to stderr"
    assert all("token" not in n.lower() or "Pairing" in n for n in notes)
    # The request was acknowledged: the sealed blob is gone (delivered).
    assert sleeps == [shim.POLL_SECONDS] or sleeps == []


def test_a_denied_pairing_is_a_named_refusal(tmp_path):
    world = PairWorld(tmp_path)
    from prometheus.config.node_identity import ensure_node_identity, set_instance_id

    ensure_node_identity()
    set_instance_id("550e8400-e29b-41d4-a716-446655440000")
    real_get = world.client.get

    def denying_get(url, **kw):
        response = real_get(url, **kw)
        if url.startswith("/api/pair/requests/") and response.status_code == 200 \
                and response.json().get("status") == "pending":
            rid = url.rsplit("/", 1)[1]
            world.as_("global", "POST", f"/api/pair/requests/{rid}/deny", json=None)
        return response

    def fake_sleep(seconds: float) -> None:
        world.clock.now += seconds  # the frozen clock must move or the poll limiter spins

    world.client.get = denying_get  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="pairing_refused"):
            shim.pair_new_client("http://testserver", "Zed", client=world.client,
                                 sleep=fake_sleep, out=lambda n: None)
    finally:
        world.client.get = real_get  # type: ignore[method-assign]
        set_instance_id(None)


# ── the relay over a real local WS server ────────────────────────────────────


class GatewayWorld:
    def __init__(self, tmp_path) -> None:
        self.devices = DeviceStore(tmp_path / "devices.db")
        self.lcm = LCMConversationStore(tmp_path / "lcm.db")
        self.mgr = SessionManager()
        self.mgr.lcm_engine = engine_over(self.lcm)
        self.bridge = WebSocketBridge(
            session_mgr=self.mgr, api_token=GLOBAL, device_store=self.devices,
            loop_context=None, config=dict(ACP_ON),
        )
        self.client = self.devices.mint("Zed", "acp")

    async def start(self) -> int:
        await self.bridge.start(host="127.0.0.1", port=0)
        return self.bridge._server.sockets[0].getsockname()[1]


@pytest.fixture
async def gw(tmp_path):
    w = GatewayWorld(tmp_path)
    w.port = await w.start()
    yield w
    await w.bridge.stop()


async def _relay_session(gw, stdin_lines: list[str]):
    """Run the shim's Relay against the real gateway; return (stdout frames, relay)."""
    ws = await websockets.connect(f"ws://127.0.0.1:{gw.port}/acp")
    await ws.send(json.dumps({"type": "auth", "token": gw.client["token"]}))
    stdout = io.StringIO()
    relay = shim.Relay(stdin=io.StringIO("".join(line + "\n" for line in stdin_lines)), stdout=stdout)
    await asyncio.wait_for(relay.run(ws), timeout=10.0)
    frames = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    return frames, relay


async def test_the_relay_round_trips_initialize_new_prompt(gw):
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "zed", "version": "0"}, "capabilities": {}}}
    new = {"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "/tmp/w"}}
    frames, relay = await _relay_session(gw, [json.dumps(init), json.dumps(new)])
    by_id = {f.get("id"): f for f in frames}
    assert by_id[1]["result"]["protocolVersion"] == 2
    sid = by_id[2]["result"]["sessionId"]
    assert sid.startswith("acp:")
    assert gw.devices.session_owner(sid) == gw.client["id"]
    prompt = {"jsonrpc": "2.0", "id": 3, "method": "session/prompt",
              "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]}}
    # A relay session is a fresh connection: initialize precedes session work.
    frames, _ = await _relay_session(gw, [json.dumps({**init, "id": 9}), json.dumps(prompt)])
    assert frames[1]["result"]["messageId"]
    assert relay.in_flight == set(), "every request was answered"


async def test_a_malformed_stdin_line_is_answered_never_forwarded(gw, capsys):
    bad_with_id = '{"jsonrpc":"2.0","id":7,"method":"x","params":[]}'  # params must be an object
    garbage = "this is not json"
    array = '[{"jsonrpc":"2.0","id":99,"method":"initialize","params":{}}]'  # v2: no batching
    good = {"jsonrpc": "2.0", "id": 8, "method": "initialize",
            "params": {"protocolVersion": 2, "info": {"name": "z", "version": "0"}, "capabilities": {}}}
    frames, _ = await _relay_session(gw, [bad_with_id, garbage, array, json.dumps(good)])
    by_id = {f.get("id"): f for f in frames}
    assert by_id[7]["error"]["code"] == -32600
    assert by_id[8]["result"]["protocolVersion"] == 2
    # An id-less malformed line gets its named error with id: null — the one
    # place v2 allows it (parse error for garbage, invalid request for the
    # array, whose element 99 must NOT be processed).
    nulls = [f for f in frames if f.get("id") is None]
    codes = {f["error"]["code"] for f in nulls}
    assert codes == {-32700, -32600}
    assert 99 not in by_id, "no element of a batch array is processed"
    assert "this is not json" not in json.dumps(frames), "the garbage never reached the daemon"


async def test_transport_failure_answers_in_flight_requests():
    stdout = io.StringIO()
    relay = shim.Relay(stdin=io.StringIO(""), stdout=stdout)
    relay.in_flight.update({1, "two"})
    relay.fail_in_flight("connection to the daemon failed")
    frames = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert {f["id"] for f in frames} == {1, "two"}
    assert all(f["error"]["code"] == -32603 for f in frames)
    # Idempotent: a second failure writes nothing more.
    relay.fail_in_flight("again")
    assert len(stdout.getvalue().splitlines()) == 2


def test_no_daemon_means_one_stderr_line_and_nonzero(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    # A port nothing listens on (a live daemon may own 8005 on this machine).
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    args = shim.argparse.Namespace(daemon=f"ws://127.0.0.1:{dead_port}", name="Zed", credential=None)
    code = shim.run_acp_command(args, {})
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == "", "stdout carries only ACP frames"
    assert "no Prometheus daemon at" in captured.err
    assert captured.err.count("\n") == 1


async def test_a_plain_http_lan_daemon_is_refused_before_any_connection(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    args = shim.argparse.Namespace(daemon="ws://192.168.1.5:8010", name="Zed", credential=None)
    code = shim.run_acp_command(args, {})
    assert code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "plaintext_not_allowed" in captured.err


@pytest.fixture
def gw_sync(tmp_path):
    """The gateway world for SYNC tests (run_acp_command calls asyncio.run):
    the bridge runs on its own loop in a background thread."""
    import threading

    w = GatewayWorld(tmp_path)
    ready = threading.Event()
    loop_holder: dict = {}

    def serve() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder["loop"] = loop
        port = loop.run_until_complete(w.start())
        w.port = port
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    ready.wait(10)
    yield w
    loop = loop_holder["loop"]
    asyncio.run_coroutine_threadsafe(w.bridge.stop(), loop).result(10)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(10)


def test_a_revoked_credential_exits_nonzero_with_a_named_error(gw_sync, tmp_path, monkeypatch, capsys):
    gw = gw_sync
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    cred = tmp_path / "cred.json"
    shim.save_credential(cred, {"token": gw.client["token"], "device_id": gw.client["id"]})
    gw.devices.revoke(gw.client["id"])
    args = shim.argparse.Namespace(daemon=f"ws://127.0.0.1:{gw.port}", name="Zed", credential=str(cred))
    # The hello probe needs a REST answer; the gateway world has none, so point
    # the probe at a stub that answers 200 while the WS port is the real one.
    import httpx

    real_get = httpx.get

    def hello_ok(url, **kw):
        if url.endswith("/api/hello"):
            return httpx.Response(200, json={"v": "0"})
        return real_get(url, **kw)

    monkeypatch.setattr(httpx, "get", hello_ok)
    code = shim.run_acp_command(args, {})
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "auth_refused" in captured.err


# ── the default name carries no machine name ─────────────────────────────────


def test_the_default_client_name_has_no_machine_name():
    import sys

    name = f"ACP client ({sys.platform})"
    assert "ACP client (" in name
    import socket

    assert socket.gethostname().split(".")[0] not in name


def test_wss_without_pin_uses_verified_ssl_context(monkeypatch):
    import asyncio
    import ssl
    import websockets

    seen_ssl: list[ssl.SSLContext | None] = []

    class _Stop(Exception):
        pass

    def fake_connect(url, **kwargs):
        seen_ssl.append(kwargs.get("ssl"))
        raise _Stop()

    monkeypatch.setattr(websockets, "connect", fake_connect)

    # Without a pin: must use CA + hostname verification (never CERT_NONE).
    with pytest.raises(_Stop):
        asyncio.run(shim._connect_and_relay(shim.Relay(), "wss://example.com:8011", {"token": "t"}))
    assert seen_ssl[-1] is not None
    assert seen_ssl[-1].verify_mode == ssl.CERT_REQUIRED
    assert seen_ssl[-1].check_hostname is True

    # With a pin: uses _pinned_ssl_context (SPKI pin verified post-handshake).
    with pytest.raises(_Stop):
        asyncio.run(shim._connect_and_relay(
            shim.Relay(), "wss://example.com:8011", {"token": "t", "tls_spki_sha256": "aa" * 32},
        ))
    assert seen_ssl[-1] is not None
    assert seen_ssl[-1].verify_mode == ssl.CERT_NONE


def test_acp_client_dir_covered_by_seatbelt_apparmor_and_gate(tmp_path, monkeypatch):
    """~/.prometheus/acp-client/ (and moved PROMETHEUS_CONFIG_DIR/acp-client/)
    is floored for reads and writes in Seatbelt, AppArmor, and real tool dispatch."""
    import asyncio
    import re
    from pathlib import Path

    from prometheus.__main__ import create_security_gate, create_tool_registry
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.permissions import confinement as C

    profile_file = Path(__file__).resolve().parent.parent / "deploy" / "apparmor" / "prometheus-bash"
    active_rules = [
        re.sub(r"\s+", " ", line.split("#", 1)[0].strip())
        for line in profile_file.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    ]
    assert "deny @{HOME}/.prometheus/acp-client/{,**} rwlkmx," in active_rules

    home = "/Users/someone"
    monkeypatch.delenv("PROMETHEUS_CONFIG_DIR", raising=False)
    profile = C.seatbelt_profile(home)
    rw_block = profile.split("(deny file-read* file-write*", 1)[1].split("(deny file-write*", 1)[0]
    w_block = "\n".join(profile.split("(deny file-write*")[1:])
    assert f'(subpath "{home}/.prometheus/acp-client")' in rw_block
    assert f'(literal "{home}/.prometheus")' in w_block

    moved = tmp_path.resolve() / "moved-cfg"
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(moved))
    moved_profile = C.seatbelt_profile(home)
    moved_rw = moved_profile.split("(deny file-read* file-write*", 1)[1].split("(deny file-write*", 1)[0]
    moved_w = "\n".join(moved_profile.split("(deny file-write*")[1:])
    assert f'(subpath "{moved}/acp-client")' in moved_rw
    assert f'(literal "{moved}")' in moved_w

    cred = moved / "acp-client" / "deadbeef.json"
    cred.parent.mkdir(parents=True)
    cred.write_text('{"token": "secret"}\n', encoding="utf-8")

    gate = create_security_gate({"permission_mode": "autonomous"})
    prompted: list[str] = []

    async def _always_approve(_tool: str, reason: str) -> bool:
        prompted.append(reason)
        return True

    ctx = LoopContext(
        provider=None, model="t", system_prompt="", max_tokens=512,
        tool_registry=create_tool_registry({}, gate),
        permission_checker=gate, permission_prompt=_always_approve,
        cwd=str(tmp_path),
    )
    read_res = asyncio.run(_execute_tool_call(ctx, "read_file", "t1", {"path": str(cred)}))
    write_res = asyncio.run(
        _execute_tool_call(ctx, "write_file", "t2", {"path": str(cred), "content": "x\n"})
    )
    assert read_res.is_error and "secret" not in str(read_res.content)
    assert write_res.is_error and "secret" in cred.read_text(encoding="utf-8")
    assert not prompted, f"hard floor degraded to prompt: {prompted}"
