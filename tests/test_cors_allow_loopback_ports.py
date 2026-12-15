"""Security-hardened tests for ``web.cors.allow_loopback_ports``.

Motivation: embedded loopback WebViews (such as a companion app's bundle served from an
ephemeral ``http://127.0.0.1:<port>`` origin) cannot be pinned to a single static port in
``web.cors.allowed_origins``. Enabling ``web.cors.allow_loopback_ports: true`` admits
canonical loopback origins ONLY under strict narrowing:

* **Scoped device tokens only** (REST 403 / WS 4403 for the master API key, owner devices,
  upload-only / ACP / pillar credentials, unauthenticated callers, and auth-disabled mode);
* **Strict route exclusions** (both preflight and direct requests): ``/acp``, all approvals
  routes, all upload routes (plus WS ``chat_upload``), all ``OPERATOR_ONLY`` routes,
  ``MARKED_DEVICE_ALLOWED`` routes, public routes, and non-scoped routes;
* **Precedence preserved**: origins explicitly listed in ``web.cors.allowed_origins`` and
  the daemon's own dashboard (``own_ui_origin`` on WS) keep their normal behaviour.
"""

from __future__ import annotations

import asyncio
import base64
import json
import secrets

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.permissions.approval_queue import ApprovalQueue, PendingAction  # noqa: E402
from prometheus.permissions.checker import PermissionMode, SecurityGate  # noqa: E402
from prometheus.web import route_access  # noqa: E402
from prometheus.web.cors import CorsPolicy, is_loopback_origin  # noqa: E402
from prometheus.web.public_routes import PUBLIC_ROUTES  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

TOKEN = "loopback-cors-global-" + secrets.token_hex(8)
LOOPBACK = "http://127.0.0.1:23932"
EXT_A = "a" * 32

VALID_LOOPBACK_ORIGINS = [
    "http://127.0.0.1:23932",
    "https://127.0.0.1:23932",
    "http://localhost:5173",
    "https://localhost:5173",
    "http://[::1]:8080",
    "https://[::1]:8080",
    "http://127.0.0.1",
    "https://127.0.0.1",
    "http://localhost",
    "https://localhost",
    "http://[::1]",
    "https://[::1]",
]

INVALID_LOOPBACK_ORIGINS = [
    "null",
    "*",
    "",
    "http://192.168.1.10:3000",
    "https://evil.example",
    "http://127.0.0.1.evil.com:23932",
    "http://localhost.evil.com:8080",
    "http://evil.localhost:8080",
    "http://127.0.0.2:23932",
    "http://127.9.9.9:8005",
    "http://0.0.0.0:8080",
    "http://user@127.0.0.1:23932",
    "http://:pass@127.0.0.1:23932",
    "http://127.0.0.1:23932/path",
    "http://127.0.0.1:23932?q=1",
    "http://127.0.0.1:23932#frag",
    "http://127.0.0.1:0",
    "http://127.0.0.1:99999",
    "http://127.0.0.1:",
    "http://127.0.0.1:0080",
    "HTTP://127.0.0.1:23932",
    "http://127.0.0.1:23932/",
    "ws://127.0.0.1:8010",
    "file://127.0.0.1",
    f"chrome-extension://{EXT_A}",
]


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))


def _preflight(client: TestClient, origin: str, path: str, method: str = "GET"):
    return client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )


def _cors_headers(resp) -> list[str]:
    return [k for k in resp.headers if k.lower().startswith("access-control-")]


def _make_rest_harness(
    tmp_path,
    *,
    allow_loopback_ports: bool = True,
    allowed_origins: list[str] | None = None,
    api_token: str = TOKEN,
    api_port: int | None = None,
    root_path: str = "",
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = DeviceStore(tmp_path / "devices.db")
    cors_cfg: dict = {"allow_loopback_ports": allow_loopback_ports}
    if allowed_origins is not None:
        cors_cfg["allowed_origins"] = allowed_origins
    web_cfg: dict = {"api_token": api_token, "cors": cors_cfg}
    if api_port is not None:
        web_cfg["api_port"] = api_port
    app = create_app({"web": web_cfg}, device_store=store)
    gate = SecurityGate(mode=PermissionMode.DEFAULT, audit_logger=None)
    queue = ApprovalQueue(security_gate=gate)
    app.state.approval_queue = queue
    owner = store.mint_owner("Mac Beacon", "macos", by="same-mac-pairing")
    scoped = store.mint("Even G2", "ios")
    marked = store.mint("Marked Phone", "ios")
    store.set_computer(marked["id"], True, by="test")
    uploader = store.mint_uploader("recorder", EXT_A)
    acp = store.mint("Editor", "acp")
    acp_upper = store.mint("Editor Upper", "ACP")
    pillar = store.mint("BB Pillar", "pillar:blackboard")
    store.claim_session("web:scoped-1", scoped["id"])
    queue.pending["req-1"] = PendingAction(
        request_id="req-1",
        tool_name="bash",
        description="run echo hi",
        grant_command="echo hi",
        session_id="web:scoped-1",
    )
    client = TestClient(app, client=("127.0.0.1", 50123), root_path=root_path)
    return {
        "app": app,
        "client": client,
        "store": store,
        "queue": queue,
        "owner": owner,
        "scoped": scoped,
        "marked": marked,
        "uploader": uploader,
        "acp": acp,
        "acp_upper": acp_upper,
        "pillar": pillar,
    }


def _ws_roundtrip_factory(websockets, ConnectionClosed):
    async def roundtrip(port: int, token: str | None, origin: str | None, path: str = ""):
        extra = {"additional_headers": {"Origin": origin}} if origin is not None else {}
        url = f"ws://127.0.0.1:{port}{path}"
        received: list[dict] = []
        async with websockets.connect(url, **extra) as ws:
            try:
                if token is not None:
                    await ws.send(json.dumps({"type": "auth", "token": token}))
                frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                received.append(frame)
                return ("connected", frame["type"], received)
            except ConnectionClosed as exc:
                return ("closed", exc.rcvd.code if exc.rcvd else None, received)

    return roundtrip


# ── Unit tests: origin matching, config parsing, route policy ─────────────────────────────────────────────


@pytest.mark.parametrize("origin", VALID_LOOPBACK_ORIGINS)
def test_is_loopback_origin_accepts_canonical_loopback(origin: str):
    assert is_loopback_origin(origin) is True


@pytest.mark.parametrize("origin", INVALID_LOOPBACK_ORIGINS)
def test_is_loopback_origin_rejects_non_loopback_and_malformed(origin: str):
    assert is_loopback_origin(origin) is False


@pytest.mark.parametrize("bad_value", ["true", "false", 1, 0, None, [], {}])
def test_non_boolean_allow_loopback_ports_is_ignored_with_warning(bad_value):
    policy = CorsPolicy.from_config({"web": {"cors": {"allow_loopback_ports": bad_value}}})
    assert policy.allow_loopback_ports is False
    assert policy.allows(LOOPBACK, "/api/speech", method="GET") is False
    assert policy.allows(LOOPBACK, "/ws") is False
    assert any("allow_loopback_ports" in p for p in policy.problems)


def test_default_policy_has_allow_loopback_ports_disabled():
    for cfg in ({}, {"web": {}}, {"web": {"cors": {}}}, {"web": {"cors": {"allow_loopback_ports": False}}}):
        policy = CorsPolicy.from_config(cfg)
        assert policy.allow_loopback_ports is False
        assert policy.problems == ()
        for origin in VALID_LOOPBACK_ORIGINS:
            assert policy.allows(origin, "/api/speech", method="GET") is False
            assert policy.allows(origin, "/ws") is False


def test_policy_loopback_fails_closed_without_path():
    policy = CorsPolicy.from_config({"web": {"cors": {"allow_loopback_ports": True}}})
    assert policy.allows(LOOPBACK) is False
    assert policy.allows(LOOPBACK, "") is False
    assert policy.allows(LOOPBACK, "/ws") is True
    assert policy.allows(LOOPBACK, "/acp") is False


def test_every_operator_only_marked_public_and_outside_route_is_refused_by_loopback_policy():
    policy = CorsPolicy.from_config({"web": {"cors": {"allow_loopback_ports": True}}})
    disallowed = (
        route_access.OPERATOR_ONLY
        | route_access.MARKED_DEVICE_ALLOWED
        | route_access.UPLOAD_ONLY_ALLOWED
        | route_access.OUTSIDE_THE_GATE
        | PUBLIC_ROUTES
    )
    for method, pattern in sorted(disallowed):
        concrete = pattern.replace("{session_id}", "s1").replace("{device_id}", "d1").replace(
            "{request_id}", "r1").replace("{grant_id}", "g1").replace("{artifact_id}", "a1").replace(
            "{key}", "k1").replace("{version_id}", "v1").replace("{name}", "n1").replace(
            "{task_id}", "t1").replace("{draft_id}", "dr1").replace("{preset}", "p1").replace(
            "{model:path}", "m/1").replace("{piece_id}", "pc1").replace("{code_id}", "c1").replace(
            "{project_id}", "pr1").replace("{service_id}", "sv1").replace("{checkpoint_id}", "cp1").replace(
            "{backend_id}", "b1").replace("{story_pk}", "st1").replace("{subpath:path}", "x/y").replace(
            "{handoff_id}", "h1").replace("{mission_id}", "ms1").replace("{pillar_id}", "pl1").replace(
            "{bot_id}", "bt1")
        assert policy.allows(LOOPBACK, concrete, method=method) is False, f"{method} {concrete} must be refused"


@pytest.mark.parametrize("method,path", [
    ("GET", "/acp"),
    ("POST", "/acp"),
    ("GET", "/acp/turn"),
    ("GET", "/api/approvals"),
    ("GET", "/api/approvals/"),
    ("GET", "//api/approvals"),
    ("GET", "/api/approvals/req-1"),
    ("POST", "/api/approvals/req-1/approve"),
    ("POST", "/api/approvals/req-1/deny"),
    ("GET", "/api/approvals/grants"),
    ("DELETE", "/api/approvals/grants/g-1"),
    ("POST", "/api/learning/live-upload"),
    ("POST", "/api/learning/video-ingest/upload"),
    ("POST", "/api/chat/upload"),
    ("POST", "/api/files/upload"),
    ("POST", "/api/uploads"),
])
def test_excluded_routes_refused_by_loopback_policy(method: str, path: str):
    policy = CorsPolicy.from_config({"web": {"cors": {"allow_loopback_ports": True}}})
    assert policy.allows(LOOPBACK, path, method=method) is False
    assert policy.allows(LOOPBACK, path) is False


# ── REST integration: flag OFF (default) ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("origin", ["http://127.0.0.1:23932", "http://localhost:5173", "http://[::1]:8080"])
def test_rest_default_flag_off_refuses_loopback_ports(tmp_path, origin: str):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=False)
    pre = _preflight(h["client"], origin, "/api/speech", "GET")
    assert pre.status_code == 400
    assert "Disallowed CORS origin" in pre.text
    assert pre.headers.get("access-control-allow-origin") is None

    got = h["client"].get(
        "/api/speech",
        headers={"Origin": origin, "Authorization": f"Bearer {h['scoped']['token']}"},
    )
    assert got.headers.get("access-control-allow-origin") is None


# ── REST integration: flag ON — strict scoped-device-only identity ────────────────────────────────────────


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/speech"),
    ("GET", "/api/sessions"),
    ("POST", "/api/chat/send"),
    ("GET", "/api/devices"),
    ("GET", "/api/pause"),
])
def test_rest_loopback_refuses_main_key_and_owner_with_403(tmp_path, method: str, path: str):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    for label, token in (
        ("global", TOKEN),
        ("owner", h["owner"]["token"]),
        ("uploader", h["uploader"]["token"]),
        ("acp", h["acp"]["token"]),
        ("acp_upper", h["acp_upper"]["token"]),
        ("pillar", h["pillar"]["token"]),
    ):
        kwargs = {"json": {"session_id": "web:scoped-1", "message": "hi"}} if method == "POST" else {}
        resp = h["client"].request(
            method,
            path,
            headers={"Origin": LOOPBACK, "Authorization": f"Bearer {token}"},
            **kwargs,
        )
        assert resp.status_code == 403, f"{label} on {method} {path}: got {resp.status_code} {resp.text}"
        assert not _cors_headers(resp)


def test_rest_loopback_refuses_unauthenticated_with_403(tmp_path):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    for path in ("/api/speech", "/api/sessions", "/api/devices", "/api/skills", "/acp", "/health"):
        resp = h["client"].get(path, headers={"Origin": LOOPBACK})
        assert resp.status_code == 403, f"{path}: got {resp.status_code}"
        assert not _cors_headers(resp)


def test_rest_loopback_fails_closed_when_auth_disabled(tmp_path):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True, api_token="")
    for path in ("/api/speech", "/api/sessions", "/api/devices", "/api/skills", "/acp", "/health"):
        # Neither anonymous nor sending a device token may pass when daemon auth is OFF.
        resp = h["client"].get(path, headers={"Origin": LOOPBACK})
        assert resp.status_code == 403, f"auth-off anon {path}: {resp.status_code}"
        assert resp.json()["error"] == "loopback_origin_scoped_device_only"
        assert not _cors_headers(resp)

        resp_tok = h["client"].get(
            path,
            headers={"Origin": LOOPBACK, "Authorization": f"Bearer {h['scoped']['token']}"},
        )
        assert resp_tok.status_code == 403, f"auth-off token {path}: {resp_tok.status_code}"
        assert not _cors_headers(resp_tok)


@pytest.mark.parametrize("origin", [
    "http://127.0.0.1:23932",
    "https://127.0.0.1:23932",
    "http://localhost:5173",
    "https://localhost:5173",
    "http://[::1]:8080",
    "https://[::1]:8080",
    "http://127.0.0.1",
])
def test_rest_loopback_allows_scoped_device_on_permitted_routes(tmp_path, origin: str):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    headers = {"Origin": origin, "Authorization": f"Bearer {h['scoped']['token']}"}

    speech = h["client"].get("/api/speech", headers=headers)
    assert speech.status_code == 200, speech.text
    assert speech.headers.get("access-control-allow-origin") == origin

    sessions = h["client"].get("/api/sessions", headers=headers)
    assert sessions.status_code == 200, sessions.text
    assert sessions.headers.get("access-control-allow-origin") == origin

    created = h["client"].post("/api/sessions", headers=headers, json={"gateway": "even"})
    assert created.status_code in (200, 201), created.text
    assert created.headers.get("access-control-allow-origin") == origin

    devices = h["client"].get("/api/devices", headers=headers)
    assert devices.status_code == 200, devices.text
    assert devices.headers.get("access-control-allow-origin") == origin

    # /api/chat/send: reaches handler (without a wired ws_bridge -> 503, proving auth + CORS passed) with CORS echoed
    chat = h["client"].post(
        "/api/chat/send",
        headers=headers,
        json={"session_id": "web:scoped-1", "message": "hello from glasses"},
    )
    assert chat.status_code == 503, chat.text
    assert chat.headers.get("access-control-allow-origin") == origin


@pytest.mark.parametrize("origin", [
    "null",
    "*",
    "http://192.168.1.10:3000",
    "https://evil.example",
    "http://127.0.0.1.evil.com:23932",
    "http://localhost.evil.com:8080",
    "http://evil.localhost:8080",
    "http://user@127.0.0.1:23932",
    "http://127.0.0.1:23932/extra",
])
def test_rest_loopback_rejects_bad_and_non_loopback_origins(tmp_path, origin: str):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    pre = _preflight(h["client"], origin, "/api/speech", "GET")
    assert pre.status_code == 400
    assert "Disallowed CORS origin" in pre.text
    assert pre.headers.get("access-control-allow-origin") is None

    got = h["client"].get(
        "/api/speech",
        headers={"Origin": origin, "Authorization": f"Bearer {h['scoped']['token']}"},
    )
    assert got.headers.get("access-control-allow-origin") is None


# ── REST integration: preflight & direct-request route exclusions ─────────────────────────────────────────


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/speech"),
    ("POST", "/api/speech/transcribe"),
    ("POST", "/api/speech/event"),
    ("POST", "/api/speech/speak"),
    ("GET", "/api/sessions"),
    ("POST", "/api/sessions"),
    ("POST", "/api/chat/send"),
    ("GET", "/api/devices"),
    ("GET", "/api/pause"),
])
def test_rest_preflight_allowed_on_permitted_scoped_routes(tmp_path, method: str, path: str):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    pre = _preflight(h["client"], LOOPBACK, path, method)
    assert pre.status_code == 200, f"preflight {method} {path}: {pre.status_code} {pre.text}"
    assert pre.headers.get("access-control-allow-origin") == LOOPBACK


@pytest.mark.parametrize("method,path", [
    # /acp
    ("GET", "/acp"),
    ("POST", "/acp"),
    # Approvals (even though GET/POST /api/approvals* are in SCOPED_ALLOWED!)
    ("GET", "/api/approvals"),
    ("GET", "/api/approvals/req-1"),
    ("POST", "/api/approvals/req-1/approve"),
    ("POST", "/api/approvals/req-1/deny"),
    ("GET", "/api/approvals/grants"),
    ("DELETE", "/api/approvals/grants/g-1"),
    # Uploads
    ("POST", "/api/learning/live-upload"),
    ("POST", "/api/learning/video-ingest/upload"),
    ("POST", "/api/chat/upload"),
    ("POST", "/api/files/upload"),
    ("POST", "/api/uploads"),
    # OPERATOR_ONLY
    ("GET", "/api/skills"),
    ("GET", "/api/status"),
    ("GET", "/api/config"),
    ("POST", "/api/devices"),
    ("POST", "/api/cron"),
    ("PUT", "/api/pause"),
    ("DELETE", "/api/pause"),
    ("GET", "/api/soul"),
    ("PUT", "/api/soul"),
    ("POST", "/api/restart"),
    ("POST", "/api/chat-projects"),
    # MARKED_DEVICE_ALLOWED (must be refused even for a computer-marked scoped device!)
    ("GET", "/api/computer/apps"),
    ("POST", "/api/computer/tasks"),
    # Non-scoped / unauthenticated
    ("GET", "/health"),
    ("GET", "/"),
])
def test_rest_excluded_routes_refused_on_preflight_and_direct_request(tmp_path, method: str, path: str):
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)

    # 1. Preflight MUST return 400 with NO Access-Control-Allow-Origin header
    pre = _preflight(h["client"], LOOPBACK, path, method)
    assert pre.status_code == 400, f"preflight {method} {path}: {pre.status_code} {pre.text}"
    assert pre.headers.get("access-control-allow-origin") is None
    assert "Disallowed CORS origin" in pre.text or pre.json().get("error") == "browser_not_allowed"

    # 2. Direct request (defense-in-depth, no preflight) with a valid scoped AND computer-marked device MUST be 403
    for token in (h["scoped"]["token"], h["marked"]["token"]):
        resp = h["client"].request(
            method,
            path,
            headers={"Origin": LOOPBACK, "Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 403, f"direct {method} {path}: got {resp.status_code} {resp.text}"
        assert not _cors_headers(resp)

    # Pending approval was never resolved by any blocked request
    assert "req-1" in h["queue"].pending


def test_rest_explicit_allowed_origins_precedence_not_downgraded(tmp_path):
    """An origin listed in web.cors.allowed_origins keeps normal allowlist semantics even with allow_loopback_ports."""
    listed = "http://localhost:3000"
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True, allowed_origins=[listed])

    # Main/global key on an OPERATOR_ONLY route from the explicitly listed origin still works!
    ok_pre = _preflight(h["client"], listed, "/api/skills", "GET")
    assert ok_pre.status_code == 200
    assert ok_pre.headers.get("access-control-allow-origin") == listed

    ok = h["client"].get(
        "/api/skills",
        headers={"Origin": listed, "Authorization": f"Bearer {TOKEN}"},
    )
    assert ok.status_code == 200
    assert ok.headers.get("access-control-allow-origin") == listed

    # Meanwhile an unlisted loopback port is STILL strictly scoped-device-only & excludes /api/skills!
    blocked = h["client"].get(
        "/api/skills",
        headers={"Origin": LOOPBACK, "Authorization": f"Bearer {TOKEN}"},
    )
    assert blocked.status_code == 403
    assert not _cors_headers(blocked)


# ── WebSocket :8010 integration ───────────────────────────────────────────────────────────────────────────


def test_ws_default_flag_off_refuses_loopback_ports(tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    async def run():
        store = DeviceStore(tmp_path / "ws-off.db")
        scoped = store.mint("Even G2", "ios")
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store, config={})
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            for origin in ("http://127.0.0.1:23932", "http://localhost:5173", "http://[::1]:8080"):
                status, code, frames = await roundtrip(port, scoped["token"], origin)
                assert (status, code, frames) == ("closed", WS_CLOSE_ORIGIN_REFUSED, []), origin
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_ws_loopback_enforces_scoped_device_only_and_zero_frames_on_refusal(tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WS_CLOSE_UNAUTHORIZED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    async def run():
        store = DeviceStore(tmp_path / "ws-on.db")
        scoped = store.mint("Even G2", "ios")
        owner = store.mint_owner("Mac Beacon", "macos", by="same-mac-pairing")
        uploader = store.mint_uploader("recorder", EXT_A)
        acp = store.mint("Editor", "acp")
        pillar = store.mint("BB Pillar", "pillar:blackboard")
        cfg = {"web": {"cors": {"allow_loopback_ports": True}}}
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store, config=cfg)
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            # Main/global API key -> closed 4403, ZERO frames sent
            assert await roundtrip(port, TOKEN, LOOPBACK) == ("closed", WS_CLOSE_ORIGIN_REFUSED, [])
            # Owner device -> closed 4403, ZERO frames sent
            assert await roundtrip(port, owner["token"], LOOPBACK) == ("closed", WS_CLOSE_ORIGIN_REFUSED, [])
            # ACP / pillar credentials -> closed 4403, ZERO frames sent
            assert await roundtrip(port, acp["token"], LOOPBACK) == ("closed", WS_CLOSE_ORIGIN_REFUSED, [])
            assert await roundtrip(port, pillar["token"], LOOPBACK) == ("closed", WS_CLOSE_ORIGIN_REFUSED, [])
            # Upload-only -> refused 4403 on loopback-only origin, ZERO frames sent
            assert await roundtrip(port, uploader["token"], LOOPBACK) == ("closed", WS_CLOSE_ORIGIN_REFUSED, [])
            # Wrong token -> refused 4401, ZERO frames sent
            assert await roundtrip(port, "not-a-valid-token", LOOPBACK) == ("closed", WS_CLOSE_UNAUTHORIZED, [])

            # Scoped device ALLOWED across canonical loopback origins -> receives `connected` welcome
            for origin in (
                "http://127.0.0.1:23932",
                "https://127.0.0.1:23932",
                "http://localhost:5173",
                "http://[::1]:8080",
                "http://127.0.0.1",
            ):
                status, kind, frames = await roundtrip(port, scoped["token"], origin)
                assert status == "connected" and kind == "connected" and len(frames) == 1, origin

            # Bad / non-loopback origins -> closed 4403, ZERO frames sent
            for bad_origin in (
                "null",
                "*",
                "http://192.168.1.10:3000",
                "https://evil.example",
                "http://127.0.0.1.evil.com:23932",
                "http://localhost.evil.com:8080",
                f"chrome-extension://{EXT_A}",
            ):
                assert await roundtrip(port, scoped["token"], bad_origin) == (
                    "closed", WS_CLOSE_ORIGIN_REFUSED, []
                ), bad_origin

            # /acp MUST still refuse ANY Origin (including loopback with allow_loopback_ports=True)
            assert await roundtrip(port, acp["token"], LOOPBACK, path="/acp") == (
                "closed", WS_CLOSE_ORIGIN_REFUSED, []
            )
            assert await roundtrip(port, scoped["token"], LOOPBACK, path="/acp") == (
                "closed", WS_CLOSE_ORIGIN_REFUSED, []
            )
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_ws_loopback_fails_closed_when_auth_disabled(tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    async def run():
        cfg = {"web": {"cors": {"allow_loopback_ports": True}}}
        bridge = WebSocketBridge(api_token="", config=cfg)
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            # Native (no Origin) unchanged
            status, kind, _ = await roundtrip(port, None, None)
            assert (status, kind) == ("connected", "connected")
            # Own dashboard UI unchanged
            status, kind, _ = await roundtrip(port, None, "http://localhost:8005")
            assert (status, kind) == ("connected", "connected")
            # Arbitrary loopback ports REFUSED 4403 with zero frames when auth is OFF
            for origin in ("http://127.0.0.1:23932", "http://localhost:5173", "http://[::1]:8080"):
                assert await roundtrip(port, None, origin) == ("closed", WS_CLOSE_ORIGIN_REFUSED, []), origin
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_ws_loopback_refuses_chat_upload(tmp_path):
    """Uploads over WS (``chat_upload``) are refused on loopback-port-only sockets."""
    websockets = pytest.importorskip("websockets")

    from prometheus.web.ws_server import WebSocketBridge

    async def run():
        store = DeviceStore(tmp_path / "ws-upload.db")
        scoped = store.mint("Even G2", "ios")
        store.claim_session("web:scoped-1", scoped["id"])
        cfg = {"web": {"cors": {"allow_loopback_ports": True}}}
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store, config=cfg)
        upload_called = False

        async def _boom(*_args, **_kwargs):
            nonlocal upload_called
            upload_called = True

        bridge._handle_file_upload = _boom  # type: ignore[method-assign]
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}",
                additional_headers={"Origin": LOOPBACK},
            ) as ws:
                await ws.send(json.dumps({"type": "auth", "token": scoped["token"]}))
                welcome = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert welcome["type"] == "connected"

                await ws.send(json.dumps({
                    "type": "chat_upload",
                    "payload": {
                        "session_id": "web:scoped-1",
                        "filename": "test.txt",
                        "content_base64": base64.b64encode(b"hello").decode("ascii"),
                        "mime_type": "text/plain",
                    },
                }))
                err = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                assert err["type"] == "error"
                assert err["payload"]["kind"] == "forbidden"
                assert upload_called is False
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_ws_explicit_allowed_origins_and_own_ui_precedence(tmp_path):
    """Explicitly listed allowed_origins and own_ui_origin still permit the main/global API key on WS."""
    websockets = pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    async def run():
        store = DeviceStore(tmp_path / "ws-prec.db")
        listed = "http://localhost:3000"
        cfg = {"web": {"cors": {"allowed_origins": [listed], "allow_loopback_ports": True}}}
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store, config=cfg)
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            # Explicitly listed origin permits main key
            status, kind, _ = await roundtrip(port, TOKEN, listed)
            assert (status, kind) == ("connected", "connected")
            # Own dashboard UI permits main key
            status, kind, _ = await roundtrip(port, TOKEN, "http://localhost:8005")
            assert (status, kind) == ("connected", "connected")
            # Unlisted loopback port refuses main key
            assert await roundtrip(port, TOKEN, LOOPBACK) == ("closed", WS_CLOSE_ORIGIN_REFUSED, [])
        finally:
            await bridge.stop()

    asyncio.run(run())


# ── Security Review #1 regression tests (P0 / P1 / P2) ────────────────────────────────────────────────────


@pytest.mark.parametrize("ui_origin", ["http://localhost:8005", "http://127.0.0.1:8005"])
def test_rest_own_ui_origin_not_broken_and_gets_no_rest_cors(tmp_path, ui_origin: str):
    """P0 #1: Mission Control dashboard (own_ui_origin) keeps same-origin REST writes with master key and
    auth-off when allow_loopback_ports: true, AND never receives Access-Control-Allow-Origin on REST unless
    explicitly listed in web.cors.allowed_origins."""
    # 1. Auth ON: master key & owner device same-origin POST/GET succeed, NO ACAO echoed
    h = _make_rest_harness(tmp_path / "on", allow_loopback_ports=True)
    for token in (TOKEN, h["owner"]["token"]):
        post = h["client"].post(
            "/api/sessions",
            headers={"Origin": ui_origin, "Authorization": f"Bearer {token}"},
            json={"gateway": "desktop"},
        )
        assert post.status_code in (200, 201), f"{ui_origin}: {post.status_code} {post.text}"
        assert post.headers.get("access-control-allow-origin") is None

        skills = h["client"].get(
            "/api/skills",
            headers={"Origin": ui_origin, "Authorization": f"Bearer {token}"},
        )
        assert skills.status_code == 200
        assert skills.headers.get("access-control-allow-origin") is None

    # Scoped device with own_ui_origin also gets NO REST Access-Control-Allow-Origin (matches test_cors_allowlist:379)
    scoped_get = h["client"].get(
        "/api/speech",
        headers={"Origin": ui_origin, "Authorization": f"Bearer {h['scoped']['token']}"},
    )
    assert scoped_get.status_code == 200
    assert scoped_get.headers.get("access-control-allow-origin") is None

    # 2. Auth OFF: dashboard same-origin POST/GET succeed, NO ACAO echoed
    h_off = _make_rest_harness(tmp_path / "off", allow_loopback_ports=True, api_token="")
    post_off = h_off["client"].post(
        "/api/sessions",
        headers={"Origin": ui_origin},
        json={"gateway": "desktop"},
    )
    assert post_off.status_code in (200, 201), post_off.text
    assert post_off.headers.get("access-control-allow-origin") is None

    # 3. Custom api_port: http://localhost:9005 is own_ui_origin, while :8005 is loopback-only
    h_custom = _make_rest_harness(tmp_path / "custom", allow_loopback_ports=True, api_port=9005)
    ok_9005 = h_custom["client"].get(
        "/api/skills",
        headers={"Origin": "http://localhost:9005", "Authorization": f"Bearer {TOKEN}"},
    )
    assert ok_9005.status_code == 200
    assert ok_9005.headers.get("access-control-allow-origin") is None

    blocked_8005 = h_custom["client"].get(
        "/api/skills",
        headers={"Origin": "http://localhost:8005", "Authorization": f"Bearer {TOKEN}"},
    )
    assert blocked_8005.status_code == 403


def test_rest_pair_requests_refused_with_loopback_origin(tmp_path):
    """Public pairing route POST /api/pair/requests refuses loopback Origin on both preflight and direct call."""
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    pre = _preflight(h["client"], LOOPBACK, "/api/pair/requests", "POST")
    assert pre.status_code == 400
    assert pre.json()["error"] == "browser_not_allowed"
    assert not _cors_headers(pre)

    post = h["client"].post("/api/pair/requests", headers={"Origin": LOOPBACK}, json={})
    assert post.status_code == 400
    assert post.json()["error"] == "browser_not_allowed"
    assert not _cors_headers(post)


def test_rest_empty_acrm_bare_options_and_head_requests(tmp_path):
    """P1 #4: Empty Access-Control-Request-Method, bare OPTIONS, and HEAD handling."""
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)

    # Empty / whitespace Access-Control-Request-Method MUST NOT take preflight fast-path or echo ACAO
    for acrm in ("", "   "):
        r_unauth = h["client"].options(
            "/api/speech",
            headers={"Origin": LOOPBACK, "Access-Control-Request-Method": acrm},
        )
        assert r_unauth.status_code == 403
        assert not _cors_headers(r_unauth)

        r_scoped = h["client"].options(
            "/api/speech",
            headers={
                "Origin": LOOPBACK,
                "Access-Control-Request-Method": acrm,
                "Authorization": f"Bearer {h['scoped']['token']}",
            },
        )
        assert r_scoped.status_code == 403
        assert not _cors_headers(r_scoped)

    # Bare OPTIONS without ACRM
    bare = h["client"].options("/api/speech", headers={"Origin": LOOPBACK})
    assert bare.status_code == 403
    assert not _cors_headers(bare)

    # HEAD on permitted GET route works with scoped token, refused on excluded routes
    head_ok = h["client"].head(
        "/api/speech",
        headers={"Origin": LOOPBACK, "Authorization": f"Bearer {h['scoped']['token']}"},
    )
    assert head_ok.status_code != 403
    assert head_ok.headers.get("access-control-allow-origin") == LOOPBACK

    head_blocked = h["client"].head(
        "/api/approvals",
        headers={"Origin": LOOPBACK, "Authorization": f"Bearer {h['scoped']['token']}"},
    )
    assert head_blocked.status_code == 403
    assert not _cors_headers(head_blocked)


def test_rest_path_normalisation_variants(tmp_path):
    """URL-encoded, double-slash, uppercase, and trailing-slash variants over REST TestClient."""
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    headers = {"Origin": LOOPBACK, "Authorization": f"Bearer {h['scoped']['token']}"}

    for bad_path in ("/api/%61pprovals", "//api/approvals", "/api/APPROVALS", "/api/approvals/"):
        pre = _preflight(h["client"], LOOPBACK, bad_path, "GET")
        assert pre.status_code == 400, f"preflight {bad_path}: {pre.status_code}"
        assert pre.headers.get("access-control-allow-origin") is None

        direct = h["client"].get(bad_path, headers=headers)
        assert direct.status_code == 403, f"direct {bad_path}: {direct.status_code}"
        assert not _cors_headers(direct)

    # Trailing slash on a permitted route works consistently
    pre_ok = _preflight(h["client"], LOOPBACK, "/api/sessions/", "GET")
    assert pre_ok.status_code == 200
    assert pre_ok.headers.get("access-control-allow-origin") == LOOPBACK


def test_rest_preflight_allow_methods_narrowed_for_loopback_only(tmp_path):
    """P1 #5: Loopback-only preflights echo ONLY the methods permitted for that path in LOOPBACK_CORS_ALLOWED,
    while explicitly configured web.cors.allowed_origins keeps normal allow_methods."""
    listed = "http://localhost:3000"
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True, allowed_origins=[listed])

    # /api/devices: only GET is scoped-allowed (POST is OPERATOR_ONLY)
    pre_devices = _preflight(h["client"], LOOPBACK, "/api/devices", "GET")
    assert pre_devices.status_code == 200
    assert pre_devices.headers.get("access-control-allow-origin") == LOOPBACK
    methods_devices = {m.strip().upper() for m in pre_devices.headers.get("access-control-allow-methods", "").split(",") if m.strip()}
    assert methods_devices == {"GET"}

    # /api/devices with HEAD preflight allows GET, HEAD (still never POST/PUT/DELETE)
    pre_devices_head = _preflight(h["client"], LOOPBACK, "/api/devices", "HEAD")
    assert pre_devices_head.status_code == 200
    methods_head = {m.strip().upper() for m in pre_devices_head.headers.get("access-control-allow-methods", "").split(",") if m.strip()}
    assert methods_head == {"GET", "HEAD"}

    # /api/sessions: GET and POST only
    pre_sessions = _preflight(h["client"], LOOPBACK, "/api/sessions", "POST")
    assert pre_sessions.status_code == 200
    methods_sessions = {m.strip().upper() for m in pre_sessions.headers.get("access-control-allow-methods", "").split(",") if m.strip()}
    assert methods_sessions == {"GET", "POST"}

    # /api/pause: GET only (PUT/DELETE are OPERATOR_ONLY)
    pre_pause = _preflight(h["client"], LOOPBACK, "/api/pause", "GET")
    assert pre_pause.status_code == 200
    methods_pause = {m.strip().upper() for m in pre_pause.headers.get("access-control-allow-methods", "").split(",") if m.strip()}
    assert methods_pause == {"GET"}

    # Explicitly listed origin preserves full Starlette allow_methods (includes POST on /api/devices)
    pre_listed = _preflight(h["client"], listed, "/api/devices", "GET")
    assert pre_listed.status_code == 200
    methods_listed = {m.strip().upper() for m in pre_listed.headers.get("access-control-allow-methods", "").split(",") if m.strip()}
    assert {"GET", "POST", "PUT", "DELETE"}.issubset(methods_listed)


def test_rest_root_path_handled_consistently_by_cors_middleware(tmp_path):
    """P1 #8: AllowlistCORSMiddleware strips root_path identically to _routed_path(scope)."""
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True, root_path="/prom")
    headers = {"Origin": LOOPBACK, "Authorization": f"Bearer {h['scoped']['token']}"}

    # Calling /prom/api/... with root_path="/prom" sets scope["path"]="/prom/api/..." and
    # scope["root_path"]="/prom", exercising routed_path() prefix stripping end-to-end.
    pre_ok = _preflight(h["client"], LOOPBACK, "/prom/api/speech", "GET")
    assert pre_ok.status_code == 200, pre_ok.text
    assert pre_ok.headers.get("access-control-allow-origin") == LOOPBACK

    got_ok = h["client"].get("/prom/api/speech", headers=headers)
    assert got_ok.status_code == 200, got_ok.text
    assert got_ok.headers.get("access-control-allow-origin") == LOOPBACK

    for bad_path in ("/prom/api/approvals", "/prom/api/skills"):
        pre_bad = _preflight(h["client"], LOOPBACK, bad_path, "GET")
        assert pre_bad.status_code == 400
        assert pre_bad.headers.get("access-control-allow-origin") is None

        direct_bad = h["client"].get(bad_path, headers=headers)
        assert direct_bad.status_code == 403
        assert not _cors_headers(direct_bad)


def test_rest_events_and_activity_feeds_filter_approval_rows_for_loopback(tmp_path, monkeypatch):
    """P1 #6: /api/events/recent and /api/activity/recent withhold approval_pending / approval_resolved rows
    when requested from a loopback-port-only origin, while still returning ordinary own-session rows."""
    h = _make_rest_harness(tmp_path, allow_loopback_ports=True)
    fake_rows = [
        {
            "id": 1,
            "timestamp": "2026-12-14T00:00:00Z",
            "signal_type": "approval_pending",
            "payload": {"request_id": "req-1", "session_id": "web:scoped-1", "tool_name": "bash"},
            "source_subsystem": "permissions",
        },
        {
            "id": 2,
            "timestamp": "2026-12-14T00:00:01Z",
            "signal_type": "approval_resolved",
            "payload": {"request_id": "req-1", "session_id": "web:scoped-1", "resolution": "denied"},
            "source_subsystem": "permissions",
        },
        {
            "id": 3,
            "timestamp": "2026-12-14T00:00:02Z",
            "signal_type": "turn_completed",
            "payload": {"session_id": "web:scoped-1", "summary": "done"},
            "source_subsystem": "agent",
        },
    ]

    class _FakeTel:
        def signal_events_since(self, *_args, **_kwargs):
            return list(fake_rows)

    import prometheus.telemetry.tracker as tracker_mod

    monkeypatch.setattr(tracker_mod, "get_telemetry_handle", lambda: _FakeTel())

    for endpoint in ("/api/events/recent", "/api/activity/recent"):
        # Loopback-only origin: approval rows MUST be filtered out
        lb = h["client"].get(
            endpoint,
            headers={"Origin": LOOPBACK, "Authorization": f"Bearer {h['scoped']['token']}"},
        )
        assert lb.status_code == 200, lb.text
        assert lb.headers.get("access-control-allow-origin") == LOOPBACK
        assert [r["signal_type"] for r in lb.json()] == ["turn_completed"]

        # Native client (no Origin): sees own session's approval rows as before
        native = h["client"].get(
            endpoint,
            headers={"Authorization": f"Bearer {h['scoped']['token']}"},
        )
        assert native.status_code == 200, native.text
        assert {r["signal_type"] for r in native.json()} == {
            "approval_pending", "approval_resolved", "turn_completed",
        }


def test_ws_loopback_suppresses_thumbnails_and_approval_frames(tmp_path):
    """P0 #3 & P1 #6: Computer-marked scoped device over a loopback-port origin has viewer_count == 0,
    receives zero computer_step_thumbnail frames, and receives zero approval_pending / approval_resolved frames,
    while normal own-session chat_message frames still arrive."""
    websockets = pytest.importorskip("websockets")

    from prometheus.web.ws_server import WebSocketBridge

    async def run():
        store = DeviceStore(tmp_path / "ws-suppress.db")
        marked = store.mint("Marked Glasses", "ios")
        store.set_computer(marked["id"], True, by="test")
        store.claim_session("web:marked-1", marked["id"])
        cfg = {"web": {"cors": {"allow_loopback_ports": True}}}
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store, config=cfg)
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}",
                additional_headers={"Origin": LOOPBACK},
            ) as ws_lb:
                await ws_lb.send(json.dumps({"type": "auth", "token": marked["token"]}))
                welcome = json.loads(await asyncio.wait_for(ws_lb.recv(), timeout=5))
                assert welcome["type"] == "connected"

                # Subscribe with computer-thumbnails capability
                await ws_lb.send(json.dumps({
                    "type": "subscribe",
                    "payload": {"sessions": ["web:marked-1"], "capabilities": ["computer-thumbnails"]},
                }))
                sub = json.loads(await asyncio.wait_for(ws_lb.recv(), timeout=5))
                assert sub["type"] == "subscribed"

                # P0 #3: loopback socket is NEVER eligible for desktop screenshots
                assert bridge.viewer_count("web:marked-1") == 0
                await bridge.send_thumbnail("web:marked-1", {"session_id": "web:marked-1", "jpeg_base64": "AAAA"})

                # P1 #6: approval_pending and approval_resolved are suppressed on loopback WS sockets
                await bridge.broadcast({
                    "type": "approval_pending",
                    "timestamp": 1.0,
                    "payload": {"request_id": "req-1", "session_id": "web:marked-1", "tool_name": "bash"},
                })
                await bridge.broadcast({
                    "type": "approval_resolved",
                    "timestamp": 2.0,
                    "payload": {"request_id": "req-1", "session_id": "web:marked-1", "resolution": "denied"},
                })

                # Send a normal own-session chat_message as a sentinel: it MUST be the FIRST and ONLY frame received!
                await bridge.broadcast({
                    "type": "chat_message",
                    "timestamp": 3.0,
                    "payload": {"session_id": "web:marked-1", "role": "assistant", "content": "sentinel"},
                })
                got = json.loads(await asyncio.wait_for(ws_lb.recv(), timeout=5))
                assert got["type"] == "chat_message"
                assert got["payload"]["content"] == "sentinel"
        finally:
            await bridge.stop()

    asyncio.run(run())
