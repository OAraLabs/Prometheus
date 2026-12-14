"""Security-hardened tests for ``web.cors.allow_loopback_ports``.

Motivation: embedded loopback WebViews (such as Even Hub ``.ehpk`` apps served from an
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
):
    store = DeviceStore(tmp_path / "devices.db")
    cors_cfg: dict = {"allow_loopback_ports": allow_loopback_ports}
    if allowed_origins is not None:
        cors_cfg["allowed_origins"] = allowed_origins
    app = create_app({"web": {"api_token": api_token, "cors": cors_cfg}}, device_store=store)
    gate = SecurityGate(mode=PermissionMode.DEFAULT, audit_logger=None)
    queue = ApprovalQueue(security_gate=gate)
    app.state.approval_queue = queue
    owner = store.mint_owner("Mac Beacon", "macos", by="same-mac-pairing")
    scoped = store.mint("Even G2", "ios")
    marked = store.mint("Marked Phone", "ios")
    store.set_computer(marked["id"], True, by="test")
    uploader = store.mint_uploader("recorder", EXT_A)
    acp = store.mint("Editor", "acp")
    pillar = store.mint("BB Pillar", "pillar:blackboard")
    store.claim_session("web:scoped-1", scoped["id"])
    queue.pending["req-1"] = PendingAction(
        request_id="req-1",
        tool_name="bash",
        description="run echo hi",
        grant_command="echo hi",
        session_id="web:scoped-1",
    )
    client = TestClient(app, client=("127.0.0.1", 50123))
    return {
        "client": client,
        "store": store,
        "queue": queue,
        "owner": owner,
        "scoped": scoped,
        "marked": marked,
        "uploader": uploader,
        "acp": acp,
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
        ("pillar", h["pillar"]["token"]),
    ):
        kwargs = {"json": {"session_id": "web:scoped-1", "content": "hi"}} if method == "POST" else {}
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

    # /api/chat/send: reaches handler (even without a running ws_bridge -> 503, NOT 403) with CORS echoed
    chat = h["client"].post(
        "/api/chat/send",
        headers=headers,
        json={"session_id": "web:scoped-1", "content": "hello from glasses"},
    )
    assert chat.status_code != 403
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
            # Upload-only -> refused 4401, ZERO frames sent
            assert await roundtrip(port, uploader["token"], LOOPBACK) == ("closed", WS_CLOSE_UNAUTHORIZED, [])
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
