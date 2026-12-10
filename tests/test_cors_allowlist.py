"""CORS answers only the origins the owner listed and the extensions that are registered; never ``*``."""

from __future__ import annotations

import secrets

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.web.cors import CorsPolicy, normalise_origin  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

EXT_A = "a" * 32
EXT_B = "b" * 32
TOKEN = "cors-global-" + secrets.token_hex(8)
UPLOAD = "/api/learning/live-upload"


def _preflight(client: TestClient, origin: str, path: str = "/api/skills"):
    return client.options(path, headers={
        "Origin": origin, "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization"})


@pytest.mark.parametrize("value, expected", [
    ("http://localhost:3000", "http://localhost:3000"),
    ("HTTP://LocalHost:3000/", "http://localhost:3000"),
    ("https://app.example.com", "https://app.example.com"),
    ("*", None), ("null", None), ("", None), (None, None), (5, None),
    ("https://*.example.com", None),
    ("https://example.com/path", None),
    ("https://user@example.com", None),
    ("example.com", None),
])
def test_normalise_origin(value, expected):
    assert normalise_origin(value) == expected


def test_policy_from_config_and_problems():
    policy = CorsPolicy.from_config({"web": {"cors": {
        "allowed_origins": ["http://localhost:3000", "*", "null", "https://x.test/p"],
        "extension_ids": [EXT_A, "short", "Z" * 32]}}})
    assert policy.allows("http://localhost:3000")
    assert policy.allows(f"chrome-extension://{EXT_A}", UPLOAD)
    assert not policy.allows("*") and not policy.allows("null")
    assert not policy.allows("https://evil.example")
    assert not policy.allows(f"chrome-extension://{EXT_B}", UPLOAD)
    assert not policy.allows("chrome-extension://short", UPLOAD)
    assert len(policy.problems) == 5                      # three origins and two ids refused, said so


def test_no_config_allows_no_page():
    policy = CorsPolicy.from_config({})
    assert not policy.allows("http://localhost:3000")
    assert not policy.allows("https://anything.example")
    assert policy.problems == ()


def test_registered_ids_are_asked_every_time():
    live = {EXT_A}
    policy = CorsPolicy.from_config({}, registered_extension_ids=lambda: set(live))
    assert policy.allows(f"chrome-extension://{EXT_A}", UPLOAD)
    live.clear()                                          # a revoked device drops its origin at once
    assert not policy.allows(f"chrome-extension://{EXT_A}", UPLOAD)


def test_a_registry_that_fails_allows_nobody():
    def boom() -> set[str]:
        raise RuntimeError("db gone")

    assert not CorsPolicy.from_config({}, registered_extension_ids=boom).allows(f"chrome-extension://{EXT_A}", UPLOAD)


def test_no_wildcard_on_any_response_with_auth_off():
    client = TestClient(create_app({"web": {"api_token": "", "cors": {"allowed_origins": ["http://localhost:3000"]}}}))
    for origin in ("https://evil.example", "null", "http://localhost:3001"):
        pre = _preflight(client, origin)
        assert pre.headers.get("access-control-allow-origin") is None
        got = client.get("/api/skills", headers={"Origin": origin})
        assert got.headers.get("access-control-allow-origin") is None
    ok = client.get("/api/skills", headers={"Origin": "http://localhost:3000"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert _preflight(client, "http://localhost:3000").headers["access-control-allow-origin"] == "http://localhost:3000"


def test_default_config_has_no_star_even_for_an_authenticated_call():
    client = TestClient(create_app({"web": {"api_token": TOKEN}}))
    got = client.get("/api/skills", headers={"Origin": "https://evil.example", "Authorization": f"Bearer {TOKEN}"})
    assert got.status_code == 200
    assert got.headers.get("access-control-allow-origin") is None


def test_an_upload_only_devices_extension_origin_is_allowed_until_it_is_revoked(tmp_path):
    store = DeviceStore(tmp_path / "devices.db")
    app = create_app({"web": {"api_token": ""}}, device_store=store)
    client = TestClient(app)
    origin = f"chrome-extension://{EXT_A}"
    assert _preflight(client, origin, UPLOAD).headers.get("access-control-allow-origin") is None
    minted = store.mint_uploader("recorder", EXT_A)
    assert _preflight(client, origin, UPLOAD).headers["access-control-allow-origin"] == origin
    assert _preflight(client, f"chrome-extension://{EXT_B}", UPLOAD).headers.get("access-control-allow-origin") is None
    assert store.revoke(minted["id"])
    assert _preflight(client, origin, UPLOAD).headers.get("access-control-allow-origin") is None


# ── what the Beacon desktop finding requires: extension ids only, no `null`, no Origin = unchanged ──────────

def _client_with_extension(tmp_path):
    store = DeviceStore(tmp_path / "devices.db")
    minted = store.mint_uploader("recorder", EXT_A)
    app = create_app({"web": {"api_token": TOKEN}}, device_store=store)
    return TestClient(app), store, minted


def test_stock_install_has_no_allowed_page_at_all():
    assert CorsPolicy.from_config({}).allows("http://localhost:3000") is False
    assert CorsPolicy.from_config({"web": {"cors": {}}}).allows("https://x.test") is False


def test_a_listed_extension_gets_its_origin_echoed_on_the_upload_route_only(tmp_path):
    client, _, _ = _client_with_extension(tmp_path)
    origin = f"chrome-extension://{EXT_A}"
    # an authenticated preflight to the upload: the token-less OPTIONS reaches the CORS layer (L1) ...
    pre = _preflight(client, origin, UPLOAD)
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == origin
    # ... and the call itself carries the echoed origin, never a star
    got = client.options(UPLOAD, headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    assert got.headers["access-control-allow-origin"] == origin
    # every other route: no CORS for an extension (its preflight there is refused with no CORS header)
    for path in ("/api/skills", "/api/chat", "/api/learning/skill-drafts", "/api/devices"):
        other = _preflight(client, origin, path)
        assert other.status_code == 400 and other.headers.get("access-control-allow-origin") is None, path
        read = client.get(path, headers={"Origin": origin, "Authorization": f"Bearer {TOKEN}"})
        assert read.headers.get("access-control-allow-origin") is None, path


def test_a_preflight_to_the_upload_from_anyone_else_is_refused(tmp_path):
    client, _, _ = _client_with_extension(tmp_path)
    for origin in (f"chrome-extension://{EXT_B}", "https://evil.example", "null"):
        pre = _preflight(client, origin, UPLOAD)
        assert pre.status_code == 400 and pre.headers.get("access-control-allow-origin") is None, origin
    # a plain OPTIONS with no Access-Control-Request-Method is not a preflight and is not let through
    plain = client.options(UPLOAD, headers={"Origin": f"chrome-extension://{EXT_A}"})
    assert plain.status_code == 401


def test_an_unlisted_extension_and_an_unlisted_page_get_nothing(tmp_path):
    client, _, _ = _client_with_extension(tmp_path)
    for origin in (f"chrome-extension://{EXT_B}", "https://evil.example", "http://localhost:5173"):
        got = client.get("/api/skills", headers={"Origin": origin, "Authorization": f"Bearer {TOKEN}"})
        assert got.status_code == 200
        assert got.headers.get("access-control-allow-origin") is None, origin


@pytest.mark.parametrize("auth_on", [True, False])
def test_null_origin_is_never_allowed(auth_on):
    cfg = {"web": {"api_token": TOKEN if auth_on else "", "cors": {"allowed_origins": ["null"]}}}
    client = TestClient(create_app(cfg))
    headers = {"Origin": "null", **({"Authorization": f"Bearer {TOKEN}"} if auth_on else {})}
    assert client.get("/api/skills", headers=headers).headers.get("access-control-allow-origin") is None
    assert _preflight(client, "null").headers.get("access-control-allow-origin") is None


@pytest.mark.parametrize("auth_on", [True, False])
def test_a_request_with_no_origin_works_exactly_as_before(auth_on):
    """Beacon's main process, iOS, the CLI and Telegram send no Origin: not a refusal, and no CORS header."""
    cfg = {"web": {"api_token": TOKEN if auth_on else ""}}
    client = TestClient(create_app(cfg))
    headers = {"Authorization": f"Bearer {TOKEN}"} if auth_on else {}
    got = client.get("/api/skills", headers=headers)
    assert got.status_code == 200
    assert "access-control-allow-origin" not in got.headers
    assert client.get("/health").status_code == 200


def test_preflight_for_a_listed_extension_with_auth_off_and_for_the_rest(tmp_path):
    store = DeviceStore(tmp_path / "devices.db")
    store.mint_uploader("recorder", EXT_A)
    client = TestClient(create_app({"web": {"api_token": ""}}, device_store=store))
    ok = _preflight(client, f"chrome-extension://{EXT_A}", UPLOAD)
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == f"chrome-extension://{EXT_A}"
    for origin in (f"chrome-extension://{EXT_B}", "null", "https://evil.example"):
        bad = _preflight(client, origin, UPLOAD)
        assert bad.status_code == 400 and bad.headers.get("access-control-allow-origin") is None
    # the listed extension is allowed on the upload and nowhere else
    assert _preflight(client, f"chrome-extension://{EXT_A}", "/api/skills").headers.get(
        "access-control-allow-origin") is None


def test_with_auth_on_a_preflight_from_an_unlisted_origin_is_refused():
    """With auth on, a token-less preflight goes on to the CORS layer (browsers never send a token on one), which
    refuses an unlisted origin: a 400 with no CORS header. A listed origin is covered in test_cors_preflight."""
    client = TestClient(create_app({"web": {"api_token": TOKEN}}))
    pre = _preflight(client, "https://evil.example")
    assert pre.status_code == 400 and pre.headers.get("access-control-allow-origin") is None


@pytest.mark.parametrize("path", ["/api/learning/skill-drafts/abc123/accept", "/api/learning/skill-drafts/abc123/reject",
                                  UPLOAD, "/api/learning/skill-drafts/abc123/accept/", UPLOAD + "/",
                                  "/api/learning/skill-drafts/a%2Fb/accept"])
def test_a_listed_page_gets_no_preflight_answer_on_the_routes_a_page_may_not_drive(path):
    """A listed dev UI may read the API, but never accept or reject a draft or upload a recording: the preflight for
    those routes is refused before the CORS layer, with no CORS header."""
    page = "http://localhost:5173"
    client = TestClient(create_app({"web": {"api_token": TOKEN, "cors": {"allowed_origins": [page]}}}))
    assert _preflight(client, page, "/api/skills").headers.get("access-control-allow-origin") == page
    pre = _preflight(client, page, path)
    assert pre.status_code == 400 and pre.headers.get("access-control-allow-origin") is None
    assert pre.json()["error"] == "browser_not_allowed"


def _ws_roundtrip_factory(websockets, ConnectionClosed):
    import asyncio
    import json

    async def roundtrip(port: int, token: str | None, origin: str | None):
        extra = {"additional_headers": {"Origin": origin}} if origin is not None else {}
        async with websockets.connect(f"ws://127.0.0.1:{port}", **extra) as ws:
            try:
                if token is not None:
                    await ws.send(json.dumps({"type": "auth", "token": token}))
                return ("connected", json.loads(await asyncio.wait_for(ws.recv(), timeout=5))["type"])
            except ConnectionClosed as exc:
                return ("closed", exc.rcvd.code if exc.rcvd else None)

    return roundtrip


def test_websocket_origin_rule_with_auth_on(tmp_path):
    """No Origin: as before. `null`, an unlisted page and an extension: refused 4403 before any frame."""
    websockets = pytest.importorskip("websockets")
    import asyncio

    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WS_CLOSE_UNAUTHORIZED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    async def run():
        store = DeviceStore(tmp_path / "ws-devices.db")
        uploader = store.mint_uploader("recorder", EXT_A)
        cfg = {"web": {"cors": {"allowed_origins": ["http://localhost:3000"]}}}
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store, config=cfg)
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            assert await roundtrip(port, TOKEN, None) == ("connected", "connected")             # unchanged
            assert await roundtrip(port, "wrong", None) == ("closed", WS_CLOSE_UNAUTHORIZED)    # unchanged
            assert await roundtrip(port, uploader["token"], None) == ("closed", WS_CLOSE_UNAUTHORIZED)
            assert await roundtrip(port, TOKEN, "http://localhost:3000") == ("connected", "connected")
            for origin in ("null", "https://evil.example", "http://localhost:3001", "",
                           f"chrome-extension://{EXT_A}", f"chrome-extension://{EXT_B}"):
                assert await roundtrip(port, TOKEN, origin) == ("closed", WS_CLOSE_ORIGIN_REFUSED), origin
        finally:
            await bridge.stop()

    asyncio.run(run())


def test_websocket_origin_rule_with_auth_off(tmp_path):
    """With no token there is no first frame to stop a page, so the handshake is the whole defence."""
    websockets = pytest.importorskip("websockets")
    import asyncio

    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    async def run():
        bridge = WebSocketBridge(api_token="", config={})
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            assert await roundtrip(port, None, None) == ("connected", "connected")               # no Origin: unchanged
            for origin in ("null", "https://evil.example", "http://localhost:3000"):
                assert await roundtrip(port, None, origin) == ("closed", WS_CLOSE_ORIGIN_REFUSED), origin
        finally:
            await bridge.stop()

    asyncio.run(run())


# ── the page the daemon itself serves (the dashboard) must still reach its WebSocket ─────────────────────

def _roundtrip_for(tmp_path, config, token=TOKEN):
    websockets = pytest.importorskip("websockets")
    import asyncio

    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_ORIGIN_REFUSED, WebSocketBridge

    roundtrip = _ws_roundtrip_factory(websockets, ConnectionClosed)

    def run(origins: list[str]) -> dict[str, tuple]:
        async def go():
            bridge = WebSocketBridge(api_token=token, config=config)
            await bridge.start(host="127.0.0.1", port=0)
            port = bridge._server.sockets[0].getsockname()[1]
            try:
                return {o: await roundtrip(port, token or None, o) for o in origins}
            finally:
                await bridge.stop()

        return asyncio.run(go())

    return run, ("connected", "connected"), ("closed", WS_CLOSE_ORIGIN_REFUSED)


def test_the_dashboard_the_daemon_serves_connects_with_auth_on_and_off(tmp_path):
    for token in (TOKEN, ""):
        run, ok, refused = _roundtrip_for(tmp_path, {}, token)
        got = run(["http://localhost:8005", "http://127.0.0.1:8005", "http://[::1]:8005"])
        assert all(v == ok for v in got.values()), got


def test_names_anyone_on_the_network_can_answer_for_are_not_the_dashboards_own(tmp_path):
    """The machine's host name, its bare label, `<label>.local`, other 127.x addresses, and https while the TLS
    listener is off: refused unless listed in web.identity_hosts."""
    import socket

    machine = socket.gethostname().strip().lower().rstrip(".")
    label = machine.partition(".")[0] if machine else "somehost"
    names = [f"http://{label}:8005", f"http://{label}.local:8005", "http://127.9.9.9:8005", "https://localhost:8006"]
    for token in (TOKEN, ""):
        run, ok, refused = _roundtrip_for(tmp_path, {}, token)
        got = run(names)
        assert all(v == refused for v in got.values()), got
    run, ok, refused = _roundtrip_for(tmp_path, {"web": {"identity_hosts": [label]}})
    assert run([f"http://{label}:8005"])[f"http://{label}:8005"] == ok


def test_https_is_the_dashboards_own_only_while_the_tls_listener_runs(tmp_path):
    run, ok, refused = _roundtrip_for(tmp_path, {"network": {"home_network": True}})
    got = run(["https://localhost:8006", "https://127.0.0.1:8006", "https://localhost:8005"])
    assert got["https://localhost:8006"] == ok and got["https://127.0.0.1:8006"] == ok
    assert got["https://localhost:8005"] == refused


def test_another_port_another_host_or_null_is_refused_even_next_door(tmp_path):
    run, ok, refused = _roundtrip_for(tmp_path, {})
    bad = ["http://localhost:8006", "http://localhost:3000", "http://localhost:5173", "http://localhost:80",
           "http://localhost", "https://localhost:8005", "http://evil.example:8005", "http://localhost.evil.example:8005",
           "http://127.0.0.1.evil.example:8005", "http://localhost:8005.evil", "null", "", "http://8.8.8.8:8005",
           "http://localhost:8005/x", f"chrome-extension://{EXT_A}"]
    got = run(bad)
    assert all(v == refused for v in got.values()), got


def test_the_configured_ui_port_is_the_own_one(tmp_path):
    run, ok, refused = _roundtrip_for(tmp_path, {"web": {"api_port": 9005, "tls_api_port": 9006},
                                                 "network": {"home_network": True}})
    got = run(["http://localhost:9005", "https://127.0.0.1:9006", "http://localhost:8005", "https://localhost:8006"])
    assert got["http://localhost:9005"] == ok and got["https://127.0.0.1:9006"] == ok
    assert got["http://localhost:8005"] == refused and got["https://localhost:8006"] == refused


def test_listed_identity_host_and_the_serve_name_are_own_names(tmp_path):
    cfg = {"web": {"api_token": TOKEN, "identity_hosts": ["dash.home.example"],
                   "tailscale": {"enabled": True, "name": "box.tail1234.ts.net"}}}
    run, ok, refused = _roundtrip_for(tmp_path, cfg)
    got = run(["http://dash.home.example:8005", "https://box.tail1234.ts.net", "https://box.tail1234.ts.net:8443",
               "http://other.home.example:8005", "https://other.tail1234.ts.net"])
    assert got["http://dash.home.example:8005"] == ok
    assert got["https://box.tail1234.ts.net"] == ok                 # the Serve page on its REST port (443)
    assert got["https://box.tail1234.ts.net:8443"] == refused       # the WS port is not a page
    assert got["http://other.home.example:8005"] == refused
    assert got["https://other.tail1234.ts.net"] == refused


def test_own_ui_origin_is_for_the_websocket_only_never_for_rest_cors(tmp_path):
    client = TestClient(create_app({"web": {"api_token": ""}}))
    got = client.get("/api/skills", headers={"Origin": "http://localhost:8005"})
    assert got.headers.get("access-control-allow-origin") is None
