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
    assert policy.allows(f"chrome-extension://{EXT_A}")
    assert not policy.allows("*") and not policy.allows("null")
    assert not policy.allows("https://evil.example")
    assert not policy.allows(f"chrome-extension://{EXT_B}")
    assert not policy.allows("chrome-extension://short")
    assert len(policy.problems) == 5                      # three origins and two ids refused, said so


def test_no_config_allows_no_page():
    policy = CorsPolicy.from_config({})
    assert not policy.allows("http://localhost:3000")
    assert not policy.allows("https://anything.example")
    assert policy.problems == ()


def test_registered_ids_are_asked_every_time():
    live = {EXT_A}
    policy = CorsPolicy.from_config({}, registered_extension_ids=lambda: set(live))
    assert policy.allows(f"chrome-extension://{EXT_A}")
    live.clear()                                          # a revoked device drops its origin at once
    assert not policy.allows(f"chrome-extension://{EXT_A}")


def test_a_registry_that_fails_allows_nobody():
    def boom() -> set[str]:
        raise RuntimeError("db gone")

    assert not CorsPolicy.from_config({}, registered_extension_ids=boom).allows(f"chrome-extension://{EXT_A}")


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
    assert client.get("/api/skills", headers={"Origin": origin}).headers.get("access-control-allow-origin") is None
    minted = store.mint_uploader("recorder", EXT_A)
    assert client.get("/api/skills", headers={"Origin": origin}).headers["access-control-allow-origin"] == origin
    assert client.get("/api/skills", headers={"Origin": f"chrome-extension://{EXT_B}"}
                      ).headers.get("access-control-allow-origin") is None
    assert store.revoke(minted["id"])
    assert client.get("/api/skills", headers={"Origin": origin}).headers.get("access-control-allow-origin") is None


# ── what the Beacon desktop finding requires: extension ids only, no `null`, no Origin = unchanged ──────────

def _client_with_extension(tmp_path):
    store = DeviceStore(tmp_path / "devices.db")
    minted = store.mint_uploader("recorder", EXT_A)
    app = create_app({"web": {"api_token": TOKEN}}, device_store=store)
    return TestClient(app), store, minted


def test_stock_install_has_no_allowed_page_at_all():
    assert CorsPolicy.from_config({}).allows("http://localhost:3000") is False
    assert CorsPolicy.from_config({"web": {"cors": {}}}).allows("https://x.test") is False


def test_a_listed_extension_gets_its_origin_echoed_never_a_star(tmp_path):
    client, _, _ = _client_with_extension(tmp_path)
    origin = f"chrome-extension://{EXT_A}"
    got = client.get("/api/hello", headers={"Origin": origin})
    # a public route refuses a browser outright (unchanged); an authenticated one carries the echoed origin
    assert got.status_code == 400
    auth = client.get("/api/skills", headers={"Origin": origin, "Authorization": f"Bearer {TOKEN}"})
    assert auth.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-origin" in auth.headers and auth.headers["access-control-allow-origin"] != "*"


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
    ok = _preflight(client, f"chrome-extension://{EXT_A}")
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == f"chrome-extension://{EXT_A}"
    for origin in (f"chrome-extension://{EXT_B}", "null", "https://evil.example"):
        bad = _preflight(client, origin)
        assert bad.status_code == 400 and bad.headers.get("access-control-allow-origin") is None


def test_with_auth_on_a_preflight_is_still_refused_before_this_layer():
    """Unchanged: the bearer gate wraps the CORS layer, so a token-less preflight is a 401 with no CORS header."""
    client = TestClient(create_app({"web": {"api_token": TOKEN}}))
    pre = _preflight(client, "https://evil.example")
    assert pre.status_code == 401 and pre.headers.get("access-control-allow-origin") is None


def test_the_websocket_upgrade_has_no_origin_gate_so_nothing_here_changes_it(tmp_path):
    """The bridge authenticates by the first-frame token and never refused on Origin; that stays true.

    No Origin, `null`, an unlisted page and a listed extension all reach the same decision (the token's), and
    an upload-only token is refused whatever the Origin.
    """
    websockets = pytest.importorskip("websockets")
    import asyncio
    import json

    from websockets.exceptions import ConnectionClosed

    from prometheus.web.ws_server import WS_CLOSE_UNAUTHORIZED, WebSocketBridge

    async def roundtrip(port: int, token: str, origin: str | None):
        extra = {"additional_headers": {"Origin": origin}} if origin is not None else {}
        async with websockets.connect(f"ws://127.0.0.1:{port}", **extra) as ws:
            await ws.send(json.dumps({"type": "auth", "token": token}))
            try:
                return ("connected", json.loads(await asyncio.wait_for(ws.recv(), timeout=5))["type"])
            except ConnectionClosed as exc:
                return ("closed", exc.rcvd.code if exc.rcvd else None)

    async def run():
        store = DeviceStore(tmp_path / "ws-devices.db")
        uploader = store.mint_uploader("recorder", EXT_A)
        bridge = WebSocketBridge(api_token=TOKEN, device_store=store)
        await bridge.start(host="127.0.0.1", port=0)
        port = bridge._server.sockets[0].getsockname()[1]
        try:
            for origin in (None, "null", "https://evil.example", f"chrome-extension://{EXT_A}"):
                assert await roundtrip(port, TOKEN, origin) == ("connected", "connected"), origin
                assert await roundtrip(port, uploader["token"], origin) == ("closed", WS_CLOSE_UNAUTHORIZED), origin
        finally:
            await bridge.stop()

    asyncio.run(run())
