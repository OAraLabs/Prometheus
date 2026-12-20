"""A studio-only device (OAra Studio's credential) generates media, is metered, and does nothing else."""

from __future__ import annotations

import base64
import json
import secrets
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.api_token import GLOBAL_IDENTITY, DeviceIdentity, verify_token  # noqa: E402
from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.web import media_proxy_routes, route_access  # noqa: E402
from prometheus.web.media_proxy_routes import (  # noqa: E402
    register_media_proxy_routes,
    studio_estimate_usd,
    studio_spend_settings,
)
from prometheus.web.server import create_app  # noqa: E402

GLOBAL = "studio-only-global-" + secrets.token_hex(8)
PNG = b"\x89PNG\r\n\x1a\nfake-png"


@pytest.fixture
def world(tmp_path: Path):
    store = DeviceStore(tmp_path / "devices.db")
    app = create_app({"web": {"api_token": GLOBAL}}, device_store=store)
    client = TestClient(app)
    minted = client.post("/api/devices", json={"name": "OAra Studio", "studio_only": True}, headers=_bearer(GLOBAL))
    assert minted.status_code == 201, minted.text
    return client, store, minted.json()


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ── minting ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_mint_requires_the_global_token(world):
    client, store, minted = world
    assert minted["studio_only"] is True and minted["token"] and minted["platform"] == "other"
    body = {"name": "second studio", "studio_only": True}
    assert client.post("/api/devices", json=body, headers=_bearer(minted["token"])).status_code in (401, 403)
    ordinary = store.mint("phone", "ios")
    assert client.post("/api/devices", json=body, headers=_bearer(ordinary["token"])).status_code in (401, 403)
    owner = store.mint_owner("mac", "macos", by="test")
    assert client.post("/api/devices", json=body, headers=_bearer(owner["token"])).status_code in (401, 403)
    assert store.studio_device_ids() == {minted["id"]}


@pytest.mark.parametrize("body", [
    {"name": "x", "studio_only": True, "owner": True},
    {"name": "x", "studio_only": True, "upload_only": True, "extension_id": "d" * 32},
    {"name": "x", "studio_only": "yes"},
    {"name": "x", "studio_only": 1},
])
def test_mint_refuses_mixed_or_malformed_requests(world, body):
    client, store, minted = world
    before = [d.id for d in store.list_devices()]
    r = client.post("/api/devices", json=body, headers=_bearer(GLOBAL))
    assert r.status_code == 400, r.text
    assert [d.id for d in store.list_devices()] == before    # nothing was minted
    assert store.studio_device_ids() == {minted["id"]}


def test_the_store_keeps_only_a_digest(world, tmp_path):
    _, _, minted = world
    raw = (tmp_path / "devices.db").read_bytes()
    assert minted["token"].encode() not in raw


# ── what it may call ─────────────────────────────────────────────────────────────────────────────────────────


def test_its_table_is_exactly_studios_routes_and_every_route_exists():
    assert route_access.STUDIO_ONLY_ALLOWED == {
        ("GET", "/api/media/providers"),
        ("POST", "/api/media/generate"),
    }
    app = create_app({"web": {"api_token": "t"}})
    registered = {(m, r.path) for r in app.routes for m in getattr(r, "methods", None) or ()}
    assert set(route_access.STUDIO_ONLY_ALLOWED) <= registered
    assert not route_access.is_studio_only_allowed("GET", "/api/media/generate")
    assert not route_access.is_studio_only_allowed("POST", "/api/media/generate/x")
    assert not route_access.is_studio_only_allowed("GET", "/api/speech")
    # Not speech, until Studio calls the daemon's real speech routes and speech is metered (Will, 2026-12-20).
    assert not route_access.is_studio_only_allowed("POST", "/api/speech/speak")
    assert not route_access.is_studio_only_allowed("POST", "/api/speech/transcribe")
    # The media routes are still the operator's for every OTHER scoped device.
    assert ("POST", "/api/media/generate") in route_access.OPERATOR_ONLY
    assert ("GET", "/api/media/providers") in route_access.OPERATOR_ONLY


def test_it_reaches_its_routes(world, monkeypatch):
    client, _, minted = world
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with patch("prometheus.providers.xai_oauth.is_logged_in", return_value=False):
        r = client.get("/api/media/providers", headers=_bearer(minted["token"]))
    assert r.status_code == 200, r.text


def test_the_speech_routes_refuse_it(world):
    # The speech routes are a chat client's, and not metered: the middleware refuses them before any voice box.
    client, _, minted = world
    for path, kw in (("/api/speech/speak", {"json": {"text": "hello"}}),
                     ("/api/speech/transcribe", {"content": b"RIFF", "headers": {"Content-Type": "audio/wav"}})):
        headers = {**_bearer(minted["token"]), **kw.pop("headers", {})}
        r = client.post(path, headers=headers, **kw)
        assert r.status_code == 403 and r.json()["error"] == "studio_only", (path, r.status_code, r.text)


@pytest.mark.parametrize("method, path", [
    ("GET", "/api/skills"), ("GET", "/api/status"), ("GET", "/api/devices"), ("POST", "/api/devices"),
    ("DELETE", "/api/devices/some-device"), ("POST", "/api/chat"), ("POST", "/api/chat/send"),
    ("GET", "/api/sessions"), ("POST", "/api/sessions"), ("GET", "/api/approvals"), ("GET", "/api/config"),
    ("PUT", "/api/config"), ("GET", "/api/pause"), ("GET", "/api/events/recent"), ("POST", "/v1/chat/completions"),
    ("GET", "/api/speech"), ("GET", "/api/speech/settings"), ("PUT", "/api/speech/backends"),
    ("GET", "/api/media"), ("POST", "/api/learning/live-upload"),
])
def test_everything_else_is_refused_even_a_chat_clients_routes(world, method, path):
    client, _, minted = world
    r = client.request(method, path, headers=_bearer(minted["token"]), json={})
    assert r.status_code == 403, (method, path, r.status_code)
    assert r.json()["error"] == "studio_only"


def test_it_cannot_revoke_itself_but_the_owner_can(world):
    client, store, minted = world
    r = client.delete(f"/api/devices/{minted['id']}", headers=_bearer(minted["token"]))
    assert r.status_code == 403
    assert store.is_studio(minted["id"])
    assert client.delete(f"/api/devices/{minted['id']}", headers=_bearer(GLOBAL)).status_code in (200, 204)
    assert client.get("/api/media/providers", headers=_bearer(minted["token"])).status_code == 401
    assert store.studio_device_ids() == set() and not store.is_studio(minted["id"])


def test_an_ordinary_scoped_device_still_cannot_generate(world):
    client, store, _ = world
    ordinary = store.mint("phone", "ios")
    r = client.post("/api/media/generate", headers=_bearer(ordinary["token"]),
                    json={"slot": "image", "prompt": "x"})
    assert r.status_code == 403 and r.json()["error"] == "operator_only"


def test_identity_flags_come_from_the_registry_only(world):
    _, store, minted = world
    ident = verify_token(minted["token"], GLOBAL, store)
    assert ident is not None and ident.studio_only and not ident.is_operator and not ident.upload_only
    ordinary = verify_token(store.mint("phone", "ios")["token"], GLOBAL, store)
    assert ordinary is not None and not ordinary.studio_only


def test_listing_shows_the_flag_to_the_operator(world):
    client, _, minted = world
    rows = client.get("/api/devices", headers=_bearer(GLOBAL)).json()
    [row] = [r for r in rows if r["id"] == minted["id"]]
    assert row["studio_only"] is True and row["owner"] is False and row["upload_only"] is False


def test_the_websocket_refuses_it(world):
    # The /acp gateway authenticates through this same first frame, so it is refused there too.
    from prometheus.web.ws_server import WebSocketBridge

    _, store, minted = world
    bridge = WebSocketBridge(config={"web": {"api_token": GLOBAL}}, device_store=store)
    bridge._api_token = GLOBAL
    identity, reason, _ = bridge._auth_decision(json.dumps({"type": "auth", "token": minted["token"]}))
    assert identity is None and "only generate media over REST" in reason


def test_a_loopback_browser_origin_refuses_it(tmp_path):
    store = DeviceStore(tmp_path / "devices.db")
    app = create_app({"web": {"api_token": GLOBAL, "cors": {"allow_loopback_ports": True}}}, device_store=store)
    client = TestClient(app)
    minted = store.mint_studio("OAra Studio")
    r = client.get("/api/media/providers",
                   headers={**_bearer(minted["token"]), "Origin": "http://127.0.0.1:5173"})
    assert r.status_code == 403 and r.json()["error"] == "loopback_origin_scoped_device_only"


# ── the daily spend cap ──────────────────────────────────────────────────────────────────────────────────────


def _metered_app(handler: Any, store: Any, identity: DeviceIdentity, config: dict | None) -> FastAPI:
    app = FastAPI()

    @app.middleware("http")
    async def _as(request: Request, call_next):
        request.state.device_identity = identity
        return await call_next(request)

    register_media_proxy_routes(app, transport=httpx.MockTransport(handler), validate_dns=False,
                                poll_interval_s=0.01, max_poll_s=1.0,
                                config=(lambda: config), devices=(lambda: store))
    return app


def _png_handler(calls: list[str]):
    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(PNG).decode()}]})
    return handler


def _studio(tmp_path: Path) -> tuple[DeviceStore, DeviceIdentity]:
    store = DeviceStore(tmp_path / "devices.db")
    minted = store.mint_studio("OAra Studio")
    return store, DeviceIdentity(id=minted["id"], name="OAra Studio", platform="other", studio_only=True)


def _image(client: TestClient):
    with (patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
          patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-123456789")):
        return client.post("/api/media/generate", json={"provider": "xai", "slot": "image", "prompt": "a lamp"})


def test_the_cap_refuses_before_the_provider_is_called(tmp_path):
    store, ident = _studio(tmp_path)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 0.25, "image_usd": 0.10}}}
    client = TestClient(_metered_app(_png_handler(calls), store, ident, cfg))
    assert _image(client).status_code == 200
    assert _image(client).status_code == 200
    third = _image(client)
    assert third.status_code == 429
    body = third.json()
    assert body["error"] == "daily_spend_cap" and body["cap_usd"] == 0.25 and body["estimate_usd"] == 0.10
    assert body["spent_usd"] == 0.2
    assert len(calls) == 2                                   # the refused request never reached the provider


def test_the_meter_is_per_device_and_per_utc_day(tmp_path):
    store, ident = _studio(tmp_path)
    other = store.mint_studio("second Studio")
    other_ident = DeviceIdentity(id=other["id"], name="second Studio", platform="other", studio_only=True)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 0.10}}}
    a = TestClient(_metered_app(_png_handler(calls), store, ident, cfg))
    b = TestClient(_metered_app(_png_handler(calls), store, other_ident, cfg))
    with patch.object(media_proxy_routes, "_utc_day", return_value="2026-12-19"):
        assert _image(a).status_code == 200
        assert _image(a).status_code == 429
        assert _image(b).status_code == 200
    with patch.object(media_proxy_routes, "_utc_day", return_value="2026-12-20"):
        assert _image(a).status_code == 200
    assert store.studio_spent(ident.id, "2026-12-19") == pytest.approx(0.10)


def test_a_failed_generation_is_still_charged(tmp_path):
    store, ident = _studio(tmp_path)
    cfg = {"web": {"studio_device": {"daily_cap_usd": 0.10}}}
    client = TestClient(_metered_app(lambda req: httpx.Response(500, text="provider broke: internal-id-42"),
                                     store, ident, cfg))
    r = _image(client)
    assert r.status_code == 502
    assert "internal-id-42" not in r.text                    # Studio gets the status, not the provider's text
    assert r.json()["upstream_status"] == 500
    assert _image(client).status_code == 429                 # the failed call used the day's estimate


def test_the_owner_is_never_metered(tmp_path):
    store, _ = _studio(tmp_path)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 0}}}
    for who in (GLOBAL_IDENTITY, DeviceIdentity(id="owner-dev", name="mac", owner=True)):
        client = TestClient(_metered_app(_png_handler(calls), store, who, cfg))
        assert _image(client).status_code == 200
    assert len(calls) == 2


def test_no_meter_means_no_generation(tmp_path):
    _, ident = _studio(tmp_path)
    calls: list[str] = []
    client = TestClient(_metered_app(_png_handler(calls), None, ident, None))
    r = _image(client)
    assert r.status_code == 503 and r.json()["error"] == "spend_meter_unavailable"
    assert calls == []


@pytest.mark.parametrize("bad", [-1, "5", True, float("nan"), float("inf"), [5]])
def test_a_nonsense_cap_refuses_everything_never_unlimited(tmp_path, bad):
    assert studio_spend_settings({"web": {"studio_device": {"daily_cap_usd": bad}}})[0] == 0.0
    store, ident = _studio(tmp_path)
    calls: list[str] = []
    client = TestClient(_metered_app(_png_handler(calls), store, ident,
                                     {"web": {"studio_device": {"daily_cap_usd": bad}}}))
    assert _image(client).status_code == 429 and calls == []


def test_settings_defaults_and_bad_estimates():
    assert studio_spend_settings(None) == (5.0, 0.10, 0.75)
    assert studio_spend_settings({"web": {"studio_device": None}}) == (5.0, 0.10, 0.75)
    assert studio_spend_settings({"web": {"studio_device": {"daily_cap_usd": 2, "image_usd": -3,
                                                            "video_second_usd": "x"}}}) == (2.0, 0.10, 0.75)


@pytest.mark.parametrize("provider, duration, seconds", [
    ("xai", 5, 5), ("xai", 0, 1), ("xai", 99, 15), ("gemini", 1, 4), ("gemini", 6, 6), ("gemini", 30, 8),
])
def test_video_is_estimated_on_the_seconds_the_provider_will_make(provider, duration, seconds):
    assert studio_estimate_usd(provider, "video", duration, image_usd=0.1, video_second_usd=0.5) == 0.5 * seconds
    assert studio_estimate_usd(provider, "image", duration, image_usd=0.1, video_second_usd=0.5) == 0.1


def test_two_connections_cannot_both_spend_the_last_of_the_cap(tmp_path):
    store, ident = _studio(tmp_path)
    second = DeviceStore(tmp_path / "devices.db")           # another connection to the same file
    assert store.reserve_studio_spend(ident.id, 3.0, cap=5.0, day="d") == (True, 3.0)
    assert second.reserve_studio_spend(ident.id, 3.0, cap=5.0, day="d") == (False, 3.0)
    assert second.reserve_studio_spend(ident.id, 2.0, cap=5.0, day="d") == (True, 5.0)
    assert store.reserve_studio_spend(ident.id, 0.01, cap=5.0, day="d")[0] is False
    assert store.reserve_studio_spend(ident.id, 0.0, cap=5.0, day="d")[0] is True
    with pytest.raises(ValueError):
        store.reserve_studio_spend(ident.id, -1.0, cap=5.0, day="d")


# ── Review #1 on ca658d0 ─────────────────────────────────────────────────────────────────────────────────────


def test_a_studio_caller_may_use_only_the_model_its_estimate_prices(tmp_path):
    from prometheus.web.media_proxy_routes import DEFAULT_XAI_IMAGE_MODEL

    store, ident = _studio(tmp_path)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 1.0}}}
    client = TestClient(_metered_app(_png_handler(calls), store, ident, cfg))
    with (patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
          patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-123456789")):
        r = client.post("/api/media/generate", json={"provider": "xai", "slot": "image", "prompt": "a lamp",
                                                     "model": "some-premium-model-v9"})
        assert r.status_code == 400 and r.json()["error"] == "model_not_allowed"
        assert r.json()["allowed_model"] == DEFAULT_XAI_IMAGE_MODEL
        assert calls == [] and store.studio_spent(ident.id, media_proxy_routes._utc_day()) == 0.0
        ok = client.post("/api/media/generate", json={"provider": "xai", "slot": "image", "prompt": "a lamp",
                                                      "model": DEFAULT_XAI_IMAGE_MODEL})
        assert ok.status_code == 200 and len(calls) == 1
    # The owner still chooses any model.
    owner = TestClient(_metered_app(_png_handler(calls), store, GLOBAL_IDENTITY, cfg))
    with (patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
          patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-123456789")):
        assert owner.post("/api/media/generate", json={"provider": "xai", "slot": "image", "prompt": "a lamp",
                                                       "model": "some-premium-model-v9"}).status_code == 200


def test_a_studio_caller_may_not_name_another_video_model(tmp_path):
    from prometheus.web.media_proxy_routes import DEFAULT_XAI_VIDEO_MODEL

    store, ident = _studio(tmp_path)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 100.0}}}
    client = TestClient(_metered_app(_png_handler(calls), store, ident, cfg))
    with (patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
          patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-123456789")):
        r = client.post("/api/media/generate", json={"provider": "xai", "slot": "video", "prompt": "waves",
                                                     "duration_s": 5, "model": "some-premium-video-v9"})
    assert r.status_code == 400 and r.json()["error"] == "model_not_allowed"
    assert r.json()["allowed_model"] == DEFAULT_XAI_VIDEO_MODEL
    assert calls == [] and store.studio_spent(ident.id, media_proxy_routes._utc_day()) == 0.0


def test_auto_falling_back_to_gemini_pins_gemini_s_default(tmp_path, monkeypatch):
    # With xAI not set up, auto resolves to Gemini; a model named for xAI is then refused against Gemini's default,
    # before any charge. (Studio should leave ``model`` out when it asks for auto.)
    from prometheus.web.media_proxy_routes import DEFAULT_GEMINI_IMAGE_MODEL, DEFAULT_XAI_IMAGE_MODEL

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTEST-gemini-key-0123456789")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    store, ident = _studio(tmp_path)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 100.0}}}
    client = TestClient(_metered_app(_png_handler(calls), store, ident, cfg))
    with patch("prometheus.providers.xai_oauth.is_logged_in", return_value=False):
        r = client.post("/api/media/generate", json={"slot": "image", "prompt": "a lamp",
                                                     "model": DEFAULT_XAI_IMAGE_MODEL})
    assert r.status_code == 400 and r.json()["error"] == "model_not_allowed"
    assert r.json()["allowed_model"] == DEFAULT_GEMINI_IMAGE_MODEL
    assert calls == [] and store.studio_spent(ident.id, media_proxy_routes._utc_day()) == 0.0


def test_auto_is_metered_on_the_provider_it_picks(tmp_path, monkeypatch):
    store, ident = _studio(tmp_path)
    calls: list[str] = []
    cfg = {"web": {"studio_device": {"daily_cap_usd": 1.0, "image_usd": 0.25}}}
    client = TestClient(_metered_app(_png_handler(calls), store, ident, cfg))
    with (patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
          patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-123456789")):
        r = client.post("/api/media/generate", json={"slot": "image", "prompt": "a lamp"})   # provider: auto
    assert r.status_code == 200 and len(calls) == 1
    assert store.studio_spent(ident.id, media_proxy_routes._utc_day()) == pytest.approx(0.25)


@pytest.mark.parametrize("asked, sent", [(1, 4), (6, 6), (30, 8), (-5, 4)])
def test_gemini_video_is_charged_the_seconds_it_is_asked_to_make(tmp_path, monkeypatch, asked, sent):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTEST-gemini-key-0123456789")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    file_uri = "https://generativelanguage.googleapis.com/v1beta/files/v1:download?alt=media"
    seconds_sent: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith(":predictLongRunning"):
            seconds_sent.append(json.loads(req.content)["parameters"]["durationSeconds"])
            return httpx.Response(200, json={"name": "operations/op-1"})
        if req.url.path == "/v1beta/operations/op-1":
            return httpx.Response(200, json={"done": True, "response": {"generateVideoResponse": {
                "generatedSamples": [{"video": {"uri": file_uri}}]}}})
        if str(req.url) == file_uri:
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42v")
        return httpx.Response(404)

    store, ident = _studio(tmp_path)
    cfg = {"web": {"studio_device": {"daily_cap_usd": 100.0, "video_second_usd": 0.5}}}
    client = TestClient(_metered_app(handler, store, ident, cfg))
    with patch("prometheus.providers.xai_oauth.is_logged_in", return_value=False):
        monkeypatch.delenv("XAI_API_KEY", raising=False)
        r = client.post("/api/media/generate", json={"slot": "video", "prompt": "waves", "duration_s": asked})
    assert r.status_code == 200, r.text
    assert seconds_sent == [sent]
    assert store.studio_spent(ident.id, media_proxy_routes._utc_day()) == pytest.approx(0.5 * sent)


def test_parser_and_internal_error_text_never_reaches_studio(tmp_path):
    store, ident = _studio(tmp_path)
    cfg = {"web": {"studio_device": {"daily_cap_usd": 1.0}}}

    def html(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    def boom(req: httpx.Request) -> httpx.Response:
        raise RuntimeError("internal-detail-7f3a")

    for handler in (html, boom):
        studio = TestClient(_metered_app(handler, store, ident, cfg))
        r = _image(studio)
        assert r.status_code == 502
        assert "Expecting value" not in r.text and "internal-detail-7f3a" not in r.text, r.text
    assert _image(TestClient(_metered_app(html, store, ident, cfg))).json()["error"] == "upstream_response_invalid"
    # The owner still sees the cause.
    owner = TestClient(_metered_app(boom, store, GLOBAL_IDENTITY, cfg))
    assert "internal-detail-7f3a" in _image(owner).text


def test_a_blank_cap_refuses_everything():
    assert studio_spend_settings({"web": {"studio_device": {"daily_cap_usd": None}}})[0] == 0.0
    assert studio_spend_settings({"web": {"studio_device": {}}})[0] == 5.0


def test_the_store_refuses_nan_and_an_open_transaction(tmp_path):
    store, ident = _studio(tmp_path)
    for usd, cap in ((float("nan"), 5.0), (1.0, float("nan")), (float("inf"), 5.0), (1.0, float("inf"))):
        with pytest.raises(ValueError):
            store.reserve_studio_spend(ident.id, usd, cap=cap, day="d")
    store._conn.execute("INSERT INTO studio_spend (device_id, day, usd) VALUES ('x', 'd', 0)")  # left open
    with pytest.raises(RuntimeError):
        store.reserve_studio_spend(ident.id, 1.0, cap=5.0, day="d")
    store._conn.rollback()
    assert store.reserve_studio_spend(ident.id, 1.0, cap=5.0, day="d") == (True, 1.0)


def test_concurrent_connections_never_spend_past_the_cap(tmp_path):
    import threading

    store, ident = _studio(tmp_path)
    db = tmp_path / "devices.db"
    results: list[bool] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def worker() -> None:
        own = DeviceStore(db)
        start.wait()
        for _ in range(10):
            ok, _ = own.reserve_studio_spend(ident.id, 0.5, cap=5.0, day="race")
            with lock:
                results.append(ok)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 10                         # exactly cap / charge, never more
    assert store.studio_spent(ident.id, "race") == pytest.approx(5.0)
