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
