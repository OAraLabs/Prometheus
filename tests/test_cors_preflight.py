"""CORS preflight (OPTIONS) handling under bearer auth.

Browsers and WebViews (e.g. Even Realities G2 iPhone WKWebView) send a CORS
preflight ``OPTIONS`` request without an ``Authorization`` header before any
authenticated cross-origin request carrying ``Authorization: Bearer ...``.

Pinned here:
* CORS preflight ``OPTIONS`` to authenticated ``/api/*`` routes (including
  ``/api/speech/transcribe`` and ``/api/speech/event``) returns 200 with the
  CORS headers even when bearer auth is enabled, for an origin the owner listed in
  ``web.cors.allowed_origins`` (the API never answers ``*``: an unlisted origin is refused);
* unauthenticated actual requests (``POST``, ``GET``, ...) and bare ``OPTIONS``
  without preflight headers remain strictly 401;
* browser-refused routes (public pairing/hello routes and ``POST /api/restart``)
  still refuse both actual browser requests and preflights with 400
  ``browser_not_allowed`` and NO ``Access-Control-*`` headers.
"""

from __future__ import annotations

import secrets

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.web.server import create_app  # noqa: E402

TOKEN = "cors-preflight-test-" + secrets.token_hex(8)
ORIGIN = "http://192.168.68.58:5173"


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app({"web": {"api_token": TOKEN, "cors": {"allowed_origins": [ORIGIN]}}}))


def _cors_headers(response) -> list[str]:
    return [name for name in response.headers if name.lower().startswith("access-control-")]


@pytest.mark.parametrize("path", ["/api/speech/transcribe", "/api/speech/event"])
def test_preflight_to_speech_routes_returns_200_with_cors_headers(client: TestClient, path: str):
    resp = client.options(
        path,
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("access-control-allow-origin") == ORIGIN
    allow_methods = {m.strip().upper() for m in resp.headers.get("access-control-allow-methods", "").split(",")}
    assert "POST" in allow_methods
    allow_headers = {h.strip().lower() for h in resp.headers.get("access-control-allow-headers", "").split(",")}
    assert {"authorization", "content-type"}.issubset(allow_headers)


@pytest.mark.parametrize("path", ["/api/speech/transcribe", "/api/speech/event"])
def test_unauthenticated_post_remains_401(client: TestClient, path: str):
    assert client.post(path).status_code == 401
    assert client.post(path, headers={"Origin": ORIGIN}).status_code == 401


@pytest.mark.parametrize("path", ["/api/speech/transcribe", "/api/speech/event", "/api/status"])
def test_bare_options_without_preflight_headers_remains_401(client: TestClient, path: str):
    assert client.options(path).status_code == 401
    assert client.options(path, headers={"Origin": ORIGIN}).status_code == 401


def test_public_pair_requests_with_origin_still_refused_without_cors(client: TestClient):
    post_resp = client.post("/api/pair/requests", headers={"Origin": ORIGIN}, json={})
    assert post_resp.status_code == 400
    assert post_resp.json()["error"] == "browser_not_allowed"
    assert not _cors_headers(post_resp)

    preflight_resp = client.options(
        "/api/pair/requests",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight_resp.status_code == 400
    assert preflight_resp.json()["error"] == "browser_not_allowed"
    assert not _cors_headers(preflight_resp)


@pytest.mark.parametrize("path,req_method", [
    ("/api/hello", "GET"),
    ("/api/pair/local", "POST"),
    ("/api/pair/owner", "POST"),
    ("/api/identity/challenge", "POST"),
    ("/api/restart", "POST"),
])
def test_browser_refused_routes_refuse_preflight_without_cors(client: TestClient, path: str, req_method: str):
    resp = client.options(
        path,
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": req_method,
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"] == "browser_not_allowed"
    assert not _cors_headers(resp)


@pytest.mark.parametrize("path", ["/api/speech/transcribe", "/api/speech/event"])
def test_preflight_from_an_unlisted_origin_gets_no_cors_headers(path: str):
    """The API never answers ``*``: a WebView on an origin the owner did not list gets no allow-origin header."""
    unlisted = TestClient(create_app({"web": {"api_token": TOKEN}}))
    resp = unlisted.options(
        path,
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert resp.status_code == 400
    assert "access-control-allow-origin" not in resp.headers   # the browser blocks the call
