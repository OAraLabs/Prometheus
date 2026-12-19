"""Tests for owner-only Prometheus media generation proxy (/api/media/providers, /api/media/generate)."""

from __future__ import annotations

import base64
import json
from typing import Any
from unittest.mock import patch

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from prometheus.web.media_proxy_routes import (
    DEFAULT_XAI_IMAGE_MODEL,
    _is_safe_public_https_url,
    _scrub_secret,
    _sniff_image_mime,
    register_media_proxy_routes,
)
from prometheus.web.route_access import OPERATOR_ONLY, SCOPED_ALLOWED


def _make_app(handler: Any, *, validate_dns: bool = False) -> FastAPI:
    app = FastAPI()
    register_media_proxy_routes(
        app,
        transport=httpx.MockTransport(handler),
        validate_dns=validate_dns,
        poll_interval_s=0.01,
        max_poll_s=1.0,
    )
    return app


def test_media_proxy_routes_are_operator_only_in_route_access() -> None:
    assert ("GET", "/api/media/providers") in OPERATOR_ONLY
    assert ("POST", "/api/media/generate") in OPERATOR_ONLY
    assert ("GET", "/api/media/providers") not in SCOPED_ALLOWED
    assert ("POST", "/api/media/generate") not in SCOPED_ALLOWED


def test_providers_prefers_xai_oauth_and_never_exposes_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-secret-key-should-never-appear")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    app = _make_app(lambda req: httpx.Response(200, json={}))
    client = TestClient(app)
    with patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True):
        resp = client.get("/api/media/providers")

    assert resp.status_code == 200
    assert resp.headers.get("cache-control") == "no-store"
    body = resp.json()
    assert body["version"] == 1
    by_id = {p["id"]: p for p in body["providers"]}
    assert by_id["xai"]["ready"] is True
    assert by_id["xai"]["auth_source"] == "oauth"
    assert by_id["gemini"]["ready"] is False
    assert "xai-secret-key" not in resp.text


def test_generate_xai_image_uses_oauth_token() -> None:
    seen_auth: list[str] = []
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-data"

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization", ""))
        assert str(req.url) == "https://api.x.ai/v1/images/generations"
        payload = json.loads(req.content)
        assert payload["model"] == "grok-imagine-image"
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png_bytes).decode()}]})

    client = TestClient(_make_app(handler))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-supergrok-123456"),
    ):
        resp = client.post(
            "/api/media/generate",
            json={"provider": "xai", "slot": "image", "prompt": "Brass armilla on obsidian stone"},
        )

    assert resp.status_code == 200
    assert resp.content == png_bytes
    assert resp.headers["content-type"].startswith("image/png")
    assert resp.headers["x-prometheus-media-provider"] == "xai"
    assert resp.headers["x-prometheus-media-auth-source"] == "oauth"
    assert seen_auth == ["Bearer oauth-tok-supergrok-123456"]


def test_generate_xai_video_polls_and_downloads_verified_mp4() -> None:
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42fake-video"
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url}")
        if req.url.path == "/v1/videos/generations":
            assert req.headers.get("authorization") == "Bearer oauth-vid-tok-987654"
            return httpx.Response(200, json={"request_id": "req_abc123"})
        if req.url.path == "/v1/videos/req_abc123":
            return httpx.Response(
                200,
                json={"status": "done", "video": {"url": "https://cdn.x.ai/renders/req_abc123.mp4"}},
            )
        if str(req.url) == "https://cdn.x.ai/renders/req_abc123.mp4":
            return httpx.Response(200, content=mp4_bytes, headers={"Content-Type": "video/mp4"})
        return httpx.Response(404)

    client = TestClient(_make_app(handler, validate_dns=False))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-vid-tok-987654"),
    ):
        resp = client.post(
            "/api/media/generate",
            json={
                "provider": "xai",
                "slot": "video",
                "prompt": "Sweeping golden desert dunes",
                "aspect_ratio": "16:9",
                "duration_s": 6,
            },
        )

    assert resp.status_code == 200
    assert resp.content == mp4_bytes
    assert resp.headers["content-type"].startswith("video/mp4")
    assert resp.headers["x-prometheus-media-provider"] == "xai"
    assert resp.headers["x-prometheus-media-auth-source"] == "oauth"
    assert resp.headers["x-prometheus-media-job-id"] == "req_abc123"
    assert len(calls) == 3


def test_generate_refuses_unsafe_ssrf_download_url() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/videos/generations":
            return httpx.Response(200, json={"video": {"url": "https://127.0.0.1:8005/secret"}})
        raise AssertionError(f"Should never fetch unsafe URL: {req.url}")

    client = TestClient(_make_app(handler, validate_dns=False))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-ssrf-test"),
    ):
        resp = client.post(
            "/api/media/generate",
            json={"provider": "xai", "slot": "video", "prompt": "test"},
        )

    assert resp.status_code == 502
    assert resp.json()["error"] == "unsafe_media_url"


def test_upstream_error_scrubs_oauth_token() -> None:
    secret = "oauth-super-secret-token-xyz987"

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text=f"Forbidden for credential {secret}")

    client = TestClient(_make_app(handler))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value=secret),
    ):
        resp = client.post(
            "/api/media/generate",
            json={"provider": "xai", "slot": "video", "prompt": "test"},
        )

    assert resp.status_code == 403
    assert secret not in resp.text
    assert secret[:12] not in resp.text
    assert resp.json()["error"] == "upstream_refused"
    assert resp.json()["auth_source"] == "oauth"


def test_expired_xai_oauth_reports_clear_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    client = TestClient(_make_app(lambda req: httpx.Response(200)))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value=None),
    ):
        resp = client.post(
            "/api/media/generate",
            json={"provider": "xai", "slot": "image", "prompt": "test"},
        )
    assert resp.status_code == 503
    assert resp.json()["error"] == "xai_oauth_expired"


def test_url_and_secret_guards() -> None:
    assert _is_safe_public_https_url("https://cdn.x.ai/v.mp4", resolve_dns=False)
    assert not _is_safe_public_https_url("http://cdn.x.ai/v.mp4", resolve_dns=False)
    assert not _is_safe_public_https_url("https://127.0.0.1/v.mp4", resolve_dns=False)
    assert not _is_safe_public_https_url("https://169.254.169.254/latest", resolve_dns=False)
    assert not _is_safe_public_https_url("https://10.0.0.5/v.mp4", resolve_dns=False)
    assert not _is_safe_public_https_url("https://localhost/v.mp4", resolve_dns=False)
    assert not _is_safe_public_https_url("https://user:pass@cdn.x.ai/v.mp4", resolve_dns=False)

    assert "secret-token-123" not in _scrub_secret("bad secret-token-123 here", "secret-token-123")
    assert DEFAULT_XAI_IMAGE_MODEL == "grok-imagine-image"
    assert _sniff_image_mime(b"\xff\xd8\xff\xe0\x00\x10JFIF") == "image/jpeg"
    assert _sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBP") == "image/webp"
    assert _sniff_image_mime(b"\x89PNG\r\n\x1a\n") == "image/png"
