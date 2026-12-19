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

    assert resp.status_code == 502  # never the upstream's 403 as if it were our gate's
    assert resp.json()["upstream_status"] == 403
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


# --- #1098 review: the Gemini key stays on the Gemini API host -------------------

_GEMINI_KEY = "AIzaTEST-gemini-key-0123456789"
_GEMINI_FILE = "https://generativelanguage.googleapis.com/v1beta/files/vid123:download?alt=media"


def _gemini_video_handler(seen: list[tuple[str, str | None]], *, video_uri: str, hops: dict[str, httpx.Response]) -> Any:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        seen.append((url, req.headers.get("x-goog-api-key")))
        if req.url.path.endswith(":predictLongRunning"):
            return httpx.Response(200, json={"name": "operations/op-1"})
        if req.url.path == "/v1beta/operations/op-1":
            return httpx.Response(
                200,
                json={
                    "done": True,
                    "response": {"generateVideoResponse": {"generatedSamples": [{"video": {"uri": video_uri}}]}},
                },
            )
        if url in hops:
            return hops[url]
        return httpx.Response(404)

    return handler


def _post_gemini_video(handler: Any, monkeypatch: pytest.MonkeyPatch) -> httpx.Response:
    monkeypatch.setenv("GEMINI_API_KEY", _GEMINI_KEY)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    client = TestClient(_make_app(handler, validate_dns=False))
    return client.post("/api/media/generate", json={"provider": "gemini", "slot": "video", "prompt": "waves"})


def test_gemini_key_sent_on_api_host_and_dropped_on_cross_origin_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    mp4 = b"\x00\x00\x00\x18ftypmp42gemini"
    cdn = "https://video-cdn.example.net/blob/vid123.mp4"
    seen: list[tuple[str, str | None]] = []
    handler = _gemini_video_handler(
        seen,
        video_uri=_GEMINI_FILE,
        hops={_GEMINI_FILE: httpx.Response(302, headers={"location": cdn}), cdn: httpx.Response(200, content=mp4)},
    )
    resp = _post_gemini_video(handler, monkeypatch)

    assert resp.status_code == 200, resp.text
    assert resp.content == mp4
    by_url = dict(seen)
    assert by_url[_GEMINI_FILE] == _GEMINI_KEY  # first hop, on the API host
    assert cdn in by_url and by_url[cdn] is None  # cross-origin hop: no key header at all


def test_gemini_key_never_sent_when_video_uri_is_off_the_api_host(monkeypatch: pytest.MonkeyPatch) -> None:
    other = "https://storage.example.com/vid123.mp4"
    seen: list[tuple[str, str | None]] = []
    handler = _gemini_video_handler(seen, video_uri=other, hops={other: httpx.Response(200, content=b"vid")})
    resp = _post_gemini_video(handler, monkeypatch)

    assert resp.status_code == 200, resp.text
    assert dict(seen)[other] is None


def test_gemini_key_stays_dropped_when_a_redirect_comes_back_to_the_api_host(monkeypatch: pytest.MonkeyPatch) -> None:
    bounce = "https://bounce.example.org/r"
    back = "https://generativelanguage.googleapis.com/v1beta/files/vid123:final"
    seen: list[tuple[str, str | None]] = []
    handler = _gemini_video_handler(
        seen,
        video_uri=_GEMINI_FILE,
        hops={
            _GEMINI_FILE: httpx.Response(302, headers={"location": bounce}),
            bounce: httpx.Response(302, headers={"location": back}),
            back: httpx.Response(200, content=b"vid"),
        },
    )
    resp = _post_gemini_video(handler, monkeypatch)

    assert resp.status_code == 200, resp.text
    by_url = dict(seen)
    assert by_url[_GEMINI_FILE] == _GEMINI_KEY
    assert by_url[bounce] is None
    assert by_url[back] is None


def test_download_pins_the_validated_address_and_keeps_host_and_sni(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from prometheus.web import media_proxy_routes as mpr

    answers = iter(["93.184.216.34", "127.0.0.1", "127.0.0.1"])
    lookups: list[str] = []

    def fake_getaddrinfo(host: str, port: Any, *a: Any, **k: Any) -> list[Any]:
        lookups.append(host)
        return [(2, 1, 6, "", (next(answers), port))]

    monkeypatch.setattr(mpr.socket, "getaddrinfo", fake_getaddrinfo)
    reqs: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        reqs.append(req)
        return httpx.Response(200, content=b"pinned")

    async def run() -> bytes:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await mpr._download_verified_bytes(c, "https://cdn.example.net/v.mp4", max_bytes=1024)

    assert asyncio.run(run()) == b"pinned"
    assert lookups == ["cdn.example.net"]  # resolved once, by us; a rebinding answer never gets used
    (req,) = reqs
    assert req.url.host == "93.184.216.34"
    assert req.headers["host"] == "cdn.example.net"
    assert req.extensions.get("sni_hostname") == "cdn.example.net"
    assert req.headers["connection"] == "close"  # no cross-host reuse of the pinned connection


# --- Review #1 on f23f8d4 ---------------------------------------------------------


class _UnreadStreamTransport(httpx.AsyncBaseTransport):
    """Like a real network transport: response bodies are streams nobody has read yet."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        resp: httpx.Response = self._handler(request)
        body = resp.content if resp.is_stream_consumed or hasattr(resp, "_content") else b""

        async def gen() -> Any:
            yield body

        class _Stream(httpx.AsyncByteStream):
            async def __aiter__(self) -> Any:
                async for c in gen():
                    yield c

        return httpx.Response(resp.status_code, headers=resp.headers, stream=_Stream())


def _xai_video_app_unread(download_status: int) -> FastAPI:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/videos/generations":
            return httpx.Response(200, json={"video": {"url": "https://cdn.x.ai/r/expired.mp4"}})
        if str(req.url) == "https://cdn.x.ai/r/expired.mp4":
            return httpx.Response(download_status, content=b"signature expired")
        return httpx.Response(404)

    app = FastAPI()
    register_media_proxy_routes(
        app, transport=_UnreadStreamTransport(handler), validate_dns=False, poll_interval_s=0.01, max_poll_s=1.0
    )
    return app


@pytest.mark.parametrize("status", [403, 404, 300, 304])
def test_failed_media_download_is_a_502_with_an_audit_row_not_a_500(status: int) -> None:
    rows: list[dict[str, Any]] = []
    client = TestClient(_xai_video_app_unread(status), raise_server_exceptions=False)
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-dl-fail-1"),
        patch("prometheus.web.media_proxy_routes._audit", side_effect=lambda *a, **k: rows.append(k)),
    ):
        resp = client.post("/api/media/generate", json={"provider": "xai", "slot": "video", "prompt": "x"})

    assert resp.status_code == 502, resp.text
    assert resp.json()["error"] == "media_download_failed"
    assert resp.json()["upstream_status"] == status
    assert rows and rows[-1]["allowed"] is False
    assert rows[-1]["tool_input"]["upstream_status"] == status


@pytest.mark.parametrize("status", [401, 403, 429])
def test_upstream_api_refusal_is_never_passed_through_as_our_own_status(status: int) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="denied for oauth-tok-pass-through-77")

    client = TestClient(_make_app(handler))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value="oauth-tok-pass-through-77"),
    ):
        resp = client.post("/api/media/generate", json={"provider": "xai", "slot": "image", "prompt": "x"})

    assert resp.status_code == 502
    assert resp.json()["upstream_status"] == status
    assert "oauth-tok-pass-through-77" not in resp.text


def test_secret_straddling_the_detail_cut_is_scrubbed_before_cutting() -> None:
    secret = "oauth-straddle-0123456789abcdef"

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="x" * 290 + secret)  # the 300-char cut lands inside the secret

    client = TestClient(_make_app(handler))
    with (
        patch("prometheus.providers.xai_oauth.is_logged_in", return_value=True),
        patch("prometheus.providers.xai_oauth.get_access_token", return_value=secret),
    ):
        resp = client.post("/api/media/generate", json={"provider": "xai", "slot": "image", "prompt": "x"})

    assert resp.status_code == 502
    assert secret[:8] not in resp.json()["detail"]


@pytest.mark.parametrize(
    "addr",
    [
        "::127.0.0.1",  # IPv4-compatible ::/96
        "64:ff9b::a9fe:a9fe",  # NAT64 of 169.254.169.254
        "64:ff9b::a00:1",  # NAT64 of 10.0.0.1
        "64:ff9b:1::a00:1",  # local-use NAT64
        "2002:a00:1::1",  # 6to4 of 10.0.0.1
        "2001:0:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
        "fec0::1",  # site-local
        "ff02::1",  # multicast
        "::ffff:127.0.0.1",
        "224.0.0.1",
    ],
)
def test_non_public_ipv6_transition_and_multicast_addresses_are_refused(addr: str) -> None:
    host = f"[{addr}]" if ":" in addr else addr
    assert not _is_safe_public_https_url(f"https://{host}/v.mp4", resolve_dns=False)


def test_public_addresses_still_pass() -> None:
    for host in ("93.184.216.34", "[2606:2800:220:1:248:1893:25c8:1946]", "[64:ff9b::5db8:d822]"):
        assert _is_safe_public_https_url(f"https://{host}/v.mp4", resolve_dns=False), host
