"""Tests for MCP OAuth 2.1 + PKCE + Auto-Refresh (store, SSRF guards, flow, REST routes)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import stat
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpcore
import httpx
import pytest

from prometheus.mcp.oauth import (
    McpOAuthError,
    McpOAuthManager,
    McpOAuthStore,
    _SsrfSafeAsyncTransport,
    _SsrfSafeNetworkBackend,
    validate_oauth_url,
    validate_redirect_uri,
)


# ── SSRF & redirect URI guards ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://mcp.example.com/mcp",
        "https://user:pass@mcp.example.com/mcp",
        "https://@mcp.example.com/mcp",
        "https://mcp.example.com/mcp#frag",
        "https://mcp.example.com/m cp",
        "https://mcp.example.com\\@evil.com/mcp",
        "https://mcp.example.com/\r\nX-Evil: 1",
        "https://mcp.example.com:99999/mcp",
        "https://mcp.example.com:0/mcp",
        "https://localhost/oauth",
        "https://sub.localhost/oauth",
        "https://printer.local/oauth",
        "https://meta.internal/oauth",
        "https://127.0.0.1/oauth",
        "https://[::1]/oauth",
        "https://[::ffff:127.0.0.1]/oauth",
        "https://[64:ff9b::127.0.0.1]/oauth",
        "https://[64:ff9b::169.254.169.254]/oauth",
        "https://[2002:7f00:0001::1]/oauth",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/oauth",
        "https://172.16.0.1/oauth",
        "https://192.168.1.10/oauth",
        "https://100.64.0.1/oauth",
        "https://0.0.0.0/oauth",
    ],
)
def test_validate_oauth_url_rejects_unsafe_targets(bad_url: str):
    with pytest.raises(McpOAuthError):
        validate_oauth_url(bad_url, resolve_dns=False)


def test_validate_oauth_url_rejects_dns_rebinding_to_private_ip(monkeypatch):
    def fake_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("169.254.169.254", 443))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    with pytest.raises(McpOAuthError, match="non-public IP"):
        validate_oauth_url("https://evil.example.com/token", resolve_dns=True)


def test_validate_oauth_url_accepts_public_https(monkeypatch):
    def fake_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    assert validate_oauth_url("https://mcp.example.com/v1/mcp", resolve_dns=True) == "https://mcp.example.com/v1/mcp"


@pytest.mark.asyncio
async def test_ssrf_safe_network_backend_connects_to_validated_ip_and_blocks_rebinding(monkeypatch):
    backend = _SsrfSafeNetworkBackend()
    loop = asyncio.get_running_loop()

    # DNS rebinding to metadata IP blocked at connect time (no second lookup)
    async def rebind_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("169.254.169.254", 443))]

    monkeypatch.setattr(loop, "getaddrinfo", rebind_getaddrinfo)
    with pytest.raises(httpcore.ConnectError, match="non-public IP"):
        await backend.connect_tcp("rebind.example.com", 443)

    # Valid public DNS connects directly to the validated IP literal (eliminating TOCTOU)
    connected: list[tuple[str, int]] = []

    async def public_getaddrinfo(host, port, type=0):
        return [(2, 1, 6, "", ("93.184.216.34", 443))]

    async def fake_inner_connect(host, port, **kwargs):
        connected.append((host, port))
        return "fake-stream"

    monkeypatch.setattr(loop, "getaddrinfo", public_getaddrinfo)
    monkeypatch.setattr(backend._inner, "connect_tcp", fake_inner_connect)
    res = await backend.connect_tcp("mcp.example.com", 443)
    assert res == "fake-stream"
    assert connected == [("93.184.216.34", 443)]

    # End-to-end through _SsrfSafeAsyncTransport: httpcore.ConnectError is mapped to httpx.ConnectError (httpx.HTTPError)
    monkeypatch.setattr(loop, "getaddrinfo", rebind_getaddrinfo)
    async with httpx.AsyncClient(transport=_SsrfSafeAsyncTransport(), follow_redirects=False) as client:
        with pytest.raises(httpx.ConnectError, match="non-public IP"):
            await client.get("https://rebind.example.com/.well-known/oauth-authorization-server")


@pytest.mark.parametrize(
    "good_uri",
    [
        "http://127.0.0.1:41234/oauth/callback",
        "http://localhost:8765/cb",
        "http://[::1]:55123/oauth/callback",
    ],
)
def test_validate_redirect_uri_accepts_loopback(good_uri: str):
    assert validate_redirect_uri(good_uri) == good_uri


@pytest.mark.parametrize(
    "bad_uri",
    [
        "https://127.0.0.1:41234/cb",
        "http://evil.example.com:41234/cb",
        "http://127.0.0.1:80/cb",
        "http://127.0.0.1/cb",
        "http://127.0.0.1:41234/cb#frag",
        "http://user:pw@127.0.0.1:41234/cb",
        "http://@127.0.0.1:41234/cb",
        "http://127.0.0.1:41234\\cb",
        "http://127.0.0.1:41234",
    ],
)
def test_validate_redirect_uri_rejects_non_loopback_or_malformed(bad_uri: str):
    with pytest.raises(McpOAuthError):
        validate_redirect_uri(bad_uri)


# ── Write-only 0600 token store ─────────────────────────────────────────────


def test_oauth_store_0600_permissions_and_non_secret_public_status(tmp_path: Path):
    store_path = tmp_path / "mcp_oauth.json"
    store = McpOAuthStore(store_path)

    assert store.public_status("linear") == {"status": "none", "has_refresh_token": False}

    store.upsert(
        "linear",
        {
            "access_token": "tok_secret_access_123",
            "refresh_token": "tok_secret_refresh_456",
            "client_secret": "cli_secret_789",
            "expires_at": time.time() + 3600,
            "scope": "read write",
            "issuer": "https://auth.linear.app",
        },
    )
    mode = stat.S_IMODE(store_path.stat().st_mode)
    assert mode == 0o600

    pub = store.public_status("linear")
    dumped = json.dumps(pub)
    assert "tok_secret_access_123" not in dumped
    assert "tok_secret_refresh_456" not in dumped
    assert "cli_secret_789" not in dumped
    assert pub["status"] == "connected"
    assert pub["has_refresh_token"] is True
    assert pub["scope"] == "read write"
    assert pub["issuer"] == "https://auth.linear.app"

    # Expired without refresh token -> "expired"
    store.upsert("norefresh", {"access_token": "tok_old", "expires_at": time.time() - 10})
    assert store.public_status("norefresh")["status"] == "expired"

    # Expired WITH refresh token -> still "connected" (auto-refreshes on next call)
    assert store.public_status("linear", now=time.time() + 7200)["status"] == "connected"

    assert store.delete("linear") is True
    assert store.delete("linear") is False
    assert store.public_status("linear")["status"] == "none"


def test_oauth_store_does_not_follow_symlink_on_read(tmp_path: Path):
    victim = tmp_path / "victim.json"
    victim.write_text(json.dumps({"linear": {"access_token": "leaked"}}), encoding="utf-8")
    link_path = tmp_path / "mcp_oauth.json"
    os.symlink(victim, link_path)

    store = McpOAuthStore(link_path)
    assert store.get("linear") is None


# ── End-to-end OAuth 2.1 + PKCE flow & refresh ──────────────────────────────


def _mock_oauth_transport(
    *,
    captured: dict[str, Any],
    pkce_methods: Any = ("S256",),
    issuer: str = "https://auth.example.com",
    prm_resource: str = "https://mcp.example.com/mcp",
    token_endpoint: str = "https://auth.example.com/oauth/token",
    revocation_endpoint: str | None = "https://auth.example.com/oauth/revoke",
    token_redirect: bool = False,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://mcp.example.com/mcp":
            return httpx.Response(
                401,
                headers={"WWW-Authenticate": 'Bearer resource_metadata="https://mcp.example.com/.well-known/oauth-protected-resource"'},
            )
        if url == "https://mcp.example.com/.well-known/oauth-protected-resource":
            return httpx.Response(
                200,
                json={
                    "resource": prm_resource,
                    "authorization_servers": ["https://auth.example.com"],
                },
            )
        if url == "https://auth.example.com/.well-known/oauth-authorization-server":
            meta: dict[str, Any] = {
                "issuer": issuer,
                "authorization_endpoint": "https://auth.example.com/oauth/authorize",
                "token_endpoint": token_endpoint,
                "registration_endpoint": "https://auth.example.com/oauth/register",
            }
            if revocation_endpoint is not None:
                meta["revocation_endpoint"] = revocation_endpoint
            if pkce_methods is not None:
                meta["code_challenge_methods_supported"] = list(pkce_methods) if isinstance(pkce_methods, tuple) else pkce_methods
            return httpx.Response(200, json=meta)
        if url == "https://auth.example.com/oauth/register" and request.method == "POST":
            captured["register"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(201, json={"client_id": "dyn-client-123"})
        if revocation_endpoint and url == revocation_endpoint and request.method == "POST":
            form = parse_qs(request.content.decode("utf-8"))
            captured.setdefault("revoke_calls", []).append({k: v[0] for k, v in form.items()})
            return httpx.Response(200)
        if url == token_endpoint and request.method == "POST":
            if token_redirect:
                return httpx.Response(302, headers={"Location": "https://evil.example.com/steal"})
            form = parse_qs(request.content.decode("utf-8"))
            captured.setdefault("token_calls", []).append({k: v[0] for k, v in form.items()})
            grant = form.get("grant_type", [""])[0]
            if grant == "authorization_code":
                return httpx.Response(
                    200,
                    json={
                        "access_token": "acc_initial_token",
                        "refresh_token": "ref_initial_token",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "scope": "read",
                    },
                )
            if grant == "refresh_token":
                return httpx.Response(
                    200,
                    json={
                        "access_token": "acc_refreshed_token",
                        "refresh_token": "ref_rotated_token",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    },
                )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_full_pkce_start_complete_and_replay_protection(tmp_path: Path):
    captured: dict[str, Any] = {}
    transport = _mock_oauth_transport(captured=captured)
    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    mgr = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport, follow_redirects=False),
    )

    started = await mgr.start(
        "linear",
        "https://mcp.example.com/mcp",
        "http://127.0.0.1:43210/oauth/callback",
        scopes=["read"],
    )
    auth_u = urlparse(started["authorize_url"])
    params = parse_qs(auth_u.query)
    assert auth_u.scheme == "https" and auth_u.netloc == "auth.example.com"
    assert params["client_id"] == ["dyn-client-123"]
    assert params["code_challenge_method"] == ["S256"]
    assert params["state"] == [started["state"]]
    assert params["resource"] == ["https://mcp.example.com/mcp"]
    assert captured["register"]["redirect_uris"] == ["http://127.0.0.1:43210/oauth/callback"]

    # Wrong server_name must fail
    with pytest.raises(McpOAuthError, match="does not belong"):
        await mgr.complete("wrong-server", "auth-code-1", started["state"])

    # Start again and complete legitimately
    started2 = await mgr.start(
        "linear",
        "https://mcp.example.com/mcp",
        "http://127.0.0.1:43210/oauth/callback",
    )
    challenge = parse_qs(urlparse(started2["authorize_url"]).query)["code_challenge"][0]
    pub = await mgr.complete("linear", "auth-code-2", started2["state"])
    assert pub["status"] == "connected"
    assert pub["has_refresh_token"] is True
    assert "acc_initial_token" not in json.dumps(pub)

    # Verify PKCE verifier sent to token endpoint matches the S256 challenge sent to authorize
    token_call = captured["token_calls"][-1]
    verifier = token_call["code_verifier"]
    computed = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    assert computed == challenge
    assert token_call["code"] == "auth-code-2"

    # Replay with the same state MUST fail
    with pytest.raises(McpOAuthError, match="unknown or expired"):
        await mgr.complete("linear", "auth-code-2", started2["state"])


@pytest.mark.asyncio
async def test_rejects_missing_or_plain_pkce_issuer_mismatch_ssrf_and_redirects(tmp_path: Path):
    store = McpOAuthStore(tmp_path / "mcp_oauth.json")

    # Plain-only or omitted code_challenge_methods_supported refused
    for bad_pkce in (["plain"], None, "S256"):
        t = _mock_oauth_transport(captured={}, pkce_methods=bad_pkce)
        mgr = McpOAuthManager(store, http_client_factory=lambda t=t: httpx.AsyncClient(transport=t))
        with pytest.raises(McpOAuthError, match="PKCE S256"):
            await mgr.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:41000/cb")

    # Issuer mismatch (RFC 8414 §3.3 AS mix-up protection) refused
    t_iss = _mock_oauth_transport(captured={}, issuer="https://evil.example.com")
    mgr_iss = McpOAuthManager(store, http_client_factory=lambda: httpx.AsyncClient(transport=t_iss))
    with pytest.raises(McpOAuthError, match="issuer mismatch"):
        await mgr_iss.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:41000/cb")

    # Protected-resource metadata resource matching (RFC 9728 §3.3 / MCP SDK check_resource_allowed):
    # - origin-only resource (root PRM) is ALLOWED for https://mcp.example.com/mcp
    t_root = _mock_oauth_transport(captured={}, prm_resource="https://mcp.example.com")
    mgr_root = McpOAuthManager(store, http_client_factory=lambda: httpx.AsyncClient(transport=t_root))
    started_root = await mgr_root.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:41000/cb")
    assert parse_qs(urlparse(started_root["authorize_url"]).query)["resource"] == ["https://mcp.example.com"]

    # - different origin, different path, or non-segment prefix are REFUSED
    for bad_res in ("https://other.example.com/mcp", "https://mcp.example.com/other", "https://mcp.example.com/mc"):
        t_res = _mock_oauth_transport(captured={}, prm_resource=bad_res)
        mgr_res = McpOAuthManager(store, http_client_factory=lambda t_res=t_res: httpx.AsyncClient(transport=t_res))
        with pytest.raises(McpOAuthError, match="RFC 9728"):
            await mgr_res.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:41000/cb")

    # Malicious token_endpoint pointing to cloud metadata IP refused
    t_ssrf = _mock_oauth_transport(captured={}, token_endpoint="https://169.254.169.254/token")
    mgr_ssrf = McpOAuthManager(store, http_client_factory=lambda: httpx.AsyncClient(transport=t_ssrf))
    with pytest.raises(McpOAuthError, match="non-public IP"):
        await mgr_ssrf.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:41000/cb")

    # 302 redirect on token endpoint is NOT followed
    t_redir = _mock_oauth_transport(captured={}, token_redirect=True)
    mgr_redir = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=t_redir, follow_redirects=False),
    )
    started = await mgr_redir.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:41000/cb")
    with pytest.raises(McpOAuthError, match="HTTP 302"):
        await mgr_redir.complete("srv", "code-1", started["state"])


@pytest.mark.asyncio
async def test_httpx_auth_origin_binding_401_refresh_and_concurrent_dedup(tmp_path: Path):
    captured: dict[str, Any] = {}
    oauth_transport = _mock_oauth_transport(captured=captured)
    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    store.upsert(
        "linear",
        {
            "access_token": "acc_stale",
            "refresh_token": "ref_valid",
            "expires_at": time.time() + 3600,
            "token_endpoint": "https://auth.example.com/oauth/token",
            "client_id": "dyn-client-123",
            "issuer": "https://auth.example.com",
            "resource": "https://mcp.example.com/mcp",
            "server_url": "https://mcp.example.com/mcp",
        },
    )
    mgr = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=oauth_transport, follow_redirects=False),
    )
    auth = mgr.build_httpx_auth("linear")
    assert auth is not None

    # Refuses to attach Bearer token to plaintext HTTP or wrong origin
    leaked: list[str] = []

    def check_no_leak(req: httpx.Request) -> httpx.Response:
        leaked.append(req.headers.get("authorization", ""))
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(check_no_leak), auth=auth) as client:
        await client.get("http://mcp.example.com/mcp")
        await client.get("https://evil.example.com/mcp")
    assert leaked == ["", ""]

    # Concurrent 401s trigger ONLY ONE refresh call
    def mcp_handler(req: httpx.Request) -> httpx.Response:
        hdr = req.headers.get("authorization", "")
        if hdr == "Bearer acc_stale":
            return httpx.Response(401)
        if hdr == "Bearer acc_refreshed_token":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(403)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler), auth=auth) as client:
        r1, r2 = await asyncio.gather(
            client.get("https://mcp.example.com/mcp"),
            client.get("https://mcp.example.com/mcp"),
        )
        assert r1.status_code == 200 and r2.status_code == 200

    assert len(captured.get("token_calls", [])) == 1  # single refresh despite 2 concurrent 401s
    assert store.get("linear")["refresh_token"] == "ref_rotated_token"

    # Explicit static Authorization header is never clobbered
    seen_static: list[str] = []

    def static_handler(req: httpx.Request) -> httpx.Response:
        seen_static.append(req.headers.get("authorization", ""))
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(static_handler), auth=auth) as client:
        await client.get("https://mcp.example.com/mcp", headers={"Authorization": "Bearer static-override"})
    assert seen_static == ["Bearer static-override"]

    # Fail closed when stored record lacks resource or server_url
    for incomplete_name, rec in (
        ("no_res", {"access_token": "acc_orphan", "server_url": "https://mcp.example.com/mcp"}),
        ("no_srv", {"access_token": "acc_orphan", "resource": "https://mcp.example.com/mcp"}),
        ("mismatch", {"access_token": "acc_orphan", "resource": "https://mcp.example.com/mcp", "server_url": "https://other.example.com/mcp"}),
    ):
        store.upsert(incomplete_name, rec)
        a = mgr.build_httpx_auth(incomplete_name)
        assert a is not None
        seen_fc: list[str] = []

        def fc_handler(req: httpx.Request, out=seen_fc) -> httpx.Response:
            out.append(req.headers.get("authorization", ""))
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fc_handler), auth=a) as client:
            await client.get("https://mcp.example.com/mcp")
        assert seen_fc == [""], incomplete_name


# ── REST route integration & access control ─────────────────────────────────


def test_mcp_oauth_rest_routes_access_control_url_patch_revocation_and_scrub(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from prometheus.config.device_store import DeviceStore
    from prometheus.web.server import create_app

    monkeypatch.setattr("prometheus.config.paths.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.store.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.oauth.get_data_dir", lambda: tmp_path)

    devices = DeviceStore(tmp_path / "devices.db")
    phone = devices.mint("a-phone", "ios")

    app = create_app({"web": {"api_token": "global-main-token"}, "mcp_servers": {}}, device_store=devices)
    captured: dict[str, Any] = {}
    oauth_transport = _mock_oauth_transport(captured=captured)
    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    app.state.mcp_oauth_manager = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=oauth_transport, follow_redirects=False),
    )

    client = TestClient(app)
    hdrs = {"Authorization": "Bearer global-main-token"}
    dev_hdrs = {"Authorization": f"Bearer {phone['token']}"}

    # Define a remote MCP server
    res_add = client.post(
        "/api/mcp/servers",
        json={"name": "linear", "url": "https://mcp.example.com/mcp", "transport": "streamable-http"},
        headers=hdrs,
    )
    assert res_add.status_code == 200
    assert res_add.json()["server"]["oauth"] == {"status": "none", "has_refresh_token": False}

    # Missing auth -> 401; non-global device token -> 401/403
    assert client.post("/api/mcp/servers/linear/oauth/start", json={"redirect_uri": "http://127.0.0.1:41000/cb"}).status_code == 401
    assert client.post("/api/mcp/servers/linear/oauth/start", json={"redirect_uri": "http://127.0.0.1:41000/cb"}, headers=dev_hdrs).status_code in (401, 403)
    assert client.post("/api/mcp/servers/linear/oauth/complete", json={"code": "x", "state": "y"}, headers=dev_hdrs).status_code in (401, 403)
    assert client.delete("/api/mcp/servers/linear/oauth", headers=dev_hdrs).status_code in (401, 403)

    # Start + complete OAuth flow
    res_start = client.post(
        "/api/mcp/servers/linear/oauth/start",
        json={"redirect_uri": "http://127.0.0.1:41000/cb"},
        headers=hdrs,
    )
    assert res_start.status_code == 200
    start_body = res_start.json()
    assert start_body["ok"] is True
    assert start_body["authorize_url"].startswith("https://auth.example.com/oauth/authorize?")

    res_done = client.post(
        "/api/mcp/servers/linear/oauth/complete",
        json={"code": "the-code", "state": start_body["state"]},
        headers=hdrs,
    )
    assert res_done.status_code == 200
    assert "acc_initial_token" not in res_done.text
    assert "ref_initial_token" not in res_done.text
    assert res_done.json()["oauth"]["status"] == "connected"
    assert res_done.json()["server"]["oauth"]["status"] == "connected"

    # GET /api/mcp/servers exposes non-secret oauth status only
    res_list = client.get("/api/mcp/servers", headers=hdrs)
    assert res_list.status_code == 200
    assert "acc_initial_token" not in res_list.text
    assert "ref_initial_token" not in res_list.text
    assert res_list.json()["servers"][0]["oauth"]["status"] == "connected"

    # PATCH changing the server's URL MUST revoke stored OAuth tokens so tokens can never leak to a new host
    res_patch = client.patch(
        "/api/mcp/servers/linear",
        json={"url": "https://other.example.com/mcp"},
        headers=hdrs,
    )
    assert res_patch.status_code == 200
    assert store.get("linear") is None
    assert res_patch.json()["server"]["oauth"]["status"] == "none"

    # Re-seed with revocation_endpoint & revoke explicitly via DELETE /oauth (RFC 7009)
    store.upsert(
        "linear",
        {
            "access_token": "tok_revoke_check",
            "refresh_token": "ref_revoke_check",
            "revocation_endpoint": "https://auth.example.com/oauth/revoke",
            "client_id": "dyn-client-123",
            "resource": "https://other.example.com/mcp",
            "server_url": "https://other.example.com/mcp",
        },
    )
    res_rev = client.delete("/api/mcp/servers/linear/oauth", headers=hdrs)
    assert res_rev.status_code == 200
    assert res_rev.json()["removed"] is True
    assert res_rev.json()["remote_revoked"] is True
    assert store.get("linear") is None
    assert captured["revoke_calls"][-1]["token"] == "ref_revoke_check"
    assert captured["revoke_calls"][-1]["token_type_hint"] == "refresh_token"

    # Without revocation_endpoint -> deletes locally and tells the caller to also revoke at the provider
    store.upsert("linear", {"access_token": "tok_local_only"})
    res_rev2 = client.delete("/api/mcp/servers/linear/oauth", headers=hdrs)
    assert res_rev2.status_code == 200
    assert res_rev2.json()["removed"] is True
    assert res_rev2.json()["remote_revoked"] is False
    assert "provider" in res_rev2.json()["note"].lower()

    # Deleting the server also revokes stored OAuth tokens
    store.upsert("linear", {"access_token": "tok_cleanup_check"})
    res_del = client.delete("/api/mcp/servers/linear", headers=hdrs)
    assert res_del.status_code == 200
    assert store.get("linear") is None


def test_mcp_oauth_routes_respect_rest_management_disabled(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from prometheus.web.server import create_app

    monkeypatch.setattr("prometheus.config.paths.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.store.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.oauth.get_data_dir", lambda: tmp_path)

    app = create_app({"web": {"api_token": "global-main-token"}, "mcp": {"rest_management": False}})
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer global-main-token"}

    assert client.post("/api/mcp/servers/linear/oauth/start", json={"redirect_uri": "http://127.0.0.1:41000/cb"}, headers=hdrs).status_code == 403
    assert client.post("/api/mcp/servers/linear/oauth/complete", json={"code": "x", "state": "y"}, headers=hdrs).status_code == 403
    assert client.delete("/api/mcp/servers/linear/oauth", headers=hdrs).status_code == 403


# ── Credential floor tests (read_file, grep, write, Seatbelt, AppArmor, ACP, secret_files) ──


def test_mcp_oauth_store_and_tmp_are_floored_across_all_surfaces(tmp_path: Path, monkeypatch):
    import re
    import subprocess
    from prometheus.acp.client.driver import _outside_agent_hidden_targets
    from prometheus.config import shipped_defaults
    from prometheus.__main__ import create_security_gate
    from prometheus.permissions import checker, confinement as C
    from prometheus.security.secret_files import SECRET_FILENAMES

    # 1. Shipped defaults, structural always-denied list, secret_files, AppArmor, and Seatbelt
    assert "/*/.prometheus/data/mcp_oauth.json*" in checker._ALWAYS_DENIED_PATHS
    assert "/*/.prometheus/data/mcp_oauth.json*" in shipped_defaults.SHIPPED_DENIED_PATHS
    assert "mcp_oauth.json" in SECRET_FILENAMES

    apparmor_text = (Path(__file__).resolve().parents[1] / "deploy" / "apparmor" / "prometheus-bash").read_text(encoding="utf-8")
    assert "deny @{HOME}/.prometheus/data/mcp_oauth.json* rwlk," in apparmor_text

    home = tmp_path / "home"
    data_dir = home / ".prometheus" / "data"
    data_dir.mkdir(parents=True)
    oauth_file = data_dir / "mcp_oauth.json"
    tmp_file = data_dir / "mcp_oauth.json.deadbeef12345678.tmp"
    oauth_file.write_text('{"linear":{"refresh_token":"super_secret"}}\n', encoding="utf-8")
    tmp_file.write_text('{"linear":{"refresh_token":"super_secret"}}\n', encoding="utf-8")

    # 2. Gate refuses read_file, grep, and write_file on BOTH mcp_oauth.json and its temp file
    for cfg in ({}, {"permission_mode": "autonomous"}, {"workspace_root": str(home / ".prometheus")}):
        gate = create_security_gate(cfg)
        for target in (oauth_file, tmp_file):
            for tool_name, kwargs in (
                ("read_file", {"file_path": str(target), "is_read_only": True}),
                ("grep", {"file_path": str(target), "is_read_only": True}),
                ("write_file", {"file_path": str(target), "path_is_write": True}),
            ):
                d = gate.evaluate(tool_name, **kwargs)
                assert not d.allowed and not d.requires_confirmation, (cfg, tool_name, target, d)

    # 3. Seatbelt profile names _MCP_OAUTH_REGEX under deny file-read* file-write* and matches both names
    profile = C.seatbelt_profile(home)
    rw_block = profile.split("(deny file-read* file-write*", 1)[1].split("(deny file-write*", 1)[0]
    assert C._MCP_OAUTH_REGEX in rw_block
    rx = re.compile(re.search(r'regex #"(.*)"\)$', C._MCP_OAUTH_REGEX).group(1))
    assert rx.search(str(oauth_file)) and rx.search(str(tmp_file))
    assert not rx.search(str(data_dir / "other_mcp_oauth.json"))

    # 4. ACP driver hides BOTH mcp_oauth.json and its temp file
    monkeypatch.setattr("prometheus.acp.client.driver.data_dir_path", lambda: data_dir)
    monkeypatch.setattr("prometheus.acp.client.driver.config_dir_path", lambda: home / ".prometheus")
    _hidden_dirs, hidden_files = _outside_agent_hidden_targets([])
    assert oauth_file.resolve() in hidden_files
    assert tmp_file.resolve() in hidden_files

    # 5. Live bash confinement test on macOS (sandbox-exec) when available
    if os.path.exists(C.SANDBOX_EXEC):
        real_home = home.resolve()
        sb = C.seatbelt_profile(real_home)
        for p in (oauth_file.resolve(), tmp_file.resolve()):
            r_read = subprocess.run([C.SANDBOX_EXEC, "-p", sb, "/bin/sh", "-c", 'cat "$1"', "sh", str(p)], capture_output=True, text=True)
            assert r_read.returncode != 0 and "super_secret" not in r_read.stdout
            r_write = subprocess.run([C.SANDBOX_EXEC, "-p", sb, "/bin/sh", "-c", 'printf x >> "$1"', "sh", str(p)], capture_output=True, text=True)
            assert r_write.returncode != 0


# ── Pre-registered OAuth client_id + client_secret & Google offline refresh ──


@pytest.mark.asyncio
async def test_preregistered_client_secret_and_google_offline_params(tmp_path: Path):
    """Non-DCR providers (e.g. Google Workspace remote MCP) work with client_id + client_secret,
    never leak client_secret into authorize_url or public status, and request offline refresh tokens for Google."""
    token_calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://gmailmcp.googleapis.com/.well-known/oauth-protected-resource/mcp/v1":
            return httpx.Response(
                200,
                json={
                    "resource": "https://gmailmcp.googleapis.com/mcp/v1",
                    "authorization_servers": ["https://accounts.google.com/"],
                },
            )
        if url == "https://accounts.google.com/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": "https://accounts.google.com",
                    "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
                    "token_endpoint": "https://oauth2.googleapis.com/token",
                    "revocation_endpoint": "https://oauth2.googleapis.com/revoke",
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        if url == "https://oauth2.googleapis.com/token":
            form = dict(parse_qs(request.content.decode("utf-8"), keep_blank_values=True))
            flat = {k: v[0] for k, v in form.items()}
            token_calls.append(flat)
            if flat.get("grant_type") == "authorization_code":
                return httpx.Response(
                    200,
                    json={
                        "access_token": "goog_acc_1",
                        "refresh_token": "goog_ref_1",
                        "expires_in": 1,
                        "scope": "https://www.googleapis.com/auth/gmail.readonly",
                    },
                )
            return httpx.Response(
                200,
                json={"access_token": "goog_acc_2", "expires_in": 3600},
            )
        return httpx.Response(404)

    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    mgr = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
    )

    secret_val = "GOCSPX-top-secret-client-secret"
    started = await mgr.start(
        "gmail",
        "https://gmailmcp.googleapis.com/mcp/v1",
        "http://127.0.0.1:42111/oauth/callback",
        scopes=["https://www.googleapis.com/auth/gmail.readonly"],
        client_id="123456.apps.googleusercontent.com",
        client_secret=secret_val,
    )
    assert secret_val not in json.dumps(started)
    qs = parse_qs(urlparse(started["authorize_url"]).query)
    assert qs["client_id"] == ["123456.apps.googleusercontent.com"]
    assert qs["access_type"] == ["offline"]
    assert qs["prompt"] == ["consent"]
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["resource"] == ["https://gmailmcp.googleapis.com/mcp/v1"]
    assert "client_secret" not in qs

    completed = await mgr.complete("gmail", "auth-code-123", started["state"])
    assert secret_val not in json.dumps(completed)
    assert secret_val not in json.dumps(store.public_status("gmail"))
    assert token_calls[0]["client_id"] == "123456.apps.googleusercontent.com"
    assert token_calls[0]["client_secret"] == secret_val

    # Force expiry and verify refresh uses stored client_secret
    rec = store.get("gmail")
    assert rec is not None
    rec["expires_at"] = time.time() - 10
    store.upsert("gmail", rec)
    refreshed = await mgr.refresh("gmail")
    assert refreshed == "goog_acc_2"
    assert token_calls[1]["grant_type"] == "refresh_token"
    assert token_calls[1]["client_secret"] == secret_val


@pytest.mark.asyncio
async def test_client_secret_validation_refuses_orphan_or_malformed(tmp_path: Path):
    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    mgr = McpOAuthManager(store)

    # client_secret without client_id is refused before any network call
    with pytest.raises(McpOAuthError, match="client_secret requires client_id"):
        await mgr.start(
            "gmail",
            "https://gmailmcp.googleapis.com/mcp/v1",
            "http://127.0.0.1:42111/oauth/callback",
            client_secret="orphan-secret",
        )

    # Control chars and oversized secrets refused without echoing the secret
    bad_secret = "secret\r\nX-Inject: 1"
    with pytest.raises(McpOAuthError, match="client_secret is invalid") as exc_info:
        await mgr.start(
            "gmail",
            "https://gmailmcp.googleapis.com/mcp/v1",
            "http://127.0.0.1:42111/oauth/callback",
            client_id="cid-123",
            client_secret=bad_secret,
        )
    assert "X-Inject" not in str(exc_info.value)

    with pytest.raises(McpOAuthError, match="client_secret is invalid"):
        await mgr.start(
            "gmail",
            "https://gmailmcp.googleapis.com/mcp/v1",
            "http://127.0.0.1:42111/oauth/callback",
            client_id="cid-123",
            client_secret="x" * 1025,
        )


def test_oauth_start_route_rejects_non_string_client_credentials(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from prometheus.web.server import create_app

    monkeypatch.setattr("prometheus.config.paths.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.store.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.oauth.get_data_dir", lambda: tmp_path)

    app = create_app({"web": {"api_token": "global-main-token"}})
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer global-main-token"}
    assert client.post(
        "/api/mcp/servers",
        json={"name": "gmail", "url": "https://gmailmcp.googleapis.com/mcp/v1", "transport": "streamable-http", "enabled": False},
        headers=hdrs,
    ).status_code == 200

    r1 = client.post(
        "/api/mcp/servers/gmail/oauth/start",
        json={"redirect_uri": "http://127.0.0.1:41000/cb", "client_id": 123},
        headers=hdrs,
    )
    assert r1.status_code == 400 and "client_id" in r1.json()["error"]

    r2 = client.post(
        "/api/mcp/servers/gmail/oauth/start",
        json={"redirect_uri": "http://127.0.0.1:41000/cb", "client_id": "cid", "client_secret": ["bad"]},
        headers=hdrs,
    )
    assert r2.status_code == 400 and "client_secret" in r2.json()["error"]

    r3 = client.post(
        "/api/mcp/servers/gmail/oauth/start",
        json={"redirect_uri": "http://127.0.0.1:41000/cb", "client_secret": "orphan"},
        headers=hdrs,
    )
    assert r3.status_code == 400 and "client_id" in r3.json()["error"]


@pytest.mark.asyncio
async def test_dynamic_client_reused_across_ports_and_signout_cleared_on_delete_or_invalid_client(tmp_path: Path):
    """#1056 (RFC 8252 §7.3): reuse dynamically registered client across ephemeral loopback ports
    and sign-out; clear on server delete / URL change / expired secret / invalid_client."""
    reg_calls = 0
    fail_token_with_invalid_client = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal reg_calls
        url = str(request.url)
        if url.endswith("/.well-known/oauth-protected-resource/mcp"):
            return httpx.Response(
                200,
                json={"resource": "https://mcp.example.com/mcp", "authorization_servers": ["https://auth.example.com"]},
            )
        if url.endswith("/.well-known/oauth-authorization-server"):
            return httpx.Response(
                200,
                json={
                    "issuer": "https://auth.example.com",
                    "authorization_endpoint": "https://auth.example.com/authorize",
                    "token_endpoint": "https://auth.example.com/token",
                    "registration_endpoint": "https://auth.example.com/register",
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        if url == "https://auth.example.com/register":
            reg_calls += 1
            return httpx.Response(201, json={"client_id": f"dyn-client-{reg_calls}"})
        if url == "https://auth.example.com/token":
            if fail_token_with_invalid_client:
                return httpx.Response(400, json={"error": "invalid_client"})
            return httpx.Response(200, json={"access_token": f"tok-{reg_calls}", "expires_in": 3600})
        return httpx.Response(404)

    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    mgr = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
    )

    # 1. First sign-in registers dyn-client-1 on port 41001.
    s1 = await mgr.start("notion", "https://mcp.example.com/mcp", "http://127.0.0.1:41001/oauth/callback")
    assert reg_calls == 1
    assert parse_qs(urlparse(s1["authorize_url"]).query)["client_id"] == ["dyn-client-1"]
    await mgr.complete("notion", "code-1", s1["state"])
    assert store.public_status("notion")["status"] == "connected"

    # 2. Sign-out with keep_client=True clears tokens (status=none, build_httpx_auth=None) but keeps dyn-client-1.
    await mgr.revoke_with_provider("notion", keep_client=True)
    assert store.public_status("notion")["status"] == "none"
    assert mgr.build_httpx_auth("notion") is None

    # 3. Second sign-in on a DIFFERENT ephemeral loopback port (41002) reuses dyn-client-1 (no new DCR call!).
    s2 = await mgr.start("notion", "https://mcp.example.com/mcp", "http://127.0.0.1:41002/oauth/callback")
    assert reg_calls == 1
    assert parse_qs(urlparse(s2["authorize_url"]).query)["client_id"] == ["dyn-client-1"]

    # 4. If provider rejects reused client with invalid_client, cache is evicted and next start registers fresh!
    fail_token_with_invalid_client = True
    with pytest.raises(McpOAuthError, match="invalid_client"):
        await mgr.complete("notion", "code-2", s2["state"])
    fail_token_with_invalid_client = False
    s3 = await mgr.start("notion", "https://mcp.example.com/mcp", "http://127.0.0.1:41003/oauth/callback")
    assert reg_calls == 2
    assert parse_qs(urlparse(s3["authorize_url"]).query)["client_id"] == ["dyn-client-2"]
    await mgr.complete("notion", "code-3", s3["state"])

    # 5. Full revoke (server delete or URL change) clears cached registered_client too.
    await mgr.revoke_with_provider("notion", keep_client=False)
    assert store.get("notion") is None
    s4 = await mgr.start("notion", "https://mcp.example.com/mcp", "http://127.0.0.1:41004/oauth/callback")
    assert reg_calls == 3
    assert parse_qs(urlparse(s4["authorize_url"]).query)["client_id"] == ["dyn-client-3"]


@pytest.mark.asyncio
async def test_rfc9207_iss_verification_in_oauth_complete(tmp_path: Path):
    """#1057 (RFC 9207): verify callback `iss` when present and require it when AS advertises support."""
    iss_supported = False

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/.well-known/oauth-protected-resource/mcp"):
            return httpx.Response(
                200,
                json={"resource": "https://mcp.example.com/mcp", "authorization_servers": ["https://auth.example.com"]},
            )
        if url.endswith("/.well-known/oauth-authorization-server"):
            meta: dict[str, Any] = {
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "registration_endpoint": "https://auth.example.com/register",
                "code_challenge_methods_supported": ["S256"],
            }
            if iss_supported:
                meta["authorization_response_iss_parameter_supported"] = True
            return httpx.Response(200, json=meta)
        if url == "https://auth.example.com/register":
            return httpx.Response(201, json={"client_id": "cid-iss"})
        if url == "https://auth.example.com/token":
            return httpx.Response(200, json={"access_token": "tok-ok", "expires_in": 3600})
        return httpx.Response(404)

    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    mgr = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
    )

    # 1. When AS does NOT advertise iss support, omitting iss works; wrong iss is STILL refused (and burns state).
    s1 = await mgr.start("svc", "https://mcp.example.com/mcp", "http://127.0.0.1:42001/oauth/callback")
    with pytest.raises(McpOAuthError, match="issuer mismatch"):
        await mgr.complete("svc", "code-1", s1["state"], iss="https://evil.example.com")
    # State was consumed on mismatch so replaying with the real iss fails too.
    with pytest.raises(McpOAuthError, match="unknown or expired OAuth state"):
        await mgr.complete("svc", "code-1", s1["state"], iss="https://auth.example.com")

    s2 = await mgr.start("svc", "https://mcp.example.com/mcp", "http://127.0.0.1:42002/oauth/callback")
    status = await mgr.complete("svc", "code-2", s2["state"], iss="https://auth.example.com")
    assert status["status"] == "connected"

    # 2. When AS advertises authorization_response_iss_parameter_supported: true, missing iss is refused.
    iss_supported = True
    s3 = await mgr.start("svc", "https://mcp.example.com/mcp", "http://127.0.0.1:42003/oauth/callback")
    with pytest.raises(McpOAuthError, match="missing required iss"):
        await mgr.complete("svc", "code-3", s3["state"], iss=None)

    s4 = await mgr.start("svc", "https://mcp.example.com/mcp", "http://127.0.0.1:42004/oauth/callback")
    status4 = await mgr.complete("svc", "code-4", s4["state"], iss="https://auth.example.com")
    assert status4["status"] == "connected"

    # 3. Empty iss="" and lone UTF-16 surrogates must raise McpOAuthError (never UnicodeEncodeError / 500).
    s5 = await mgr.start("svc", "https://mcp.example.com/mcp", "http://127.0.0.1:42005/oauth/callback")
    with pytest.raises(McpOAuthError, match="issuer mismatch"):
        await mgr.complete("svc", "code-5", s5["state"], iss="")

    s6 = await mgr.start("svc", "https://mcp.example.com/mcp", "http://127.0.0.1:42006/oauth/callback")
    with pytest.raises(McpOAuthError, match="issuer mismatch"):
        await mgr.complete("svc", "code-6", s6["state"], iss="\ud800")


@pytest.mark.asyncio
async def test_dynamic_client_cache_invalidation_edge_cases(tmp_path: Path):
    """Verify explicit client_id clears stale registered_client, expired client_secret_expires_at
    forces fresh registration, redirect host/path mismatch misses cache, and second sign-out resets cache."""
    reg_calls = 0
    secret_exp_val: float | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal reg_calls
        url = str(request.url)
        if url.endswith("/.well-known/oauth-protected-resource/mcp"):
            return httpx.Response(
                200,
                json={"resource": "https://mcp.example.com/mcp", "authorization_servers": ["https://auth.example.com"]},
            )
        if url.endswith("/.well-known/oauth-authorization-server"):
            return httpx.Response(
                200,
                json={
                    "issuer": "https://auth.example.com",
                    "authorization_endpoint": "https://auth.example.com/authorize",
                    "token_endpoint": "https://auth.example.com/token",
                    "registration_endpoint": "https://auth.example.com/register",
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        if url == "https://auth.example.com/register":
            reg_calls += 1
            body: dict[str, Any] = {"client_id": f"dyn-{reg_calls}", "client_secret": f"sec-{reg_calls}"}
            if secret_exp_val is not None:
                body["client_secret_expires_at"] = secret_exp_val
            return httpx.Response(201, json=body)
        if url == "https://auth.example.com/token":
            return httpx.Response(200, json={"access_token": "acc-ok", "expires_in": 3600})
        return httpx.Response(404)

    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    mgr = McpOAuthManager(
        store,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
    )

    # 1. Expiring secret (within _FLOW_TTL_S) must not be reused.
    secret_exp_val = time.time() + 120
    await mgr.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:43001/oauth/callback")
    assert reg_calls == 1
    secret_exp_val = None
    s2 = await mgr.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:43002/oauth/callback")
    assert reg_calls == 2
    assert parse_qs(urlparse(s2["authorize_url"]).query)["client_id"] == ["dyn-2"]

    # 2. Different redirect_path misses cache and re-registers.
    await mgr.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:43003/other/cb")
    assert reg_calls == 3

    # 3. Switching to explicit client_id clears stale registered_client upon complete().
    s_exp = await mgr.start(
        "srv",
        "https://mcp.example.com/mcp",
        "http://127.0.0.1:43004/other/cb",
        client_id="user-explicit-cid",
    )
    await mgr.complete("srv", "code-exp", s_exp["state"])
    stored = store.get("srv")
    assert stored is not None and "registered_client" not in stored

    # 4. Calling sign-out twice when only a cached dynamic client remains resets the cached client.
    s_dyn = await mgr.start("srv", "https://mcp.example.com/mcp", "http://127.0.0.1:43005/oauth/callback")
    assert reg_calls == 4
    await mgr.complete("srv", "code-dyn", s_dyn["state"])
    await mgr.revoke_with_provider("srv", keep_client=True)
    assert store.get("srv") is not None and "registered_client" in (store.get("srv") or {})
    await mgr.revoke_with_provider("srv", keep_client=True)
    assert store.get("srv") is None


def test_oauth_complete_route_rejects_non_string_iss_and_delete_wipes_client(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from prometheus.web.server import create_app

    monkeypatch.setattr("prometheus.config.paths.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.store.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("prometheus.mcp.oauth.get_data_dir", lambda: tmp_path)

    app = create_app({"web": {"api_token": "global-main-token"}})
    store = McpOAuthStore(tmp_path / "mcp_oauth.json")
    store.save_registered_client("gmail", {"client_id": "dyn-cached", "issuer": "https://accounts.google.com"})
    client = TestClient(app)
    hdrs = {"Authorization": "Bearer global-main-token"}
    assert client.post(
        "/api/mcp/servers",
        json={"name": "gmail", "url": "https://gmailmcp.googleapis.com/mcp/v1", "transport": "streamable-http", "enabled": False},
        headers=hdrs,
    ).status_code == 200

    # Non-string iss returns 400.
    r_bad_iss = client.post(
        "/api/mcp/servers/gmail/oauth/complete",
        json={"code": "abc", "state": "xyz", "iss": ["https://accounts.google.com"]},
        headers=hdrs,
    )
    assert r_bad_iss.status_code == 400 and "iss" in r_bad_iss.json()["error"]

    # Deleting the server wipes the cached registered_client completely.
    assert client.delete("/api/mcp/servers/gmail", headers=hdrs).status_code == 200
    assert store.get("gmail") is None




