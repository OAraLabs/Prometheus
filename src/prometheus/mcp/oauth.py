"""MCP OAuth 2.1 + PKCE + Auto-Refresh — write-only token store and flow manager.

Implements the MCP Authorization specification (RFC 9728 Protected Resource Metadata,
RFC 8414 / OIDC Authorization Server Metadata, RFC 7591 Dynamic Client Registration,
RFC 7636 PKCE S256, RFC 8252 loopback redirect URIs, RFC 8707 resource indicator)
with a decoupled two-phase start/complete flow so both local and remote clients
(Beacon Desktop over Tailscale, CLI, iOS) can sign in through a browser without
ever holding or seeing the server's OAuth tokens.

Security invariants:
- Tokens (`access_token`, `refresh_token`, `client_secret`) live strictly on disk
  in ``~/.prometheus/data/mcp_oauth.json`` (0o600, O_NOFOLLOW + unique temp file
  + fchmod + fsync + atomic replace, serialized by a store-wide lock) and are
  NEVER returned by any API endpoint or written to logs/audit trails.
- Every outbound OAuth URL (server, metadata, registration, token, authorize) is
  validated to be HTTPS with no embedded credentials, no fragments, no backslashes,
  valid port, and no private, loopback, link-local, metadata, CGNAT, NAT64, 6to4,
  or Teredo IP targets.
- Outbound OAuth HTTP connections use an SSRF-safe `httpcore.AsyncNetworkBackend`
  that performs async `loop.getaddrinfo()`, validates every returned IP, and opens
  the TCP socket directly to the validated IP (eliminating DNS-rebinding TOCTOU
  while preserving TLS SNI), with redirects disabled (`follow_redirects=False`)
  and bounded streamed response reading.
- `redirect_uri` is restricted strictly to loopback HTTP (`127.0.0.1`, `[::1]`, or
  `localhost`) on an explicit unprivileged port (1024..65535).
- PKCE S256 is mandatory (`code_challenge_methods_supported` must list `"S256"`),
  and `as_meta["issuer"]` is verified per RFC 8414 §3.3 against the discovered
  authorization server identifier to prevent AS mix-up.
- Pending PKCE flows are bounded in memory, expire after 10 minutes, use
  256-bit `state` verified with `hmac.compare_digest`, and are consumed before
  the token exchange (strictly single-use).
- `_McpOAuthHttpxAuth` only attaches OAuth Bearer tokens to HTTPS requests whose
  origin matches the stored `resource` origin, never clobbers explicit static
  `Authorization` headers, and deduplicates concurrent 401 refreshes.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import ssl
import threading
import time
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import httpcore
import httpx

from prometheus.config.paths import get_data_dir

logger = logging.getLogger(__name__)

_OAUTH_STORE_FILENAME = "mcp_oauth.json"
_FLOW_TTL_S = 600.0
_MAX_PENDING_FLOWS = 32
_REFRESH_SKEW_S = 60.0
_HTTP_TIMEOUT_S = 20.0
_MAX_RESPONSE_BYTES = 256 * 1024

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_NAT64_WELL_KNOWN_NET = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_NET = ipaddress.ip_network("64:ff9b:1::/48")
_WWW_AUTH_PARAM_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*"([^"]*)"')
_FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")


class McpOAuthError(RuntimeError):
    """Client-facing OAuth failure (never carries tokens or secrets)."""


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse standard IPv4/IPv6 literals AND legacy POSIX IPv4 shorthands (decimal, hex, octal, 127.1)."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Reject non-public, loopback, private, link-local, metadata, CGNAT, NAT64, 6to4, and Teredo IPs."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return _is_forbidden_ip(ip_obj.ipv4_mapped)
        if ip_obj.sixtofour is not None:
            return _is_forbidden_ip(ip_obj.sixtofour)
        if ip_obj.teredo is not None:
            server_ip, client_ip = ip_obj.teredo
            return _is_forbidden_ip(server_ip) or _is_forbidden_ip(client_ip)
        if ip_obj in _NAT64_WELL_KNOWN_NET or ip_obj in _NAT64_LOCAL_NET:
            return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _origin_tuple(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    port = parsed.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _resource_matches_server(server_url: str, prm_resource: str) -> bool:
    """RFC 9728 §3.3 / MCP SDK check_resource_allowed semantics.

    Returns True iff ``prm_resource`` shares the exact same origin as ``server_url``
    and ``server_url``'s path starts with ``prm_resource``'s path at a segment boundary
    (so a root PRM advertising the bare origin matches ``https://host/mcp``, while
    ``https://host/mc`` or ``https://host/other`` or another origin is refused).
    """
    if _origin_tuple(server_url) != _origin_tuple(prm_resource):
        return False
    srv_path = urlparse(server_url).path or "/"
    prm_path = urlparse(prm_resource).path or "/"
    if not srv_path.endswith("/"):
        srv_path += "/"
    if not prm_path.endswith("/"):
        prm_path += "/"
    return srv_path.startswith(prm_path)


def validate_oauth_url(
    url: str,
    *,
    label: str = "OAuth URL",
    resolve_dns: bool = False,
) -> str:
    """Validate an HTTPS OAuth endpoint URL against SSRF and parser-differential smuggling.

    Note: outbound connections additionally enforce connect-time async DNS validation
    inside ``_SsrfSafeNetworkBackend`` so there is no DNS-rebinding TOCTOU window.
    """
    if not isinstance(url, str) or not url or len(url) > 2048:
        raise McpOAuthError(f"{label} must be a non-empty HTTPS URL")
    if _has_control_chars(url) or any(c.isspace() for c in url) or "\\" in url:
        raise McpOAuthError(f"{label} contains spaces, backslashes, or control characters")
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise McpOAuthError(f"{label} must use https://")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise McpOAuthError(f"{label} must not embed credentials")
    if parsed.fragment:
        raise McpOAuthError(f"{label} must not contain a URL fragment")
    try:
        port = parsed.port
    except ValueError:
        raise McpOAuthError(f"{label} has an invalid port") from None
    if port is not None and not (1 <= port <= 65535):
        raise McpOAuthError(f"{label} has an invalid port")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise McpOAuthError(f"{label} has no hostname")
    if host == "localhost" or any(host.endswith(suf) for suf in _FORBIDDEN_HOST_SUFFIXES):
        raise McpOAuthError(f"{label} host {host!r} is not allowed for OAuth")

    ip_obj = _parse_ip_literal(host)

    if ip_obj is not None:
        if _is_forbidden_ip(ip_obj):
            raise McpOAuthError(f"{label} resolves to a non-public IP address")
        return url

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise McpOAuthError(f"could not resolve {label} host {host!r}: {exc}") from None
        if not infos:
            raise McpOAuthError(f"could not resolve {label} host {host!r}")
        for _fam, _type, _proto, _canon, sockaddr in infos:
            try:
                resolved_ip = ipaddress.ip_address(sockaddr[0])
            except ValueError:
                raise McpOAuthError(f"{label} resolved to invalid address") from None
            if _is_forbidden_ip(resolved_ip):
                raise McpOAuthError(f"{label} resolves to a non-public IP address")
    return url


def validate_redirect_uri(uri: str) -> str:
    """Restrict OAuth callback redirect URIs strictly to RFC 8252 loopback HTTP."""
    if not isinstance(uri, str) or not uri or len(uri) > 512:
        raise McpOAuthError("redirect_uri must be a loopback http:// URL")
    if _has_control_chars(uri) or any(c.isspace() for c in uri) or "\\" in uri:
        raise McpOAuthError("redirect_uri contains spaces, backslashes, or control characters")
    parsed = urlparse(uri)
    if parsed.scheme != "http":
        raise McpOAuthError("redirect_uri must use loopback http:// (RFC 8252)")
    if parsed.username or parsed.password or "@" in parsed.netloc or parsed.fragment:
        raise McpOAuthError("redirect_uri must not include credentials or a fragment")
    host = (parsed.hostname or "").strip().lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise McpOAuthError("redirect_uri host must be 127.0.0.1, [::1], or localhost")
    try:
        port = parsed.port
    except ValueError:
        raise McpOAuthError("redirect_uri port is invalid") from None
    if port is None or port < 1024 or port > 65535:
        raise McpOAuthError("redirect_uri must specify an explicit port between 1024 and 65535")
    if not parsed.path or not parsed.path.startswith("/"):
        raise McpOAuthError("redirect_uri must include a callback path (e.g. /oauth/callback)")
    return uri


def _validate_client_id(value: str, label: str = "client_id") -> str:
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 256 or _has_control_chars(cleaned) or any(c.isspace() for c in cleaned):
        raise McpOAuthError(f"{label} must be a non-empty string without spaces or control characters")
    return cleaned


def _sanitize_scope(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 1024 or _has_control_chars(cleaned):
        return None
    return cleaned


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _parse_www_authenticate_resource_metadata(header_value: str) -> str | None:
    if not header_value:
        return None
    for match in _WWW_AUTH_PARAM_RE.finditer(header_value):
        if match.group(1).lower() == "resource_metadata":
            return match.group(2)
    return None


async def _read_json_bounded(resp: httpx.Response, label: str) -> dict[str, Any]:
    """Stream response bytes up to ``_MAX_RESPONSE_BYTES`` to avoid unbounded memory reads."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        total += len(chunk)
        if total > _MAX_RESPONSE_BYTES:
            raise McpOAuthError(f"{label} response exceeded {_MAX_RESPONSE_BYTES} bytes")
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise McpOAuthError(f"{label} did not return valid JSON") from None
    if not isinstance(data, dict):
        raise McpOAuthError(f"{label} must be a JSON object")
    return data


# ── TOCTOU-free SSRF-safe async network backend ─────────────────────────────


_HTTPCORE_EXC_MAP: tuple[tuple[type[BaseException], type[httpx.HTTPError]], ...] = (
    (httpcore.ConnectTimeout, httpx.ConnectTimeout),
    (httpcore.ReadTimeout, httpx.ReadTimeout),
    (httpcore.WriteTimeout, httpx.WriteTimeout),
    (httpcore.PoolTimeout, httpx.PoolTimeout),
    (httpcore.TimeoutException, httpx.TimeoutException),
    (httpcore.ConnectError, httpx.ConnectError),
    (httpcore.ReadError, httpx.ReadError),
    (httpcore.WriteError, httpx.WriteError),
    (httpcore.NetworkError, httpx.NetworkError),
    (httpcore.RemoteProtocolError, httpx.RemoteProtocolError),
    (httpcore.LocalProtocolError, httpx.LocalProtocolError),
    (httpcore.ProtocolError, httpx.ProtocolError),
    (httpcore.UnsupportedProtocol, httpx.UnsupportedProtocol),
)


@contextlib.contextmanager
def _map_httpcore_exceptions():
    try:
        yield
    except Exception as exc:
        for src_cls, dst_cls in _HTTPCORE_EXC_MAP:
            if isinstance(exc, src_cls):
                raise dst_cls(str(exc)) from exc
        raise


class _SsrfSafeNetworkBackend(httpcore.AsyncNetworkBackend):
    """Connect-time async DNS validator that connects directly to the validated IP.

    Eliminates DNS-rebinding TOCTOU and avoids blocking the asyncio event loop:
    ``httpcore`` passes the original hostname to ``start_tls(..., server_hostname=host)``
    while the TCP connection itself is opened to the already-validated IP literal.
    """

    def __init__(self) -> None:
        self._inner = httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        norm = host.strip().lstrip("[").rstrip("]").lower().rstrip(".")
        if not norm or norm == "localhost" or any(norm.endswith(s) for s in _FORBIDDEN_HOST_SUFFIXES):
            raise httpcore.ConnectError(f"OAuth connection to host {host!r} is forbidden")

        literal_ip = _parse_ip_literal(norm)

        if literal_ip is not None:
            if _is_forbidden_ip(literal_ip):
                raise httpcore.ConnectError("OAuth target is a non-public IP address")
            target_ip = str(literal_ip)
        else:
            loop = asyncio.get_running_loop()
            try:
                infos = await loop.getaddrinfo(norm, port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise httpcore.ConnectError(f"DNS lookup failed for {host!r}: {exc}") from None
            if not infos:
                raise httpcore.ConnectError(f"DNS lookup returned no addresses for {host!r}")
            validated: list[str] = []
            for _fam, _type, _proto, _canon, sockaddr in infos:
                try:
                    resolved = ipaddress.ip_address(sockaddr[0])
                except ValueError:
                    raise httpcore.ConnectError("DNS lookup returned an invalid IP address") from None
                if _is_forbidden_ip(resolved):
                    raise httpcore.ConnectError("OAuth target resolves to a non-public IP address")
                validated.append(str(resolved))
            target_ip = validated[0]

        return await self._inner.connect_tcp(
            target_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: Any = None
    ) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("Unix sockets are forbidden for OAuth connections")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _SsrfSafeAsyncTransport(httpx.AsyncBaseTransport):
    """httpx AsyncBaseTransport backed by ``_SsrfSafeNetworkBackend`` with no env proxies."""

    def __init__(self) -> None:
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl.create_default_context(),
            network_backend=_SsrfSafeNetworkBackend(),
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme != "https":
            raise httpx.ConnectError("OAuth transport permits https:// requests only")
        req = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        with _map_httpcore_exceptions():
            resp = await self._pool.handle_async_request(req)
        return httpx.Response(
            status_code=resp.status,
            headers=resp.headers,
            stream=_HttpcoreResponseStream(resp.stream),
            extensions=resp.extensions,
        )

    async def aclose(self) -> None:
        await self._pool.aclose()


class _HttpcoreResponseStream(httpx.AsyncByteStream):
    def __init__(self, stream: Any) -> None:
        self._stream = stream

    async def __aiter__(self):
        with _map_httpcore_exceptions():
            async for chunk in self._stream:
                yield chunk

    async def aclose(self) -> None:
        with _map_httpcore_exceptions():
            await self._stream.aclose()


# ── Write-only OAuth token store (0600, O_NOFOLLOW, store-wide lock) ────────


class McpOAuthStore:
    """Daemon-owned 0600 store for per-server MCP OAuth tokens and client metadata."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (get_data_dir() / _OAUTH_STORE_FILENAME)
        self._lock = threading.Lock()

    def _load_unlocked(self) -> dict[str, dict[str, Any]]:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self._path, flags)
        except FileNotFoundError:
            return {}
        except OSError:
            logger.warning("McpOAuthStore: %s unreadable — treating as empty", self._path)
            return {}
        try:
            with os.fdopen(fd, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            logger.warning("McpOAuthStore: %s unreadable — treating as empty", self._path)
            return {}

    def _save_unlocked(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Prefix with the store filename (no leading dot) so every `mcp_oauth.json*` floor rule covers it.
        tmp = self._path.with_name(f"{self._path.name}.{secrets.token_hex(8)}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                os.fchmod(fh.fileno(), 0o600)
                json.dump(data, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def get(self, server_name: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._load_unlocked().get(server_name)
            return dict(rec) if isinstance(rec, dict) else None

    def upsert(self, server_name: str, record: dict[str, Any]) -> None:
        with self._lock:
            all_records = self._load_unlocked()
            all_records[server_name] = dict(record)
            self._save_unlocked(all_records)

    def delete(self, server_name: str) -> bool:
        with self._lock:
            all_records = self._load_unlocked()
            if server_name not in all_records:
                return False
            del all_records[server_name]
            self._save_unlocked(all_records)
            return True

    def public_status(self, server_name: str, *, now: float | None = None) -> dict[str, Any]:
        """Non-secret OAuth status safe to include in GET /api/mcp/servers."""
        rec = self.get(server_name)
        if not rec or not rec.get("access_token"):
            return {"status": "none", "has_refresh_token": False}
        t = time.time() if now is None else now
        expires_at = rec.get("expires_at")
        expired = isinstance(expires_at, (int, float)) and expires_at <= t
        has_refresh = bool(rec.get("refresh_token"))
        status = "expired" if (expired and not has_refresh) else "connected"
        out: dict[str, Any] = {
            "status": status,
            "has_refresh_token": has_refresh,
        }
        if isinstance(expires_at, (int, float)):
            out["expires_at"] = int(expires_at)
        scope = _sanitize_scope(rec.get("scope"))
        if scope:
            out["scope"] = scope
        if isinstance(rec.get("issuer"), str) and rec["issuer"]:
            out["issuer"] = rec["issuer"]
        return out


# ── Pending PKCE flow & OAuth 2.1 manager ───────────────────────────────────


@dataclass
class _PendingFlow:
    server_name: str
    server_url: str
    state: str
    redirect_uri: str
    code_verifier: str
    token_endpoint: str
    revocation_endpoint: str | None
    client_id: str
    client_secret: str | None
    issuer: str
    resource: str
    scope: str | None
    created_at: float
    expires_at: float


class McpOAuthManager:
    """Two-phase OAuth 2.1 + PKCE manager for remote MCP servers."""

    def __init__(
        self,
        store: McpOAuthStore,
        *,
        http_client_factory: Any | None = None,
    ) -> None:
        self._store = store
        self._http_client_factory = http_client_factory
        self._pending: dict[str, _PendingFlow] = {}
        self._refresh_locks: dict[str, asyncio.Lock] = {}

    @property
    def store(self) -> McpOAuthStore:
        return self._store

    def _client(self) -> httpx.AsyncClient:
        if self._http_client_factory is not None:
            return self._http_client_factory()
        return httpx.AsyncClient(
            transport=_SsrfSafeAsyncTransport(),
            timeout=httpx.Timeout(_HTTP_TIMEOUT_S),
            follow_redirects=False,
            trust_env=False,
            headers={"Accept": "application/json", "User-Agent": "Prometheus-MCP/1.0"},
        )

    def _lock_for(self, server_name: str) -> asyncio.Lock:
        lock = self._refresh_locks.get(server_name)
        if lock is None:
            lock = asyncio.Lock()
            self._refresh_locks[server_name] = lock
        return lock

    def cancel_pending(self, server_name: str) -> int:
        """Drop any in-flight PKCE states for ``server_name``."""
        stale = [st for st, fl in self._pending.items() if fl.server_name == server_name]
        for st in stale:
            self._pending.pop(st, None)
        return len(stale)

    def revoke(self, server_name: str) -> bool:
        """Clear both pending PKCE flows and stored OAuth tokens for ``server_name``."""
        self.cancel_pending(server_name)
        return self._store.delete(server_name)

    def _prune_pending(self, now: float) -> None:
        expired = [st for st, fl in self._pending.items() if fl.expires_at <= now]
        for st in expired:
            self._pending.pop(st, None)
        if len(self._pending) >= _MAX_PENDING_FLOWS:
            oldest = sorted(self._pending.items(), key=lambda kv: kv[1].created_at)
            for st, _fl in oldest[: len(self._pending) - _MAX_PENDING_FLOWS + 1]:
                self._pending.pop(st, None)

    async def _get_json(self, client: httpx.AsyncClient, url: str, label: str) -> dict[str, Any] | None:
        validate_oauth_url(url, label=label)
        try:
            async with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    return None
                return await _read_json_bounded(resp, label)
        except (httpx.HTTPError, McpOAuthError):
            return None

    async def _discover_metadata(
        self,
        client: httpx.AsyncClient,
        server_url: str,
    ) -> tuple[dict[str, Any], str, str, str | None]:
        """Discover RFC 9728 Protected Resource Metadata + RFC 8414 Auth Server Metadata.

        Returns ``(auth_server_metadata, resource_indicator, issuer, revocation_endpoint)``.
        """
        parsed = urlparse(server_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        path = parsed.path.rstrip("/")

        # 1. Headers-only probe for WWW-Authenticate resource_metadata hint (RFC 9728 §5.1)
        prm_candidates: list[str] = []
        try:
            async with client.stream(
                "GET", server_url, headers={"Accept": "application/json, text/event-stream"}
            ) as probe:
                hint = _parse_www_authenticate_resource_metadata(probe.headers.get("www-authenticate", ""))
                if hint:
                    prm_candidates.append(validate_oauth_url(hint, label="resource_metadata URL"))
        except (httpx.HTTPError, McpOAuthError):
            pass

        if path:
            prm_candidates.append(f"{origin}/.well-known/oauth-protected-resource{path}")
        prm_candidates.append(f"{origin}/.well-known/oauth-protected-resource")

        auth_server_url: str | None = None
        resource: str = server_url
        seen_prm: set[str] = set()
        for prm_url in prm_candidates:
            if prm_url in seen_prm:
                continue
            seen_prm.add(prm_url)
            prm = await self._get_json(client, prm_url, "protected resource metadata")
            if prm is None:
                continue
            # RFC 9728 §3.3 / MCP SDK check_resource_allowed: if protected-resource metadata declares
            # `resource`, it MUST share the server's origin and be a segment-boundary prefix of the server URL.
            if "resource" in prm:
                raw_res = prm.get("resource")
                if not isinstance(raw_res, str) or not raw_res:
                    raise McpOAuthError("protected resource metadata has an invalid resource value (RFC 9728 §3.3)")
                validated_res = validate_oauth_url(raw_res, label="resource indicator")
                if not _resource_matches_server(server_url, validated_res):
                    raise McpOAuthError("protected resource metadata resource does not match MCP server URL (RFC 9728 §3.3)")
                resource = validated_res
            servers = prm.get("authorization_servers")
            if isinstance(servers, list) and servers and isinstance(servers[0], str):
                auth_server_url = validate_oauth_url(servers[0], label="authorization server URL")
                break

        # 2. Discover Authorization Server Metadata (RFC 8414 / OIDC fallback)
        base_as = auth_server_url or origin
        as_parsed = urlparse(base_as)
        as_origin = f"{as_parsed.scheme}://{as_parsed.netloc}"
        as_path = as_parsed.path.rstrip("/")
        expected_issuer = f"{as_origin}{as_path}".rstrip("/")

        as_candidates: list[str] = []
        if as_path:
            as_candidates.append(f"{as_origin}/.well-known/oauth-authorization-server{as_path}")
            as_candidates.append(f"{as_origin}/.well-known/openid-configuration{as_path}")
            as_candidates.append(f"{as_origin}{as_path}/.well-known/openid-configuration")
        as_candidates.append(f"{as_origin}/.well-known/oauth-authorization-server")
        as_candidates.append(f"{as_origin}/.well-known/openid-configuration")

        as_meta: dict[str, Any] | None = None
        seen_as: set[str] = set()
        for meta_url in as_candidates:
            if meta_url in seen_as:
                continue
            seen_as.add(meta_url)
            cand = await self._get_json(client, meta_url, "authorization server metadata")
            if cand is None:
                continue
            if isinstance(cand.get("authorization_endpoint"), str) and isinstance(cand.get("token_endpoint"), str):
                as_meta = cand
                break

        if as_meta is None:
            raise McpOAuthError(
                "this MCP server does not advertise OAuth 2.1 metadata; sign in with an API key or bearer token instead"
            )

        validate_oauth_url(as_meta["authorization_endpoint"], label="authorization_endpoint")
        validate_oauth_url(as_meta["token_endpoint"], label="token_endpoint")

        revocation_endpoint: str | None = None
        raw_rev = as_meta.get("revocation_endpoint")
        if isinstance(raw_rev, str) and raw_rev.strip():
            revocation_endpoint = validate_oauth_url(raw_rev.strip(), label="revocation_endpoint")

        # RFC 8414 §3.3: verify issuer is a valid HTTPS URL matching the discovered AS identifier.
        raw_issuer = as_meta.get("issuer")
        if not isinstance(raw_issuer, str) or not raw_issuer:
            raise McpOAuthError("authorization server metadata is missing a valid issuer")
        issuer = validate_oauth_url(raw_issuer, label="issuer")
        if issuer.rstrip("/") != expected_issuer:
            raise McpOAuthError("authorization server issuer mismatch (RFC 8414 §3.3)")

        # MCP Authorization spec / OAuth 2.1: PKCE S256 is mandatory.
        pkce_methods = as_meta.get("code_challenge_methods_supported")
        if not isinstance(pkce_methods, list) or "S256" not in pkce_methods:
            raise McpOAuthError("authorization server does not advertise PKCE S256 support")

        return as_meta, resource, issuer, revocation_endpoint

    async def _register_client(
        self,
        client: httpx.AsyncClient,
        registration_endpoint: str,
        redirect_uri: str,
        client_name: str,
    ) -> tuple[str, str | None]:
        reg_url = validate_oauth_url(registration_endpoint, label="registration_endpoint")
        payload = {
            "client_name": client_name,
            "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        try:
            async with client.stream("POST", reg_url, json=payload) as resp:
                if resp.status_code not in (200, 201):
                    raise McpOAuthError(f"OAuth dynamic client registration refused (HTTP {resp.status_code})")
                body = await _read_json_bounded(resp, "client registration")
        except httpx.HTTPError as exc:
            raise McpOAuthError(f"OAuth dynamic client registration failed: {exc}") from None

        raw_cid = body.get("client_id")
        if not isinstance(raw_cid, str):
            raise McpOAuthError("OAuth client registration returned no usable client_id")
        client_id = _validate_client_id(raw_cid, "registered client_id")
        client_secret = body.get("client_secret")
        if client_secret is not None:
            if not isinstance(client_secret, str) or len(client_secret) > 1024 or _has_control_chars(client_secret):
                client_secret = None
        return client_id, client_secret

    async def start(
        self,
        server_name: str,
        server_url: str,
        redirect_uri: str,
        *,
        scopes: list[str] | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        client_name: str = "OAra Prometheus",
    ) -> dict[str, Any]:
        """Begin OAuth 2.1 + PKCE sign-in and return the browser authorization URL + state."""
        clean_server_url = validate_oauth_url(server_url, label="MCP server URL")
        clean_redirect = validate_redirect_uri(redirect_uri)

        resolved_client_id: str | None = None
        if client_id is not None and client_id.strip():
            resolved_client_id = _validate_client_id(client_id, "client_id")

        resolved_client_secret: str | None = None
        if client_secret is not None:
            if not isinstance(client_secret, str):
                raise McpOAuthError("client_secret must be a string")
            trimmed_secret = client_secret.strip()
            if trimmed_secret:
                if not resolved_client_id:
                    raise McpOAuthError("client_secret requires client_id")
                if len(trimmed_secret) > 1024 or _has_control_chars(trimmed_secret):
                    raise McpOAuthError("client_secret is invalid")
                resolved_client_secret = trimmed_secret

        scope_str: str | None = None
        if scopes:
            raw_scope = " ".join(s.strip() for s in scopes if isinstance(s, str) and s.strip())
            if raw_scope:
                scope_str = _sanitize_scope(raw_scope)
                if scope_str is None:
                    raise McpOAuthError("scope contains invalid characters or exceeds length limit")

        async with self._client() as client:
            as_meta, resource, issuer, revocation_endpoint = await self._discover_metadata(client, clean_server_url)
            if not resolved_client_id:
                reg_ep = as_meta.get("registration_endpoint")
                if not isinstance(reg_ep, str) or not reg_ep:
                    raise McpOAuthError(
                        "authorization server requires a pre-registered client_id (no dynamic client registration endpoint)"
                    )
                resolved_client_id, resolved_client_secret = await self._register_client(
                    client, reg_ep, clean_redirect, client_name
                )

        verifier, challenge = _pkce_pair()
        state = secrets.token_urlsafe(32)

        auth_params: dict[str, str] = {
            "response_type": "code",
            "client_id": resolved_client_id,
            "redirect_uri": clean_redirect,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "resource": resource,
        }
        if scope_str:
            auth_params["scope"] = scope_str
        # Google Identity issues a refresh_token only when access_type=offline is requested.
        if issuer.rstrip("/") == "https://accounts.google.com":
            auth_params["access_type"] = "offline"
            auth_params["prompt"] = "consent"

        auth_ep = str(as_meta["authorization_endpoint"])
        sep = "&" if "?" in auth_ep else "?"
        authorize_url = f"{auth_ep}{sep}{urlencode(auth_params)}"

        now = time.time()
        self._prune_pending(now)
        self._pending[state] = _PendingFlow(
            server_name=server_name,
            server_url=clean_server_url,
            state=state,
            redirect_uri=clean_redirect,
            code_verifier=verifier,
            token_endpoint=str(as_meta["token_endpoint"]),
            revocation_endpoint=revocation_endpoint,
            client_id=resolved_client_id,
            client_secret=resolved_client_secret,
            issuer=issuer,
            resource=resource,
            scope=scope_str,
            created_at=now,
            expires_at=now + _FLOW_TTL_S,
        )

        return {
            "authorize_url": authorize_url,
            "state": state,
            "expires_in": int(_FLOW_TTL_S),
            "issuer": issuer,
            "scope": scope_str,
        }

    def _pop_pending_flow(self, server_name: str, state: str) -> _PendingFlow:
        if not isinstance(state, str) or not state or len(state) > 256:
            raise McpOAuthError("missing OAuth state")
        now = time.time()
        matched_key: str | None = None
        for key in list(self._pending):
            if hmac.compare_digest(key, state):
                matched_key = key
                break
        if matched_key is None:
            raise McpOAuthError("unknown or expired OAuth state — start sign-in again")
        flow = self._pending.pop(matched_key)
        if flow.expires_at <= now:
            raise McpOAuthError("OAuth sign-in timed out — start sign-in again")
        if flow.server_name != server_name:
            raise McpOAuthError("OAuth state does not belong to this server")
        return flow

    def _parse_and_store_token(
        self,
        server_name: str,
        body: dict[str, Any],
        *,
        token_endpoint: str,
        revocation_endpoint: str | None,
        client_id: str,
        client_secret: str | None,
        issuer: str,
        resource: str,
        server_url: str,
        fallback_refresh: str | None = None,
        fallback_scope: str | None = None,
    ) -> dict[str, Any]:
        access_token = body.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip() or _has_control_chars(access_token):
            raise McpOAuthError("token endpoint did not return a valid access_token")
        token_type = body.get("token_type") or "Bearer"
        if not isinstance(token_type, str) or _has_control_chars(token_type):
            token_type = "Bearer"
        refresh_token = body.get("refresh_token")
        if not isinstance(refresh_token, str) or not refresh_token.strip() or _has_control_chars(refresh_token):
            refresh_token = fallback_refresh
        expires_at: float | None = None
        raw_exp = body.get("expires_in")
        if isinstance(raw_exp, (int, float)) and raw_exp > 0:
            expires_at = time.time() + float(raw_exp)
        scope = _sanitize_scope(body.get("scope")) or _sanitize_scope(fallback_scope)

        record: dict[str, Any] = {
            "access_token": access_token.strip(),
            "token_type": token_type.strip() or "Bearer",
            "refresh_token": refresh_token.strip() if isinstance(refresh_token, str) and refresh_token.strip() else None,
            "expires_at": expires_at,
            "scope": scope,
            "token_endpoint": token_endpoint,
            "revocation_endpoint": revocation_endpoint,
            "client_id": client_id,
            "client_secret": client_secret,
            "issuer": issuer,
            "resource": resource,
            "server_url": server_url,
            "updated_at": time.time(),
        }
        self._store.upsert(server_name, record)
        return record

    async def complete(self, server_name: str, code: str, state: str) -> dict[str, Any]:
        """Verify state, exchange authorization code + PKCE verifier, and persist tokens."""
        if not isinstance(code, str) or not code.strip() or len(code) > 2048 or _has_control_chars(code):
            raise McpOAuthError("missing or invalid OAuth authorization code")
        flow = self._pop_pending_flow(server_name, state)
        token_url = validate_oauth_url(flow.token_endpoint, label="token_endpoint")

        form: dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code.strip(),
            "redirect_uri": flow.redirect_uri,
            "client_id": flow.client_id,
            "code_verifier": flow.code_verifier,
            "resource": flow.resource,
        }
        if flow.client_secret:
            form["client_secret"] = flow.client_secret

        async with self._client() as client:
            try:
                async with client.stream(
                    "POST",
                    token_url,
                    data=form,
                    headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                ) as resp:
                    status_code = resp.status_code
                    if status_code != 200:
                        err_code = ""
                        try:
                            err_body = await _read_json_bounded(resp, "token error")
                            raw_err = err_body.get("error")
                            if isinstance(raw_err, str) and raw_err and not _has_control_chars(raw_err):
                                err_code = f" ({raw_err[:64]})"
                        except McpOAuthError:
                            pass
                        raise McpOAuthError(f"OAuth token exchange refused (HTTP {status_code}{err_code})")
                    body = await _read_json_bounded(resp, "token response")
            except httpx.HTTPError as exc:
                raise McpOAuthError(f"OAuth token exchange failed: {exc}") from None

        self._parse_and_store_token(
            server_name,
            body,
            token_endpoint=token_url,
            revocation_endpoint=flow.revocation_endpoint,
            client_id=flow.client_id,
            client_secret=flow.client_secret,
            issuer=flow.issuer,
            resource=flow.resource,
            server_url=flow.server_url,
            fallback_scope=flow.scope,
        )
        return self._store.public_status(server_name)

    async def revoke_with_provider(self, server_name: str) -> dict[str, Any]:
        """Remove local OAuth tokens and attempt RFC 7009 revocation at the provider when advertised."""
        rec = self._store.get(server_name)
        removed = self.revoke(server_name)
        remote_revoked = False

        rev_ep = rec.get("revocation_endpoint") if isinstance(rec, dict) else None
        if isinstance(rec, dict) and isinstance(rev_ep, str) and rev_ep.strip():
            # Prefer revoking refresh_token (per RFC 7009 §2.1, revoking it typically invalidates access tokens too),
            # falling back to access_token when no refresh token is stored.
            token_val = rec.get("refresh_token") or rec.get("access_token")
            token_hint = "refresh_token" if rec.get("refresh_token") else "access_token"
            client_id = rec.get("client_id")
            if isinstance(token_val, str) and token_val and isinstance(client_id, str) and client_id:
                try:
                    rev_url = validate_oauth_url(rev_ep, label="revocation_endpoint")
                    form: dict[str, str] = {
                        "token": token_val,
                        "token_type_hint": token_hint,
                        "client_id": client_id,
                    }
                    if isinstance(rec.get("client_secret"), str) and rec["client_secret"]:
                        form["client_secret"] = rec["client_secret"]
                    async with self._client() as client:
                        async with client.stream(
                            "POST",
                            rev_url,
                            data=form,
                            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                        ) as resp:
                            remote_revoked = resp.status_code in (200, 204)
                except (McpOAuthError, httpx.HTTPError):
                    logger.warning("MCP OAuth RFC 7009 remote revocation failed for %r; local tokens removed", server_name)

        note = (
            "Signed out locally and revoked token with the provider."
            if remote_revoked
            else "Signed out on this machine only. Also revoke access in your provider's account settings if you no longer want it authorized."
        )
        return {
            "removed": removed,
            "remote_revoked": remote_revoked,
            "note": note,
        }

    async def refresh(
        self,
        server_name: str,
        *,
        force: bool = False,
        failed_token: str | None = None,
    ) -> str | None:
        """Return a valid access token, refreshing under a per-server lock when needed.

        Passing ``failed_token`` prevents concurrent 401s from triggering duplicate refreshes:
        if another coroutine already rotated the token while we waited for the lock, we
        return the new token without calling the token endpoint again.
        """
        async with self._lock_for(server_name):
            rec = self._store.get(server_name)
            if not rec or not rec.get("access_token"):
                return None
            current_token = str(rec["access_token"])
            expires_at = rec.get("expires_at")
            expiring = isinstance(expires_at, (int, float)) and expires_at <= time.time() + _REFRESH_SKEW_S
            if force and failed_token and current_token != failed_token and not expiring:
                return current_token
            if not force and not expiring:
                return current_token

            refresh_token = rec.get("refresh_token")
            token_endpoint = rec.get("token_endpoint")
            client_id = rec.get("client_id")
            resource = rec.get("resource")
            server_url = rec.get("server_url")
            if not (
                isinstance(refresh_token, str)
                and refresh_token
                and isinstance(token_endpoint, str)
                and client_id
                and isinstance(resource, str)
                and resource
                and isinstance(server_url, str)
                and server_url
            ):
                return None if force else current_token

            token_url = validate_oauth_url(token_endpoint, label="token_endpoint")
            form: dict[str, str] = {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": str(client_id),
                "resource": resource,
            }
            if isinstance(rec.get("client_secret"), str) and rec["client_secret"]:
                form["client_secret"] = rec["client_secret"]

            async with self._client() as client:
                try:
                    async with client.stream(
                        "POST",
                        token_url,
                        data=form,
                        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                    ) as resp:
                        if resp.status_code != 200:
                            logger.warning("MCP OAuth refresh refused for %r (HTTP %d)", server_name, resp.status_code)
                            return None
                        body = await _read_json_bounded(resp, "refresh response")
                except httpx.HTTPError:
                    logger.warning("MCP OAuth refresh network error for %r", server_name)
                    return None
                except McpOAuthError:
                    logger.warning("MCP OAuth refresh returned unusable response for %r", server_name)
                    return None

            try:
                updated = self._parse_and_store_token(
                    server_name,
                    body,
                    token_endpoint=token_url,
                    revocation_endpoint=rec.get("revocation_endpoint") if isinstance(rec.get("revocation_endpoint"), str) else None,
                    client_id=str(client_id),
                    client_secret=rec.get("client_secret"),
                    issuer=str(rec.get("issuer") or ""),
                    resource=resource,
                    server_url=server_url,
                    fallback_refresh=refresh_token,
                    fallback_scope=rec.get("scope"),
                )
            except McpOAuthError:
                logger.warning("MCP OAuth refresh returned unusable token for %r", server_name)
                return None
            return str(updated["access_token"])

    def build_httpx_auth(self, server_name: str) -> httpx.Auth | None:
        """Build an httpx.Auth injecting stored OAuth Bearer tokens + single-retry refresh."""
        if self._store.get(server_name) is None:
            return None
        return _McpOAuthHttpxAuth(self, server_name)


class _McpOAuthHttpxAuth(httpx.Auth):
    """httpx.Auth adapter for McpRuntime HTTP/SSE connections (origin-bound + 401 refresh)."""

    def __init__(self, manager: McpOAuthManager, server_name: str) -> None:
        self._manager = manager
        self._server_name = server_name

    def _allowed_for_request(self, request: httpx.Request) -> bool:
        """Fail closed: only send OAuth Bearer tokens over HTTPS to the bound resource AND server origin."""
        if request.url.scheme.lower() != "https":
            return False
        rec = self._manager.store.get(self._server_name)
        if not rec:
            return False
        resource = rec.get("resource")
        server_url = rec.get("server_url")
        if not (isinstance(resource, str) and resource and isinstance(server_url, str) and server_url):
            return False
        req_origin = _origin_tuple(str(request.url))
        return req_origin == _origin_tuple(resource) and req_origin == _origin_tuple(server_url)

    async def async_auth_flow(self, request: httpx.Request):
        # Never clobber an explicit static Authorization header configured on the server.
        if any(k.lower() == "authorization" for k in request.headers):
            yield request
            return

        if not self._allowed_for_request(request):
            yield request
            return

        token = await self._manager.refresh(self._server_name, force=False)
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        response = yield request

        if response.status_code == 401:
            refreshed = await self._manager.refresh(self._server_name, force=True, failed_token=token)
            if refreshed and refreshed != token and self._allowed_for_request(request):
                request.headers["Authorization"] = f"Bearer {refreshed}"
                yield request
