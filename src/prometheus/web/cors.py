"""Which web pages a browser lets read this API: a list, never ``*``.

The REST app used to answer every origin with ``Access-Control-Allow-Origin: *``. With the bearer token on that is
mostly inert (a page cannot make an authenticated cross-origin call without the token, and the bearer middleware
answers a preflight 401 before this layer), but with auth off it let any web page in the owner's browser read and
drive the daemon on loopback. Now an origin is allowed only when it is

* one the owner listed in ``web.cors.allowed_origins`` (an exact ``scheme://host[:port]``),
* a browser extension the owner registered: an id in ``web.cors.extension_ids`` or the id of a live upload-only
  device (``DeviceStore.mint_uploader``), as ``chrome-extension://<id>``, and for the recording upload route ONLY
  (:data:`EXTENSION_PATHS`): an extension is no web-UI origin. The registry is asked on every request, so
  revoking the device drops its origin at once, or
* when ``web.cors.allow_loopback_ports`` is explicitly ``true``, a canonical loopback origin
  (``http(s)://(127.0.0.1|localhost|[::1])(:<port>)?`` — e.g. an embedded WebView such as an Even Hub ``.ehpk``
  app on an ephemeral loopback port) ONLY on scoped-device REST routes (:data:`route_access.LOOPBACK_CORS_ALLOWED`,
  never ``/acp``, approvals, uploads, ``OPERATOR_ONLY``, or non-scoped routes) and the WebSocket bridge ``/ws``.
  Both REST and WS additionally enforce that requests admitted solely via ``allow_loopback_ports`` present an
  authenticated **scoped device** token (never the master API key, owner device, or auth-off mode).

Everything else gets no CORS header at all. ``*`` and ``null`` are refused wherever they appear: a wildcard in the
list is dropped with a boot WARNING (``CorsPolicy.problems``), never honoured. Native clients (Beacon's
main process, iOS) send no Origin and are not subject to CORS.
"""

from __future__ import annotations

import re
import contextvars
from collections.abc import Callable, Collection, Mapping
from typing import Any
from urllib.parse import urlsplit

from starlette.middleware.cors import CORSMiddleware

#: The origins a stock install allows with no configuration.
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = ()

_EXTENSION_ID_RE = re.compile(r"[a-p]{32}")
_EXTENSION_SCHEME = "chrome-extension://"

#: The only routes a registered extension's origin is allowed on: the recording upload.
EXTENSION_PATHS: frozenset[str] = frozenset({"/api/learning/live-upload"})

_LOOPBACK_ORIGIN_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_LOOPBACK_ORIGIN_SCHEMES: frozenset[str] = frozenset({"http", "https"})


def normalise_origin(value: object) -> str | None:
    """``scheme://host[:port]`` lowercased, or None when *value* is not one concrete web origin.

    A wildcard, ``null``, a path, a query, userinfo or a missing scheme or host is not an origin.
    """
    if not isinstance(value, str):
        return None
    text = value.strip().rstrip("/")
    if not text or "*" in text or text.lower() == "null":
        return None
    parts = urlsplit(text)
    if (
        not parts.scheme
        or not parts.hostname
        or parts.path
        or parts.query
        or parts.fragment
        or parts.username is not None
        or parts.password is not None
        or "@" in parts.netloc
    ):
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme.lower()}://{host}" + (f":{port}" if port is not None else "")


def is_loopback_origin(origin: object) -> bool:
    """Is *origin* a canonical ``http(s)://(127.0.0.1|localhost|[::1])(:<port>)?`` origin?

    Uses :func:`normalise_origin` + ``urlsplit`` and requires an exact canonical match: never matches
    ``*``, ``null``, userinfo, paths, queries, fragments, non-HTTP(S) schemes, subdomains such as
    ``127.0.0.1.evil.com`` or ``localhost.evil.com``, or port 0.
    """
    normalised = normalise_origin(origin)
    if normalised is None or normalised != origin:
        return False
    parts = urlsplit(normalised)
    if parts.scheme not in _LOOPBACK_ORIGIN_SCHEMES:
        return False
    if (parts.hostname or "") not in _LOOPBACK_ORIGIN_HOSTS:
        return False
    if parts.port is not None and not (1 <= parts.port <= 65535):
        return False
    return True


def own_ui_origin(origin: str, config: Mapping[str, Any] | None, *, local_ip: str | None = None) -> bool:
    """Is *origin* a page the daemon itself serves (the shipped dashboard on ``web.api_port``)?

    For the WebSocket handshake only: the dashboard opens ``ws://<its own host>:8010`` and the browser sends the
    page's origin, so that origin must be let in without anyone listing it. It is exactly

    * ``http://<own host>:<web.api_port>``, and ``https://<own host>:<web.tls_api_port>`` only while the TLS
      listener runs (``network.home_network`` on), where *own host* is ``localhost``, ``127.0.0.1``, ``[::1]``, the
      address the socket arrived on, or a name or address in ``web.identity_hosts``; and
    * the ``tailscale serve`` page, ``https://<web.tailscale name>`` on its REST port.

    Narrower than ``identity_challenge.is_own_name`` on purpose: this machine's host name, its bare label,
    ``<label>.local`` and the mDNS name are NOT own hosts here, because anyone on the same network can answer for
    them, and with auth off this check is the only thing between a page and the bridge. Someone who opens the
    dashboard by such a name lists it in ``web.identity_hosts``. A different port on the same host is another
    program's page and is refused, as is any other host. Never ``null``.
    """
    normalised = normalise_origin(origin)
    if normalised is None or normalised != origin:
        return False
    parts = urlsplit(origin)
    host, port = parts.hostname or "", parts.port
    web = (config or {}).get("web") or {}
    web = web if isinstance(web, Mapping) else {}

    def _port(key: str, default: int) -> int:
        value = web.get(key, default)
        return value if isinstance(value, int) and not isinstance(value, bool) else default

    from prometheus.web.identity_challenge import identity_hosts
    from prometheus.web.tailscale_serve import serve_settings

    serve = serve_settings(config)
    if serve is not None and parts.scheme == "https" and origin == f"https://{serve.origin(serve.rest_port)}":
        return True
    network = (config or {}).get("network") or {}
    tls_on = isinstance(network, Mapping) and network.get("home_network", False) is True
    wanted = {"http": _port("api_port", 8005), "https": _port("tls_api_port", 8006) if tls_on else None}.get(
        parts.scheme)
    if wanted is None or port != wanted:
        return False
    return _own_ui_host(host, local_ip=local_ip, extra_hosts=identity_hosts(config))


def _own_ui_host(host: str, *, local_ip: str | None, extra_hosts: Collection[str]) -> bool:
    """``localhost``, the loopback literals, the address the connection arrived on, or a listed identity host."""
    import ipaddress

    def _ip(value: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
        try:
            return ipaddress.ip_address((value or "").strip("[]"))
        except ValueError:
            return None

    if host == "localhost" or host in extra_hosts:
        return True
    candidate = _ip(host)
    if candidate is None or candidate.is_unspecified:
        return False
    if candidate in (ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1")):
        return True
    local = _ip(local_ip)
    if local is not None and not local.is_unspecified and candidate == local:
        return True
    return str(candidate) in extra_hosts


def routed_path(scope: Mapping[str, Any]) -> str:
    """The path the router dispatches on: ``scope["path"]`` less any ``root_path`` prefix,
    matching Starlette's routing and ``web/server.py:_routed_path``. Never reads ``request.url``."""
    path = str(scope.get("path") or "")
    root_path = str(scope.get("root_path") or "")
    if root_path and path.startswith(root_path):
        if path == root_path:
            return ""
        if path[len(root_path)] == "/":
            return path[len(root_path):]
    return path


def scope_local_ip(scope: Mapping[str, Any]) -> str | None:
    """The server socket's local host/IP from an ASGI scope, or None."""
    server = scope.get("server")
    if isinstance(server, (tuple, list)) and server:
        return str(server[0])
    return None


class CorsPolicy:
    """The allow-list: configured origins and extension ids, live extension ids, and optional loopback-port policy."""

    def __init__(
        self,
        origins: tuple[str, ...] = (),
        extension_ids: frozenset[str] = frozenset(),
        registered_extension_ids: Callable[[], set[str]] | None = None,
        problems: tuple[str, ...] = (),
        allow_loopback_ports: bool = False,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self._origins = frozenset(origins)
        self._extension_ids = extension_ids
        self._registered = registered_extension_ids
        self.problems = problems
        self._allow_loopback_ports = allow_loopback_ports is True
        self._config = config

    @property
    def allow_loopback_ports(self) -> bool:
        return self._allow_loopback_ports

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any] | None,
        registered_extension_ids: Callable[[], set[str]] | None = None,
    ) -> CorsPolicy:
        web = (config or {}).get("web") or {}
        section = web.get("cors") if isinstance(web, Mapping) else None
        section = section if isinstance(section, Mapping) else {}
        problems: list[str] = []
        origins: list[str] = list(DEFAULT_ALLOWED_ORIGINS)
        for raw in section.get("allowed_origins") or []:
            origin = normalise_origin(raw)
            if origin is None:
                problems.append(
                    f"allowed_origins entry {raw!r} is not a single origin (scheme://host[:port]; no wildcard, "
                    "path or null): ignored")
            else:
                origins.append(origin)
        ids: set[str] = set()
        for raw in section.get("extension_ids") or []:
            text = str(raw).strip().lower()
            if _EXTENSION_ID_RE.fullmatch(text):
                ids.add(text)
            else:
                problems.append(f"extension_ids entry {raw!r} is not a Chrome extension id (32 letters a to p): ignored")
        raw_loopback = section.get("allow_loopback_ports", False)
        if isinstance(raw_loopback, bool):
            allow_loopback_ports = raw_loopback is True
        else:
            allow_loopback_ports = False
            problems.append(
                f"allow_loopback_ports value {raw_loopback!r} is not a boolean (true/false): ignored")
        return cls(
            tuple(origins),
            frozenset(ids),
            registered_extension_ids,
            tuple(problems),
            allow_loopback_ports=allow_loopback_ports,
            config=config,
        )

    def allows_explicit(self, origin: str, path: str | None = None) -> bool:
        """Is *origin* allowed via ``web.cors.allowed_origins`` or a registered extension on :data:`EXTENSION_PATHS`?"""
        if not isinstance(origin, str) or not origin:
            return False
        if origin.startswith(_EXTENSION_SCHEME):
            if path not in EXTENSION_PATHS:
                return False
            ext_id = origin[len(_EXTENSION_SCHEME):]
            if not _EXTENSION_ID_RE.fullmatch(ext_id):
                return False
            if ext_id in self._extension_ids:
                return True
            if self._registered is None:
                return False
            try:
                return ext_id in self._registered()
            except Exception:  # noqa: BLE001 - a registry that cannot answer allows nobody
                return False
        normalised = normalise_origin(origin)
        return normalised is not None and normalised == origin and normalised in self._origins

    def is_own_ui_origin(self, origin: str, *, local_ip: str | None = None) -> bool:
        """Is *origin* the daemon's own dashboard page (exempt from loopback-only downgrading)?"""
        return own_ui_origin(origin, self._config, local_ip=local_ip)

    def is_loopback_only(self, origin: str, *, local_ip: str | None = None) -> bool:
        """True when *origin* is admitted ONLY via ``web.cors.allow_loopback_ports``
        (NOT explicitly listed in ``web.cors.allowed_origins`` and NOT the daemon's ``own_ui_origin``)."""
        if not self._allow_loopback_ports or not isinstance(origin, str) or not origin:
            return False
        if not is_loopback_origin(origin):
            return False
        if origin in self._origins:
            return False
        if self.is_own_ui_origin(origin, local_ip=local_ip):
            return False
        return True

    def allows_loopback_route(self, method: str | None, path: str | None) -> bool:
        """May a loopback-port-only origin reach *method* *path*?

        Permits ``/ws`` (WebSocket bridge; first-frame scoped-device check enforced by ``ws_server.py``) and
        the narrowed scoped-device REST allowlist (:func:`route_access.is_loopback_cors_allowed`), which
        excludes ``/acp``, approvals, uploads, ``OPERATOR_ONLY``, ``MARKED_DEVICE_ALLOWED``, and public/non-scoped
        routes. Fails closed when *path* is absent.
        """
        if not isinstance(path, str) or not path:
            return False
        if path == "/ws":
            return True
        from prometheus.web.route_access import is_loopback_cors_allowed

        return is_loopback_cors_allowed(method, path)

    def loopback_allowed_methods(self, path: str | None, *, requested_method: str | None = None) -> tuple[str, ...]:
        """HTTP methods permitted for *path* under ``web.cors.allow_loopback_ports``."""
        if not isinstance(path, str) or not path:
            return ()
        from prometheus.web.route_access import loopback_cors_allowed_methods

        return loopback_cors_allowed_methods(path, requested_method=requested_method)

    def allows(
        self,
        origin: str,
        path: str | None = None,
        *,
        method: str | None = None,
        local_ip: str | None = None,
    ) -> bool:
        """May a page at *origin* read the answer for *path*?

        Explicitly configured origins (``web.cors.allowed_origins``) take precedence and keep normal allowlist
        semantics. The daemon's own dashboard (``own_ui_origin``) is never treated as loopback-only on REST
        (so it never receives REST CORS headers unless explicitly listed). A registered extension is allowed only
        on :data:`EXTENSION_PATHS`. A loopback origin matched only via ``web.cors.allow_loopback_ports`` is
        allowed only on permitted scoped-device routes or ``/ws``. With no path given, neither extension nor
        loopback-only origins are allowed.
        """
        if self.allows_explicit(origin, path):
            return True
        if self.is_loopback_only(origin, local_ip=local_ip):
            return self.allows_loopback_route(method, path)
        return False


_request_path: contextvars.ContextVar[str] = contextvars.ContextVar("cors_request_path", default="")
_request_method: contextvars.ContextVar[str | None] = contextvars.ContextVar("cors_request_method", default=None)
_request_local_ip: contextvars.ContextVar[str | None] = contextvars.ContextVar("cors_request_local_ip", default=None)


class AllowlistCORSMiddleware(CORSMiddleware):
    """Starlette's CORS layer with the origin decision handed to a :class:`CorsPolicy` (asked per request, per route)."""

    def __init__(self, app: Any, policy: CorsPolicy) -> None:
        # allow_origins stays empty: the wildcard is never turned on, and is_allowed_origin below decides.
        super().__init__(app, allow_origins=(), allow_methods=("*",), allow_headers=("*",))
        self._policy = policy

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        path = routed_path(scope) if scope.get("type") == "http" else ""
        local_ip = scope_local_ip(scope) if scope.get("type") == "http" else None
        method: str | None = None
        if scope.get("type") == "http":
            raw_method = str(scope.get("method") or "").upper()
            if raw_method == "OPTIONS":
                # Fail closed: an OPTIONS request with blank/missing Access-Control-Request-Method passes ""
                # (never None), so is_loopback_cors_allowed("", path) returns False instead of path-only matching.
                method = ""
                for k, v in scope.get("headers") or ():
                    if k.lower() == b"access-control-request-method":
                        method = v.decode("latin-1").strip().upper()
                        break
            else:
                method = raw_method or ""
        path_token = _request_path.set(path)
        method_token = _request_method.set(method)
        local_ip_token = _request_local_ip.set(local_ip)
        try:
            await super().__call__(scope, receive, send)
        finally:
            _request_path.reset(path_token)
            _request_method.reset(method_token)
            _request_local_ip.reset(local_ip_token)

    def is_allowed_origin(self, origin: str) -> bool:
        return self._policy.allows(
            origin,
            _request_path.get(),
            method=_request_method.get(),
            local_ip=_request_local_ip.get(),
        )

    def preflight_response(self, request_headers: Any) -> Any:
        response = super().preflight_response(request_headers)
        requested_origin = request_headers.get("origin", "")
        if response.status_code == 200 and self._policy.is_loopback_only(
            requested_origin, local_ip=_request_local_ip.get()
        ):
            requested_method = request_headers.get("access-control-request-method", "")
            allowed = self._policy.loopback_allowed_methods(
                _request_path.get(), requested_method=requested_method
            )
            response.headers["Access-Control-Allow-Methods"] = ", ".join(allowed)
        return response
