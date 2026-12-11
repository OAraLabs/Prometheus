"""Which web pages a browser lets read this API: a list, never ``*``.

The REST app used to answer every origin with ``Access-Control-Allow-Origin: *``. With the bearer token on that is
mostly inert (a page cannot make an authenticated cross-origin call without the token, and the bearer middleware
answers a preflight 401 before this layer), but with auth off it let any web page in the owner's browser read and
drive the daemon on loopback. Now an origin is allowed only when it is

* one the owner listed in ``web.cors.allowed_origins`` (an exact ``scheme://host[:port]``), or
* a browser extension the owner registered: an id in ``web.cors.extension_ids`` or the id of a live upload-only
  device (``DeviceStore.mint_uploader``), as ``chrome-extension://<id>``, and for the recording upload route ONLY
  (:data:`EXTENSION_PATHS`): an extension is no web-UI origin. The registry is asked on every request, so
  revoking the device drops its origin at once.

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
    if not parts.scheme or not parts.hostname or parts.path or parts.query or parts.fragment or parts.username:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme.lower()}://{host}" + (f":{port}" if port is not None else "")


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


class CorsPolicy:
    """The allow-list: configured origins and extension ids, plus the registry's live extension ids."""

    def __init__(
        self,
        origins: tuple[str, ...] = (),
        extension_ids: frozenset[str] = frozenset(),
        registered_extension_ids: Callable[[], set[str]] | None = None,
        problems: tuple[str, ...] = (),
    ) -> None:
        self._origins = frozenset(origins)
        self._extension_ids = extension_ids
        self._registered = registered_extension_ids
        self.problems = problems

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
        return cls(tuple(origins), frozenset(ids), registered_extension_ids, tuple(problems))

    def allows(self, origin: str, path: str | None = None) -> bool:
        """May a page at *origin* read the answer for *path*? A registered extension only on :data:`EXTENSION_PATHS`;
        with no path given an extension origin is never allowed."""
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


_request_path: contextvars.ContextVar[str] = contextvars.ContextVar("cors_request_path", default="")


class AllowlistCORSMiddleware(CORSMiddleware):
    """Starlette's CORS layer with the origin decision handed to a :class:`CorsPolicy` (asked per request, per route)."""

    def __init__(self, app: Any, policy: CorsPolicy) -> None:
        # allow_origins stays empty: the wildcard is never turned on, and is_allowed_origin below decides.
        super().__init__(app, allow_origins=(), allow_methods=("*",), allow_headers=("*",))
        self._policy = policy

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        token = _request_path.set(str(scope.get("path") or "") if scope.get("type") == "http" else "")
        try:
            await super().__call__(scope, receive, send)
        finally:
            _request_path.reset(token)

    def is_allowed_origin(self, origin: str) -> bool:
        return self._policy.allows(origin, _request_path.get())
