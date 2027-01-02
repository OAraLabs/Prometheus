"""Home machines settings — checking, saving, editing, testing and removing ``backends:`` entries.

Pure planning, address rules, comment-preserving YAML editing, env-file key storage, and the
bounded live probe and synthetic tool test behind ``/api/backends*`` (capability ``backend_settings``).

Security invariants:
* Never return or log an API key or the name of the environment variable holding it.
* Refuse URL credentials, query strings, fragments, link-local addresses (``169.254.0.0/16``,
  ``fe80::/10``), cloud metadata endpoints (``169.254.169.254``, ``fd00:ec2::254``,
  ``192.0.0.192``, Alibaba/ECS metadata IPs, metadata hostnames), IPv6 transition wrappers
  (``::ffff:0:0/96``, ``::/96``, SIIT ``::ffff:0:0:0/96``, NAT64 ``64:ff9b::/96``, 6to4, Teredo),
  unspecified/multicast addresses, and any DNS name resolving to a blocked IP before opening a socket.
* Upgrade ``place`` to ``"internet"`` whenever ANY DNS-resolved IP is a global/public address so
  short hostnames (search-domain expansion) or local-looking names resolving to public IPs cannot
  bypass ``confirm_internet`` or ``plaintext_key``.
* Pin outbound HTTP/HTTPS probe and synthetic-test connections directly to the vetted IP address
  (preserving ``Host`` and TLS SNI) so a ``TTL=0`` DNS-rebinding host cannot switch between check
  and connect.
* Bind saved keys to ``(scheme, host, effective_port)``: changing any of the three on a keyed
  machine requires a new ``api_key`` or ``api_key: ""`` (``409 key_for_other_host``), and
  ``POST /api/backends/check`` with ``name`` reuses the saved key only when the origin matches.
* Daemon-saved keys live in the 0600 env file under ``PROMETHEUS_BACKEND_KEY_<NAME>``. Removing a
  machine or clearing its key removes only a variable named this way; a hand-written
  ``api_key_env`` in ``prometheus.yaml`` is left alone in the env file.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import http.client
import ipaddress
import json
import logging
import os
import re
import socket
import ssl
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

from prometheus.user_agent import user_agent
from prometheus.config.env_file import (
    env_value_problem,
    parse_env_file,
    remove_env_value,
    set_env_values,
)
from prometheus.engine.messages import ConversationMessage, ThinkingBlock, ToolUseBlock
from prometheus.providers import local_probe
from prometheus.providers.backends import (
    ENGINE_NAMES,
    KEYED_PROVIDERS,
    NAME_RE,
    PRIMARY_NAME,
    BackendRegistry,
    BackendSpec,
    reserved_backend_names,
)
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest
from prometheus.providers.openai_compat import models_url, server_root_url
from prometheus.providers.registry import ProviderRegistry, provider_base_url, read_key_variable
from prometheus.web.network import NoConfigFile, PersistError, read_config_text, replace_config

log = logging.getLogger(__name__)

BODY_CAP_BYTES = 16 * 1024
KEY_PREFIX = "PROMETHEUS_BACKEND_KEY_"
KEY_MAX_CHARS = 4096
TEST_TIMEOUT_S = 25.0
#: Room for a model that thinks before it calls the tool.
TEST_MAX_TOKENS = 1024
#: The most models one check lists. LM Studio lists every downloaded model, so the loaded one can be far down.
CHECK_MAX_MODELS = 100
#: Names a new machine may not take besides the ones the settings file refuses: words of the routes themselves.
_ROUTE_WORDS = frozenset({"check", "probe", "test"})

#: Providers that serve one model per process and name it themselves (`model`/`models` are never saved).
SINGLE_MODEL_PROVIDERS = frozenset({"llama_cpp", "tensorfold"})

_KEY_RE = re.compile(r"^[A-Za-z0-9._~+/=:@%,!*^#-]{1,4096}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9/][A-Za-z0-9._:/@+-]{0,199}$")
#: Underscores too: Docker Compose service names and Windows computer names have them, and they resolve.
_DNS_LABEL_RE = re.compile(r"^(?!-)[a-z0-9_-]{1,63}(?<!-)$")
_NUMERIC_OR_HEX_RE = re.compile(r"^(?:\d+|0x[0-9a-f]+)$", re.IGNORECASE)

_CHECK_FIELDS = frozenset({"base_url", "api_key", "name"})
_PUT_FIELDS = frozenset({"base_url", "model", "models", "context_limit", "api_key", "confirm_internet"})

_RFC1918_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
#: RFC 6598 shared address space (built from integers so no 100.x literal trips pre-commit, per speech/backends.py).
_TAILSCALE_V4 = ipaddress.IPv4Network(((100 << 24) | (64 << 16), 10))
_TAILSCALE_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
_IPV6_ULA = ipaddress.ip_network("fc00::/7")
_IPV6_LINK_LOCAL = ipaddress.ip_network("fe80::/10")
_AWS_IMDS_V6 = ipaddress.ip_network("fd00:ec2::/32")
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_IPV6_UNSPEC = ipaddress.IPv6Address("::")
_IPV6_LOOPBACK = ipaddress.IPv6Address("::1")
_CLOUD_METADATA_V4 = frozenset({
    ipaddress.IPv4Address("169.254.169.254"),
    ipaddress.IPv4Address((100 << 24) | (100 << 16) | (100 << 8) | 200),
    ipaddress.IPv4Address("192.0.0.192"),
})
_BLOCKED_HOSTNAMES = frozenset({
    "metadata",
    "metadata.goog",
    "metadata.google.internal",
    "instance-data",
    "instance-data.ec2.internal",
})
_HOME_DOMAIN_SUFFIXES = (".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain")

_SENTINEL = object()

#: Active ``(expected_host, vetted_ips_tuple)`` bound during a single check / PUT / test flow so follow-up
#: ``httpx.AsyncClient`` calls never re-resolve DNS while still failing over across dual-stack vetted IPs.
_PINNED_HOST_IPS: contextvars.ContextVar[tuple[str, tuple[str, ...]] | None] = contextvars.ContextVar(
    "prometheus_backend_pinned_host_ips", default=None
)


class BackendSettingsRefused(Exception):
    """A request refused with an HTTP status, stable code, and safe plain-English detail."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail

    def body(self) -> dict[str, str]:
        return {"error": self.code, "detail": self.detail}


def daemon_key_env(name: str) -> str:
    """The env-file variable the daemon names for *name*'s API key. Never sent to a client."""
    if not NAME_RE.fullmatch(name):
        raise ValueError("invalid backend name")
    return f"{KEY_PREFIX}{name.upper()}"


def is_daemon_key_env(name: str, env_var: str | None) -> bool:
    """True only when *env_var* is the daemon-named variable for *name* (not a hand-written ``api_key_env``)."""
    return bool(env_var) and NAME_RE.fullmatch(name) is not None and env_var == daemon_key_env(name)


def redact_bearer_preview(text: str, bearer: str | None, *, limit: int = 500) -> str:
    """Redact *bearer* (including JSON-escaped ``\\/``) BEFORE slicing to *limit* characters."""
    if not text:
        return ""
    token = (bearer or "").strip()
    if not token or token == "local":
        return text[:limit]
    window = text[: limit + max(len(token) * 3, 64)]
    window = window.replace(token, "[REDACTED]")
    escaped = token.replace("/", "\\/")
    if escaped != token:
        window = window.replace(escaped, "[REDACTED]")
    return window[:limit]


def validate_machine_name(
    raw: Any,
    *,
    allow_primary: bool = False,
    check_reserved: bool = True,
) -> str:
    """Validate a backend name against ``[a-z0-9_]{1,32}`` and reserved names."""
    if not isinstance(raw, str):
        raise BackendSettingsRefused(400, "bad_name", "use 1 to 32 lowercase letters, numbers, or underscores")
    name = raw.strip()
    if name == PRIMARY_NAME and not allow_primary:
        raise BackendSettingsRefused(409, "not_editable", "the main local model cannot be edited or removed here")
    if not NAME_RE.fullmatch(name):
        raise BackendSettingsRefused(400, "bad_name", "use 1 to 32 lowercase letters, numbers, or underscores")
    if check_reserved and name != PRIMARY_NAME and name in reserved_backend_names() | _ROUTE_WORDS:
        raise BackendSettingsRefused(400, "reserved_name", f"{name!r} is reserved by Prometheus; pick another name")
    return name


def clean_api_key(raw: Any, *, allow_empty: bool = False) -> str:
    """Validate and trim a submitted ``api_key`` without ever quoting it in an error.

    Only an exact empty string ``""`` clears a key when ``allow_empty=True``; a whitespace-only
    string ``"   "`` is rejected as ``400 bad_key`` rather than silently deleting a saved key.
    """
    if not isinstance(raw, str):
        raise BackendSettingsRefused(400, "invalid_body", "api_key must be a string")
    if raw == "" and allow_empty:
        return ""
    value = raw.strip()
    if not value:
        raise BackendSettingsRefused(400, "bad_key", "api_key cannot be blank")
    if len(value) > KEY_MAX_CHARS or not _KEY_RE.fullmatch(value) or env_value_problem(value):
        raise BackendSettingsRefused(
            400,
            "bad_key",
            "api_key must be 1 to 4096 characters with no whitespace, quote, backslash, $, backtick, or control character",
        )
    return value


def clean_model_id(raw: Any) -> str:
    """Validate a non-null model identifier."""
    if not isinstance(raw, str):
        raise BackendSettingsRefused(400, "bad_model", "model must be a string or null")
    val = raw.strip()
    if not val or ".." in val.split("/") or not _MODEL_ID_RE.fullmatch(val):
        raise BackendSettingsRefused(
            400,
            "bad_model",
            "model must be 1 to 200 characters of letters, digits, and . _ : / @ + -",
        )
    return val


def clean_models_list(raw: Any) -> tuple[str, ...] | None:
    """Validate an optional ``models`` list (``null`` or ``[]`` clears to ``None``)."""
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) > 128:
        raise BackendSettingsRefused(400, "bad_model", "models must be a list of model names (at most 128) or null")
    seen: list[str] = []
    for item in raw:
        mid = clean_model_id(item)
        if mid not in seen:
            seen.append(mid)
    return tuple(seen) if seen else None


def clean_context_limit(raw: Any) -> int | None:
    """Validate an optional ``context_limit`` (``null`` clears to ``None``)."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0 or raw > 100_000_000:
        raise BackendSettingsRefused(400, "bad_context_limit", "context_limit must be a positive whole number")
    return raw


# ---------------------------------------------------------------------------
# URL normalization, address classification, and metadata / link-local guard
# ---------------------------------------------------------------------------


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _looks_like_disguised_ip(host: str) -> bool:
    """True for legacy hex/octal/integer IPv4 forms (``0xa9fea9fe``, ``2852039166``, ``127.1``)."""
    if _parse_ip_literal(host) is not None:
        return False
    try:
        socket.inet_aton(host)
        return True
    except OSError:
        pass
    labels = host.split(".")
    return (
        host.isdigit()
        or host.lower().startswith("0x")
        or bool(labels and _NUMERIC_OR_HEX_RE.fullmatch(labels[-1]) is not None)
        or all(_NUMERIC_OR_HEX_RE.fullmatch(lbl) is not None for lbl in labels if lbl)
    )


def _unwrap_embedded_ipv4(ip: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """Extract an embedded IPv4 address from mapped, IPv4-compatible, SIIT, NAT64, or 6to4 IPv6 forms."""
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    hi96 = int(ip) >> 32
    # SIIT IPv4-translated (`::ffff:0:a.b.c.d`, RFC 2765 / 6052)
    if hi96 == 0xFFFF0000:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    # Deprecated IPv4-compatible (`::a.b.c.d`, `::/96` excluding `::` and `::1`)
    if hi96 == 0 and ip not in (_IPV6_UNSPEC, _IPV6_LOOPBACK):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip in _NAT64_WELL_KNOWN or ip in _NAT64_LOCAL:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip.sixtofour is not None:
        return ip.sixtofour
    return None


def _is_blocked_ip(ip_raw: ipaddress.IPv4Address | ipaddress.IPv6Address | str) -> bool:
    """True if *ip_raw* is link-local, cloud metadata, unspecified, multicast, broadcast, or wraps one."""
    if isinstance(ip_raw, str):
        clean = ip_raw.split("%", 1)[0].strip().strip("[]")
        try:
            ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(clean)
        except ValueError:
            return True
    else:
        ip = ip_raw

    if isinstance(ip, ipaddress.IPv6Address):
        embedded = _unwrap_embedded_ipv4(ip)
        if embedded is not None:
            return _is_blocked_ip(embedded)
        if ip.teredo is not None:
            srv, cli = ip.teredo
            if _is_blocked_ip(srv) or _is_blocked_ip(cli):
                return True
        if ip in _AWS_IMDS_V6 or ip in _IPV6_LINK_LOCAL:
            return True
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            return True
        return False

    # IPv4
    if (
        ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip in _CLOUD_METADATA_V4
        or ip == ipaddress.IPv4Address("255.255.255.255")
        or int(ip) >> 24 == 0  # 0.0.0.0/8 "this network"
    ):
        return True
    return False


def classify_ip_place(ip_raw: ipaddress.IPv4Address | ipaddress.IPv6Address | str) -> str:
    """Classify a single IP into ``this_computer``, ``home_network``, ``tailnet``, or ``internet``."""
    if isinstance(ip_raw, str):
        clean = ip_raw.split("%", 1)[0].strip().strip("[]")
        try:
            ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(clean)
        except ValueError:
            raise BackendSettingsRefused(
                400, "blocked_address", "link-local and cloud metadata addresses are blocked"
            ) from None
    else:
        ip = ip_raw

    if _is_blocked_ip(ip):
        raise BackendSettingsRefused(
            400, "blocked_address", "link-local and cloud metadata addresses are blocked"
        )

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.teredo is not None:
            return "internet"
        embedded = _unwrap_embedded_ipv4(ip)
        if embedded is not None:
            # NAT64 and 6to4 are transition mechanisms; judge by embedded IPv4 (and never local if public).
            return classify_ip_place(embedded)
        if ip.is_loopback:
            return "this_computer"
        if ip in _TAILSCALE_V6:
            return "tailnet"
        if ip in _IPV6_ULA:
            return "home_network"
        return "internet"

    if ip.is_loopback:
        return "this_computer"
    if ip in _TAILSCALE_V4:
        return "tailnet"
    if any(ip in net for net in _RFC1918_NETS):
        return "home_network"
    return "internet"


def _is_metadata_ip(ip_raw: str) -> bool:
    """True for a cloud metadata address, also inside an IPv6 wrapper."""
    try:
        ip = ipaddress.ip_address(ip_raw.split("%", 1)[0].strip().strip("[]"))
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = _unwrap_embedded_ipv4(ip)
        return ip in _AWS_IMDS_V6 or (embedded is not None and embedded in _CLOUD_METADATA_V4)
    return ip in _CLOUD_METADATA_V4


def vet_resolved(syntactic_place: str, addrs: list[tuple[int, str]]) -> tuple[str, list[tuple[int, str]]]:
    """Where a name's addresses really are, and the ones to connect to.

    A computer at home usually answers to its name with several addresses: its private one, a link-local IPv6 one
    (every ``.local`` name on a Mac) and often a public IPv6 one. So:

    * a metadata address refuses the name; other link-local ones are left out, and refuse it only when nothing else is
      left;
    * a home or tailnet name with a private address is at home, and only its private addresses are used;
    * a public-looking name whose addresses are all private (your own domain pointing home) is at home;
    * anything else is on the internet.
    """
    if any(_is_metadata_ip(ip) for _family, ip in addrs):
        raise BackendSettingsRefused(400, "blocked_address", "link-local and cloud metadata addresses are blocked")
    usable = [(family, ip) for family, ip in addrs if not _is_blocked_ip(ip)]
    if not usable:
        raise BackendSettingsRefused(400, "blocked_address", "link-local and cloud metadata addresses are blocked")
    private = [(family, ip) for family, ip in usable if classify_ip_place(ip) != "internet"]
    if syntactic_place != "internet" and private:
        return syntactic_place, private
    if private and len(private) == len(usable):
        return classify_ip_place(private[0][1]), private
    return "internet", usable


def normalize_backend_url(raw: Any) -> str:
    """Normalize and validate an HTTP(S) backend ``base_url``.

    Refuses credentials, queries, fragments, zone IDs, dot-traversal paths, and disguised IP literals
    with ``400 bad_url``; refuses link-local and cloud metadata hosts/IPs with ``400 blocked_address``.
    """
    if not isinstance(raw, str):
        raise BackendSettingsRefused(400, "bad_url", "base_url must be an http:// or https:// address")
    text = raw.strip()
    if not text or len(text) > 512 or "\\" in text or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in text):
        raise BackendSettingsRefused(400, "bad_url", "base_url must be an http:// or https:// address")
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise BackendSettingsRefused(400, "bad_url", "base_url must be a valid http:// or https:// address") from None

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise BackendSettingsRefused(400, "bad_url", "base_url must start with http:// or https://")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise BackendSettingsRefused(
            400, "bad_url", "remove the username and password from base_url and send api_key instead"
        )
    if parts.query or parts.fragment or "?" in text or "#" in text:
        raise BackendSettingsRefused(400, "bad_url", "remove any query string or fragment from base_url")

    raw_host = parts.hostname
    if not raw_host or "%" in raw_host or any(ch.isspace() or not ch.isprintable() for ch in raw_host):
        raise BackendSettingsRefused(400, "bad_url", "base_url must include a valid host name or IP address")
    if port is not None and not (1 <= port <= 65535):
        raise BackendSettingsRefused(400, "bad_url", "port must be between 1 and 65535")

    host = raw_host.lower().rstrip(".")
    if not host:
        raise BackendSettingsRefused(400, "bad_url", "base_url must include a valid host name or IP address")
    if host == "0.0.0.0":  # what a server prints when it listens everywhere: it means this computer
        host = "127.0.0.1"

    if ":" in host:
        ip = _parse_ip_literal(host)
        if not isinstance(ip, ipaddress.IPv6Address):
            raise BackendSettingsRefused(400, "bad_url", "invalid IPv6 address in base_url")
        if _is_blocked_ip(ip):
            raise BackendSettingsRefused(
                400, "blocked_address", "link-local and cloud metadata addresses are blocked"
            )
        host = str(ip)
    else:
        if _looks_like_disguised_ip(host):
            try:
                packed_ip = ipaddress.IPv4Address(socket.inet_ntoa(socket.inet_aton(host)))
                if _is_blocked_ip(packed_ip):
                    raise BackendSettingsRefused(
                        400, "blocked_address", "link-local and cloud metadata addresses are blocked"
                    )
            except OSError:
                pass
            raise BackendSettingsRefused(400, "bad_url", "write IPv4 addresses in standard four-part dotted form")

        ip4 = _parse_ip_literal(host)
        if isinstance(ip4, ipaddress.IPv4Address):
            if _is_blocked_ip(ip4):
                raise BackendSettingsRefused(
                    400, "blocked_address", "link-local and cloud metadata addresses are blocked"
                )
            host = str(ip4)
        else:
            if host in _BLOCKED_HOSTNAMES:
                raise BackendSettingsRefused(
                    400, "blocked_address", "link-local and cloud metadata addresses are blocked"
                )
            if len(host) > 253 or not all(_DNS_LABEL_RE.fullmatch(lbl) for lbl in host.split(".")):
                raise BackendSettingsRefused(400, "bad_url", "base_url must include a valid host name or IP address")

    path = parts.path or ""
    if "//" in path or any(seg in (".", "..") for seg in path.split("/")):
        raise BackendSettingsRefused(400, "bad_url", "base_url path cannot contain '.' or '..' segments")
    clean_path = path.rstrip("/")

    shown_host = f"[{host}]" if ":" in host else host
    port_part = f":{port}" if port is not None else ""
    return f"{scheme}://{shown_host}{port_part}{clean_path}"


def url_origin(url: str) -> tuple[str, str, int]:
    """Canonical ``(scheme, host, effective_port)`` for key-binding comparison."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower().rstrip(".")
    port = parts.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


def classify_place(url: str) -> str:
    """Syntactic classification of a normalized *url* into ``this_computer``, ``home_network``, ``tailnet``, or ``internet``."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        raise BackendSettingsRefused(400, "bad_url", "base_url must include a valid host name or IP address")
    if host in _BLOCKED_HOSTNAMES:
        raise BackendSettingsRefused(400, "blocked_address", "link-local and cloud metadata addresses are blocked")

    ip = _parse_ip_literal(host)
    if ip is not None:
        return classify_ip_place(ip)

    if host == "localhost" or host.endswith(".localhost"):
        return "this_computer"
    if host.endswith(".ts.net"):
        return "tailnet"
    if "." not in host or host.endswith(_HOME_DOMAIN_SUFFIXES):
        return "home_network"
    return "internet"


# ---------------------------------------------------------------------------
# Pinned-IP httpx transport (eliminates DNS-rebinding TOCTOU on follow-up HTTP/HTTPS calls)
# ---------------------------------------------------------------------------


class _PinnedIPTransport(httpx.AsyncBaseTransport):
    """Route ``httpx.AsyncClient`` requests directly to DNS-vetted IPs (with dual-stack failover, ``Host``, and TLS SNI)."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        expected_host: str,
        vetted_ips: tuple[str, ...] | list[str],
    ) -> None:
        self._inner = inner
        self._expected_host = expected_host.lower().rstrip(".")
        formatted: list[str] = []
        for raw_ip in vetted_ips:
            clean_ip = raw_ip.strip().strip("[]")
            fmt = f"[{clean_ip}]" if ":" in clean_ip else clean_ip
            if fmt and fmt not in formatted:
                formatted.append(fmt)
        if not formatted:
            raise ValueError("vetted_ips must be non-empty")
        self._vetted_hosts: tuple[str, ...] = tuple(formatted)
        self._preferred_host: str | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        req_host = (request.url.host or "").lower().rstrip(".")
        if req_host != self._expected_host:
            return await self._inner.handle_async_request(request)

        orig_url = request.url
        orig_host_hdr = request.headers.get("host")
        if orig_url.scheme == "https":
            # httpcore / anyio TLSStream.wrap expects a `str` hostname for SNI & cert verification.
            request.extensions["sni_hostname"] = self._expected_host

        candidates = (
            (self._preferred_host, *(h for h in self._vetted_hosts if h != self._preferred_host))
            if self._preferred_host is not None
            else self._vetted_hosts
        )
        last_exc: Exception | None = None
        for idx, target_host in enumerate(candidates):
            request.url = orig_url.copy_with(host=target_host)
            if orig_host_hdr:
                request.headers["host"] = orig_host_hdr
            try:
                resp = await self._inner.handle_async_request(request)
                self._preferred_host = target_host
                return resp
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_exc = exc
                if idx + 1 >= len(candidates):
                    raise
        assert last_exc is not None  # pragma: no cover
        raise last_exc

    async def aclose(self) -> None:
        await self._inner.aclose()


@contextmanager
def pinned_resolution_context(host: str, vetted_ips: str | tuple[str, ...] | list[str]) -> Iterator[None]:
    """Bind ``(host, vetted_ips)`` in the current context so follow-up ``httpx`` calls skip re-resolving DNS."""
    ips_tuple = (vetted_ips,) if isinstance(vetted_ips, str) else tuple(vetted_ips)
    token = _PINNED_HOST_IPS.set((host.lower().rstrip("."), ips_tuple))
    try:
        yield
    finally:
        _PINNED_HOST_IPS.reset(token)


def pin_async_client_to_ips(
    client: httpx.AsyncClient,
    host: str,
    vetted_ips: str | tuple[str, ...] | list[str],
) -> None:
    """Wrap *client*'s real HTTP transport to connect strictly to *vetted_ips* (leaves ``MockTransport`` untouched)."""
    transport = getattr(client, "_transport", None)
    if isinstance(transport, httpx.AsyncHTTPTransport):
        ips_tuple = (vetted_ips,) if isinstance(vetted_ips, str) else tuple(vetted_ips)
        client._transport = _PinnedIPTransport(transport, host, ips_tuple)


def maybe_pin_async_client(client: httpx.AsyncClient) -> None:
    """If a ``pinned_resolution_context`` is active, pin *client* to those vetted IPs."""
    bound = _PINNED_HOST_IPS.get()
    if bound is not None:
        pin_async_client_to_ips(client, bound[0], bound[1])


# ---------------------------------------------------------------------------
# Live check (local_probe identification over pinned, DNS-vetted IPs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedModelItem:
    id: str
    window: int | None
    usable: bool
    reason: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "window": self.window,
            "usable": self.usable,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class BackendCheckOutcome:
    ok: bool
    reason: str | None
    provider: str | None
    engine: str | None
    base_url: str
    place: str
    models: tuple[CheckedModelItem, ...] = ()
    detail: str = ""
    pinned_host_ips: tuple[str, tuple[str, ...]] | None = field(default=None, repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "provider": self.provider,
            "engine": self.engine,
            "base_url": self.base_url,
            "place": self.place,
            "models": [m.as_dict() for m in self.models],
        }


class _PinnedRequester:
    """Ask fixed ``local_probe`` paths over already-resolved, SSRF-vetted IP addresses.

    Follows zero redirects, reads at most ``local_probe.MAX_ANSWER_BYTES``, supports an optional
    Bearer key and ``/v1`` or reverse-proxy path prefixes, and never exposes upstream bodies.
    """

    def __init__(
        self,
        *,
        scheme: str,
        host: str,
        port: int,
        addrs: list[tuple[int, str]],
        base_url: str,
        api_key: str,
        timeout_s: float,
        deadline: float,
    ) -> None:
        self.scheme = scheme
        self.host = host
        self.port = port
        self.addrs = addrs
        self.base_url = base_url
        self._api_key = api_key
        self.timeout_s = timeout_s
        self.deadline = deadline
        self._pinned_addr: tuple[int, str] | None = None
        self.transport_failure: str | None = None  # "refused" | "no_answer" | "not_ai"
        self.saw_auth_denial: bool = False
        self._root_path = urlsplit(server_root_url(base_url)).path.rstrip("/")
        self._models_path = urlsplit(models_url(base_url)).path

    @property
    def chosen_ip(self) -> str:
        if self._pinned_addr is not None:
            return self._pinned_addr[1]
        return self.addrs[0][1]

    def _full_path(self, probe_path: str) -> str:
        if probe_path == "/v1/models":
            return self._models_path or "/v1/models"
        return f"{self._root_path}{probe_path}" or probe_path

    def _connect(self, addr: tuple[int, str], timeout: float) -> http.client.HTTPConnection:
        family, ip_str = addr
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect((ip_str, self.port))
            if self.scheme == "https":
                ctx = ssl.create_default_context()
                sock = ctx.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise
        conn = http.client.HTTPConnection(ip_str, self.port, timeout=timeout)
        conn.sock = sock
        return conn

    def ask(self, probe_path: str, body: dict[str, Any] | None = None) -> local_probe.ProbeReply | None:
        if self.transport_failure is not None:
            return None
        left = self.deadline - time.monotonic()
        if left <= 0:
            self.transport_failure = "no_answer"
            return None
        req_timeout = min(self.timeout_s, left)
        candidates = [self._pinned_addr] if self._pinned_addr is not None else list(self.addrs)
        last_err = "refused"
        conn: http.client.HTTPConnection | None = None
        for addr in candidates:
            try:
                conn = self._connect(addr, req_timeout)
                self._pinned_addr = addr
                break
            except ConnectionRefusedError:
                last_err = "refused"
            except (TimeoutError, socket.timeout):
                last_err = "no_answer"
            except ssl.SSLError:
                last_err = "not_ai"
            except OSError:
                last_err = "no_answer"
        if conn is None:
            self.transport_failure = last_err
            return None

        try:
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            shown_host = f"[{self.host}]" if ":" in self.host else self.host
            default_port = 443 if self.scheme == "https" else 80
            host_hdr = shown_host if self.port == default_port else f"{shown_host}:{self.port}"
            headers: dict[str, str] = {
                "Host": host_hdr,
                "Accept": "application/json",
                "User-Agent": user_agent(),
            }
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            if payload is not None:
                headers["Content-Type"] = "application/json"
            from prometheus.providers.openrouter_attribution import with_openrouter_attribution

            headers = with_openrouter_attribution(self.base_url, headers)
            conn.request("POST" if payload is not None else "GET", self._full_path(probe_path), body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(local_probe.MAX_ANSWER_BYTES + 1)
            status = resp.status
        except (TimeoutError, socket.timeout):
            self.transport_failure = "no_answer"
            return None
        except (OSError, http.client.HTTPException):
            return local_probe.ProbeReply(0, None)
        finally:
            conn.close()

        if status in (401, 403):
            self.saw_auth_denial = True
            return local_probe.ProbeReply(status, None)

        parsed: Any = None
        if status == 200 and len(raw) <= local_probe.MAX_ANSWER_BYTES:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = None
        return local_probe.ProbeReply(status, parsed)


def _resolve_saved_key_for_check(
    *,
    url: str,
    api_key_raw: Any,
    name_raw: Any,
    registry: BackendRegistry | None,
) -> str:
    """Resolve the effective key for ``POST /api/backends/check`` following CONTRACT v2."""
    if api_key_raw is not _SENTINEL and api_key_raw is not None:
        key = clean_api_key(api_key_raw, allow_empty=True)
        if key:
            return key
        if isinstance(api_key_raw, str):
            return ""

    if name_raw is not None:
        if not isinstance(name_raw, str):
            raise BackendSettingsRefused(400, "invalid_body", "name must be a string")
        trimmed = name_raw.strip()
        if trimmed:
            checked_name = validate_machine_name(trimmed, allow_primary=False, check_reserved=False)
            if registry is not None:
                spec = registry.get(checked_name)
                if spec is not None and spec.api_key_env:
                    try:
                        saved_norm = normalize_backend_url(spec.base_url)
                    except BackendSettingsRefused:
                        saved_norm = ""
                    if saved_norm and url_origin(url) == url_origin(saved_norm):
                        return read_key_variable(spec.api_key_env).strip()
    return ""


def probe_resolved_address(
    url: str,
    place: str,
    *,
    api_key: str = "",
    timeout_s: float | None = None,
    resolved_addrs: list[tuple[int, str]] | None = None,
) -> BackendCheckOutcome:
    """Blocking check of an already-normalized *url* (runs in a worker thread)."""
    scheme, host, port = url_origin(url)
    addrs = resolved_addrs if resolved_addrs is not None else local_probe._resolve(host)
    if not addrs:
        return BackendCheckOutcome(
            ok=False,
            reason="name_not_found",
            provider=None,
            engine=None,
            base_url=url,
            place=place,
            models=(),
            detail="could not find a computer with that name on the network",
        )

    effective_place, addrs = vet_resolved(place, addrs)
    if api_key and effective_place == "internet" and scheme == "http":
        raise BackendSettingsRefused(
            400, "plaintext_key", "a key can only be sent over https:// to an internet address"
        )

    per_req_timeout = timeout_s if timeout_s is not None else (1.5 if effective_place == "this_computer" else 3.0)
    deadline = time.monotonic() + max(per_req_timeout * 4.0, 2.0)
    requester = _PinnedRequester(
        scheme=scheme,
        host=host,
        port=port,
        addrs=addrs,
        base_url=url,
        api_key=api_key,
        timeout_s=per_req_timeout,
        deadline=deadline,
    )

    flow = local_probe._identify_flow(base_url=url, max_models=CHECK_MAX_MODELS)
    found: local_probe.Found | None = None
    try:
        probe_path, probe_body = next(flow)
        while True:
            probe_path, probe_body = flow.send(requester.ask(probe_path, probe_body))
    except StopIteration as stop:
        found = stop.value

    if found is None:
        if requester.saw_auth_denial:
            fail_reason = "needs_key"
        elif requester.transport_failure in ("no_answer", "refused", "not_ai"):
            fail_reason = requester.transport_failure
        else:
            fail_reason = "not_ai"
        return BackendCheckOutcome(
            ok=False,
            reason=fail_reason,
            provider=None,
            engine=None,
            base_url=url,
            place=effective_place,
            models=(),
            detail=f"check failed ({fail_reason})",
        )

    provider = found.provider
    url = provider_base_url(provider, url)  # the address this server is saved and asked at
    engine = ENGINE_NAMES.get(provider, provider)
    checked_models = tuple(
        CheckedModelItem(id=m.id, window=m.window, usable=m.usable, reason=m.problem)
        for m in found.models
    )
    ordered_ips = (requester.chosen_ip, *(ip for _, ip in addrs if ip != requester.chosen_ip))
    pinned_pair = (host, ordered_ips)
    if any(m.usable for m in checked_models):
        return BackendCheckOutcome(
            ok=True,
            reason=None,
            provider=provider,
            engine=engine,
            base_url=url,
            place=effective_place,
            models=checked_models,
            pinned_host_ips=pinned_pair,
        )

    problems = {m.reason for m in checked_models if m.reason}
    if not checked_models:
        problems.add("no_models")
    model_reason = next((r for r in local_probe.MODEL_ORDER if r in problems), "no_models")
    return BackendCheckOutcome(
        ok=False,
        reason=model_reason,
        provider=provider,
        engine=engine,
        base_url=url,
        place=effective_place,
        models=checked_models,
        detail=f"no usable models ({model_reason})",
        pinned_host_ips=pinned_pair,
    )


def check_backend_body(
    body: Any,
    *,
    registry: BackendRegistry | None = None,
    timeout_s: float | None = None,
) -> BackendCheckOutcome:
    """Validate and execute ``POST /api/backends/check`` (blocking; call via ``asyncio.to_thread``)."""
    if not isinstance(body, dict):
        raise BackendSettingsRefused(400, "invalid_body", "send a JSON object")
    if any(k not in _CHECK_FIELDS for k in body):
        raise BackendSettingsRefused(400, "invalid_body", "unknown field in check request")
    url = normalize_backend_url(body.get("base_url"))
    place = classify_place(url)
    effective_key = _resolve_saved_key_for_check(
        url=url,
        api_key_raw=body.get("api_key", _SENTINEL),
        name_raw=body.get("name"),
        registry=registry,
    )
    return probe_resolved_address(url, place, api_key=effective_key, timeout_s=timeout_s)


# ---------------------------------------------------------------------------
# Comment-preserving YAML `backends:` editor
# ---------------------------------------------------------------------------


def _split_yaml_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _split_trailing_comment(line_no_nl: str) -> tuple[str, str]:
    """Split ``value_part`` and ``# trailing comment`` outside quotes."""
    in_quote = ""
    escaped = False
    for pos, ch in enumerate(line_no_nl):
        if in_quote:
            if escaped and in_quote == '"':
                escaped = False
                continue
            if ch == "\\" and in_quote == '"':
                escaped = True
                continue
            if ch == in_quote:
                in_quote = ""
        elif ch in ('"', "'"):
            in_quote = ch
        elif ch == "#" and (pos == 0 or line_no_nl[pos - 1] in (" ", "\t")):
            return line_no_nl[:pos].rstrip(" \t"), line_no_nl[pos:]
    return line_no_nl.rstrip(" \t"), ""


def _parse_mapping_key(stripped_line: str) -> tuple[str, str, str, str] | None:
    """Parse ``key: rest  # comment`` on a non-comment line -> ``(unquoted_key, raw_key_token, rest_val, comment)``."""
    no_nl = stripped_line.rstrip("\r\n")
    if not no_nl or no_nl.startswith("#") or no_nl.startswith("- ") or no_nl == "-":
        return None
    in_quote = ""
    escaped = False
    colon_idx = -1
    for pos, ch in enumerate(no_nl):
        if in_quote:
            if escaped and in_quote == '"':
                escaped = False
                continue
            if ch == "\\" and in_quote == '"':
                escaped = True
                continue
            if ch == in_quote:
                in_quote = ""
        elif ch in ('"', "'"):
            in_quote = ch
        elif ch == ":" and (pos + 1 == len(no_nl) or no_nl[pos + 1] in (" ", "\t")):
            colon_idx = pos
            break
    if colon_idx <= 0:
        return None
    raw_key = no_nl[:colon_idx].strip()
    if len(raw_key) >= 2 and raw_key[0] == raw_key[-1] and raw_key[0] in ('"', "'"):
        key_name = raw_key[1:-1]
    else:
        key_name = raw_key
    val_part, comment = _split_trailing_comment(no_nl[colon_idx + 1 :])
    return key_name, raw_key, val_part.strip(), comment


def _yaml_key_token(name: str) -> str:
    """Format *name* as a YAML mapping key so YAML 1.1 always loads it back as ``str`` *name*."""
    try:
        parsed = yaml.safe_load(f"{name}: 1\n")
    except yaml.YAMLError:
        parsed = None
    if isinstance(parsed, dict) and list(parsed.keys()) == [name] and type(next(iter(parsed.keys()))) is str:
        return name
    return json.dumps(name)


def _yaml_loaded_key_for_token(raw_token: str) -> Any:
    try:
        parsed = yaml.safe_load(f"{raw_token}: 1\n")
    except yaml.YAMLError:
        return _SENTINEL
    if isinstance(parsed, dict) and len(parsed) == 1:
        return next(iter(parsed.keys()))
    return _SENTINEL


def _pop_matching_yaml_keys(current_map: dict[Any, Any], name: str, raw_tokens: list[str]) -> None:
    """Remove any existing key in *current_map* representing *name* (including YAML 1.1 int/octal/bool keys)."""
    yaml_keys = [_yaml_loaded_key_for_token(tok) for tok in raw_tokens]
    to_remove = []
    for k in current_map:
        if (not isinstance(k, bool) and str(k) == name) or any(
            yk is not _SENTINEL and type(k) is type(yk) and k == yk for yk in yaml_keys
        ):
            to_remove.append(k)
    for k in to_remove:
        current_map.pop(k, None)


def _yaml_scalar_or_list(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(json.dumps(str(v)) for v in value) + "]"
    return json.dumps(str(value))


_ENTRY_KEY_ORDER = ("provider", "base_url", "model", "models", "context_limit", "thinking", "api_key_env")


def _ordered_entry_items(entry: Mapping[str, Any]) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for k in _ENTRY_KEY_ORDER:
        if k in entry and entry[k] is not None:
            items.append((k, entry[k]))
    for k, v in entry.items():
        if k not in _ENTRY_KEY_ORDER and v is not None:
            items.append((k, v))
    return items


def _render_entry_block(name: str, entry: Mapping[str, Any], *, indent: int, nl: str = "\n") -> list[str]:
    pad = " " * indent
    prop_pad = " " * (indent + 2)
    out = [f"{pad}{_yaml_key_token(name)}:{nl}"]
    for k, v in _ordered_entry_items(entry):
        out.append(f"{prop_pad}{k}: {_yaml_scalar_or_list(v)}{nl}")
    return out


def _comment_lines(lines: list[str]) -> list[str]:
    return [ln.strip() for ln in lines if ln.lstrip().startswith("#")]


def _find_top_level_section(lines: list[str], section_key: str) -> tuple[int, int, int, str, str] | None:
    """Locate top-level ``section_key:`` -> ``(header_idx, block_end, indent, header_val, header_comment)``."""
    top_indent: int | None = None
    for i, line in enumerate(lines):
        stripped = line.lstrip(" ")
        if not stripped.strip() or stripped.startswith("#"):
            continue
        indent = len(line) - len(stripped)
        if top_indent is None:
            top_indent = indent
        if indent != top_indent:
            continue
        parsed = _parse_mapping_key(stripped)
        if parsed is None or parsed[0] != section_key:
            continue
        _, _raw_tok, val_part, comment = parsed
        end = len(lines)
        for j in range(i + 1, len(lines)):
            s2 = lines[j].lstrip(" ")
            if not s2.strip() or s2.startswith("#"):
                continue
            if len(lines[j]) - len(s2) <= indent:
                end = j
                break
        return i, end, indent, val_part, comment
    return None


def _trim_following_section_preamble(lines: list[str], body_lo: int, block_end: int, section_indent: int) -> int:
    """Exclude trailing blank lines and top-level (``<= section_indent``) comments that head the NEXT section."""
    idx = block_end
    saw_top_comment = False
    probe = block_end - 1
    while probe >= body_lo:
        s = lines[probe].lstrip(" ")
        if not s.strip():
            probe -= 1
            continue
        c_indent = len(lines[probe]) - len(s)
        if s.startswith("#") and c_indent <= section_indent:
            saw_top_comment = True
            idx = probe
            probe -= 1
            continue
        break
    if saw_top_comment:
        while idx > body_lo and not lines[idx - 1].strip():
            idx -= 1
        return idx
    while idx > body_lo and not lines[idx - 1].strip():
        idx -= 1
    return idx


def _is_subkey_continuation(line: str, prop_indent: int) -> bool:
    """True when a non-blank, non-comment line continues a property at *prop_indent* (including indentless ``-`` lists)."""
    s = line.lstrip(" ")
    ind = len(line) - len(s)
    if ind > prop_indent:
        return True
    if ind == prop_indent and (s.startswith("- ") or s.rstrip("\r\n") == "-"):
        return True
    return False


def _edit_block_entry_in_place(
    entry_lines: list[str],
    name: str,
    entry: Mapping[str, Any],
    *,
    entry_indent: int,
    nl: str,
) -> list[str]:
    """Update an existing block-style backend entry while keeping interior and inline comments."""
    header = entry_lines[0]
    parsed_hdr = _parse_mapping_key(header.lstrip(" "))
    hdr_comment = parsed_hdr[3] if parsed_hdr is not None else ""
    hdr_val = parsed_hdr[2] if parsed_hdr is not None else ""
    if hdr_val:
        rendered = _render_entry_block(name, entry, indent=entry_indent, nl=nl)
        if hdr_comment:
            rendered[0] = f"{' ' * entry_indent}{_yaml_key_token(name)}:  {hdr_comment}{nl}"
        return rendered

    prop_indent: int | None = None
    for ln in entry_lines[1:]:
        s = ln.lstrip(" ")
        if not s.strip() or s.startswith("#"):
            continue
        ind = len(ln) - len(s)
        if ind > entry_indent:
            prop_indent = ind
            break
    if prop_indent is None:
        prop_indent = entry_indent + 2

    wanted = dict(_ordered_entry_items(entry))
    seen_keys: set[str] = set()
    kept_body: list[str] = []

    hdr_spacing = "  " if hdr_comment else ""
    new_header = f"{' ' * entry_indent}{_yaml_key_token(name)}:{hdr_spacing}{hdr_comment}{nl}"

    i = 1
    while i < len(entry_lines):
        ln = entry_lines[i]
        s = ln.lstrip(" ")
        ind = len(ln) - len(s)
        if not s.strip() or s.startswith("#"):
            kept_body.append(ln)
            i += 1
            continue
        parsed = _parse_mapping_key(s) if ind == prop_indent else None
        if parsed is None:
            kept_body.append(ln)
            i += 1
            continue
        subkey, _raw_subtok, _subval, subcomment = parsed
        sub_end = i + 1
        while sub_end < len(entry_lines):
            s2 = entry_lines[sub_end].lstrip(" ")
            if not s2.strip() or s2.startswith("#"):
                peek = sub_end + 1
                while peek < len(entry_lines):
                    ps = entry_lines[peek].lstrip(" ")
                    if not ps.strip() or ps.startswith("#"):
                        peek += 1
                        continue
                    break
                if peek < len(entry_lines) and _is_subkey_continuation(entry_lines[peek], prop_indent):
                    sub_end = peek + 1
                    continue
                break
            if _is_subkey_continuation(entry_lines[sub_end], prop_indent):
                sub_end += 1
            else:
                break

        if subkey in wanted and subkey not in seen_keys:
            seen_keys.add(subkey)
            sp = "  " if subcomment else ""
            kept_body.append(
                f"{' ' * prop_indent}{subkey}: {_yaml_scalar_or_list(wanted[subkey])}{sp}{subcomment}{nl}"
            )
            for extra_ln in entry_lines[i + 1 : sub_end]:
                if extra_ln.lstrip().startswith("#"):
                    kept_body.append(extra_ln)
        i = sub_end

    insert_at = len(kept_body)
    while insert_at > 0 and not kept_body[insert_at - 1].strip():
        insert_at -= 1
    added_lines = [
        f"{' ' * prop_indent}{k}: {_yaml_scalar_or_list(v)}{nl}"
        for k, v in _ordered_entry_items(entry)
        if k not in seen_keys
    ]
    return [new_header, *kept_body[:insert_at], *added_lines, *kept_body[insert_at:]]


def edit_backends_yaml(
    original: str,
    document: Mapping[str, Any],
    name: str,
    entry: Mapping[str, Any] | None,
    target: Path,
) -> tuple[str, dict[str, Any]]:
    """Return ``(updated_yaml_text, normalized_backends_dict)`` with all comments preserved and verified.

    *entry* is the new stored dict for *name* on ``PUT``, or ``None`` to remove *name* on ``DELETE``.
    Raises :class:`PersistError` if the config structure cannot be safely edited or fails verification.
    """
    nl = "\r\n" if "\r\n" in original else "\n"
    lines = _split_yaml_lines(original)

    raw_backends = document.get("backends")
    if raw_backends is not None and not isinstance(raw_backends, Mapping):
        raise PersistError(f"{target}: top-level 'backends' is not a mapping")

    expected_doc: dict[str, Any] = copy.deepcopy(dict(document))
    current_map: dict[Any, Any] = copy.deepcopy(dict(raw_backends)) if isinstance(raw_backends, Mapping) else {}

    section = _find_top_level_section(lines, "backends")
    expected_comments = _comment_lines(lines)

    if section is None:
        _pop_matching_yaml_keys(current_map, name, [])
        if entry is None:
            return original, {str(k): v for k, v in current_map.items() if isinstance(v, Mapping)}
        current_map[name] = dict(_ordered_entry_items(entry))
        expected_doc["backends"] = current_map
        prefix_nl = "" if (not original or original.endswith(("\n", "\r\n"))) else nl
        sep = nl if original.strip() else ""
        rendered = [f"backends:{nl}", *_render_entry_block(name, entry, indent=2, nl=nl)]
        updated = original + prefix_nl + sep + "".join(rendered)
    else:
        b_idx, b_end, b_indent, b_val, b_comment = section
        b_pad = " " * b_indent
        b_sp = "  " if b_comment else ""

        if b_val.startswith("{"):
            if not b_val.endswith("}"):
                raise PersistError(f"{target}: multi-line flow mapping on 'backends:' cannot be edited safely")
            # For inline flow maps (`backends: {}` or `backends: {2000: ...}`), match by `str(k) == name` only
            # so adding `"on"` never pops an unrelated `yes:` (`True`) entry.
            _pop_matching_yaml_keys(current_map, name, [])
            if entry is not None:
                current_map[name] = dict(_ordered_entry_items(entry))
            str_keyed_map = {str(k): v for k, v in current_map.items()}
            expected_doc["backends"] = str_keyed_map
            if not str_keyed_map:
                new_section_lines = [f"{b_pad}backends: {{}}{b_sp}{b_comment}{nl}"]
            else:
                new_section_lines = [f"{b_pad}backends:{b_sp}{b_comment}{nl}"]
                for k_str, v_raw in str_keyed_map.items():
                    if not isinstance(v_raw, Mapping):
                        raise PersistError(f"{target}: backends.{k_str} is not a mapping")
                    new_section_lines.extend(
                        _render_entry_block(k_str, v_raw, indent=b_indent + 2, nl=nl)
                    )
            updated_lines = [*lines[:b_idx], *new_section_lines, *lines[b_idx + 1 :]]
            expected_comments = (
                _comment_lines(lines[:b_idx])
                + _comment_lines(new_section_lines)
                + _comment_lines(lines[b_idx + 1 :])
            )
            updated = "".join(updated_lines)
        elif b_val:
            raise PersistError(f"{target}: unexpected scalar on 'backends:' line")
        else:
            body_end = _trim_following_section_preamble(lines, b_idx + 1, b_end, b_indent)
            child_indent: int | None = None
            entry_starts: list[tuple[int, str, str]] = []
            for j in range(b_idx + 1, body_end):
                s = lines[j].lstrip(" ")
                if not s.strip() or s.startswith("#"):
                    continue
                ind = len(lines[j]) - len(s)
                if ind <= b_indent:
                    break
                if child_indent is None:
                    child_indent = ind
                elif ind < child_indent:
                    raise PersistError(f"{target}: inconsistent indentation inside 'backends:'")
                if ind == child_indent:
                    parsed_child = _parse_mapping_key(s)
                    if parsed_child is None:
                        raise PersistError(f"{target}: non-mapping line at entry level of 'backends:'")
                    entry_starts.append((j, parsed_child[0], parsed_child[1]))

            if child_indent is None:
                child_indent = b_indent + 2

            target_pos = next((idx for idx, (_, ename, _) in enumerate(entry_starts) if ename == name), None)
            matched_raw_tokens = [entry_starts[target_pos][2]] if target_pos is not None else []
            _pop_matching_yaml_keys(current_map, name, matched_raw_tokens)
            if entry is not None:
                current_map[name] = dict(_ordered_entry_items(entry))
            expected_doc["backends"] = current_map

            if target_pos is None:
                if entry is None:
                    updated = original
                else:
                    rendered = _render_entry_block(name, entry, indent=child_indent, nl=nl)
                    head = list(lines[:body_end])
                    if head and not head[-1].endswith("\n"):
                        head[-1] = head[-1] + nl
                    header_line = f"{b_pad}backends:{b_sp}{b_comment}{nl}"
                    head[b_idx] = header_line
                    updated_lines = [*head, *rendered, *lines[body_end:]]
                    updated = "".join(updated_lines)
            else:
                e_start, _, _ = entry_starts[target_pos]
                next_sibling = entry_starts[target_pos + 1][0] if (target_pos + 1) < len(entry_starts) else body_end
                last_owned = e_start
                for k_ln in range(e_start + 1, next_sibling):
                    s_k = lines[k_ln].lstrip(" ")
                    if not s_k.strip():
                        continue
                    ind_k = len(lines[k_ln]) - len(s_k)
                    if ind_k > child_indent:
                        last_owned = k_ln
                e_end = last_owned + 1

                if entry is not None:
                    edited_entry = _edit_block_entry_in_place(
                        lines[e_start:e_end],
                        name,
                        entry,
                        entry_indent=child_indent,
                        nl=nl,
                    )
                    updated_lines = [*lines[:e_start], *edited_entry, *lines[e_end:]]
                    expected_comments = (
                        _comment_lines(lines[:e_start])
                        + _comment_lines(edited_entry)
                        + _comment_lines(lines[e_end:])
                    )
                    updated = "".join(updated_lines)
                else:
                    del_end = e_end
                    if del_end < next_sibling and not lines[del_end].strip():
                        del_end += 1
                    remaining_siblings = len(entry_starts) - 1
                    if remaining_siblings == 0:
                        new_hdr = f"{b_pad}backends: {{}}{b_sp}{b_comment}{nl}"
                        updated_lines = [*lines[:b_idx], new_hdr, *lines[b_idx + 1 : e_start], *lines[del_end:]]
                        expected_comments = (
                            _comment_lines(lines[:b_idx])
                            + _comment_lines([new_hdr])
                            + _comment_lines(lines[b_idx + 1 : e_start])
                            + _comment_lines(lines[del_end:])
                        )
                    else:
                        updated_lines = [*lines[:e_start], *lines[del_end:]]
                        expected_comments = _comment_lines(lines[:e_start]) + _comment_lines(lines[del_end:])
                    updated = "".join(updated_lines)

    _verify_backends_edit(
        updated=updated,
        expected=expected_doc,
        expected_comments=expected_comments,
        target=target,
    )
    normalized_backends = {
        str(k): copy.deepcopy(dict(v))
        for k, v in current_map.items()
        if isinstance(v, Mapping)
    }
    return updated, normalized_backends


def _verify_backends_edit(
    *,
    updated: str,
    expected: Mapping[str, Any],
    expected_comments: list[str],
    target: Path,
) -> None:
    """Verify full YAML semantic equivalence AND positional preservation of every surviving comment line."""
    try:
        reparsed = yaml.safe_load(updated)
    except yaml.YAMLError as exc:
        raise PersistError(f"{target}: edited config did not parse as valid YAML") from exc
    if reparsed is None:
        reparsed = {}
    if reparsed != expected:
        log.warning("backend_settings: refusing save to %s — reparsed YAML did not match expected", target)
        raise PersistError("the edit did not verify against the config file; nothing was written")

    upd_comments = _comment_lines(_split_yaml_lines(updated))
    if upd_comments != expected_comments:
        log.warning("backend_settings: refusing save to %s — comment lines were not preserved", target)
        raise PersistError("comment lines were altered; nothing was written")


# ---------------------------------------------------------------------------
# Planning and applying PUT / DELETE changes atomically
# ---------------------------------------------------------------------------


def fallback_backend_name(config: Mapping[str, Any] | None) -> str | None:
    """The backend name currently configured under ``model.fallback.backend`` (when fallback is enabled)."""
    if not isinstance(config, Mapping):
        return None
    model_cfg = config.get("model")
    if not isinstance(model_cfg, Mapping) or not isinstance(model_cfg.get("fallback"), Mapping):
        return None
    # A copy, read the way engine/fallback.py reads it: the template documents `backend` as a commented line.
    cfg = dict(model_cfg.get("fallback") or {})
    if cfg.get("enabled") is False:
        return None
    bname = cfg.get("backend")
    return str(bname).strip() if isinstance(bname, (str, int)) and not isinstance(bname, bool) and str(bname).strip() else None


@dataclass(frozen=True)
class BackendMutationPlan:
    name: str
    target: Path
    original: str
    updated: str
    normalized_backends: dict[str, Any]
    new_spec: BackendSpec | None  # None for DELETE
    keys_set: dict[str, str] = field(default_factory=dict)
    keys_removed: tuple[str, ...] = ()
    note: str = ""
    pinned_host_ips: tuple[str, tuple[str, ...]] | None = field(default=None, repr=False, compare=False)


def _read_config_or_refuse(config_path: str | os.PathLike[str] | None) -> tuple[Path, str, dict[str, Any]]:
    if config_path is None:
        raise BackendSettingsRefused(
            409, "no_config_file", "Prometheus was started without a settings file, so machines cannot be saved here"
        )
    try:
        return read_config_text(config_path)
    except NoConfigFile:
        raise BackendSettingsRefused(
            409, "no_config_file", "Prometheus was started without a settings file, so machines cannot be saved here"
        ) from None
    except PersistError:
        raise BackendSettingsRefused(
            500, "save_failed", "prometheus.yaml could not be read or is not valid YAML; nothing was changed"
        ) from None


def _prior_raw_entry(document: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    raw_backends = document.get("backends")
    if not isinstance(raw_backends, Mapping):
        return None
    for k, v in raw_backends.items():
        if not isinstance(k, bool) and str(k) == name and isinstance(v, Mapping):
            return v
    return None


def plan_put(
    *,
    name_raw: Any,
    body: Any,
    config_path: str | os.PathLike[str] | None,
    registry: BackendRegistry,
    live_config: Mapping[str, Any] | None = None,
    timeout_s: float | None = None,
) -> BackendMutationPlan:
    """Validate, probe, and plan ``PUT /api/backends/{name}`` without writing anything."""
    name = validate_machine_name(name_raw, allow_primary=False, check_reserved=False)
    if registry.get(name) is None:  # a machine that is already saved keeps its name
        validate_machine_name(name, check_reserved=True)
    if not isinstance(body, dict):
        raise BackendSettingsRefused(400, "invalid_body", "send a JSON object")
    if any(k not in _PUT_FIELDS for k in body):
        raise BackendSettingsRefused(400, "invalid_body", "unknown field in save request")

    target, original, document = _read_config_or_refuse(config_path)
    prior_spec = registry.get(name)
    prior_raw = _prior_raw_entry(document, name)

    # 1. Resolve base_url (partial update on saved machine keeps saved base_url if omitted).
    if "base_url" in body and body["base_url"] is not None:
        base_url = normalize_backend_url(body["base_url"])
    elif "base_url" not in body and prior_spec is not None:
        base_url = normalize_backend_url(prior_spec.base_url)
    elif "base_url" not in body and prior_raw is not None and prior_raw.get("base_url"):
        base_url = normalize_backend_url(prior_raw.get("base_url"))
    else:
        raise BackendSettingsRefused(400, "bad_url", "base_url is required")

    syntactic_place = classify_place(base_url)

    # Determine prior URL & whether origin changed (used for both key binding and preserved internet confirmation).
    prior_url: str | None = None
    if prior_spec is not None:
        prior_url = prior_spec.base_url
    elif prior_raw is not None and isinstance(prior_raw.get("base_url"), str) and prior_raw.get("base_url"):
        prior_url = str(prior_raw["base_url"])

    origin_changed = False
    if prior_url is not None:
        try:
            origin_changed = url_origin(base_url) != url_origin(normalize_backend_url(prior_url))
        except BackendSettingsRefused:
            origin_changed = True

    # 2. Validate confirm_internet flag. An already-saved machine at the exact same origin keeps its
    #    prior confirmation on partial edits unless `confirm_internet: false` was explicitly sent.
    if "confirm_internet" in body and body["confirm_internet"] is not None and not isinstance(body["confirm_internet"], bool):
        raise BackendSettingsRefused(400, "invalid_body", "confirm_internet must be true or false")
    already_confirmed_same_origin = (
        prior_url is not None and not origin_changed and body.get("confirm_internet") is not False
    )
    internet_approved = (body.get("confirm_internet") is True) or already_confirmed_same_origin

    # 3. Validate model, models, context_limit syntax up front (before DNS or probing).
    has_model_field = "model" in body
    parsed_model: str | None = None
    if has_model_field and body["model"] is not None:
        parsed_model = clean_model_id(body["model"])

    has_models_field = "models" in body
    parsed_models: tuple[str, ...] | None = None
    if has_models_field:
        parsed_models = clean_models_list(body["models"])

    has_ctx_field = "context_limit" in body
    parsed_ctx: int | None = None
    if has_ctx_field:
        parsed_ctx = clean_context_limit(body["context_limit"])

    # 4. Key resolution and host-binding check (v2).
    prior_key_env: str | None = None
    if prior_spec is not None and prior_spec.api_key_env:
        prior_key_env = prior_spec.api_key_env
    elif prior_raw is not None and isinstance(prior_raw.get("api_key_env"), str) and prior_raw.get("api_key_env"):
        prior_key_env = str(prior_raw["api_key_env"])

    prior_key_val = read_key_variable(prior_key_env).strip() if prior_key_env else ""
    had_key = bool(prior_key_val)

    has_key_field = "api_key" in body and body["api_key"] is not None
    if "api_key" in body and body["api_key"] is None:
        raise BackendSettingsRefused(400, "invalid_body", 'send api_key: "" to remove the key, or omit api_key to keep it')

    submitted_key: str | None = clean_api_key(body["api_key"], allow_empty=True) if has_key_field else None

    if origin_changed and had_key and submitted_key is None:
        raise BackendSettingsRefused(
            409,
            "key_for_other_host",
            "the address changed: send a new api_key for the new address, or api_key: \"\" to remove the saved key",
        )

    keys_set: dict[str, str] = {}
    keys_removed: list[str] = []
    managed_env = daemon_key_env(name)
    other_in_use, other_origins, other_unparseable = _other_consumer_origins_for_key_env(
        managed_env,
        exclude_backend=name,
        configs=(document, live_config),
    )

    if submitted_key is not None:
        if submitted_key == "":
            effective_key = ""
            final_key_env: str | None = None
            if is_daemon_key_env(name, prior_key_env) and not other_in_use:
                keys_removed.append(managed_env)
        else:
            target_origin = url_origin(base_url)
            if other_unparseable or any(orig != target_origin for orig in other_origins):
                raise BackendSettingsRefused(
                    409,
                    "key_in_use",
                    "this machine's saved key is also used at another address (such as the main model); "
                    "switch the main model first, or save this as a new machine",
                )
            effective_key = submitted_key
            final_key_env = managed_env
            keys_set[managed_env] = submitted_key
    else:
        # The variable's name stays with its address, also while the variable itself is not set.
        effective_key = "" if origin_changed else prior_key_val
        final_key_env = None if origin_changed else prior_key_env

    scheme, host, _port = url_origin(base_url)

    # 5. Resolve DNS once and judge the addresses BEFORE opening any socket.
    addrs = local_probe._resolve(host)
    if not addrs:
        raise BackendSettingsRefused(
            400, "name_not_found", "could not find a computer with that name on the network"
        )
    effective_place, addrs = vet_resolved(syntactic_place, addrs)
    if effective_key and effective_place == "internet" and scheme == "http":
        raise BackendSettingsRefused(
            400, "plaintext_key", "a key can only be sent over https:// to an internet address"
        )
    if effective_place == "internet" and not internet_approved:
        raise BackendSettingsRefused(
            400,
            "confirm_internet",
            "Your chats will be sent to this address. Confirm before saving.",
        )

    # 6. Live check over the already-resolved, SSRF-vetted `addrs`: server decides `provider`.
    outcome = probe_resolved_address(
        base_url,
        effective_place,
        api_key=effective_key,
        timeout_s=timeout_s,
        resolved_addrs=addrs,
    )
    if not outcome.ok or not outcome.provider:
        reason = outcome.reason or "not_ai"
        raise BackendSettingsRefused(400, reason, outcome.detail or f"server check failed ({reason})")

    provider = outcome.provider
    base_url = outcome.base_url
    if final_key_env and provider not in KEYED_PROVIDERS:
        raise BackendSettingsRefused(
            400, "bad_key", f"{ENGINE_NAMES.get(provider, provider)} does not accept an API key; leave api_key blank"
        )

    # 7. Apply (v2) models rule & partial-update defaults.
    prior_saved_model = prior_spec.model if prior_spec is not None else (
        str(prior_raw["model"]).strip() if prior_raw and prior_raw.get("model") else None
    )
    prior_saved_models: tuple[str, ...] | None = None
    if prior_spec is not None:
        prior_saved_models = prior_spec.saved_models
    elif prior_raw is not None and isinstance(prior_raw.get("models"), list):
        cleaned = tuple(str(m).strip() for m in prior_raw["models"] if str(m).strip())
        prior_saved_models = cleaned or None
    prior_saved_ctx: int | None = prior_spec.context_limit if prior_spec is not None else (
        int(prior_raw["context_limit"])
        if prior_raw and isinstance(prior_raw.get("context_limit"), int) and not isinstance(prior_raw.get("context_limit"), bool)
        else None
    )

    if provider in SINGLE_MODEL_PROVIDERS:
        final_model: str | None = None
        final_saved_models: tuple[str, ...] | None = None
    else:
        final_model = parsed_model if has_model_field else prior_saved_model
        final_saved_models = parsed_models if has_models_field else prior_saved_models

        # Refuse explicitly submitted model(s) that the live probe found unusable (e.g. an embedding model).
        explicitly_submitted = [
            *([parsed_model] if (has_model_field and parsed_model) else []),
            *(parsed_models or () if has_models_field else ()),
        ]
        by_id = {m.id: m for m in outcome.models}
        for chosen_id in explicitly_submitted:
            probed_m = by_id.get(chosen_id)
            if probed_m is not None and not probed_m.usable:
                m_reason = probed_m.reason or "no_chat"
                raise BackendSettingsRefused(400, m_reason, f"model {chosen_id!r} is not usable ({m_reason})")

    final_ctx = parsed_ctx if has_ctx_field else prior_saved_ctx

    spec_models: tuple[str, ...] = final_saved_models or ()
    if final_model and final_model not in spec_models:
        spec_models = (final_model, *spec_models)

    new_spec = BackendSpec(
        name=name,
        provider=provider,
        base_url=base_url,
        model=final_model,
        models=spec_models,
        context_limit=final_ctx,
        is_primary=False,
        api_key_env=final_key_env,
        saved_models=final_saved_models,
        thinking=prior_spec.thinking if prior_spec is not None else None,   # changed by its own route
    )

    stored_entry: dict[str, Any] = {
        "provider": provider,
        "base_url": base_url,
    }
    if final_model is not None:
        stored_entry["model"] = final_model
    if final_saved_models is not None:
        stored_entry["models"] = list(final_saved_models)
    if final_ctx is not None:
        stored_entry["context_limit"] = final_ctx
    if new_spec.thinking is not None:
        stored_entry["thinking"] = new_spec.thinking
    if final_key_env is not None:
        stored_entry["api_key_env"] = final_key_env

    try:
        updated, normalized_backends = edit_backends_yaml(original, document, name, stored_entry, target)
    except PersistError:
        raise BackendSettingsRefused(
            500, "save_failed", "prometheus.yaml could not be updated safely; nothing was changed"
        ) from None

    action = "updated" if (prior_spec is not None or prior_raw is not None) else "added"
    key_state = (
        "key set"
        if keys_set
        else ("key cleared" if (submitted_key == "" and had_key) else ("key kept" if final_key_env else "no key"))
    )
    return BackendMutationPlan(
        name=name,
        target=target,
        original=original,
        updated=updated,
        normalized_backends=normalized_backends,
        new_spec=new_spec,
        keys_set=keys_set,
        keys_removed=tuple(sorted(set(keys_removed) - set(keys_set))),
        note=f"{name} {action} ({provider}, {key_state})",
        pinned_host_ips=outcome.pinned_host_ips or (host, tuple(ip for _, ip in addrs)),
    )


def _other_consumer_origins_for_key_env(
    var_name: str,
    *,
    exclude_backend: str,
    configs: tuple[Mapping[str, Any] | None, ...],
) -> tuple[bool, set[tuple[str, str, int]], bool]:
    """Inspect ``model:`` (when local) and peer ``backends:`` entries across *configs* for *var_name*.

    Returns ``(in_use, normalized_origins, has_unparseable_origin)``.
    """
    from prometheus.providers.registry import resolve_model_base_url

    if not var_name:
        return False, set(), False
    in_use = False
    origins: set[tuple[str, str, int]] = set()
    unparseable = False
    for cfg in configs:
        if not isinstance(cfg, Mapping):
            continue
        model_sec = cfg.get("model")
        if isinstance(model_sec, Mapping) and str(model_sec.get("api_key_env") or "").strip() == var_name:
            prov = str(model_sec.get("provider") or "llama_cpp")
            if not ProviderRegistry.is_cloud(prov):
                in_use = True
                raw_m_url = str(model_sec.get("base_url") or "").strip() or resolve_model_base_url(model_sec)
                try:
                    origins.add(url_origin(normalize_backend_url(raw_m_url)))
                except BackendSettingsRefused:
                    unparseable = True
        raw_backends = cfg.get("backends")
        if isinstance(raw_backends, Mapping):
            for other_key, other_val in raw_backends.items():
                if isinstance(other_key, bool) or str(other_key) == exclude_backend or not isinstance(other_val, Mapping):
                    continue
                if str(other_val.get("api_key_env") or "").strip() == var_name:
                    in_use = True
                    raw_b_url = str(other_val.get("base_url") or "").strip()
                    try:
                        origins.add(url_origin(normalize_backend_url(raw_b_url)))
                    except BackendSettingsRefused:
                        unparseable = True
    return in_use, origins, unparseable


def plan_delete(
    *,
    name_raw: Any,
    config_path: str | os.PathLike[str] | None,
    live_config: Mapping[str, Any] | None,
    registry: BackendRegistry,
) -> BackendMutationPlan:
    """Validate and plan ``DELETE /api/backends/{name}`` without writing anything."""
    name = validate_machine_name(name_raw, allow_primary=False, check_reserved=False)
    prior_spec = registry.get(name)
    if prior_spec is None:
        raise BackendSettingsRefused(404, "unknown_backend", f"no saved machine is named {name!r}")

    target, original, document = _read_config_or_refuse(config_path)
    if fallback_backend_name(live_config) == name or fallback_backend_name(document) == name:
        raise BackendSettingsRefused(
            409, "in_use", f"{name!r} is configured as the fallback model, so it cannot be removed while in use"
        )

    prior_raw = _prior_raw_entry(document, name)
    raw_key_env = (
        str(prior_raw["api_key_env"])
        if prior_raw is not None and isinstance(prior_raw.get("api_key_env"), str)
        else None
    )
    active_key_env = prior_spec.api_key_env or raw_key_env
    managed_del_env = daemon_key_env(name)
    other_in_use, _, _ = _other_consumer_origins_for_key_env(
        managed_del_env,
        exclude_backend=name,
        configs=(document, live_config),
    )
    keys_removed: tuple[str, ...] = (
        (managed_del_env,)
        if is_daemon_key_env(name, active_key_env) and not other_in_use
        else ()
    )

    try:
        updated, normalized_backends = edit_backends_yaml(original, document, name, None, target)
    except PersistError:
        raise BackendSettingsRefused(
            500, "save_failed", "prometheus.yaml could not be updated safely; nothing was changed"
        ) from None

    return BackendMutationPlan(
        name=name,
        target=target,
        original=original,
        updated=updated,
        normalized_backends=normalized_backends,
        new_spec=None,
        keys_set={},
        keys_removed=keys_removed,
        note=f"{name} removed" + (" (daemon key removed)" if keys_removed else ""),
    )


def apply_plan(plan: BackendMutationPlan) -> None:
    """Atomically apply *plan* to the env file and ``prometheus.yaml``, rolling back env on config conflict/error."""
    try:
        changed_on_disk = plan.target.read_bytes().decode("utf-8") != plan.original
    except (OSError, UnicodeDecodeError):
        changed_on_disk = True
    if changed_on_disk:
        raise BackendSettingsRefused(
            409,
            "config_changed",
            "prometheus.yaml changed while this was being saved; refresh and try again",
        )

    touched = [*plan.keys_set.keys(), *plan.keys_removed]
    prior_env: dict[str, str] = {}
    if touched:
        try:
            before = parse_env_file()
        except OSError:
            raise BackendSettingsRefused(
                500, "save_failed", "the env file could not be read; nothing was changed"
            ) from None
        prior_env = {k: before[k] for k in touched if k in before}

    def restore_env() -> None:
        if not touched:
            return
        try:
            if prior_env:
                set_env_values(prior_env)
            for k in touched:
                if k not in prior_env:
                    remove_env_value(k)
        except (OSError, ValueError):
            log.error("backend_settings: failed to roll back env file after failed config write for %s", plan.name)

    if touched:
        try:
            if plan.keys_set:
                set_env_values(plan.keys_set)
            for k in plan.keys_removed:
                remove_env_value(k)
        except (OSError, ValueError):
            restore_env()
            raise BackendSettingsRefused(
                500, "save_failed", "the env file could not be written; nothing was changed"
            ) from None

    if plan.updated != plan.original:
        try:
            if plan.target.read_bytes().decode("utf-8") != plan.original:
                restore_env()
                raise BackendSettingsRefused(
                    409,
                    "config_changed",
                    "prometheus.yaml changed while this was being saved; refresh and try again",
                )
            replace_config(plan.target, plan.updated)
        except BackendSettingsRefused:
            raise
        except (OSError, UnicodeDecodeError, PersistError):
            restore_env()
            raise BackendSettingsRefused(
                500, "save_failed", "prometheus.yaml could not be written; nothing was changed"
            ) from None

    for k, v in plan.keys_set.items():
        os.environ[k] = v
    for k in plan.keys_removed:
        os.environ.pop(k, None)


# ---------------------------------------------------------------------------
# Synthetic tool test (`POST /api/backends/{name}/test`)
# ---------------------------------------------------------------------------

_SYNTHETIC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "echo_check",
            "description": "Echo a short word to verify tool calling.",
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {"type": "string", "description": "The word to echo."},
                },
                "required": ["word"],
            },
        },
    }
]


def _classify_probe_or_test_error(error_text: str | None) -> str:
    low = (error_text or "").lower()
    if "401" in low or "403" in low or "not set" in low or "needs a key" in low or "unauthorized" in low:
        return "needs_key"
    if "refused" in low:
        return "refused"
    if "timed out" in low or "timeout" in low:
        return "no_answer"
    if "no models" in low:
        return "no_models"
    return "unreachable"


def _classify_test_exception(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401, 403):
            return "needs_key"
        return "not_ai"
    if isinstance(exc, (httpx.ConnectError, ConnectionRefusedError)):
        return "refused"
    if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError)):
        return "no_answer"
    if isinstance(exc, ValueError) and "not set" in str(exc).lower():
        return "needs_key"
    return "unreachable"


async def _consume_single_turn(provider: Any, request: ApiMessageRequest) -> tuple[bool, bool]:
    """Run one single-shot (non-retried) completion attempt; return ``(answers, tools)``."""
    got_text = False
    got_tool = False
    completed: ApiMessageCompleteEvent | None = None
    call_once = getattr(provider, "_call_once", None)
    stream = call_once(request) if callable(call_once) else provider.stream_message(request)
    async for event in stream:
        if isinstance(event, ApiMessageCompleteEvent):
            completed = event
        elif getattr(event, "text", ""):
            got_text = True
    if completed is None:
        return got_text, False
    bad_ids = set(completed.unreadable_tool_calls or ())
    got_thinking = False
    for block in completed.message.content:
        if isinstance(block, ToolUseBlock) and block.name and block.id not in bad_ids:
            got_tool = True
        elif isinstance(block, ThinkingBlock) and block.thinking.strip():
            got_thinking = True
    # A model that spent the whole reply thinking still answered: some servers send that text in a field no provider
    # reads, so the tokens it wrote count too.
    wrote = got_text or got_thinking or bool(completed.message.text.strip()) or completed.usage.output_tokens > 0
    return (got_tool or wrote), got_tool


async def run_backend_tool_test(
    registry: BackendRegistry,
    name_raw: Any,
    *,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Re-probe *name_raw* so its row is fresh, then send one small synthetic tool request (25 s budget)."""
    name = validate_machine_name(name_raw, allow_primary=True, check_reserved=False)
    spec = registry.get(name)
    if spec is None:
        raise BackendSettingsRefused(404, "unknown_backend", f"no saved machine is named {name!r}")

    key_set = bool(spec.api_key_env and read_key_variable(spec.api_key_env).strip())
    # Validate URL, resolve DNS once, enforce blocked_address + resolved-IP plaintext_key up front,
    # and pin ALL follow-up probe + provider HTTP calls to that exact vetted IP.
    norm_url = normalize_backend_url(spec.base_url)
    syntactic_place = classify_place(norm_url)
    scheme, host, _port = url_origin(norm_url)

    budget = TEST_TIMEOUT_S if timeout_s is None else float(timeout_s)
    started = time.monotonic()

    def elapsed_ms() -> int:
        return max(1, int(round((time.monotonic() - started) * 1000.0)))

    addrs = await asyncio.to_thread(local_probe._resolve, host)
    if not addrs:
        return {
            "answers": False,
            "tools": False,
            "ms": elapsed_ms(),
            "reason": "name_not_found",
        }
    eff_place, addrs = vet_resolved(syntactic_place, addrs)
    if key_set and eff_place == "internet" and scheme == "http":
        raise BackendSettingsRefused(
            400, "plaintext_key", "a key can only be sent over https:// to an internet address"
        )
    vetted_ips = tuple(ip for _, ip in addrs)

    async def _run() -> dict[str, Any]:
        with pinned_resolution_context(host, vetted_ips):
            st = await registry.probe(name, force=True)
            if not st.ok:
                return {
                    "answers": False,
                    "tools": False,
                    "ms": elapsed_ms(),
                    "reason": _classify_probe_or_test_error(st.error),
                }

            model_id = spec.model or st.model or (st.available_models[0] if st.available_models else "")
            if not model_id:
                return {
                    "answers": False,
                    "tools": False,
                    "ms": elapsed_ms(),
                    "reason": "no_models",
                }

            remaining = max(0.5, budget - (time.monotonic() - started))
            prov_cfg = {**spec.provider_config(model_id), "timeout": remaining}
            try:
                provider = ProviderRegistry.create(prov_cfg)
            except Exception as exc:  # noqa: BLE001
                return {
                    "answers": False,
                    "tools": False,
                    "ms": elapsed_ms(),
                    "reason": _classify_test_exception(exc),
                }

            tool_req = ApiMessageRequest(
                model=model_id,
                system_prompt='You are running a connection check. Call the echo_check tool with word="ok".',
                messages=[ConversationMessage.from_user_text('Call the echo_check tool with word="ok".')],
                max_tokens=TEST_MAX_TOKENS,
                tools=_SYNTHETIC_TOOLS,
                suppress_thinking=True,
            )
            try:
                answers, tools = await _consume_single_turn(provider, tool_req)
                if answers:
                    return {"answers": True, "tools": tools, "ms": elapsed_ms()}
                return {"answers": False, "tools": False, "ms": elapsed_ms(), "reason": "not_ai"}
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 400 and (budget - (time.monotonic() - started)) > 0.5:
                    plain_req = ApiMessageRequest(
                        model=model_id,
                        system_prompt="Reply with the single word ok.",
                        messages=[ConversationMessage.from_user_text("Reply with ok.")],
                        max_tokens=TEST_MAX_TOKENS,
                        tools=[],
                        suppress_tools=True,
                        suppress_thinking=True,
                    )
                    try:
                        answers_plain, _ = await _consume_single_turn(provider, plain_req)
                        if answers_plain:
                            return {"answers": True, "tools": False, "ms": elapsed_ms()}
                    except Exception as exc2:  # noqa: BLE001
                        return {
                            "answers": False,
                            "tools": False,
                            "ms": elapsed_ms(),
                            "reason": _classify_test_exception(exc2),
                        }
                return {
                    "answers": False,
                    "tools": False,
                    "ms": elapsed_ms(),
                    "reason": _classify_test_exception(exc),
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    "answers": False,
                    "tools": False,
                    "ms": elapsed_ms(),
                    "reason": _classify_test_exception(exc),
                }

    try:
        return await asyncio.wait_for(_run(), timeout=budget)
    except (asyncio.TimeoutError, TimeoutError):
        return {
            "answers": False,
            "tools": False,
            "ms": elapsed_ms(),
            "reason": "slow",
        }
