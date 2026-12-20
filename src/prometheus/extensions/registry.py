"""Extension registry, manifest discovery, and separated read/control proxy.

Security invariants:
- Extensions run out-of-process; no third-party or extension code is ever
  imported into Prometheus.
- Loopback URLs (``127.0.0.1``, ``localhost``, ``::1``) are allowed by default;
  non-loopback URLs require ``allow_remote: true`` explicitly in config.
- Read calls (``manifest``, ``health``, ``status``) use ``url`` + ``token_env``
  ONLY. Write calls (``control/intent``, ``control/confirm``) use
  ``control_url`` + ``control_token_env`` ONLY — a read misconfiguration can
  never reach a write route.
- Public responses NEVER include backend URLs, tokens, or env var names.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
MANIFEST_SAFE_KEYS = frozenset({
    "schema", "name", "version", "kind", "capabilities", "scopes", "api_version", "read_paths", "read_params",
})
_READ_PATH_TEMPLATE_RE = re.compile(r"^/v1(?:/(?:[A-Za-z0-9._-]+|\{[A-Za-z0-9_]+\}))+$")
_READ_PARAM_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
#: One segment of a proxied read path, as the web layer hands it over (already percent-decoded once). No ``%``:
#: a segment that still holds one was encoded twice, and the extension would decode it again (``%2e%2e`` to
#: ``..``, ``%2f`` to ``/``) into a path the allowlist never saw.
_READ_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
#: Hard cap on bytes buffered from ``POST /v1/approval-preview`` before JSON parsing.
_PREVIEW_MAX_RESPONSE_BYTES = 32 * 1024
#: Hard cap on JSON container nesting depth accepted by ``post_read_preview`` before ``json.loads``.
_PREVIEW_MAX_PARSE_DEPTH = 64


def _exceeds_json_depth(raw: bytes, max_depth: int) -> bool:
    """Return True when raw JSON bytes nest ``{``/``[`` deeper than *max_depth*."""
    depth = 0
    in_string = False
    escaped = False
    for b in raw:
        if in_string:
            if escaped:
                escaped = False
            elif b == 0x5C:  # \
                escaped = True
            elif b == 0x22:  # "
                in_string = False
            continue
        if b == 0x22:  # "
            in_string = True
        elif b in (0x7B, 0x5B):  # { or [
            depth += 1
            if depth > max_depth:
                return True
        elif b in (0x7D, 0x5D):  # } or ]
            if depth > 0:
                depth -= 1
    return False


def sanitize_read_paths(raw: Any) -> list[str]:
    """Keep only safe ``/v1/...`` path templates (no traversal, query, or scheme)."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw[:32]:
        if not isinstance(item, str):
            continue
        p = item.strip()
        if ".." in p or "?" in p or "#" in p:
            continue
        if _READ_PATH_TEMPLATE_RE.match(p):
            if p not in out:
                out.append(p)
    return out


def sanitize_read_params(raw: Any) -> dict[str, list[str]]:
    """Keep only safe ``/v1/...`` path template -> declared query param name lists."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, v in list(raw.items())[:32]:
        if not isinstance(k, str) or not isinstance(v, (list, tuple)):
            continue
        p = k.strip()
        if ".." in p or "?" in p or "#" in p or not _READ_PATH_TEMPLATE_RE.match(p):
            continue
        names: list[str] = []
        for item in v[:16]:
            if not isinstance(item, str):
                continue
            n = item.strip()
            if _READ_PARAM_NAME_RE.fullmatch(n) and n not in names:
                names.append(n)
        out[p] = names
    return out


def _matches_read_template(path: str, template: str) -> bool:
    """Match a concrete ``/v1/...`` path against an allowlisted template."""
    p_parts = path.strip("/").split("/")
    t_parts = template.strip("/").split("/")
    if len(p_parts) != len(t_parts):
        return False
    for p_seg, t_seg in zip(p_parts, t_parts):
        if t_seg.startswith("{") and t_seg.endswith("}"):
            if not p_seg or p_seg in (".", ".."):
                return False
            continue
        if p_seg != t_seg:
            return False
    return True


class ExtensionConfigError(ValueError):
    """Invalid or unsafe extension configuration."""


class ExtensionUnavailable(RuntimeError):
    """Extension service could not be reached or answered an error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        code: str = "extension_unavailable",
        upstream_status: int | None = None,
        unknown: list[str] | None = None,
        accepted: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.upstream_status = upstream_status
        self.unknown = unknown
        self.accepted = accepted


def _upstream_error(status: int) -> ExtensionUnavailable:
    """The error for an Extension that answered *status* (400 or above).

    A 5xx, and the Extension's own 401 or 403 (it refused Prometheus's token), become 502 ``extension_error``
    with ``upstream_status``: passed through, a 401 reads as Prometheus refusing the CLIENT's credential, and a
    client would drop a key that is fine. Any other 4xx keeps its status, as before.
    """
    if status >= 500 or status in (401, 403):
        return ExtensionUnavailable(f"extension answered {status}", status_code=502, code="extension_error",
                                    upstream_status=status)
    return ExtensionUnavailable(f"extension answered {status}", status_code=status, code="extension_error",
                                upstream_status=status)


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    h = host.strip().lower().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _validate_url(url: str, *, allow_remote: bool, label: str) -> str:
    s = (url or "").strip().rstrip("/")
    parsed = urlparse(s)
    if parsed.scheme not in ("http", "https"):
        raise ExtensionConfigError(f"{label}: scheme must be http or https")
    if not parsed.hostname:
        raise ExtensionConfigError(f"{label}: missing host")
    if parsed.username or parsed.password:
        raise ExtensionConfigError(f"{label}: embedded URL credentials are forbidden")
    if not allow_remote and not _is_loopback_host(parsed.hostname):
        raise ExtensionConfigError(
            f"{label}: non-loopback host requires allow_remote: true in config"
        )
    return s


@dataclass(frozen=True)
class ExtensionEntry:
    name: str
    url: str
    enabled: bool = True
    kind: str = "extension"
    token_env: str | None = None
    control_url: str | None = None
    control_token_env: str | None = None
    status_path: str = "/v1/status"
    manifest_path: str = "/integration/manifest"
    health_path: str = "/health"
    read_paths: tuple[str, ...] = ()
    mcp_server: str | None = None
    timeout_s: float = 5.0
    allow_remote: bool = False

    def read_headers(self) -> dict[str, str]:
        if not self.token_env:
            return {}
        tok = os.environ.get(self.token_env, "").strip()
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def control_headers(self) -> dict[str, str]:
        if not self.control_token_env:
            return {}
        tok = os.environ.get(self.control_token_env, "").strip()
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def public_summary(self, *, healthy: bool | None = None, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
        """Sanitized view safe to return over REST — never leaks URLs, keys, or env names."""
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "enabled": self.enabled,
            "has_control": bool(self.control_url),
        }
        if healthy is not None:
            out["healthy"] = healthy
        if manifest is not None:
            out["manifest"] = sanitize_manifest(manifest)
        return out


def sanitize_manifest(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k in sorted(raw):
        if k not in MANIFEST_SAFE_KEYS:
            continue
        if k == "read_paths":
            out[k] = sanitize_read_paths(raw[k])
        elif k == "read_params":
            if isinstance(raw[k], dict):
                out[k] = sanitize_read_params(raw[k])
        else:
            out[k] = raw[k]
    return out


class ExtensionRegistry:
    """Read-only registry of configured out-of-process Extensions."""

    def __init__(self, entries: dict[str, ExtensionEntry] | None = None) -> None:
        self._entries: dict[str, ExtensionEntry] = dict(entries or {})
        self._manifest_read_paths: dict[str, tuple[str, ...]] = {}
        self._manifest_read_params: dict[str, dict[str, tuple[str, ...]]] = {}

    def names(self) -> list[str]:
        return sorted(self._entries)

    def get(self, name: str) -> ExtensionEntry | None:
        if not NAME_RE.match(name or ""):
            return None
        return self._entries.get(name)

    def enabled_entries(self) -> list[ExtensionEntry]:
        return [self._entries[k] for k in sorted(self._entries) if self._entries[k].enabled]

    def find_for_mcp_server(self, server_slug: str) -> ExtensionEntry | None:
        """The one enabled Extension whose configured ``mcp_server`` matches a sanitized MCP tool server prefix.

        Only ``mcp_server``, set by the owner: an Extension's own name ties it to no server. None when none
        matches, and None when more than one does: the extension found here previews the call and can enable a
        remembered grant for it, so a server must not be previewed by the wrong one.
        """
        slug = (server_slug or "").strip().lower()
        if not slug:
            return None

        def _norm(cand: str) -> str:
            norm = re.sub(r"[^a-z0-9_]", "_", cand.strip().lower())
            return re.sub(r"_+", "_", norm).strip("_")

        matches = [e for e in self.enabled_entries()
                   if e.mcp_server and (e.mcp_server == slug or _norm(e.mcp_server) == slug)]
        return matches[0] if len(matches) == 1 else None

    async def probe(
        self,
        entry: ExtensionEntry,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Probe ``health`` and ``/integration/manifest`` on *entry* without leaking addresses."""
        owns = client is None
        cli = client or httpx.AsyncClient(timeout=entry.timeout_s, trust_env=False)
        healthy = False
        manifest: dict[str, Any] | None = None
        try:
            headers = entry.read_headers()
            try:
                hr = await cli.get(f"{entry.url}{entry.health_path}", headers=headers)
                healthy = hr.status_code == 200
            except Exception:
                healthy = False

            if healthy:
                try:
                    mr = await cli.get(f"{entry.url}{entry.manifest_path}", headers=headers)
                    if mr.status_code == 200:
                        manifest = mr.json()
                        clean_manifest = sanitize_manifest(manifest)
                        if isinstance(manifest, dict):
                            if "read_paths" in clean_manifest:
                                self._manifest_read_paths[entry.name] = tuple(clean_manifest["read_paths"])
                            if "read_params" in clean_manifest:
                                self._manifest_read_params[entry.name] = {
                                    path: tuple(params)
                                    for path, params in clean_manifest["read_params"].items()
                                }
                            else:
                                self._manifest_read_params.pop(entry.name, None)
                except Exception:
                    manifest = None
        finally:
            if owns:
                await cli.aclose()
        return entry.public_summary(healthy=healthy, manifest=manifest)

    def _allowed_read_paths(self, entry: ExtensionEntry) -> tuple[str, ...]:
        combined: list[str] = []
        for p in (*entry.read_paths, *self._manifest_read_paths.get(entry.name, ())):
            if p not in combined:
                combined.append(p)
        return tuple(combined)

    async def _ensure_read_paths(
        self,
        entry: ExtensionEntry,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> tuple[str, ...]:
        paths = self._allowed_read_paths(entry)
        if paths:
            return paths
        await self.probe(entry, client=client)
        return self._allowed_read_paths(entry)

    async def fetch_read_subpath(
        self,
        entry: ExtensionEntry,
        subpath: str,
        *,
        query_params: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> Any:
        """Proxy a read-only ``GET /v1/<subpath>`` allowed by the extension's ``read_paths``.

        Uses ``entry.url`` + ``entry.read_headers()`` ONLY; never touches ``control_url``.
        """
        segments = (subpath or "").split("/")
        if (not subpath or len(subpath) > 256
                or not all(_READ_SEGMENT_RE.fullmatch(s) and s not in (".", "..") for s in segments)):
            # Empty segments (a leading, trailing or doubled slash), dot segments, ``%`` and anything outside
            # the safe set are refused rather than normalised: the path sent is exactly the path checked.
            raise ExtensionUnavailable("invalid extension read path", status_code=400, code="bad_extension_path")
        target_path = "/v1/" + "/".join(segments)
        allowed = await self._ensure_read_paths(entry, client=client)
        matched_template = next((tmpl for tmpl in allowed if _matches_read_template(target_path, tmpl)), None)
        if matched_template is None:
            raise ExtensionUnavailable(
                f"read path {target_path!r} is not declared by extension {entry.name!r}",
                status_code=404,
                code="extension_path_not_allowed",
            )
        declared_map = self._manifest_read_params.get(entry.name)
        if query_params and declared_map is not None:
            accepted_for_path = set(declared_map.get(matched_template, ()))
            unknown = sorted(set(query_params) - accepted_for_path)
            if unknown:
                raise ExtensionUnavailable(
                    f"unknown query parameter{'s' if len(unknown) > 1 else ''}: {', '.join(unknown)}",
                    status_code=400,
                    code="unknown_query_parameter",
                    unknown=unknown,
                    accepted=sorted(accepted_for_path),
                )
        forward_params = {k: v for k, v in (query_params or {}).items() if v != ""}
        owns = client is None
        cli = client or httpx.AsyncClient(timeout=entry.timeout_s, trust_env=False)
        try:
            try:
                r = await cli.get(
                    f"{entry.url}{target_path}",
                    params=forward_params or None,
                    headers=entry.read_headers(),
                )
            except Exception as exc:
                raise ExtensionUnavailable("extension read endpoint unreachable", status_code=503) from exc
            if r.status_code >= 400:
                raise _upstream_error(r.status_code)
            try:
                return r.json()
            except Exception as exc:
                raise ExtensionUnavailable("extension returned invalid json", status_code=502) from exc
        finally:
            if owns:
                await cli.aclose()

    async def post_read_preview(
        self,
        entry: ExtensionEntry,
        payload: dict[str, Any],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any] | None:
        """Best-effort read-only ``POST /v1/approval-preview`` for structured approval cards.

        Uses ``entry.url`` + ``entry.read_headers()`` ONLY; returns ``None`` if the
        extension does not declare ``/v1/approval-preview`` or is unreachable.
        """
        allowed = await self._ensure_read_paths(entry, client=client)
        if "/v1/approval-preview" not in allowed:
            return None
        owns = client is None
        cli = client or httpx.AsyncClient(timeout=entry.timeout_s, trust_env=False)
        try:
            async with cli.stream(
                "POST",
                f"{entry.url}/v1/approval-preview",
                json=payload,
                headers=entry.read_headers(),
            ) as r:
                if r.status_code != 200:
                    return None
                chunks: list[bytes] = []
                total = 0
                async for chunk in r.aiter_bytes():
                    total += len(chunk)
                    if total > _PREVIEW_MAX_RESPONSE_BYTES:
                        return None
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)

            def _reject_non_finite(token: str) -> Any:
                raise ValueError(f"non-finite JSON constant: {token}")

            def _parse_finite_float(token: str) -> float:
                val = float(token)
                if not math.isfinite(val):
                    raise ValueError(f"non-finite JSON float: {token}")
                return val

            raw_text = raw_bytes.decode("utf-8")
            if _exceeds_json_depth(raw_bytes, _PREVIEW_MAX_PARSE_DEPTH):
                return None

            data = json.loads(
                raw_text,
                parse_constant=_reject_non_finite,
                parse_float=_parse_finite_float,
            )
            return data if isinstance(data, dict) else None
        except Exception:
            return None
        finally:
            if owns:
                await cli.aclose()

    async def fetch_status(
        self,
        entry: ExtensionEntry,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Fetch read-only status from *entry* using its read URL + read token only."""
        owns = client is None
        cli = client or httpx.AsyncClient(timeout=entry.timeout_s, trust_env=False)
        try:
            try:
                r = await cli.get(f"{entry.url}{entry.status_path}", headers=entry.read_headers())
            except Exception as exc:
                raise ExtensionUnavailable("extension status unreachable", status_code=503) from exc
            if r.status_code >= 400:
                raise _upstream_error(r.status_code)
            data = r.json()
            if not isinstance(data, dict):
                raise ExtensionUnavailable("extension status must be a JSON object", status_code=502)
            return data
        finally:
            if owns:
                await cli.aclose()

    async def post_control(
        self,
        entry: ExtensionEntry,
        subpath: str,
        payload: dict[str, Any],
        *,
        client: httpx.AsyncClient | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Proxy a two-step control call (``intent`` or ``confirm``) to ``control_url`` only."""
        if subpath not in ("intent", "confirm"):
            raise ExtensionUnavailable("unsupported control verb", status_code=400, code="bad_control_verb")
        if not entry.control_url:
            raise ExtensionUnavailable("control service not configured", status_code=403, code="control_not_configured")

        owns = client is None
        cli = client or httpx.AsyncClient(timeout=entry.timeout_s, trust_env=False)
        try:
            try:
                r = await cli.post(
                    f"{entry.control_url}/v1/control/{subpath}",
                    json=payload,
                    headers=entry.control_headers(),
                )
            except Exception as exc:
                raise ExtensionUnavailable("extension control unreachable", status_code=503) from exc
            if r.status_code in (401, 403):
                # The Extension refused Prometheus's control token: not the client's credential (see _upstream_error).
                raise _upstream_error(r.status_code)
            try:
                body = r.json()
                if not isinstance(body, dict):
                    body = {"detail": "non-object response"}
            except Exception:
                body = {"detail": "invalid json response"}
            return r.status_code, body
        finally:
            if owns:
                await cli.aclose()


def load_extension_registry(config: dict[str, Any] | None) -> ExtensionRegistry:
    """Build an :class:`ExtensionRegistry` from ``config.get('extensions', {})``."""
    raw = (config or {}).get("extensions")
    if not isinstance(raw, dict):
        return ExtensionRegistry()

    entries: dict[str, ExtensionEntry] = {}
    for name, spec in raw.items():
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ExtensionConfigError(f"invalid extension name {name!r}")
        if not isinstance(spec, dict):
            raise ExtensionConfigError(f"extensions.{name} must be a mapping")
        enabled = bool(spec.get("enabled", True))
        if not enabled:
            entries[name] = ExtensionEntry(name=name, url="", enabled=False, kind=str(spec.get("kind") or "extension"))
            continue
        allow_remote = bool(spec.get("allow_remote", False))
        url = _validate_url(str(spec.get("url") or ""), allow_remote=allow_remote, label=f"extensions.{name}.url")
        control_url_raw = spec.get("control_url")
        control_url = (
            _validate_url(str(control_url_raw), allow_remote=allow_remote, label=f"extensions.{name}.control_url")
            if control_url_raw else None
        )
        timeout_s = max(0.5, min(30.0, float(spec.get("timeout_s", 5.0))))
        entries[name] = ExtensionEntry(
            name=name,
            url=url,
            enabled=True,
            kind=str(spec.get("kind") or "extension"),
            token_env=str(spec["token_env"]) if spec.get("token_env") else None,
            control_url=control_url,
            control_token_env=str(spec["control_token_env"]) if spec.get("control_token_env") else None,
            status_path=str(spec.get("status_path") or "/v1/status"),
            manifest_path=str(spec.get("manifest_path") or "/integration/manifest"),
            health_path=str(spec.get("health_path") or "/health"),
            read_paths=tuple(sanitize_read_paths(spec.get("read_paths"))),
            mcp_server=str(spec["mcp_server"]).strip() if spec.get("mcp_server") else None,
            timeout_s=timeout_s,
            allow_remote=allow_remote,
        )
    return ExtensionRegistry(entries)
