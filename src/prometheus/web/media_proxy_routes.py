"""Owner-only media generation proxy routes (``/api/media/providers`` and ``/api/media/generate``).

Mirrors Prometheus's speech proxy (``/api/speech/*``): companion extensions such as
OAra Studio can generate images and videos through Prometheus's configured provider
credentials (including SuperGrok xAI OAuth via ``xai_oauth`` or ``XAI_API_KEY`` /
``GEMINI_API_KEY``) without ever reading credential files or receiving raw tokens.

Contract v1:
* ``GET /api/media/providers`` — cheap no-network status of media providers
  (provider id, supported slots, active auth source ``oauth`` | ``api_key`` | ``none``,
  ready flag). Never returns tokens, keys, or credential paths.
* ``POST /api/media/generate`` — generates an image or video via an allowlisted
  upstream provider and streams/returns the verified media bytes directly
  (``image/png`` or ``video/mp4``) with ``X-Prometheus-Media-*`` provenance headers.

**Who may call:** the owner (global token or owner device), and OAra Studio's studio-only device, whose media
spend is metered per day (``web.studio_device``). Both routes are
declared in ``route_access.OPERATOR_ONLY`` so scoped chat-only devices receive
``403 operator_only`` from the bearer middleware before reaching these handlers.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import logging
import math
import os
import socket
import urllib.parse
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from prometheus.user_agent import with_user_agent
from prometheus.providers.credentials import credential_status

logger = logging.getLogger(__name__)

_NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}

BODY_CAP = 65_536
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 128 * 1024 * 1024
MAX_PROMPT_CHARS = 4_000

XAI_BASE_URL = "https://api.x.ai"
GEMINI_API_HOST = "generativelanguage.googleapis.com"
GEMINI_BASE_URL = f"https://{GEMINI_API_HOST}"

DEFAULT_XAI_IMAGE_MODEL = "grok-imagine-image"
DEFAULT_XAI_VIDEO_MODEL = "grok-imagine-video"
DEFAULT_GEMINI_IMAGE_MODEL = "imagen-3.0-generate-002"
DEFAULT_GEMINI_VIDEO_MODEL = "veo-3.0-generate-preview"

ALLOWED_ASPECT_RATIOS = frozenset({"16:9", "9:16", "1:1"})
ALLOWED_SLOTS = frozenset({"image", "video"})
ALLOWED_PROVIDERS = frozenset({"xai", "gemini", "auto"})

MediaSlot = Literal["image", "video"]


def _sniff_image_mime(raw: bytes) -> str:
    """Detect actual image MIME type from magic bytes (xAI often returns JPEG in b64_json)."""
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _scrub_secret(text: str, secret: str | None) -> str:
    """Remove any occurrence (raw or base64) of a credential from upstream error text."""
    out = text
    if not secret:
        return out
    if len(secret) >= 6:
        out = out.replace(secret, "[redacted]")
        # Also catch truncated echoes (e.g. first 12 chars in a short error snippet)
        if len(secret) >= 12:
            out = out.replace(secret[:12], "[redacted]")
        b64 = base64.b64encode(secret.encode("utf-8")).decode("ascii")
        out = out.replace(b64, "[redacted]")
    elif secret in out:
        return "[upstream error withheld]"
    return out


_NAT64_WKP = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")


class MediaDownloadError(ValueError):
    """A media download hop answered a non-2xx, non-followed status."""

    def __init__(self, status: int) -> None:
        super().__init__("media_download_failed")
        self.status = int(status)


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """``is_global`` plus the ranges it lets through: multicast, IPv4-compatible ``::/96``,
    site-local ``fec0::/10``, Teredo, and IPv4-mapped / NAT64 / 6to4 forms of a private IPv4
    (judged by the IPv4 address they carry)."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_public_ip(ip.ipv4_mapped)
        if ip in _NAT64_WKP:
            return _is_public_ip(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip.sixtofour is not None:
            return _is_public_ip(ip.sixtofour)
        if ip.teredo is not None or ip.is_site_local or ip in _NAT64_LOCAL or int(ip) >> 32 == 0:
            return False
    return bool(ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified))


def _safe_target_ips(raw_url: str, *, resolve_dns: bool = True) -> list[str] | None:
    """Validate an upstream-returned media URL and return the addresses it may be fetched from.

    ``None`` means the URL is unsafe (not HTTPS, userinfo, a local name, or any resolved
    address that is not global). Otherwise the list holds the validated addresses: one
    entry for an IP-literal host, every resolved address when ``resolve_dns`` is on, and
    an empty list when the host is a name and resolution is off (tests only).
    """
    try:
        u = urllib.parse.urlparse(raw_url.strip())
        _ = u.port  # raises ValueError on a malformed port
    except Exception:
        return None
    if u.scheme != "https" or not u.hostname or u.username or u.password:
        return None
    host = u.hostname.strip().lower().rstrip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        return None
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        return [str(ip)] if _is_public_ip(ip) else None
    except ValueError:
        pass
    if not resolve_dns:
        return []
    try:
        infos = socket.getaddrinfo(host, u.port or 443, type=socket.SOCK_STREAM)
    except OSError:
        return None
    if not infos:
        return None
    out: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return None
        try:
            ip = ipaddress.ip_address(str(sockaddr[0]).split("%", 1)[0])
        except ValueError:
            return None
        if not _is_public_ip(ip):
            return None
        if str(ip) not in out:
            out.append(str(ip))
    return out


def _is_safe_public_https_url(raw_url: str, *, resolve_dns: bool = True) -> bool:
    """Validate an upstream-returned media download URL: HTTPS only, non-private host."""
    return _safe_target_ips(raw_url, resolve_dns=resolve_dns) is not None


def _origin(raw_url: str) -> tuple[str, str, int]:
    u = urllib.parse.urlparse(raw_url.strip())
    host = (u.hostname or "").lower().rstrip(".")
    return (u.scheme.lower(), host, u.port or (443 if u.scheme.lower() == "https" else 80))


def _audit(request: Request, *, allowed: bool, reason: str, tool_input: dict[str, Any]) -> None:
    """Write one security-audit row for a media generation request; never fail the route."""
    try:
        from prometheus.config.paths import get_data_dir
        from prometheus.permissions.audit import AuditDecision, AuditLogger

        identity = getattr(request.state, "device_identity", None)
        AuditLogger(get_data_dir()).log(
            tool_name="media.generate",
            decision=AuditDecision.ALLOW if allowed else AuditDecision.DENY,
            trust_level=0,
            reason=reason,
            tool_input=tool_input,
            user_id=getattr(identity, "id", None) or "global-token",
        )
    except Exception:  # noqa: BLE001 - audit sink must not break the route
        logger.warning("media proxy: failed to write security audit row", exc_info=True)


# ── OAra Studio's credential: a daily spend estimate ─────────────────────────────────────────────────────────
#
# A studio-only device (``DeviceStore.mint_studio``) may generate media, and media costs the owner money per
# call. Each of its requests is charged an ESTIMATE before the provider is called, and a request that would take
# the device's UTC-day total over ``web.studio_device.daily_cap_usd`` is refused with 429. The estimates are the
# owner's to set from their providers' prices (``image_usd`` per image, ``video_second_usd`` per second of video,
# the length clamped the way each provider clamps it); the shipped ones are on the high side. Nothing is
# refunded: a provider that failed may still have billed. The owner's own credentials are never metered.

STUDIO_DAILY_CAP_USD = 5.0
STUDIO_IMAGE_USD = 0.10
STUDIO_VIDEO_SECOND_USD = 0.75


def _usd(value: Any, fallback: float) -> float | None:
    """A configured dollar amount: a finite number >= 0, *fallback* when unset, None when set to nonsense."""
    if value is None:
        return fallback
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) and out >= 0 else None


def studio_spend_settings(config: Any) -> tuple[float, float, float]:
    """``(daily_cap_usd, image_usd, video_second_usd)`` from ``web.studio_device``.

    A cap that is SET to anything but a number >= 0 (a blank value included) is 0: every metered request refused,
    never unlimited. Only a cap that is absent is the shipped one. A bad estimate falls back to the shipped one.
    """
    web = config.get("web") if isinstance(config, dict) else None
    section = web.get("studio_device") if isinstance(web, dict) else None
    section = section if isinstance(section, dict) else {}
    raw_cap = section.get("daily_cap_usd", 5.0)
    cap = None if raw_cap is None else _usd(raw_cap, STUDIO_DAILY_CAP_USD)
    if cap is None:
        logger.warning("web.studio_device.daily_cap_usd is not a number >= 0: refusing every metered request")
        cap = 0.0
    image = _usd(section.get("image_usd", 0.10), STUDIO_IMAGE_USD)
    video = _usd(section.get("video_second_usd", 0.75), STUDIO_VIDEO_SECOND_USD)
    return cap, (STUDIO_IMAGE_USD if image is None else image), (STUDIO_VIDEO_SECOND_USD if video is None else video)


def studio_estimate_usd(provider: str, slot: str, duration_s: int, *, image_usd: float,
                        video_second_usd: float) -> float:
    """What one request is charged: one image, or the video's seconds as the provider will clamp them."""
    if slot == "image":
        return image_usd
    seconds = max(4, min(8, int(duration_s))) if provider == "gemini" else max(1, min(15, int(duration_s)))
    return video_second_usd * seconds


def studio_default_model(provider: str, slot: str) -> str:
    """The one model a studio-only device may ask for on *provider* and *slot*: the one its estimate prices."""
    if provider == "gemini":
        return DEFAULT_GEMINI_IMAGE_MODEL if slot == "image" else DEFAULT_GEMINI_VIDEO_MODEL
    return DEFAULT_XAI_IMAGE_MODEL if slot == "image" else DEFAULT_XAI_VIDEO_MODEL


#: The ValueError codes the generators raise on purpose. A studio-only device is told these; any other ValueError
#: (a parser's or a codec's message) is reported to it as ``upstream_response_invalid``.
_KNOWN_REJECTIONS = frozenset({"unsafe_media_url", "media_too_large", "too_many_redirects", "media_download_failed"})


def _studio_identity(request: Request) -> Any:
    identity = getattr(request.state, "device_identity", None)
    return identity if getattr(identity, "studio_only", False) else None


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


async def _read_capped(request: Request, cap: int) -> bytes | None:
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > cap:
            return None
    return bytes(buf)


def _provider_key_from_store(env_name: str) -> str | None:
    """Read an API key from process env (and Prometheus's key store if available)."""
    val = (os.environ.get(env_name) or "").strip()
    return val or None


def _resolve_xai_auth() -> tuple[str | None, str]:
    """Return ``(token, auth_source)`` preferring SuperGrok OAuth over ``XAI_API_KEY``."""
    from prometheus.providers import xai_oauth

    if xai_oauth.is_logged_in():
        tok = xai_oauth.get_access_token()
        if tok:
            return tok, "oauth"
        # OAuth store exists but refresh failed; fall back cleanly to API key if set
        key = _provider_key_from_store("XAI_API_KEY")
        if key:
            return key, "api_key"
        return None, "oauth_expired"

    key = _provider_key_from_store("XAI_API_KEY")
    if key:
        return key, "api_key"
    return None, "none"


def _resolve_gemini_auth() -> tuple[str | None, str]:
    key = _provider_key_from_store("GEMINI_API_KEY") or _provider_key_from_store("GOOGLE_API_KEY")
    return (key, "api_key") if key else (None, "none")


def media_providers_snapshot() -> dict[str, Any]:
    """Cheap no-network status of media generation providers Prometheus can proxy."""
    xai_cred = credential_status("xai", "XAI_API_KEY")
    if xai_cred["mode"] == "subscription":
        xai_auth = "oauth"
        xai_ready = True
        xai_detail = "ok"
    elif xai_cred["mode"] == "api_key":
        xai_auth = "api_key"
        xai_ready = True
        xai_detail = "ok"
    else:
        xai_auth = "none"
        xai_ready = False
        xai_detail = "not_configured"

    gem_key = _provider_key_from_store("GEMINI_API_KEY") or _provider_key_from_store("GOOGLE_API_KEY")
    gem_ready = bool(gem_key)

    return {
        "version": 1,
        "providers": [
            {
                "id": "xai",
                "name": "xAI Grok Imagine",
                "slots": ["image", "video"],
                "auth_source": xai_auth,
                "ready": xai_ready,
                "detail": xai_detail,
            },
            {
                "id": "gemini",
                "name": "Google Gemini / Veo",
                "slots": ["image", "video"],
                "auth_source": "api_key" if gem_ready else "none",
                "ready": gem_ready,
                "detail": "ok" if gem_ready else "not_configured",
            },
        ],
    }


async def _download_verified_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int,
    auth_headers: dict[str, str] | None = None,
    auth_host: str | None = None,
    validate_dns: bool = True,
) -> bytes:
    """Download media bytes from a verified public HTTPS URL with strict size + redirect guards.

    Credentials: ``auth_headers`` are sent only while the hop is on ``https://<auth_host>``
    (exact host, port 443) and the chain has not left the first URL's origin. A first URL
    on any other host gets no credential, and once a redirect crosses origins the
    credential is dropped for the rest of the chain, even if a later hop comes back.

    DNS pinning: with ``validate_dns`` on, each hop connects to an address that passed the
    global-IP check (the first one ``getaddrinfo`` returned), while the ``Host`` header and
    TLS SNI/certificate check still use the hostname. So httpx never resolves the name a
    second time and a rebinding answer between check and connect cannot reach a private
    address. Behind an HTTP(S) proxy httpcore verifies the certificate against the pinned
    address instead, so the download fails closed there rather than going unpinned.
    """
    cur_url = url
    first_origin = _origin(url)
    send_auth = bool(auth_headers) and bool(auth_host)
    for _ in range(4):
        ips = _safe_target_ips(cur_url, resolve_dns=validate_dns)
        if ips is None:
            raise ValueError("unsafe_media_url")
        origin = _origin(cur_url)
        if origin != first_origin or origin != ("https", (auth_host or "").lower(), 443):
            send_auth = False
        hop_headers: dict[str, str] = dict(auth_headers or {}) if send_auth else {}
        req_url = cur_url
        extensions: dict[str, Any] | None = None
        u = urllib.parse.urlparse(cur_url.strip())
        host = (u.hostname or "").lower().rstrip(".")
        try:
            ipaddress.ip_address(host.strip("[]"))
            host_is_literal = True
        except ValueError:
            host_is_literal = False
        if validate_dns and ips and not host_is_literal:
            pin = ipaddress.ip_address(ips[0])
            pin_host = f"[{pin}]" if pin.version == 6 else str(pin)
            netloc = f"{pin_host}:{u.port}" if u.port else pin_host
            req_url = urllib.parse.urlunparse(u._replace(netloc=netloc))
            hop_headers["Host"] = f"{host}:{u.port}" if u.port else host
            # The pool keys connections by address; close each pinned connection so a
            # later hop to another host on the same IP never reuses a TLS session that
            # was verified for this host.
            hop_headers["Connection"] = "close"
            extensions = {"sni_hostname": host}
        async with client.stream(
            "GET", req_url, headers=hop_headers, extensions=extensions, follow_redirects=False
        ) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location") or ""
                cur_url = urllib.parse.urljoin(cur_url, loc)
                continue
            if not 200 <= resp.status_code < 300:
                # A streamed body is unread here, so HTTPStatusError's .text would raise
                # ResponseNotRead in the handler. Refuse with a code instead (status kept).
                raise MediaDownloadError(resp.status_code)
            buf = bytearray()
            async for chunk in resp.aiter_bytes():
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise ValueError("media_too_large")
            return bytes(buf)
    raise ValueError("too_many_redirects")


async def _generate_xai(
    client: httpx.AsyncClient,
    *,
    token: str,
    slot: MediaSlot,
    prompt: str,
    aspect_ratio: str,
    duration_s: int,
    model: str | None,
    validate_dns: bool,
    poll_interval_s: float,
    max_poll_s: float,
) -> tuple[bytes, str, str, str]:
    """Generate image or video through ``https://api.x.ai``.

    Returns ``(raw_bytes, content_type, used_model, job_id)``.
    """
    hdrs = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    if slot == "image":
        used_model = model or DEFAULT_XAI_IMAGE_MODEL
        r = await client.post(
            f"{XAI_BASE_URL}/v1/images/generations",
            headers=hdrs,
            json={"model": used_model, "prompt": prompt, "n": 1, "response_format": "b64_json"},
        )
        r.raise_for_status()
        data = r.json().get("data") or []
        if not data:
            raise RuntimeError("xai_empty_image_response")
        first = data[0]
        if first.get("b64_json"):
            raw = base64.b64decode(first["b64_json"])
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("media_too_large")
            return raw, _sniff_image_mime(raw), used_model, ""
        if first.get("url"):
            raw = await _download_verified_bytes(
                client, str(first["url"]), max_bytes=MAX_IMAGE_BYTES, validate_dns=validate_dns
            )
            return raw, _sniff_image_mime(raw), used_model, ""
        raise RuntimeError("xai_no_image_payload")

    # Video generation via /v1/videos/generations (async request_id poll)
    used_model = model or DEFAULT_XAI_VIDEO_MODEL
    sub = await client.post(
        f"{XAI_BASE_URL}/v1/videos/generations",
        headers=hdrs,
        json={
            "model": used_model,
            "prompt": prompt,
            "duration": max(1, min(15, int(duration_s))),
            "aspect_ratio": aspect_ratio,
        },
    )
    sub.raise_for_status()
    sub_data = sub.json()
    req_id = str(sub_data.get("request_id") or sub_data.get("id") or "")
    video_url = (sub_data.get("video") or {}).get("url") or sub_data.get("url")
    waited = 0.0
    while not video_url and req_id and waited < max_poll_s:
        await asyncio.sleep(poll_interval_s)
        waited += poll_interval_s
        poll = await client.get(f"{XAI_BASE_URL}/v1/videos/{urllib.parse.quote(req_id, safe='')}", headers=hdrs)
        if poll.status_code == 202:
            continue
        poll.raise_for_status()
        st = poll.json()
        status = str(st.get("status") or "").lower()
        if status in ("failed", "error", "cancelled", "expired"):
            raise RuntimeError(f"xai_video_failed:{status}")
        video_url = (st.get("video") or {}).get("url") or st.get("url")
        if video_url:
            break
    if not video_url:
        raise RuntimeError("xai_video_timeout")
    raw = await _download_verified_bytes(
        client, str(video_url), max_bytes=MAX_VIDEO_BYTES, validate_dns=validate_dns
    )
    return raw, "video/mp4", used_model, req_id


async def _generate_gemini(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    slot: MediaSlot,
    prompt: str,
    aspect_ratio: str,
    duration_s: int,
    model: str | None,
    validate_dns: bool,
    poll_interval_s: float,
    max_poll_s: float,
) -> tuple[bytes, str, str, str]:
    """Generate image (Imagen) or video (Veo) through ``generativelanguage.googleapis.com``."""
    hdrs = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    if slot == "image":
        used_model = model or DEFAULT_GEMINI_IMAGE_MODEL
        r = await client.post(
            f"{GEMINI_BASE_URL}/v1beta/models/{urllib.parse.quote(used_model, safe='')}:predict",
            headers=hdrs,
            json={
                "instances": [{"prompt": prompt}],
                "parameters": {"sampleCount": 1, "aspectRatio": aspect_ratio},
            },
        )
        r.raise_for_status()
        preds = r.json().get("predictions") or []
        if not preds or not preds[0].get("bytesBase64Encoded"):
            raise RuntimeError("gemini_empty_image_response")
        raw = base64.b64decode(preds[0]["bytesBase64Encoded"])
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("media_too_large")
        return raw, _sniff_image_mime(raw), used_model, ""

    used_model = model or DEFAULT_GEMINI_VIDEO_MODEL
    sub = await client.post(
        f"{GEMINI_BASE_URL}/v1beta/models/{urllib.parse.quote(used_model, safe='')}:predictLongRunning",
        headers=hdrs,
        json={
            "instances": [{"prompt": prompt}],
            "parameters": {"aspectRatio": aspect_ratio, "durationSeconds": max(4, min(8, int(duration_s)))},
        },
    )
    sub.raise_for_status()
    op_name = str(sub.json().get("name") or "")
    if not op_name or ".." in op_name or "://" in op_name:
        raise RuntimeError("gemini_invalid_operation_name")
    op_path = op_name.lstrip("/")
    waited = 0.0
    video_uri: str | None = None
    while waited < max_poll_s:
        await asyncio.sleep(poll_interval_s)
        waited += poll_interval_s
        poll = await client.get(f"{GEMINI_BASE_URL}/v1beta/{op_path}", headers={"x-goog-api-key": api_key})
        poll.raise_for_status()
        pdata = poll.json()
        if not pdata.get("done"):
            continue
        if pdata.get("error"):
            raise RuntimeError(f"gemini_video_error:{pdata['error']}")
        samples = (
            pdata.get("response", {})
            .get("generateVideoResponse", {})
            .get("generatedSamples", [])
        )
        if samples:
            video_uri = (samples[0].get("video") or {}).get("uri")
        break
    if not video_uri:
        raise RuntimeError("gemini_video_timeout")
    raw = await _download_verified_bytes(
        client,
        str(video_uri),
        max_bytes=MAX_VIDEO_BYTES,
        auth_headers={"x-goog-api-key": api_key},
        auth_host=GEMINI_API_HOST,
        validate_dns=validate_dns,
    )
    return raw, "video/mp4", used_model, op_name


def register_media_proxy_routes(
    app: Any,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    validate_dns: bool = True,
    poll_interval_s: float = 3.0,
    max_poll_s: float = 240.0,
    config: Callable[[], Any] | None = None,
    devices: Callable[[], Any] | None = None,
) -> None:
    """Register owner-only ``GET /api/media/providers`` and ``POST /api/media/generate`` on *app*.

    *config* returns the live config (for ``web.studio_device``) and *devices* the device registry; both are
    needed only to meter a studio-only device, which is refused when either is missing.
    """

    @app.get("/api/media/providers")
    async def api_media_providers() -> JSONResponse:
        return JSONResponse(media_providers_snapshot(), headers=_NO_STORE)

    @app.post("/api/media/generate", response_model=None)
    async def api_media_generate(request: Request) -> Response:
        raw_body = await _read_capped(request, BODY_CAP)
        if raw_body is None:
            _audit(request, allowed=False, reason="media generate refused: too_large", tool_input={})
            return JSONResponse(
                status_code=413,
                content={"error": "too_large", "detail": f"Request body exceeds {BODY_CAP} bytes."},
                headers=_NO_STORE,
            )
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_json", "detail": "Request body must be a JSON object."},
                headers=_NO_STORE,
            )
        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_body", "detail": "Request body must be a JSON object."},
                headers=_NO_STORE,
            )

        provider = str(payload.get("provider") or "auto").strip().lower()
        slot = str(payload.get("slot") or "").strip().lower()
        prompt = str(payload.get("prompt") or "").strip()
        aspect_ratio = str(payload.get("aspect_ratio") or "16:9").strip()
        raw_dur = payload.get("duration_s", 5)
        model = str(payload["model"]).strip() if payload.get("model") else None

        if provider not in ALLOWED_PROVIDERS:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_provider", "detail": f"Unsupported provider: {provider!r}"},
                headers=_NO_STORE,
            )
        if slot not in ALLOWED_SLOTS:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_slot", "detail": "slot must be 'image' or 'video'."},
                headers=_NO_STORE,
            )
        if not prompt or len(prompt) > MAX_PROMPT_CHARS:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_prompt", "detail": f"prompt must be 1..{MAX_PROMPT_CHARS} chars."},
                headers=_NO_STORE,
            )
        if aspect_ratio not in ALLOWED_ASPECT_RATIOS:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_aspect_ratio", "detail": "aspect_ratio must be 16:9, 9:16, or 1:1."},
                headers=_NO_STORE,
            )
        try:
            duration_s = int(round(float(raw_dur)))
        except (TypeError, ValueError):
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_duration", "detail": "duration_s must be numeric."},
                headers=_NO_STORE,
            )
        if model is not None and (len(model) > 120 or any(c in model for c in "/\\ \r\n\t?")):
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_model", "detail": "model must be a plain identifier."},
                headers=_NO_STORE,
            )

        # Resolve target provider + credential (OAuth wins over API key for xAI)
        chosen_provider = provider
        secret: str | None = None
        auth_source = "none"
        if provider == "auto":
            secret, auth_source = _resolve_xai_auth()
            if secret:
                chosen_provider = "xai"
            else:
                g_secret, g_auth = _resolve_gemini_auth()
                if g_secret:
                    chosen_provider = "gemini"
                    secret, auth_source = g_secret, g_auth
                else:
                    chosen_provider = "xai"
        elif provider == "xai":
            secret, auth_source = _resolve_xai_auth()
        elif provider == "gemini":
            secret, auth_source = _resolve_gemini_auth()

        if not secret:
            err_code = "xai_oauth_expired" if auth_source == "oauth_expired" else "provider_not_configured"
            detail = (
                "xAI OAuth session expired and refresh failed — sign in again via Beacon (Config → Models) or `oara` CLI."
                if auth_source == "oauth_expired"
                else f"No active credential configured in Prometheus for media provider '{chosen_provider}'."
            )
            _audit(
                request,
                allowed=False,
                reason=f"media generate unavailable: {err_code}",
                tool_input={"provider": chosen_provider, "slot": slot, "auth_source": auth_source},
            )
            return JSONResponse(
                status_code=503,
                content={"error": err_code, "provider": chosen_provider, "auth_source": auth_source, "detail": detail},
                headers=_NO_STORE,
            )

        studio = _studio_identity(request)
        estimate: float | None = None
        if studio is not None:
            # The estimate prices the provider's default model, so that is the only model this credential may use:
            # a pricier one would be charged the default's estimate and the cap would no longer bound dollars.
            allowed_model = studio_default_model(chosen_provider, slot)
            if model is not None and model != allowed_model:
                _audit(request, allowed=False, reason="media generate refused: model_not_allowed",
                       tool_input={"provider": chosen_provider, "slot": slot, "model": model})
                return JSONResponse(
                    status_code=400,
                    content={"error": "model_not_allowed",
                             "detail": f"This credential may use only {allowed_model} for {chosen_provider} "
                                       f"{slot}s; leave model out to use it.",
                             "provider": chosen_provider, "allowed_model": allowed_model},
                    headers=_NO_STORE,
                )
            cap, image_usd, video_second_usd = studio_spend_settings(config() if config is not None else None)
            estimate = round(studio_estimate_usd(chosen_provider, slot, duration_s, image_usd=image_usd,
                                                 video_second_usd=video_second_usd), 6)
            metered = {"provider": chosen_provider, "slot": slot, "estimate_usd": estimate, "cap_usd": cap}
            try:
                store = devices() if devices is not None else None
                if store is None:
                    raise ValueError("no device registry")
                charged, spent = store.reserve_studio_spend(studio.id, estimate, cap=cap, day=_utc_day())
            except Exception:  # noqa: BLE001 - a meter that cannot answer refuses
                logger.warning("media proxy: studio spend meter failed", exc_info=True)
                _audit(request, allowed=False, reason="media generate refused: spend_meter_unavailable",
                       tool_input=metered)
                return JSONResponse(
                    status_code=503,
                    content={"error": "spend_meter_unavailable",
                             "detail": "The daily spend meter could not be read; nothing was generated."},
                    headers=_NO_STORE,
                )
            if not charged:
                _audit(request, allowed=False, reason="media generate refused: daily_spend_cap",
                       tool_input={**metered, "spent_usd": round(spent, 6)})
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "daily_spend_cap",
                        "detail": "This request would take today's estimated media spend over the cap the owner "
                                  "set (web.studio_device.daily_cap_usd). The day resets at 00:00 UTC.",
                        "cap_usd": cap,
                        "spent_usd": round(spent, 2),
                        "estimate_usd": estimate,
                    },
                    headers=_NO_STORE,
                )
        charged_note: dict[str, Any] = {} if estimate is None else {"estimate_usd": estimate}

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0), transport=transport, headers=with_user_agent()) as client:
                if chosen_provider == "xai":
                    raw, ctype, used_model, job_id = await _generate_xai(
                        client,
                        token=secret,
                        slot=slot,  # type: ignore[arg-type]
                        prompt=prompt,
                        aspect_ratio=aspect_ratio,
                        duration_s=duration_s,
                        model=model,
                        validate_dns=validate_dns,
                        poll_interval_s=poll_interval_s,
                        max_poll_s=max_poll_s,
                    )
                else:
                    raw, ctype, used_model, job_id = await _generate_gemini(
                        client,
                        api_key=secret,
                        slot=slot,  # type: ignore[arg-type]
                        prompt=prompt,
                        aspect_ratio=aspect_ratio,
                        duration_s=duration_s,
                        model=model,
                        validate_dns=validate_dns,
                        poll_interval_s=poll_interval_s,
                        max_poll_s=max_poll_s,
                    )
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            try:
                upstream_text = exc.response.text or ""
            except Exception:  # noqa: BLE001 - an unread or undecodable body is no reason to 500
                upstream_text = ""
            body_snip = _scrub_secret(upstream_text, secret)[:300]
            _audit(
                request,
                allowed=False,
                reason=f"media generate upstream HTTP {status}",
                tool_input={"provider": chosen_provider, "slot": slot, "auth_source": auth_source,
                            "upstream_status": status, **charged_note},
            )
            return JSONResponse(
                # Always 502: an upstream 401/403 passed through would read as OUR bearer
                # refusing the caller (a client may then discard a healthy credential).
                status_code=502,
                content={
                    "error": "upstream_refused",
                    "provider": chosen_provider,
                    "auth_source": auth_source,
                    "upstream_status": status,
                    # OAra Studio's credential gets the status, not the provider's text.
                    "detail": (body_snip if studio is None else "") or f"Upstream returned HTTP {status}",
                },
                headers=_NO_STORE,
            )
        except ValueError as exc:
            code = str(exc)
            if studio is not None and code not in _KNOWN_REJECTIONS:
                # A parser's or codec's message: the log has it, OAra Studio's credential gets a fixed code.
                logger.warning("media proxy: upstream response rejected for a studio-only device", exc_info=True)
                code = "upstream_response_invalid"
            refused: dict[str, Any] = {"provider": chosen_provider, "slot": slot, "auth_source": auth_source,
                                       **charged_note}
            content: dict[str, Any] = {
                "error": code,
                "provider": chosen_provider,
                "detail": f"Upstream media response rejected ({code}).",
            }
            if isinstance(exc, MediaDownloadError):
                refused["upstream_status"] = content["upstream_status"] = exc.status
            _audit(request, allowed=False, reason=f"media generate refused: {code}", tool_input=refused)
            return JSONResponse(status_code=502, content=content, headers=_NO_STORE)
        except Exception as exc:  # noqa: BLE001
            # OAra Studio's credential learns nothing of the daemon's internals; the log has the cause.
            detail = _scrub_secret(str(exc), secret)[:300] if studio is None else "media generation failed"
            if studio is not None:
                logger.warning("media proxy: generation failed for a studio-only device", exc_info=True)
            _audit(
                request,
                allowed=False,
                reason="media generate failed",
                tool_input={"provider": chosen_provider, "slot": slot, "auth_source": auth_source, **charged_note},
            )
            return JSONResponse(
                status_code=502,
                content={"error": "upstream_error", "provider": chosen_provider, "auth_source": auth_source, "detail": detail},
                headers=_NO_STORE,
            )

        _audit(
            request,
            allowed=True,
            reason=f"media generated via {chosen_provider} ({auth_source})",
            tool_input={
                "provider": chosen_provider,
                "slot": slot,
                "auth_source": auth_source,
                "model": used_model,
                "bytes": len(raw),
                **charged_note,
            },
        )
        headers = {
            **_NO_STORE,
            "X-Prometheus-Media-Provider": chosen_provider,
            "X-Prometheus-Media-Model": used_model,
            "X-Prometheus-Media-Auth-Source": auth_source,
            "X-Prometheus-Media-Job-Id": job_id,
        }
        return Response(content=raw, media_type=ctype, headers=headers)
