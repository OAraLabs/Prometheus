"""Desktop ``Driver`` adapter for NVIDIA Open Computer Agent (NOCA)'s
standalone HTTPS ``computer_controller`` (``:8000``, Apache 2.0).

WHY THIS EXISTS
---------------
NOCA's ``computer_controller`` exposes an independent, CA-pinned HTTPS API
with semantic accessibility providers for **macOS** (``macos_ax``),
**Windows** (``windows_uia``), and **Linux** (``linux_atspi``), using opaque
per-state element refs (``ref``), strict ``state_id`` staleness binding,
exact PID/window root locators, and semantic bounds — the exact contract
Prometheus's ``Driver`` protocol expects.

Plugging it in behind ``Driver`` keeps Prometheus's entire upper security
layer untouched (``SecurityGate``, bounded candidate table, ``RuleChooser``,
``Binding``, ``SessionConsent``, Unicode/dialog label hardening, password-safe
thumbnails, and Beacon approvals) while unlocking cross-platform and isolated
target-VM desktop automation without adding any new dependencies.

SECURITY INVARIANTS ENFORCED HERE
---------------------------------
* **TLS mandatory, never ``verify=False``, no ambient proxy/netrc:**
  ``base_url`` must use ``https://`` with no embedded credentials, no path/
  params/query/fragment, and a valid port. ``httpx.Client`` runs with
  ``trust_env=False`` and ``follow_redirects=False`` so ambient proxy env
  vars, ``~/.netrc``, or 3xx redirects can never divert or leak the bearer
  token.
* **Bounded streaming reads:** Responses are streamed via ``client.stream()``
  and aborted immediately if ``Content-Length`` or accumulated bytes exceed
  ``MAX_NOCA_RESPONSE_BYTES``.
* **Local-only by default (Decision 3):** ``base_url`` must target loopback
  (``127.0.0.1``, ``::1``, ``localhost``, or ``host.openshell.internal``)
  unless the operator explicitly sets ``allow_remote=True`` in target config.
* **Narrow verb boundary:** Only ``click``, ``set_value``, ``type_text``,
  ``press_key`` (restricted to ``ALLOWED_KEYS``), and element-targeted
  ``scroll`` are implemented. ``browser_javascript``,
  ``clipboard_write_and_paste``, ``drag``, ``move_pointer``, and ``hotkey``
  are deliberately absent.
* **Token & path redaction:** Bearer tokens are read from ``token_file``
  (stripping NOCA's optional tab-separated scope list) and never appear in
  ``repr()``, logs, or raised exceptions. Local file-open errors omit raw
  filesystem paths.
* **D19 window identity & password floor:** ``observe()`` and ``capture()``
  re-verify live window roots and assert ``header.root_id == info.root_id``.
  Non-Linux remote providers leave negative web-content evidence as ``None``
  (fail closed to ``SITE_UNKNOWN``). Nodes flagged ``protected=True`` or
  password/secure roles/states are redacted and surfaced as
  ``"password text"`` in ``WindowCapture.roles`` so ``thumbnails.py`` skips
  capturing protected screens.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import ssl
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard
from urllib.parse import urlparse

import httpx

from prometheus.computer.actions import ALLOWED_KEYS
from prometheus.computer.discovery import AppRecord, WindowRecord
from prometheus.computer.driver import (
    HALF_OK,
    HALF_UNAVAILABLE,
    ActionOutcomeUnknown,
    DriverBusy,
    DriverUnavailable,
    HalfResult,
    PreconditionResult,
    StaleSnapshot,
)
from prometheus.computer.types import (
    ContextNode,
    Element,
    Observation,
    WindowCapture,
    is_content_or_document_role,
)
from prometheus.permissions.computer_schema import DELIVERY_BACKGROUND

logger = logging.getLogger(__name__)

DEFAULT_NOCA_TIMEOUT_S = 15.0
DEFAULT_NOCA_MAX_NODES = 1000
DEFAULT_NOCA_MAX_DEPTH = 25
MAX_NOCA_NODES = 5000
MAX_NOCA_DEPTH = 100
MAX_NOCA_SCROLL_AMOUNT = 50
MAX_NOCA_RESPONSE_BYTES = 16 * 1024 * 1024

#: Hosts permitted when ``allow_remote`` is False (Decision 3 local-only floor,
#: plus OpenShell's host-bridge alias ``host.openshell.internal``).
_LOOPBACK_DNS_HOSTS: frozenset[str] = frozenset({
    "localhost",
    "host.openshell.internal",
})

#: NOCA providers known to reliably flag embedded web content on nodes.
#: Other providers (e.g. macOS AX / Windows UIA) report ``None`` rather than
#: ``False`` so ``candidates.site_of`` fails closed to ``SITE_UNKNOWN``.
_PROVIDERS_THAT_FLAG_WEB: frozenset[str] = frozenset({"linux_atspi"})

_SCROLL_DIRECTIONS: frozenset[str] = frozenset({"up", "down", "left", "right"})

#: NOCA ``ErrorCode`` values that mean the observation/state/target moved on.
_STALE_ERROR_CODES: frozenset[str] = frozenset({
    "state_stale",
    "state_not_found",
    "state_expired",
    "native_look_stale",
    "target_gone",
    "root_gone",
    "root_not_found",
    "visual_target_stale",
    "visual_geometry_changed",
    "wrong_service_instance",
    "continuation_mismatch",
})

#: NOCA ``ErrorCode`` values indicating transient contention (not dispatched).
_BUSY_ERROR_CODES: frozenset[str] = frozenset({
    "worker_busy",
    "resource_busy",
    "resource_queue_full",
    "rate_limited",
})

#: Cross-OS role normalization (macOS AX / Windows UIA -> Prometheus canonical
#: AT-SPI-style names so ``candidates._CLICKABLE_ROLES``, ``_EDITABLE_ROLES``,
#: ``_DIALOG_ROLES``, and ``_DIALOG_TEXT_ROLES`` match uniformly across OSes).
_ROLE_MAP: dict[str, str] = {
    # macOS AX roles
    "axbutton": "push button",
    "axradiobutton": "radio button",
    "axcheckbox": "check box",
    "axtextfield": "text box",
    "axtextarea": "text box",
    "axsearchfield": "text box",
    "axsecuretextfield": "password text",
    "axstatictext": "static text",
    "axheading": "heading",
    "axsheet": "sheet",
    "axdialog": "dialog",
    "axalert": "alert",
    "axmenuitem": "menu item",
    "axmenu": "menu",
    "axmenubar": "menu bar",
    "axmenubaritem": "menu item",
    "axlink": "link",
    "axtab": "tab",
    "axtabgroup": "tab",
    "axrow": "list item",
    "axcell": "list item",
    "axwebarea": "document web",
    "axgroup": "panel",
    "axwindow": "frame",
    # Windows UIA ControlType spellings
    "buttoncontrol": "push button",
    "checkboxcontrol": "check box",
    "radiobuttoncontrol": "radio button",
    "editcontrol": "text box",
    "documentcontrol": "document text",
    "textcontrol": "static text",
    "menuitemcontrol": "menu item",
    "menucontrol": "menu",
    "menubarcontrol": "menu bar",
    "hyperlinkcontrol": "link",
    "tabitemcontrol": "tab",
    "listitemcontrol": "list item",
    "windowcontrol": "frame",
    "panecontrol": "panel",
    # Generic / ARIA short spellings
    "button": "push button",
    "checkbox": "check box",
    "textbox": "text box",
    "statictext": "static text",
    "password": "password text",
}

_IMPLEMENTED_VERBS: frozenset[str] = frozenset({
    "click",
    "set_value",
    "type_text",
    "press_key",
    "scroll",
})


def _is_strict_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer, not bool")
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return int(val.strip())
        except ValueError:
            pass
    raise ValueError(f"{name} must be an integer")


def _strict_pos_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return fval


def _strict_bounded_int(val: Any, name: str, lo: int, hi: int) -> int:
    if not _is_strict_int(val):
        raise ValueError(f"{name} must be an integer")
    if val < lo or val > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return val


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if not h:
        return False
    # Check raw IP literals BEFORE stripping trailing dots so malformed IP
    # strings like "127.0.0.1." are never treated as loopback IPs.
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        pass
    return h.rstrip(".") in _LOOPBACK_DNS_HOSTS


def validate_noca_base_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Validate and normalize a NOCA ``computer_controller`` HTTPS URL.

    Enforces:
    * ``https`` scheme only (bearer tokens never travel in cleartext).
    * No control characters, backslashes, embedded credentials, path prefix,
      params, query, or fragment.
    * Valid hostname and port (cross-checked with ``httpx.URL``).
    * Loopback-only unless ``allow_remote=True``.
    """
    raw = str(base_url or "").strip()
    if not raw:
        raise ValueError("NOCA computer_controller base_url is required")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw) or "\\" in raw:
        raise ValueError(
            "NOCA computer_controller base_url contains illegal characters"
        )
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError(
            f"NOCA computer_controller base_url must use https:// "
            f"(got scheme {parsed.scheme!r})"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "NOCA computer_controller base_url must not contain embedded credentials"
        )
    host = parsed.hostname
    if not host:
        raise ValueError("NOCA computer_controller base_url must include a hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"NOCA computer_controller base_url has invalid port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("NOCA computer_controller base_url port out of range (1..65535)")
    if parsed.path not in ("", "/"):
        raise ValueError(
            "NOCA computer_controller base_url must not include a path prefix"
        )
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            "NOCA computer_controller base_url must not include params, query, or fragment"
        )
    try:
        hx = httpx.URL(raw)
    except httpx.InvalidURL as exc:
        raise ValueError(f"NOCA computer_controller base_url is invalid: {exc}") from exc
    if hx.scheme != "https" or not hx.host:
        raise ValueError("NOCA computer_controller base_url failed URL validation")
    if not allow_remote and not _is_loopback_host(host):
        raise ValueError(
            f"NOCA target host {host!r} is non-loopback and allow_remote is false "
            f"— set allow_remote: true explicitly to connect to a remote controller"
        )
    return raw.rstrip("/")


def load_noca_token(*, token_file: str | Path | None = None,
                    token: str | None = None) -> str:
    """Load the bearer token from *token_file* (or explicit *token*).

    NOCA's token files store one literal token per line with an optional
    tab-separated scope list (``<token>\\tscope1,scope2``); only the token
    before the first tab is returned. Error messages omit raw filesystem paths.
    """
    if token_file is not None:
        path = Path(token_file).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DriverUnavailable(
                f"NOCA auth token file could not be read: "
                f"{exc.strerror or exc.__class__.__name__}"
            ) from exc
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tok = stripped.split("\t", 1)[0].strip()
            if tok:
                return tok
        raise DriverUnavailable("NOCA auth token file contained no usable token")
    tok = str(token or "").strip()
    if not tok:
        raise DriverUnavailable(
            "NOCA computer_controller requires a bearer token (token_file)"
        )
    return tok


def _is_protected_node(node: dict[str, Any]) -> bool:
    if bool(node.get("protected", False)):
        return True
    raw_role = str(node.get("role") or "").strip().lower()
    if "password" in raw_role or "secure" in raw_role:
        return True
    states = node.get("states")
    if isinstance(states, list):
        for st in states:
            if isinstance(st, str):
                low = st.strip().lower()
                if "password" in low or "protected" in low:
                    return True
    return False


def _normalise_role(raw_role: Any, *, protected: bool = False) -> str:
    if protected:
        return "password text"
    text = str(raw_role or "").strip()
    if not text:
        return ""
    return _ROLE_MAP.get(text.lower(), text)


def _extract_field_str(field_obj: Any, *, protected: bool = False) -> str:
    if protected or not isinstance(field_obj, dict):
        return ""
    if field_obj.get("status") != "present":
        return ""
    val = field_obj.get("value")
    return str(val) if val is not None else ""


def _extract_field_opt_str(field_obj: Any, *, protected: bool = False) -> str | None:
    if protected or not isinstance(field_obj, dict):
        return None
    if field_obj.get("status") != "present":
        return None
    val = field_obj.get("value")
    return str(val) if val is not None else None


def _extract_bounds(raw: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, dict):
        return None
    vals: list[float] = []
    for k in ("x", "y", "width", "height"):
        v = raw.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    x, y, w, h = vals
    if w <= 0 or h <= 0:
        return None
    return (round(x), round(y), round(w), round(h))


def _is_web_node(role: str, states: list[Any]) -> bool:
    r = role.strip().lower()
    if "document" in r or r in ("embedded", "web area", "axwebarea"):
        return True
    for st in states or ():
        if isinstance(st, str) and "web" in st.lower():
            return True
    return False


@dataclass(frozen=True)
class NocaTargetConfig:
    """Connection settings for one NOCA ``computer_controller`` target."""

    base_url: str
    ca_file: str | None = None
    token_file: str | None = None
    allow_remote: bool = False
    timeout_s: float = DEFAULT_NOCA_TIMEOUT_S
    max_nodes: int = DEFAULT_NOCA_MAX_NODES
    max_depth: int = DEFAULT_NOCA_MAX_DEPTH

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> NocaTargetConfig:
        if not isinstance(raw, dict):
            raise ValueError("NOCA target connection must be a mapping")
        allow_remote = raw.get("allow_remote", False)
        if not isinstance(allow_remote, bool):
            raise ValueError("NOCA connection.allow_remote must be a boolean")
        base_url = validate_noca_base_url(
            str(raw.get("base_url") or ""), allow_remote=allow_remote
        )
        ca_raw = raw.get("ca_file")
        ca_file = str(ca_raw).strip() if ca_raw is not None and str(ca_raw).strip() else None
        tok_raw = raw.get("token_file")
        token_file = str(tok_raw).strip() if tok_raw is not None and str(tok_raw).strip() else None
        timeout_s = _strict_pos_float(
            raw.get("timeout_s", DEFAULT_NOCA_TIMEOUT_S), "NOCA connection.timeout_s"
        )
        max_nodes = _strict_bounded_int(
            raw.get("max_nodes", DEFAULT_NOCA_MAX_NODES),
            "NOCA connection.max_nodes",
            1,
            MAX_NOCA_NODES,
        )
        max_depth = _strict_bounded_int(
            raw.get("max_depth", DEFAULT_NOCA_MAX_DEPTH),
            "NOCA connection.max_depth",
            1,
            MAX_NOCA_DEPTH,
        )
        return cls(
            base_url=base_url,
            ca_file=ca_file,
            token_file=token_file,
            allow_remote=allow_remote,
            timeout_s=timeout_s,
            max_nodes=max_nodes,
            max_depth=max_depth,
        )


@dataclass(frozen=True)
class _RootInfo:
    root_id: str
    pid: int
    window_id: int
    provider: str
    app_name: str
    bundle_id: str | None
    title: str
    active: bool
    focused: bool


class NocaDriverAdapter:
    """Prometheus ``Driver`` backed by NOCA's HTTPS ``computer_controller``."""

    def __init__(
        self,
        *,
        target: str,
        base_url: str,
        ca_file: str | Path | None = None,
        token_file: str | Path | None = None,
        token: str | None = None,
        allow_remote: bool = False,
        timeout_s: float = DEFAULT_NOCA_TIMEOUT_S,
        max_nodes: int = DEFAULT_NOCA_MAX_NODES,
        max_depth: int = DEFAULT_NOCA_MAX_DEPTH,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._target = str(target)
        if not isinstance(allow_remote, bool):
            raise ValueError("allow_remote must be a boolean")
        self._base_url = validate_noca_base_url(
            base_url, allow_remote=allow_remote
        )
        self._ca_file = Path(ca_file).expanduser() if ca_file is not None else None
        self._token_file = Path(token_file).expanduser() if token_file is not None else None
        self._explicit_token = token
        self._allow_remote = allow_remote
        self._timeout_s = _strict_pos_float(timeout_s, "timeout_s")
        self._max_nodes = _strict_bounded_int(max_nodes, "max_nodes", 1, MAX_NOCA_NODES)
        self._max_depth = _strict_bounded_int(max_depth, "max_depth", 1, MAX_NOCA_DEPTH)
        self._transport = transport

        self._client: httpx.Client | None = None
        self._bearer: str | None = None
        self._lifecycle_lock = threading.Lock()
        self._busy = threading.Lock()
        self._state_lock = threading.Lock()
        #: Bijective maps between NOCA opaque root_ids and Prometheus int window_ids.
        self._root_to_wid: dict[str, int] = {}
        self._next_wid: int = 1
        self._roots_by_key: dict[tuple[int, int], _RootInfo] = {}
        #: Live state_id per (pid, window_id) — superseded on every observe/error.
        self._snapshots: dict[tuple[int, int], str] = {}
        #: Unusable observation reason per (pid, window_id) — refused in act().
        self._unusable: dict[tuple[int, int], str] = {}
        #: Remembered advertised semantic actions per (state_id, element_token).
        self._node_actions: dict[tuple[str, str], tuple[str, ...]] = {}

    def __repr__(self) -> str:
        return (
            f"NocaDriverAdapter(target={self._target!r}, "
            f"base_url={self._base_url!r}, allow_remote={self._allow_remote!r})"
        )

    # ── lifecycle ───────────────────────────────────────────────────────

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._client is not None:
                return
            bearer = load_noca_token(
                token_file=self._token_file, token=self._explicit_token
            )
            verify: ssl.SSLContext
            if self._ca_file is not None:
                try:
                    verify = ssl.create_default_context(cafile=str(self._ca_file))
                except ssl.SSLError as exc:
                    reason = getattr(exc, "reason", None) or exc.__class__.__name__
                    raise DriverUnavailable(
                        f"NOCA TLS CA file could not be loaded: {reason}"
                    ) from exc
                except OSError as exc:
                    raise DriverUnavailable(
                        f"NOCA TLS CA file could not be loaded: "
                        f"{exc.strerror or exc.__class__.__name__}"
                    ) from exc
            else:
                verify = ssl.create_default_context()

            client_kwargs: dict[str, Any] = {
                "base_url": self._base_url,
                "headers": {"Authorization": f"Bearer {bearer}"},
                "follow_redirects": False,
                "trust_env": False,
                "timeout": httpx.Timeout(self._timeout_s),
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            else:
                client_kwargs["verify"] = verify

            client = httpx.Client(**client_kwargs)
            try:
                data = self._request(
                    "GET", "/health/ready",
                    client_override=client,
                    bearer_override=bearer,
                )
                if not (isinstance(data, dict) and data.get("ready") is True):
                    reason = (
                        str(data.get("reason") or "").strip()
                        if isinstance(data, dict) else ""
                    ) or "controller did not report ready=true"
                    raise DriverUnavailable(
                        f"NOCA computer_controller is not ready: {reason}"
                    )
            except Exception:
                client.close()
                raise
            # Publish client only after readiness succeeds.
            self._client = client
            self._bearer = bearer

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            client, self._client = self._client, None
            self._bearer = None
        with self._state_lock:
            self._snapshots.clear()
            self._unusable.clear()
            self._node_actions.clear()
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                logger.warning("NOCA adapter shutdown failed", exc_info=True)

    def __enter__(self) -> NocaDriverAdapter:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()

    def check_preconditions(self) -> PreconditionResult:
        """Controller-side readiness probe (works across macOS, Windows, Linux)."""
        try:
            if self._client is None:
                self.start()
            else:
                data = self._request("GET", "/health/ready")
                if not (isinstance(data, dict) and data.get("ready") is True):
                    reason = (
                        str(data.get("reason") or "").strip()
                        if isinstance(data, dict) else ""
                    ) or "controller did not report ready=true"
                    return PreconditionResult(
                        act=HalfResult(HALF_UNAVAILABLE, "noca-controller", reason),
                        observe=HalfResult(HALF_UNAVAILABLE, "noca-controller", reason),
                    )
            return PreconditionResult(
                act=HalfResult(HALF_OK, "noca-controller"),
                observe=HalfResult(HALF_OK, "noca-controller"),
            )
        except DriverUnavailable as exc:
            detail = str(exc)
            return PreconditionResult(
                act=HalfResult(HALF_UNAVAILABLE, "noca-controller", detail),
                observe=HalfResult(HALF_UNAVAILABLE, "noca-controller", detail),
            )

    # ── discovery (D8) ──────────────────────────────────────────────────

    def list_apps(self) -> list[AppRecord]:
        self.start()
        roots = self._fetch_window_roots(pid=None)
        by_pid: dict[int, AppRecord] = {}
        for info in roots:
            existing = by_pid.get(info.pid)
            if existing is None:
                by_pid[info.pid] = AppRecord(
                    pid=info.pid,
                    name=info.app_name,
                    running=True,
                    active=info.active or info.focused,
                    bundle_id=info.bundle_id,
                )
            elif info.active or info.focused:
                by_pid[info.pid] = AppRecord(
                    pid=existing.pid,
                    name=existing.name,
                    running=True,
                    active=True,
                    bundle_id=existing.bundle_id or info.bundle_id,
                )
        return list(by_pid.values())

    def list_windows(
        self, pid: int | None = None, on_screen_only: bool = True
    ) -> list[WindowRecord]:
        self.start()
        clean_pid = _strict_int(pid, "pid") if pid is not None else None
        roots = self._fetch_window_roots(pid=clean_pid)
        out: list[WindowRecord] = []
        total = len(roots)
        for idx, info in enumerate(roots):
            # Frontmost/focused window gets the highest z_index so
            # discovery.resolve_window picks the active window consistently.
            z = (total + 1000) if info.focused else ((total + 500) if info.active else (total - idx))
            out.append(WindowRecord(
                window_id=info.window_id,
                pid=info.pid,
                app_name=info.app_name,
                title=info.title,
                is_on_screen=True,
                z_index=z,
                minimized=False,
            ))
        return out

    # ── Driver protocol: observe, act, capture ──────────────────────────

    def observe(
        self, target: str, app: str, pid: int, window_id: int
    ) -> Observation:
        self._assert_target(target)
        clean_pid = _strict_int(pid, "pid")
        clean_wid = _strict_int(window_id, "window_id")
        self.start()
        key = (clean_pid, clean_wid)

        # D19: re-verify live root identity for this PID rather than trusting
        # a potentially stale cache from an earlier list_windows() call.
        try:
            live_roots = self._fetch_window_roots(pid=clean_pid)
        except DriverBusy:
            raise
        except (StaleSnapshot, DriverUnavailable):
            self._forget(key)
            raise

        info = next((r for r in live_roots if (r.pid, r.window_id) == key), None)
        if info is None:
            self._forget(key)
            return Observation(
                target=target, app="", pid=clean_pid, window_id=clean_wid,
                snapshot_id="", elements=(),
                unusable_reason=(
                    f"window ({clean_pid}, {clean_wid}) is not known to the NOCA "
                    f"controller — refusing rather than falling back to the "
                    f"focused window"
                ),
            )
        payload = {
            "scope": {"type": "root", "root_id": info.root_id},
            "view": "tree",
            "retain": True,
            "max_nodes": self._max_nodes,
            "max_depth": self._max_depth,
        }
        try:
            data = self._request("POST", "/accessibility/snapshot", json_body=payload)
        except DriverBusy:
            raise
        except (StaleSnapshot, DriverUnavailable):
            self._forget(key)
            raise

        state = data.get("state") if isinstance(data, dict) else None
        if not isinstance(state, dict):
            self._forget(key)
            return Observation(
                target=target, app="", pid=clean_pid, window_id=clean_wid,
                snapshot_id="", elements=(),
                unusable_reason="NOCA controller returned no retained semantic state",
            )
        header = _as_dict(state.get("header"))
        state_id = str(header.get("state_id") or "").strip()
        if not state_id:
            self._forget(key)
            return Observation(
                target=target, app="", pid=clean_pid, window_id=clean_wid,
                snapshot_id="", elements=(),
                unusable_reason=(
                    "NOCA controller returned no state_id, so element refs "
                    "could not be bound to an observation"
                ),
            )
        resp_root_id = str(header.get("root_id") or "").strip()
        if resp_root_id != info.root_id:
            self._forget(key)
            return Observation(
                target=target, app="", pid=clean_pid, window_id=clean_wid,
                snapshot_id="", elements=(),
                unusable_reason=(
                    f"NOCA controller returned snapshot for unexpected root "
                    f"(expected {info.root_id!r}, got {resp_root_id!r})"
                ),
            )

        outline = _as_list(state.get("outline"))

        # Assign dense indices and map parent_ref -> parent_index.
        ref_to_index: dict[str, int] = {}
        for idx, node in enumerate(outline):
            if isinstance(node, dict):
                ref = str(node.get("ref") or "").strip()
                if ref:
                    ref_to_index[ref] = idx

        provider_flags_web = info.provider.lower() in _PROVIDERS_THAT_FLAG_WEB
        elements: list[Element] = []
        context_nodes: list[ContextNode] = []
        actions_map: dict[tuple[str, str], tuple[str, ...]] = {}
        web_seen = False

        for idx, node in enumerate(outline):
            if not isinstance(node, dict):
                continue
            protected = _is_protected_node(node)
            role = _normalise_role(node.get("role"), protected=protected)
            states_list = _as_list(node.get("states"))
            in_web = _is_web_node(role, states_list)
            if in_web:
                web_seen = True

            parent_ref = str(node.get("parent_ref") or "").strip()
            parent_index = ref_to_index.get(parent_ref) if parent_ref else None
            raw_label = _extract_field_str(node.get("name"), protected=protected)
            ctx_label = "" if (protected or is_content_or_document_role(role)) else raw_label
            context_nodes.append(ContextNode(
                element_index=idx,
                role=role,
                label=ctx_label,
                parent_index=parent_index,
            ))

            ref = str(node.get("ref") or "").strip()
            if not ref:
                continue
            raw_actions = _as_list(node.get("actions"))
            actions_tuple = tuple(str(a) for a in raw_actions if isinstance(a, str) and a)
            actions_map[(state_id, ref)] = actions_tuple
            elements.append(Element(
                element_index=idx,
                element_token=ref,
                role=role,
                label="" if protected else raw_label,
                value=_extract_field_opt_str(node.get("value"), protected=protected),
                actions=actions_tuple,
                enabled=node.get("enabled") if isinstance(node.get("enabled"), bool) else None,
                selected=node.get("selected") if isinstance(node.get("selected"), bool) else None,
                in_web_content=True if in_web else (False if provider_flags_web else None),
                parent_index=parent_index,
                bounds=_extract_bounds(node.get("bounds")),
            ))

        trunc = _as_dict(state.get("truncation"))
        truncated = bool(trunc.get("truncated", False))
        truncation_reason = str(trunc.get("reason") or "").strip() or None
        counts = _as_dict(state.get("counts"))
        total_count = counts.get("retained_nodes")
        returned_count = counts.get("returned_nodes")

        unusable: str | None = None
        if not elements:
            unusable = (
                "NOCA controller returned no addressable elements for this window "
                "— an empty tree is refused, never read as an idle window"
            )

        with self._state_lock:
            old_sid = self._snapshots.get(key)
            if old_sid and old_sid != state_id:
                self._drop_actions_for_state(old_sid)
            if unusable:
                self._snapshots.pop(key, None)
                self._unusable[key] = unusable
            else:
                self._unusable.pop(key, None)
                self._snapshots[key] = state_id
                self._node_actions.update(actions_map)

        web_content_seen: bool | None
        if not outline:
            web_content_seen = None
        elif web_seen:
            web_content_seen = True
        else:
            web_content_seen = False if provider_flags_web else None

        return Observation(
            target=target,
            # D19: authoritative app name from live controller root, never caller claim.
            app=info.app_name,
            pid=clean_pid,
            window_id=clean_wid,
            snapshot_id=state_id,
            elements=tuple(elements),
            window_title=info.title or "",
            unusable_reason=unusable,
            degraded=False,
            truncated=truncated,
            truncation_reason=truncation_reason,
            elements_complete=(not truncated),
            total_element_count=total_count if _is_strict_int(total_count) else None,
            returned_element_count=returned_count if _is_strict_int(returned_count) else None,
            web_content_seen=web_content_seen,
            context_nodes=tuple(context_nodes),
        )

    def act(self, verb: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if verb not in _IMPLEMENTED_VERBS:
            raise DriverUnavailable(
                f"verb {verb!r} is not implemented by NocaDriverAdapter"
            )
        target = str(arguments.get("target") or "")
        self._assert_target(target)

        try:
            key = (
                _strict_int(arguments["pid"], "pid"),
                _strict_int(arguments["window_id"], "window_id"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DriverUnavailable(f"{verb}: missing valid pid/window_id") from exc

        sid = str(arguments.get("snapshot_id") or "").strip()
        with self._state_lock:
            unusable_reason = self._unusable.get(key)
            live_sid = self._snapshots.get(key)
        if unusable_reason:
            raise DriverUnavailable(f"{verb}: refused against unusable observation ({unusable_reason})")
        if not sid or live_sid != sid:
            raise StaleSnapshot(
                f"{verb}: snapshot {sid!r} is stale (live: {live_sid!r})"
            )

        route, body = self._build_action(verb, sid, arguments)
        self.start()
        try:
            data = self._request("POST", route, json_body=body, is_mutation=True)
            return self._verdict(verb, data, arguments)
        except DriverBusy:
            # DriverBusy proves nothing was dispatched; keep the live snapshot.
            raise
        except Exception:
            # Any other failure (stale, unknown outcome, failed verification,
            # transport/server error) means we can no longer vouch for the
            # snapshot, so forget it immediately.
            self._forget(key)
            raise

    def capture(
        self, target: str, app: str, pid: int, window_id: int, *,
        max_dimension: int,
    ) -> WindowCapture:
        """Window-scoped snapshot + pixels enforcing Prometheus's password floor.

        Invalidates the live snapshot first (matching ``CuaDriverAdapter``),
        re-verifies the window root's authoritative ``app_name`` (D19), checks
        the whole semantic walk for completeness and ``protected`` / password /
        unnamed text fields, and only fetches pixels when positive evidence
        establishes the walk is complete and clean.

        Note: NOCA exposes semantic snapshots and screenshots as two separate
        endpoints (``POST /accessibility/snapshot`` then ``GET /screenshot/``),
        which carries a narrow TOCTOU window between the password check and
        the pixel read compared to Cua's single-call capture.
        """
        self._assert_target(target)
        clean_pid = _strict_int(pid, "pid")
        clean_wid = _strict_int(window_id, "window_id")
        clean_dim = _strict_bounded_int(max_dimension, "max_dimension", 64, 4096)
        self.start()
        key = (clean_pid, clean_wid)
        self._forget(key)

        # Re-read live roots for this pid to catch window changes (D19).
        live_roots = self._fetch_window_roots(pid=clean_pid)
        info = next((r for r in live_roots if (r.pid, r.window_id) == key), None)
        if info is None:
            return WindowCapture(
                target=target, app=app, pid=clean_pid, window_id=clean_wid,
                app_name=None,
            )

        snap_data = self._request(
            "POST",
            "/accessibility/snapshot",
            json_body={
                "scope": {"type": "root", "root_id": info.root_id},
                "view": "tree",
                "retain": False,
                "max_nodes": self._max_nodes,
                "max_depth": self._max_depth,
            },
        )
        export = (
            snap_data.get("export") if isinstance(snap_data, dict) else None
        ) or (snap_data.get("state") if isinstance(snap_data, dict) else None)
        if not isinstance(export, dict):
            return WindowCapture(
                target=target, app=app, pid=clean_pid, window_id=clean_wid,
                app_name=info.app_name or None,
                window_title=info.title or "",
                degraded=True,
            )

        # Verify response root_id matches requested window root.
        exp_header = _as_dict(export.get("header"))
        exp_root = str(
            export.get("root_id")
            or exp_header.get("root_id")
            or ""
        ).strip()
        if exp_root != info.root_id:
            return WindowCapture(
                target=target, app=app, pid=clean_pid, window_id=clean_wid,
                app_name=None,
                degraded=True,
            )

        raw_outline = export.get("outline")
        trunc = export.get("truncation")
        counts = _as_dict(export.get("counts"))

        # Positive-evidence floor: empty/missing outline, missing truncation
        # report, or truncated/dropped counts fail closed as incomplete_walk.
        truncated_nodes = counts.get("truncated_nodes")
        retained_nodes = counts.get("retained_nodes")
        returned_nodes = counts.get("returned_nodes")
        missing_evidence = (
            not isinstance(raw_outline, list)
            or len(raw_outline) == 0
            or not isinstance(trunc, dict)
            or not isinstance(trunc.get("truncated"), bool)
        )
        counts_truncated = (
            (_is_strict_int(truncated_nodes) and truncated_nodes > 0)
            or (
                _is_strict_int(retained_nodes)
                and _is_strict_int(returned_nodes)
                and retained_nodes != returned_nodes
            )
        )
        truncated = bool(trunc.get("truncated")) if isinstance(trunc, dict) else True
        if missing_evidence or counts_truncated or truncated:
            return WindowCapture(
                target=target,
                app=app,
                pid=clean_pid,
                window_id=clean_wid,
                app_name=info.app_name or None,
                window_title=info.title or "",
                degraded=missing_evidence,
                truncated=True if (truncated or counts_truncated) else False,
            )

        outline = _as_list(raw_outline)

        roles: list[str] = []
        unnamed_text_fields = 0
        has_password = False
        for node in outline:
            if not isinstance(node, dict):
                continue
            protected = _is_protected_node(node)
            role = _normalise_role(node.get("role"), protected=protected)
            roles.append(role)
            if protected or "password" in role.lower():
                has_password = True
            if role.lower() == "text box":
                lbl = _extract_field_str(node.get("name"), protected=protected).strip()
                if not lbl:
                    unnamed_text_fields += 1

        from prometheus.computer.privacy import is_vault_window

        # Privacy floor: never even request pixels if protected/unnamed text box
        # or if the window belongs to a hardcoded password-manager vault.
        if has_password or unnamed_text_fields > 0 or is_vault_window(info.app_name, info.title):
            return WindowCapture(
                target=target,
                app=app,
                pid=clean_pid,
                window_id=clean_wid,
                app_name=info.app_name or None,
                window_title=info.title or "",
                roles=tuple(roles),
                unnamed_text_fields=unnamed_text_fields,
                degraded=False,
                truncated=False,
                frame_valid=None,
            )

        shot = self._request(
            "GET",
            "/screenshot/",
            params={
                "root_id": info.root_id,
                "media_type": "image/png",
                "model_width": clean_dim,
            },
        )
        state = shot.get("state") if isinstance(shot, dict) else None
        image_mime: str | None = None
        image_b64: str | None = None
        image_w: int | None = None
        image_h: int | None = None
        frame_valid: bool | None = None

        if isinstance(state, dict):
            shot_hdr = state.get("header")
            if isinstance(shot_hdr, dict):
                shot_root = str(shot_hdr.get("root_id") or "").strip()
                if shot_root and shot_root != info.root_id:
                    return WindowCapture(
                        target=target, app=app, pid=clean_pid, window_id=clean_wid,
                        app_name=None,
                        roles=tuple(roles),
                    )
            # Support inline base64 image payload from VisualStateSummary.
            img = state.get("image") or state.get("payload")
            if isinstance(img, dict) and img.get("disposition") == "inline":
                raw_b64 = img.get("base64")
                raw_mime = img.get("media_type")
                if isinstance(raw_b64, str) and raw_b64 and isinstance(raw_mime, str):
                    image_b64 = raw_b64
                    image_mime = raw_mime
            geom = state.get("geometry")
            if isinstance(geom, dict):
                w = geom.get("model_image_width_px") or geom.get("image_width_px")
                h = geom.get("model_image_height_px") or geom.get("image_height_px")
                if _is_strict_int(w):
                    image_w = w
                if _is_strict_int(h):
                    image_h = h
            cursor = state.get("cursor")
            if isinstance(cursor, dict) and isinstance(cursor.get("composition_confirmed"), bool):
                frame_valid = cursor["composition_confirmed"]

        return WindowCapture(
            target=target,
            app=app,
            pid=clean_pid,
            window_id=clean_wid,
            app_name=info.app_name or None,
            window_title=info.title or "",
            roles=tuple(roles),
            unnamed_text_fields=unnamed_text_fields,
            degraded=False,
            truncated=False,
            frame_valid=frame_valid,
            image_mime=image_mime,
            image_base64=image_b64,
            image_width=image_w,
            image_height=image_h,
        )

    # ── internal helpers ────────────────────────────────────────────────

    def _assert_target(self, target: str) -> None:
        if target != self._target:
            raise DriverUnavailable(
                f"target mismatch: NocaDriverAdapter is bound to {self._target!r}, "
                f"not {target!r}"
            )

    def _forget(self, key: tuple[int, int]) -> None:
        with self._state_lock:
            old_sid = self._snapshots.pop(key, None)
            self._unusable.pop(key, None)
            if old_sid:
                self._drop_actions_for_state(old_sid)

    def _drop_actions_for_state(self, state_id: str) -> None:
        stale_keys = [k for k in self._node_actions if k[0] == state_id]
        for k in stale_keys:
            self._node_actions.pop(k, None)

    def _fetch_window_roots(self, *, pid: int | None) -> list[_RootInfo]:
        params = {"pid": pid} if pid is not None else None
        data = self._request("GET", "/accessibility/windows", params=params)
        raw_roots = data.get("roots") if isinstance(data, dict) else None
        if not isinstance(raw_roots, list):
            return []
        out: list[_RootInfo] = []
        seen_keys: set[tuple[int, int]] = set()
        with self._state_lock:
            for item in raw_roots:
                if not isinstance(item, dict):
                    continue
                root_id = str(item.get("root_id") or "").strip()
                item_pid = item.get("pid")
                if not root_id or not _is_strict_int(item_pid) or item_pid <= 0:
                    continue
                wid = self._root_to_wid.get(root_id)
                if wid is None:
                    wid = self._next_wid
                    self._next_wid += 1
                    self._root_to_wid[root_id] = wid
                app_name = str(item.get("app_name") or "").strip()
                provider = str(item.get("provider") or "").strip()
                bundle_raw = item.get("bundle_id")
                bundle_id = str(bundle_raw).strip() if isinstance(bundle_raw, str) and bundle_raw.strip() else None
                info = _RootInfo(
                    root_id=root_id,
                    pid=item_pid,
                    window_id=wid,
                    provider=provider,
                    app_name=app_name,
                    bundle_id=bundle_id,
                    title=str(item.get("title") or ""),
                    active=bool(item.get("active", False)),
                    focused=bool(item.get("focused", False)),
                )
                k = (info.pid, info.window_id)
                self._roots_by_key[k] = info
                seen_keys.add(k)
                out.append(info)
            # Prune vanished roots for the queried scope (all or single PID)
            # so closed windows never remain cached.
            for existing_key in list(self._roots_by_key):
                if (pid is None or existing_key[0] == pid) and existing_key not in seen_keys:
                    self._roots_by_key.pop(existing_key, None)
        return out

    def _build_action(
        self, verb: str, state_id: str, arguments: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        if verb == "click":
            token = str(arguments.get("element_token") or "").strip()
            if not token:
                raise DriverUnavailable("click requires element_token")
            with self._state_lock:
                advertised = self._node_actions.get((state_id, token), ())
            action_name = "invoke" if ("invoke" in advertised and "press" not in advertised) else "press"
            return "/accessibility/action", {
                "state_id": state_id,
                "action": {
                    "action": action_name,
                    "target": {"ref": token},
                },
            }
        if verb == "set_value":
            token = str(arguments.get("element_token") or "").strip()
            if not token:
                raise DriverUnavailable("set_value requires element_token")
            raw_text = arguments.get("text")
            if not isinstance(raw_text, str):
                raise DriverUnavailable("set_value requires a string text argument")
            with self._state_lock:
                advertised = self._node_actions.get((state_id, token), ())
            if "set_value" in advertised and "set_text" not in advertised:
                act_obj: dict[str, Any] = {
                    "action": "set_value",
                    "target": {"ref": token},
                    "value": raw_text,
                }
            else:
                act_obj = {
                    "action": "set_text",
                    "target": {"ref": token},
                    "text": raw_text,
                }
            return "/accessibility/action", {
                "state_id": state_id,
                "action": act_obj,
            }
        if verb == "type_text":
            raw_text = arguments.get("text")
            if not isinstance(raw_text, str):
                raise DriverUnavailable("type_text requires a string text argument")
            return "/keyboard/type", {
                "state_id": state_id,
                "target": {"focused": True},
                "text": raw_text,
            }
        if verb == "press_key":
            raw_key = arguments.get("key")
            key = str(raw_key or "").strip().lower() if isinstance(raw_key, str) else ""
            if not key or key not in ALLOWED_KEYS:
                raise DriverUnavailable(
                    f"press_key refused disallowed key {raw_key!r} "
                    f"(allowed: {sorted(ALLOWED_KEYS)})"
                )
            return "/keyboard/keyPress", {
                "state_id": state_id,
                "target": {"focused": True},
                "key": key,
            }
        if verb == "scroll":
            # NOCA's /mouse/scroll requires a SemanticRefTarget (or visual
            # coordinates, which this adapter deliberately does not expose).
            token = str(arguments.get("element_token") or "").strip()
            if not token:
                raise DriverUnavailable(
                    "scroll on NocaDriverAdapter requires a semantic element_token"
                )
            direction = str(arguments.get("direction") or "").strip().lower()
            if direction not in _SCROLL_DIRECTIONS:
                raise DriverUnavailable(
                    f"scroll direction {direction!r} must be one of {sorted(_SCROLL_DIRECTIONS)}"
                )
            raw_amount = arguments.get("amount", 1)
            try:
                amount = _strict_bounded_int(raw_amount, "amount", 1, MAX_NOCA_SCROLL_AMOUNT)
            except ValueError as exc:
                raise DriverUnavailable(f"scroll: {exc}") from exc
            return "/mouse/scroll", {
                "state_id": state_id,
                "target": {"ref": token},
                "direction": direction,
                "amount": amount,
            }
        raise DriverUnavailable(f"unsupported verb {verb!r}")

    def _verdict(
        self, verb: str, data: Any, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise DriverUnavailable(f"{verb}: NOCA controller returned invalid outcome")
        results = data.get("results")
        if not isinstance(results, list) or not results or not isinstance(results[0], dict):
            raise DriverUnavailable(f"{verb}: NOCA controller returned no action results")
        item = results[0]
        execution = _as_dict(item.get("execution"))
        status = str(execution.get("status") or "unknown").lower()
        if status == "unknown":
            raise ActionOutcomeUnknown(
                f"{verb}: NOCA controller reported dispatch status 'unknown'; "
                f"re-observe before acting again"
            )
        if status != "dispatched":
            err = _as_dict(item.get("error"))
            code = str(err.get("code") or status).lower()
            msg = self._scrub(str(err.get("message") or ""))
            if code in _STALE_ERROR_CODES:
                raise StaleSnapshot(f"{verb}: {code}" + (f": {msg}" if msg else ""))
            if code in _BUSY_ERROR_CODES:
                raise DriverBusy(f"{verb}: {code}" + (f": {msg}" if msg else ""))
            raise DriverUnavailable(
                f"{verb} did not land: NOCA controller reported {code}"
                + (f" ({msg})" if msg else "")
            )

        verif = _as_dict(item.get("verification"))
        vstatus = str(verif.get("status") or "not_requested").lower()
        if vstatus == "failed":
            raise DriverUnavailable(
                f"{verb} failed post-action verification on NOCA controller"
            )
        confirmed = vstatus in ("verified_execution", "verified_expectation")
        effect = "CONFIRMED" if confirmed else "UNVERIFIABLE"
        requested = str(arguments.get("delivery_mode", DELIVERY_BACKGROUND)).lower()
        enforced = verb in ("click", "set_value")
        reported = DELIVERY_BACKGROUND if enforced else "foreground"
        return {
            "verb": verb,
            "effect": effect,
            "confirmed_by_driver": confirmed,
            "landed": True,
            "delivery_requested": requested,
            "delivery_reported": reported,
            "delivery_matches": (reported == requested) if enforced else False,
            "delivery_enforced": enforced,
            "escalation": None,
        }

    def _scrub(self, text: str, *, bearer_override: str | None = None) -> str:
        secret = bearer_override or self._bearer
        if secret and secret in text:
            return text.replace(secret, "[REDACTED]")
        return text

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        is_mutation: bool = False,
        client_override: httpx.Client | None = None,
        bearer_override: str | None = None,
    ) -> Any:
        client = client_override if client_override is not None else self._client
        if client is None:
            raise DriverUnavailable("NocaDriverAdapter is not started")
        if not self._busy.acquire(blocking=False):
            raise DriverBusy("another NOCA computer_controller call is already in flight")
        try:
            try:
                with client.stream(
                    method,
                    path,
                    params=params,
                    json=json_body,
                ) as resp:
                    status_code = resp.status_code
                    if 300 <= status_code < 400:
                        raise DriverUnavailable(
                            f"NOCA controller returned unexpected redirect "
                            f"({status_code}) on {method} {path} — redirects are refused"
                        )
                    cl_header = resp.headers.get("content-length")
                    if cl_header is not None:
                        try:
                            if int(cl_header) > MAX_NOCA_RESPONSE_BYTES:
                                raise DriverUnavailable(
                                    f"NOCA controller response exceeded "
                                    f"{MAX_NOCA_RESPONSE_BYTES} bytes"
                                )
                        except ValueError:
                            pass

                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        total += len(chunk)
                        if total > MAX_NOCA_RESPONSE_BYTES:
                            raise DriverUnavailable(
                                f"NOCA controller response exceeded "
                                f"{MAX_NOCA_RESPONSE_BYTES} bytes"
                            )
                        chunks.append(chunk)
                    raw_bytes = b"".join(chunks)
            except DriverUnavailable:
                raise
            except httpx.TimeoutException as exc:
                if is_mutation:
                    raise ActionOutcomeUnknown(
                        f"NOCA controller timed out on {method} {path}; "
                        f"the action may still land"
                    ) from exc
                raise DriverUnavailable(
                    f"NOCA controller timed out on {method} {path}"
                ) from exc
            except httpx.HTTPError as exc:
                raise DriverUnavailable(
                    f"NOCA controller transport error on {method} {path}: "
                    f"{exc.__class__.__name__}"
                ) from exc

            try:
                body = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise DriverUnavailable(
                    f"NOCA controller returned non-JSON response (HTTP {status_code})"
                ) from exc

            if status_code >= 400 or (isinstance(body, dict) and body.get("ok") is False):
                err = _as_dict(body.get("error")) if isinstance(body, dict) else {}
                code = str(err.get("code") or f"http_{status_code}").lower()
                msg = self._scrub(
                    str(err.get("message") or "").strip(),
                    bearer_override=bearer_override,
                )
                detail = f"{code}: {msg}" if msg else code
                if code in _STALE_ERROR_CODES:
                    raise StaleSnapshot(f"NOCA controller rejected stale state ({detail})")
                if code in _BUSY_ERROR_CODES:
                    raise DriverBusy(f"NOCA controller busy ({detail})")
                if code == "deadline_exceeded" and is_mutation:
                    raise ActionOutcomeUnknown(
                        f"NOCA controller deadline exceeded ({detail}); the action may still land"
                    )
                raise DriverUnavailable(f"NOCA controller error ({detail})")

            if not (200 <= status_code < 300):
                raise DriverUnavailable(
                    f"NOCA controller returned unexpected HTTP {status_code} on {method} {path}"
                )

            if not isinstance(body, dict) or "data" not in body:
                raise DriverUnavailable(
                    f"NOCA controller returned malformed envelope on {method} {path}"
                )
            return body["data"]
        finally:
            self._busy.release()
