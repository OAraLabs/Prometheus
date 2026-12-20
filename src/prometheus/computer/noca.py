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
* **TLS mandatory, never ``verify=False``:** ``base_url`` must use ``https://``
  with no embedded credentials, and ``httpx.Client`` runs with
  ``follow_redirects=False`` so a 3xx redirect can never leak the bearer token.
* **Local-only by default (Decision 3):** ``base_url`` must target loopback
  (``127.0.0.1``, ``::1``, ``localhost``, or ``host.openshell.internal``)
  unless the operator explicitly sets ``allow_remote=True`` in target config.
* **Narrow verb boundary:** Only ``click``, ``set_value``, ``type_text``,
  ``press_key``, and ``scroll`` are implemented. ``browser_javascript``,
  ``clipboard_write_and_paste``, ``drag``, ``move_pointer``, and ``hotkey``
  are deliberately absent.
* **Token redaction:** Bearer tokens are read from ``token_file`` (stripping
  NOCA's optional tab-separated scope list) and never appear in ``repr()``,
  logs, or raised exceptions.
* **D19 window identity & password floor:** ``Observation.app`` comes strictly
  from the controller's authoritative root descriptor, never the caller's
  claim. Nodes flagged ``protected=True`` have their labels/values redacted
  and are surfaced as ``"password text"`` in ``WindowCapture.roles`` so
  ``thumbnails.decide_capture`` always skips capturing protected screens.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import ssl
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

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
MAX_NOCA_RESPONSE_BYTES = 16 * 1024 * 1024

#: Hosts permitted when ``allow_remote`` is False (Decision 3 local-only floor,
#: plus OpenShell's host-bridge alias ``host.openshell.internal``).
_LOOPBACK_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "::1",
    "localhost",
    "host.openshell.internal",
})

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


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower().rstrip(".")
    if h in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def validate_noca_base_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Validate and normalize a NOCA ``computer_controller`` HTTPS URL.

    Enforces:
    * ``https`` scheme only (bearer tokens never travel in cleartext).
    * No embedded username/password in the URL.
    * Non-empty hostname; loopback-only unless ``allow_remote=True``.
    """
    raw = str(base_url or "").strip()
    if not raw:
        raise ValueError("NOCA computer_controller base_url is required")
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
    if parsed.query or parsed.fragment:
        raise ValueError(
            "NOCA computer_controller base_url must not include query or fragment"
        )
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
    before the first tab is returned.
    """
    if token_file is not None:
        path = Path(token_file).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DriverUnavailable(
                f"NOCA auth token file could not be read: {exc.strerror or exc}"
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
    try:
        x = float(raw["x"])
        y = float(raw["y"])
        w = float(raw["width"])
        h = float(raw["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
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
        timeout_s = float(raw.get("timeout_s", DEFAULT_NOCA_TIMEOUT_S))
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("NOCA connection.timeout_s must be a positive number")
        return cls(
            base_url=base_url,
            ca_file=ca_file,
            token_file=token_file,
            allow_remote=allow_remote,
            timeout_s=timeout_s,
        )


@dataclass(frozen=True)
class _RootInfo:
    root_id: str
    pid: int
    window_id: int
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
        self._base_url = validate_noca_base_url(
            base_url, allow_remote=allow_remote
        )
        self._ca_file = Path(ca_file).expanduser() if ca_file is not None else None
        self._token_file = Path(token_file).expanduser() if token_file is not None else None
        self._explicit_token = token
        self._allow_remote = bool(allow_remote)
        self._timeout_s = float(timeout_s)
        self._max_nodes = int(max_nodes)
        self._max_depth = int(max_depth)
        self._transport = transport

        self._client: httpx.Client | None = None
        self._bearer: str | None = None
        self._busy = threading.Lock()
        self._state_lock = threading.Lock()
        #: Bijective maps between NOCA opaque root_ids and Prometheus int window_ids.
        self._root_to_wid: dict[str, int] = {}
        self._next_wid: int = 1
        self._roots_by_key: dict[tuple[int, int], _RootInfo] = {}
        #: Live state_id per (pid, window_id) — superseded on every observe/error.
        self._snapshots: dict[tuple[int, int], str] = {}
        #: Remembered advertised semantic actions per (state_id, element_token).
        self._node_actions: dict[tuple[str, str], tuple[str, ...]] = {}

    def __repr__(self) -> str:
        return (
            f"NocaDriverAdapter(target={self._target!r}, "
            f"base_url={self._base_url!r}, allow_remote={self._allow_remote!r})"
        )

    # ── lifecycle ───────────────────────────────────────────────────────

    def start(self) -> None:
        if self._client is not None:
            return
        bearer = load_noca_token(
            token_file=self._token_file, token=self._explicit_token
        )
        verify: ssl.SSLContext | bool
        if self._ca_file is not None:
            try:
                verify = ssl.create_default_context(cafile=str(self._ca_file))
            except (OSError, ssl.SSLError) as exc:
                raise DriverUnavailable(
                    f"NOCA TLS CA file could not be loaded: {exc}"
                ) from exc
        else:
            verify = ssl.create_default_context()

        client_kwargs: dict[str, Any] = {
            "base_url": self._base_url,
            "headers": {"Authorization": f"Bearer {bearer}"},
            "follow_redirects": False,
            "timeout": httpx.Timeout(self._timeout_s),
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport
        else:
            client_kwargs["verify"] = verify

        client = httpx.Client(**client_kwargs)
        try:
            self._client = client
            self._bearer = bearer
            data = self._request("GET", "/health/ready")
            if isinstance(data, dict) and data.get("ready") is False:
                reason = str(data.get("reason") or "controller reported ready=false")
                raise DriverUnavailable(f"NOCA computer_controller is not ready: {reason}")
        except Exception:
            self._client = None
            self._bearer = None
            client.close()
            raise

    def shutdown(self) -> None:
        client, self._client = self._client, None
        self._bearer = None
        with self._state_lock:
            self._snapshots.clear()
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
                if isinstance(data, dict) and data.get("ready") is False:
                    reason = str(data.get("reason") or "controller not ready")
                    return PreconditionResult(
                        act=HalfResult(HALF_UNAVAILABLE, reason),
                        observe=HalfResult(HALF_UNAVAILABLE, reason),
                    )
            return PreconditionResult(
                act=HalfResult(HALF_OK, "noca-controller"),
                observe=HalfResult(HALF_OK, "noca-controller"),
            )
        except DriverUnavailable as exc:
            detail = str(exc)
            return PreconditionResult(
                act=HalfResult(HALF_UNAVAILABLE, detail),
                observe=HalfResult(HALF_UNAVAILABLE, detail),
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
        roots = self._fetch_window_roots(pid=pid)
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
                is_on_screen=True if on_screen_only else True,
                z_index=z,
                minimized=False,
            ))
        return out

    # ── Driver protocol: observe, act, capture ──────────────────────────

    def observe(
        self, target: str, app: str, pid: int, window_id: int
    ) -> Observation:
        self._assert_target(target)
        self.start()
        key = (int(pid), int(window_id))
        info = self._root_for(key)
        if info is None:
            self._forget(key)
            return Observation(
                target=target, app="", pid=pid, window_id=window_id,
                snapshot_id="", elements=(),
                unusable_reason=(
                    f"window ({pid}, {window_id}) is not known to the NOCA "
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
        except DriverUnavailable:
            self._forget(key)
            raise

        state = data.get("state") if isinstance(data, dict) else None
        if not isinstance(state, dict):
            self._forget(key)
            return Observation(
                target=target, app="", pid=pid, window_id=window_id,
                snapshot_id="", elements=(),
                unusable_reason="NOCA controller returned no retained semantic state",
            )
        header = state.get("header") if isinstance(state.get("header"), dict) else {}
        state_id = str(header.get("state_id") or "").strip()
        if not state_id:
            self._forget(key)
            return Observation(
                target=target, app="", pid=pid, window_id=window_id,
                snapshot_id="", elements=(),
                unusable_reason=(
                    "NOCA controller returned no state_id, so element refs "
                    "could not be bound to an observation"
                ),
            )

        outline = state.get("outline")
        if not isinstance(outline, list):
            outline = []

        # Assign dense indices and map parent_ref -> parent_index.
        ref_to_index: dict[str, int] = {}
        for idx, node in enumerate(outline):
            if isinstance(node, dict):
                ref = str(node.get("ref") or "").strip()
                if ref:
                    ref_to_index[ref] = idx

        elements: list[Element] = []
        context_nodes: list[ContextNode] = []
        actions_map: dict[tuple[str, str], tuple[str, ...]] = {}
        web_seen = False

        for idx, node in enumerate(outline):
            if not isinstance(node, dict):
                continue
            protected = bool(node.get("protected", False))
            role = _normalise_role(node.get("role"), protected=protected)
            states_list = node.get("states") if isinstance(node.get("states"), list) else []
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
            raw_actions = node.get("actions") if isinstance(node.get("actions"), list) else []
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
                in_web_content=True if in_web else False,
                parent_index=parent_index,
                bounds=_extract_bounds(node.get("bounds")),
            ))

        trunc = state.get("truncation") if isinstance(state.get("truncation"), dict) else {}
        truncated = bool(trunc.get("truncated", False))
        truncation_reason = str(trunc.get("reason") or "").strip() or None
        counts = state.get("counts") if isinstance(state.get("counts"), dict) else {}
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
            self._snapshots[key] = state_id
            self._node_actions.update(actions_map)

        return Observation(
            target=target,
            # D19: authoritative app name from controller root, never caller claim.
            app=info.app_name,
            pid=pid,
            window_id=window_id,
            snapshot_id=state_id,
            elements=tuple(elements),
            unusable_reason=unusable,
            degraded=False,
            truncated=truncated,
            truncation_reason=truncation_reason,
            elements_complete=(not truncated),
            total_element_count=int(total_count) if isinstance(total_count, int) else None,
            returned_element_count=int(returned_count) if isinstance(returned_count, int) else None,
            web_content_seen=web_seen if outline else None,
            context_nodes=tuple(context_nodes),
        )

    def act(self, verb: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if verb not in _IMPLEMENTED_VERBS:
            raise DriverUnavailable(
                f"verb {verb!r} is not implemented by NocaDriverAdapter"
            )
        target = str(arguments.get("target") or "")
        self._assert_target(target)
        self.start()

        try:
            key = (int(arguments["pid"]), int(arguments["window_id"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise DriverUnavailable(f"{verb}: missing valid pid/window_id") from exc

        sid = str(arguments.get("snapshot_id") or "").strip()
        with self._state_lock:
            live_sid = self._snapshots.get(key)
        if not sid or live_sid != sid:
            raise StaleSnapshot(
                f"{verb}: snapshot {sid!r} is stale (live: {live_sid!r})"
            )

        route, body = self._build_action(verb, sid, arguments)
        try:
            data = self._request("POST", route, json_body=body, is_mutation=True)
            return self._verdict(verb, data, arguments)
        except (StaleSnapshot, ActionOutcomeUnknown):
            self._forget(key)
            raise

    def capture(
        self, target: str, app: str, pid: int, window_id: int, *,
        max_dimension: int,
    ) -> WindowCapture:
        """Window-scoped snapshot + pixels enforcing Prometheus's password floor.

        Invalidates the live snapshot first (matching ``CuaDriverAdapter``),
        re-verifies the window root's authoritative ``app_name`` (D19), checks
        the whole semantic walk for ``protected`` / password / unnamed text
        fields, and only fetches pixels when the walk is complete and safe.
        """
        self._assert_target(target)
        self.start()
        key = (int(pid), int(window_id))
        self._forget(key)

        # Re-read live roots for this pid to catch window changes (D19).
        live_roots = self._fetch_window_roots(pid=int(pid))
        info = next((r for r in live_roots if (r.pid, r.window_id) == key), None)
        if info is None:
            return WindowCapture(
                target=target, app=app, pid=pid, window_id=window_id,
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
                target=target, app=app, pid=pid, window_id=window_id,
                app_name=info.app_name or None,
                degraded=True,
            )

        outline = export.get("outline") if isinstance(export.get("outline"), list) else []
        trunc = export.get("truncation") if isinstance(export.get("truncation"), dict) else {}
        truncated = bool(trunc.get("truncated", False))

        roles: list[str] = []
        unnamed_text_fields = 0
        has_password = False
        for node in outline:
            if not isinstance(node, dict):
                continue
            protected = bool(node.get("protected", False))
            role = _normalise_role(node.get("role"), protected=protected)
            roles.append(role)
            if protected or "password" in role.lower():
                has_password = True
            if role.lower() == "text box":
                lbl = _extract_field_str(node.get("name"), protected=protected).strip()
                if not lbl:
                    unnamed_text_fields += 1

        # Privacy floor: never even request pixels if incomplete or protected.
        if truncated or has_password or unnamed_text_fields > 0:
            return WindowCapture(
                target=target,
                app=app,
                pid=pid,
                window_id=window_id,
                app_name=info.app_name or None,
                roles=tuple(roles),
                unnamed_text_fields=unnamed_text_fields,
                degraded=False,
                truncated=truncated,
                frame_valid=None,
            )

        shot = self._request(
            "GET",
            "/screenshot/",
            params={
                "root_id": info.root_id,
                "media_type": "image/png",
                "model_width": max(64, int(max_dimension)),
            },
        )
        state = shot.get("state") if isinstance(shot, dict) else None
        image_mime: str | None = None
        image_b64: str | None = None
        image_w: int | None = None
        image_h: int | None = None
        frame_valid: bool | None = None

        if isinstance(state, dict):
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
                if isinstance(w, int):
                    image_w = w
                if isinstance(h, int):
                    image_h = h
            cursor = state.get("cursor")
            if isinstance(cursor, dict) and isinstance(cursor.get("composition_confirmed"), bool):
                frame_valid = cursor["composition_confirmed"]

        return WindowCapture(
            target=target,
            app=app,
            pid=pid,
            window_id=window_id,
            app_name=info.app_name or None,
            roles=tuple(roles),
            unnamed_text_fields=unnamed_text_fields,
            degraded=False,
            truncated=truncated,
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
            if old_sid:
                self._drop_actions_for_state(old_sid)

    def _drop_actions_for_state(self, state_id: str) -> None:
        stale_keys = [k for k in self._node_actions if k[0] == state_id]
        for k in stale_keys:
            self._node_actions.pop(k, None)

    def _root_for(self, key: tuple[int, int]) -> _RootInfo | None:
        with self._state_lock:
            return self._roots_by_key.get(key)

    def _fetch_window_roots(self, *, pid: int | None) -> list[_RootInfo]:
        params = {"pid": int(pid)} if pid is not None else None
        data = self._request("GET", "/accessibility/windows", params=params)
        raw_roots = data.get("roots") if isinstance(data, dict) else None
        if not isinstance(raw_roots, list):
            return []
        out: list[_RootInfo] = []
        with self._state_lock:
            for item in raw_roots:
                if not isinstance(item, dict):
                    continue
                root_id = str(item.get("root_id") or "").strip()
                item_pid = item.get("pid")
                if not root_id or not isinstance(item_pid, int) or item_pid <= 0:
                    continue
                wid = self._root_to_wid.get(root_id)
                if wid is None:
                    wid = self._next_wid
                    self._next_wid += 1
                    self._root_to_wid[root_id] = wid
                app_name = str(item.get("app_name") or "").strip()
                bundle_raw = item.get("bundle_id")
                bundle_id = str(bundle_raw).strip() if isinstance(bundle_raw, str) and bundle_raw.strip() else None
                info = _RootInfo(
                    root_id=root_id,
                    pid=item_pid,
                    window_id=wid,
                    app_name=app_name,
                    bundle_id=bundle_id,
                    title=str(item.get("title") or ""),
                    active=bool(item.get("active", False)),
                    focused=bool(item.get("focused", False)),
                )
                self._roots_by_key[(info.pid, info.window_id)] = info
                out.append(info)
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
            text = str(arguments.get("text", ""))
            with self._state_lock:
                advertised = self._node_actions.get((state_id, token), ())
            if "set_value" in advertised and "set_text" not in advertised:
                act_obj: dict[str, Any] = {
                    "action": "set_value",
                    "target": {"ref": token},
                    "value": text,
                }
            else:
                act_obj = {
                    "action": "set_text",
                    "target": {"ref": token},
                    "text": text,
                }
            return "/accessibility/action", {
                "state_id": state_id,
                "action": act_obj,
            }
        if verb == "type_text":
            return "/keyboard/type", {
                "state_id": state_id,
                "target": {"focused": True},
                "text": str(arguments.get("text", "")),
            }
        if verb == "press_key":
            key = str(arguments.get("key") or "").strip()
            if not key:
                raise DriverUnavailable("press_key requires key")
            return "/keyboard/keyPress", {
                "state_id": state_id,
                "target": {"focused": True},
                "key": key,
            }
        if verb == "scroll":
            token = str(arguments.get("element_token") or "").strip()
            if not token:
                raise DriverUnavailable("scroll requires element_token")
            direction = str(arguments.get("direction") or "down").strip().lower()
            amount = max(1, int(arguments.get("amount", 1)))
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
        execution = item.get("execution") if isinstance(item.get("execution"), dict) else {}
        status = str(execution.get("status") or "unknown").lower()
        if status == "unknown":
            raise ActionOutcomeUnknown(
                f"{verb}: NOCA controller reported dispatch status 'unknown'; "
                f"re-observe before acting again"
            )
        if status != "dispatched":
            err = item.get("error") if isinstance(item.get("error"), dict) else {}
            code = str(err.get("code") or status)
            msg = str(err.get("message") or "")
            if code in _STALE_ERROR_CODES:
                raise StaleSnapshot(f"{verb}: {code}" + (f": {msg}" if msg else ""))
            raise DriverUnavailable(
                f"{verb} did not land: NOCA controller reported {code}"
                + (f" ({msg})" if msg else "")
            )

        verif = item.get("verification") if isinstance(item.get("verification"), dict) else {}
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

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        is_mutation: bool = False,
    ) -> Any:
        client = self._client
        if client is None:
            raise DriverUnavailable("NocaDriverAdapter is not started")
        if not self._busy.acquire(blocking=False):
            raise DriverBusy("another NOCA computer_controller call is already in flight")
        try:
            try:
                resp = client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                )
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

            if resp.is_redirect:
                raise DriverUnavailable(
                    f"NOCA controller returned unexpected redirect ({resp.status_code}) "
                    f"on {method} {path} — redirects are refused"
                )
            if len(resp.content) > MAX_NOCA_RESPONSE_BYTES:
                raise DriverUnavailable(
                    f"NOCA controller response exceeded {MAX_NOCA_RESPONSE_BYTES} bytes"
                )

            try:
                body = resp.json()
            except ValueError as exc:
                raise DriverUnavailable(
                    f"NOCA controller returned non-JSON response (HTTP {resp.status_code})"
                ) from exc

            if resp.status_code >= 400 or (isinstance(body, dict) and body.get("ok") is False):
                err = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else {}
                code = str(err.get("code") or f"http_{resp.status_code}").lower()
                msg = str(err.get("message") or "").strip()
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

            if not isinstance(body, dict) or "data" not in body:
                raise DriverUnavailable(
                    f"NOCA controller returned malformed envelope on {method} {path}"
                )
            return body["data"]
        finally:
            self._busy.release()
