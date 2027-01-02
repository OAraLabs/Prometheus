"""WebSocket event bridge for Mission Control.

Runs on port 8010. Subscribes to the Prometheus SignalBus and forwards
all signals as JSON events to connected browser clients. Also accepts
client→server commands (send_message, switch_session).

Usage:
    from prometheus.web.ws_server import WebSocketBridge
    bridge = WebSocketBridge(signal_bus, session_mgr, loop_context)
    await bridge.start(host="127.0.0.1", port=8010)

``host`` is whatever the daemon resolved from ``--bind`` / ``PROMETHEUS_WEB_BIND``
/ ``web.bind`` (web/bind.py). This server binds it itself, separately from the
REST server: forcing uvicorn to loopback leaves this one on every interface.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import http
import json
import logging
import re
import time
from typing import Any

from prometheus.engine import loop_watchdog as _loop_watchdog
from prometheus.version import package_version
from prometheus.web.bind import DEFAULT_BIND
from prometheus.web.loopback import is_loopback_address, is_loopback_host_header
from prometheus.web.tailscale_serve import serve_settings
from prometheus.web.session_scope import (
    APPROVAL_SIGNAL_TYPES,
    Scope,
    SessionAccess,
    event_session_id,
    scope_for,
    session_exists,
)
from prometheus.gateway.unseen_pictures import NOT_READ, NOT_STORED, Unseen, unseen_note, unseen_notice
from prometheus.utils.file_extract import attachment_note, image_block, upload_block

logger = logging.getLogger(__name__)


def _coding_frame_kinds() -> tuple[str, ...]:
    """The coding tailer's own declaration of every kind it emits.

    Deferred, like every other coding import in the web layer (``server.py``'s create_app does the
    same for ``CodingLiveStream``): importing ``prometheus.coding`` runs its package ``__init__``,
    which pulls the sandbox and the whole tool registry — ~220ms — and this module must stay
    importable without them. By the time any signal is routed, ``create_app`` has already imported
    ``coding.livestream``, so this is a ``sys.modules`` hit and never that cost.
    """
    from prometheus.coding.livestream import CODING_FRAME_KINDS

    return CODING_FRAME_KINDS

def _computer_frame_kinds() -> tuple[str, ...]:
    """The desktop action log's own declaration of every kind it emits
    (computer-use v1.1 PR 6). Promoted from the emitter's tuple for the same
    reason as the coding kinds: a copied list here is how a kind ends up
    shipped as ``sentinel_signal`` and silently dropped by every client."""
    from prometheus.computer.livestream import COMPUTER_FRAME_KINDS

    return COMPUTER_FRAME_KINDS


# Close code for an unauthenticated / failed-auth WebSocket. 4000–4999 is the
# application-private range; 4401 mirrors HTTP 401 for "unauthorized". Beacon
# and the static UI key their auth-failure UX off this exact code.
WS_CLOSE_UNAUTHORIZED = 4401
# A handshake from a web page that web.cors does not allow (4403 mirrors HTTP 403). A native client sends no
# Origin and never meets this.
WS_CLOSE_ORIGIN_REFUSED = 4403

# How long a freshly-connected socket has to send its auth frame before the
# server closes it. Short enough that an idle/probing connection can't sit
# open; long enough for a real client's first round-trip.
AUTH_FRAME_TIMEOUT_SECONDS = 5.0

#: A rejection for the same peer host and reason within this window is counted
#: instead of logged; the next one after it logs with the count (#760). A stale
#: client retrying every minute is one line plus a count, not hundreds.
REJECT_SUMMARY_SECONDS = 300.0


class _RedactAuthFrames(logging.Filter):
    """Redact token values from the websockets library's own log records (#760).

    At DEBUG, ``websockets.server`` logs every frame it receives verbatim —
    including the first-frame ``{"type": "auth", "token": ...}``. Nothing logs
    at DEBUG by default, but an operator who turns it on to chase a connection
    problem would write every client's token into the log. The record is
    rewritten before any handler sees it; nothing else about it changes.
    """

    _TOKEN = re.compile(r'("token"\s*:\s*")[^"]*(")')

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        if '"token"' in message:
            record.msg = self._TOKEN.sub(r"\1<redacted>\2", message)
            record.args = None
        return True


_AUTH_FRAME_FILTER = _RedactAuthFrames()


def _install_auth_frame_filter() -> None:
    """Attach the redaction filter to the websockets loggers, once."""
    for name in ("websockets", "websockets.server", "websockets.protocol"):
        lg = logging.getLogger(name)
        if _AUTH_FRAME_FILTER not in lg.filters:
            lg.addFilter(_AUTH_FRAME_FILTER)


def _reject_clock() -> float:
    """The rejection-log clock (patchable in tests)."""
    return time.time()


def _handshake_origin(ws: Any) -> str | None:
    """The handshake's Origin header exactly as sent (``""`` for an empty one), or None when there is none.

    Never truncated and never normalised: the decision on it is made on what the browser sent. Unreadable
    headers read as an empty Origin, which is refused (fail closed).
    """
    try:
        request = getattr(ws, "request", None)
        headers = getattr(request, "headers", None) or getattr(ws, "request_headers", None)
        if headers is None:
            return None
        values = headers.get_all("Origin") if hasattr(headers, "get_all") else [headers.get("Origin")]
        values = [v for v in values if v is not None]
    except Exception:  # noqa: BLE001
        return ""
    if not values:
        return None
    return str(values[0]) if len(values) == 1 else ""


def _handshake_header(ws: Any, name: str, limit: int = 80) -> str | None:
    """One handshake request header, truncated, or None. Never raises."""
    try:
        request = getattr(ws, "request", None)
        headers = getattr(request, "headers", None) or getattr(ws, "request_headers", None)
        value = headers.get(name) if headers is not None else None
    except Exception:
        return None
    if not value:
        return None
    value = str(value).replace("\n", " ").replace("\r", " ")
    return value if len(value) <= limit else value[:limit] + "…"

# Cadence of the ``agent_progress`` liveness pulse emitted while a turn runs.
# A turn can legitimately produce NO frames for minutes (a slow local model
# thinking before its first token, or one long tool call), which is
# indistinguishable from a dead daemon to a client — that ambiguity is what
# drove Beacon's "no reply after 30s" false alarm. This is the positive signal:
# while it keeps arriving the turn is alive, so a client never has to guess
# with a bare timeout. 3s is frequent enough to feel live and is negligible
# traffic next to token deltas.
PROGRESS_INTERVAL_SECONDS = 3.0

# Largest inbound WS frame the library will accept. The websockets default is
# 1 MiB, which silently killed chat_upload: a ~1.4 MB base64 image never
# reached _handle_client_message — the library closed the socket 1009 before
# the handler saw a byte, Beacon auto-reconnected, and nothing surfaced
# anywhere (measured live from beacon-desktop, 2026-08-28). 32 MiB sits above
# the app-level 20 MB decoded guard in _handle_file_upload (~26.7 MB as
# base64 + JSON envelope), so every oversize upload now reaches OUR guard and
# gets a visible "File too large" frame instead of a wordless close. Anything
# beyond even this is closed 1009 by the library — see _handler, which logs
# that close instead of swallowing it.
WS_MAX_FRAME_BYTES = 32 * 1024 * 1024


def _client_label(ws: Any) -> str:
    """Something an operator can correlate with a connection. Never raises —
    this runs inside an error path and must not become the second failure."""
    try:
        addr = getattr(ws, "remote_address", None)
        if addr:
            return f"{addr[0]}:{addr[1]}"
    except Exception:
        pass
    return f"id={id(ws):x}"


def _loopback_process_request(connection: Any, request: Any, *, serve: Any = None) -> Any:
    """Refuse a WebSocket handshake whose Host header is not a loopback name.

    With *serve* (``web.tailscale``, web/tailscale_serve.py) the node's tailnet name on the bridge's Serve port is
    admitted too, on a handshake relayed exactly the way ``tailscale serve`` relays it (the same rule as the REST
    guard). The peer is read from the connection; the legacy hook has none, so there it is never admitted.

    Installed only when the bridge is bound to a loopback address (DNS-rebinding
    defence, see web/loopback.py). Runs before the upgrade, so a refused client
    gets an HTTP 403 and never reaches ``_handler``.

    Two library generations call a ``process_request`` hook differently. The
    asyncio implementation (``websockets.serve`` from 14, and
    ``websockets.asyncio.server``) passes ``(connection, request)`` and wants a
    response built with ``connection.respond``; the legacy one (12, 13) passes
    ``(path, request_headers)`` and wants a ``(status, headers, body)`` tuple.
    Both are handled so the guard does not depend on which one is installed.
    """
    headers = getattr(request, "headers", request)
    try:
        hosts = list(headers.get_all("Host"))
    except Exception:  # unreadable headers: refuse, never guess
        hosts = []
    if len(hosts) == 1 and is_loopback_host_header(hosts[0]):
        return None
    if serve is not None and _relayed_by_serve(connection, headers, serve):
        return None
    shown = hosts[0] if len(hosts) == 1 else f"{len(hosts)} Host headers"
    logger.warning(
        "refused a WebSocket handshake: its Host header %r is not a loopback "
        "name, and the bridge is bound to a loopback address (see web.bind)",
        shown if len(str(shown)) <= 100 else str(shown)[:100] + "...",
    )
    message = "Forbidden: this server only answers requests addressed to localhost\n"
    if hasattr(connection, "respond"):
        return connection.respond(http.HTTPStatus.FORBIDDEN, message)
    return http.HTTPStatus.FORBIDDEN, [("Content-Type", "text/plain")], message.encode()


def _relayed_by_serve(connection: Any, headers: Any, serve: Any) -> bool:
    from prometheus.web.tailscale_serve import relayed_by_serve

    try:
        peer = getattr(connection, "remote_address", None)
        peer_host = peer[0] if isinstance(peer, (tuple, list)) and peer else None
        return relayed_by_serve(
            list(headers.get_all("Host")), list(headers.get_all("X-Forwarded-Host")),
            list(headers.get_all("X-Forwarded-For")),
            peer_is_loopback=isinstance(peer_host, str) and is_loopback_address(peer_host),
            settings=serve, port=serve.ws_port,
            funnel=bool(list(headers.get_all("Tailscale-Funnel-Request")))) is not None
    except Exception:  # unreadable: refuse, never guess
        return False


#: Rejection reason returned by ``_auth_decision`` for an upload-only device token.
_UPLOAD_ONLY_AUTH_REASON = "this credential may only upload a recording"
_STUDIO_ONLY_AUTH_REASON = "this credential may only generate media over REST"

#: The frames that carry a tool call awaiting approval (``serialize_pending`` / its resolution).
_APPROVAL_FRAMES = APPROVAL_SIGNAL_TYPES


def _final_text(event: Any) -> str:
    """The text of an AssistantTurnComplete's message ("" when it has none)."""
    message = getattr(event, "message", None)
    text = getattr(message, "text", "") if message is not None else ""
    return text if isinstance(text, str) else ""


#: How many held turns a session keeps (Stop means stop). The oldest goes first past it: it stays in the chat as
#: an unanswered message, it only loses its one-tap send-on.
HELD_TURNS_MAX = 50
#: Stopped turns whose last row is remembered per session (the line after it is for the latest few).
STOPS_KEPT = 20


@dataclasses.dataclass(eq=False)
class PendingTurn:
    """A person's message that has been added to the chat and not yet answered: waiting, or held after Stop.

    ``message`` is the ConversationMessage on ``session.messages`` (found by identity, never by text); ``row_id``
    its durable LCM row, the id clients know it by. ``queued`` is True when it arrived while a turn held the
    session (it waits, and counts in ``turn_waiting``). ``held`` is set by Stop: its turn returns without running
    and the message stays in the chat, not answered, until :meth:`WebSocketBridge.send_on`. The rest is what its
    turn runs with, kept so a send-on runs it exactly as it would have run (a scoped device's message stays a
    scoped device's).
    """

    message: Any
    row_id: int | None
    client_msg_id: str | None
    mode: str = "agent"
    tool_choice: object | None = None
    operator: bool = True
    origin: str | None = None
    queued: bool = False
    held: bool = False
    heartbeat: Any = None


def _model_of(context: Any) -> str:
    """The model *context*'s provider serves the chat with; "" when there is none to name."""
    model = getattr(context, "model", None)
    return model if isinstance(model, str) else ""


class WebSocketBridge:
    """Bridges SignalBus events to WebSocket clients."""

    # The pairing runtime, set by attach_pairing. A class-level default so a bridge built without __init__
    # (some tests do) is simply "not attached" rather than missing the attribute.
    _pairing: Any = None

    def __init__(
        self,
        signal_bus: Any | None = None,
        session_mgr: Any | None = None,
        loop_context: Any | None = None,
        agent_state_ref: Any | None = None,
        api_token: str | None = None,
        config: dict | None = None,
        approval_queue: Any | None = None,
        device_store: Any | None = None,
        detected_context_size: int | None = None,
        local_model: str | None = None,
    ) -> None:
        self.signal_bus = signal_bus
        self.session_mgr = session_mgr
        self.loop_context = loop_context
        # What the daemon detected at boot. /context typed into Beacon chat
        # routes through the same shared formatter the chat gateways use, so
        # it needs the same two inputs — otherwise the web slash surface
        # becomes a THIRD answer to "how big is the window".
        self.detected_context_size = detected_context_size
        self.local_model = local_model
        self.agent_state_ref = agent_state_ref
        # Full daemon config (config.web.*, etc.) — used by formatter commands
        # like /doctor and /beacon dispatched through the web slash-router.
        self.config = config or {}
        # Item 6 @-references: built lazily from config + the loop's
        # workspace_resolver; tests may inject one.
        self.reference_resolver: Any | None = None
        # SPRINT-WEB-PARITY: /grants, /remember, /revoke need the queue, and
        # /gate reaches the SecurityGate through it. The REST layer already had
        # it (app.state.approval_queue); the bridge never did, which is one
        # reason those commands were never dispatched here.
        self.approval_queue = approval_queue
        # Computer use v1.1 (the door): the desktop task runner, late-wired by
        # the daemon; None while computer use is off. interrupt_turn stops a
        # session's desktop tasks through it before any chat turn.
        self.computer_runner: Any = None
        # Declarative Bots (WP-X.48): lazy hook attached by web/bots_routes.attach_bridge
        # so every owner chat turn on ``bot:<id>:*`` runs through BotRunGuard without
        # importing prometheus.bots here (preserves D3 zero-boot-import).
        self.bot_session_runner: Any | None = None
        # Same secret the REST middleware uses (config.web.api_token /
        # PROMETHEUS_API_TOKEN). Empty/None => auth DISABLED, exactly like
        # the REST side, so dev/no-token setups (and the tokenless static UI)
        # keep working unchanged.
        self._api_token = api_token or ""
        # GRAFT-MOBILE-BRIDGE 1: enrolled device tokens (shared instance with
        # the REST middleware, so revocation and last_seen agree). None =>
        # only the global token authenticates, exactly as before.
        self._device_store = device_store
        self._cors: Any = None  # the web.cors allow-list, built on first use (_cors_policy)
        # websocket -> DeviceIdentity, recorded at auth. Piece 2's per-device
        # "has a live WS client" check reads this; without it a push fan-out
        # can only ask "is ANY client connected", and a desktop being open
        # would silently suppress the phone's push.
        self._ws_identity: dict[Any, Any] = {}
        # Sockets admitted solely via web.cors.allow_loopback_ports (never explicit allowed_origins / own_ui_origin).
        # Restricted to scoped devices and blocked from file uploads (chat_upload).
        self._ws_loopback_origins: set[Any] = set()
        # Device scoping: the SAME ownership rule the REST layer applies
        # (web/session_scope.py). A device socket sees and drives only the
        # sessions its device owns; the global token's socket is the firehose,
        # exactly as before. See docs/contracts/device-scoping.md.
        self._access = SessionAccess(lambda: self._device_store, self._session_exists)
        # Pairing requests (web/pairing_routes.py): set by attach_pairing. Their frames go to OPERATOR
        # sockets only, through send_to_operators and never broadcast (see there for why).
        self._pairing: Any = None
        # A token's sockets die with the token. Authentication happens once, at connect, so without
        # this a revoked device kept its open socket — and, for an owner device, every session's frames.
        add_listener = getattr(device_store, "add_revoke_listener", None)
        if callable(add_listener):
            add_listener(self._on_devices_revoked)
        # GRAFT Piece 2: set by the launcher when push.enabled. The bridge
        # feeds it agent_progress pulses and chat_done (Live Activity source);
        # bus signals reach it via its own subscription.
        self.push_dispatcher: Any | None = None
        # Each is handed every frame broadcast() is given, first thing (the speech route's reply holder; the launcher
        # registers it). An observer is synchronous and must not block.
        self.frame_observers: list[Any] = []
        # Live /acp gateway connections (A4-2/A4-3). Populated only while an
        # authenticated ACP client is connected; empty and zero-cost when off.
        self._acp_connections: set[Any] = set()
        # Optional test hook to inject a custom ACP turn runner without wiring
        # a full provider/loop_context.
        self._acp_turn_runner_override: Any | None = None
        self._acp_permission_timeout_seconds: float | None = None
        # GRAFT Piece 4: per-socket session filter. Absent / empty set = the
        # firehose (today's behaviour); a set = turn frames for those sessions
        # only. Replaced whole on every subscribe, cleaned up with the socket.
        self._ws_filters: dict[Any, set[str]] = {}
        # computer-use v1.1 PR 6b: per-socket declared capabilities, from the
        # same `subscribe` frame. Absent = declares nothing, and a socket that
        # declares nothing NEVER receives a `computer_step_thumbnail`. That is
        # the protection the capability exists for: an old client renders an
        # unknown frame kind's whole payload into its exportable Activity feed
        # (gateway-events.ts), so a picture of someone's desktop would land in
        # a file a person can copy off the machine.
        self._ws_caps: dict[Any, set[str]] = {}
        self._clients: set[Any] = set()
        # Monotonic since boot — see delivery_stats(). A frame that fails to
        # send is gone; these are the only record that it existed.
        self._frames_dropped = 0
        self._clients_discarded = 0
        self._server: Any = None
        # Interrupt plumbing (feat/ws-interrupt-frame): the running turn's
        # asyncio.Task per session, registered by _run_agent itself so BOTH
        # entry paths (fire-and-forget chat + awaited Paperclip turns) are
        # stoppable. _interrupted marks a cancel as a DELIBERATE user stop —
        # any unflagged CancelledError (daemon shutdown) keeps propagating.
        self._turn_tasks: dict[str, asyncio.Task] = {}
        # The running turn per session as the job watcher reads it (push/job_activity.py, Piece 18): when it
        # started and its live progress dict. Registered and dropped beside _turn_tasks.
        self._turn_progress: dict[str, tuple[float, dict[str, Any]]] = {}
        self._interrupted: set[str] = set()
        # STOP MEANS STOP. Per session, oldest first: the person's messages whose turn has not started yet
        # (PendingTurn), and the ones a Stop held back. A held message stays in the chat, not answered, until the
        # person sends it on (send_on). Reached through _pending_for/_held_for, so a bridge built with __new__
        # (tests) works too.
        self._pending: dict[str, list[PendingTurn]] = {}
        self._held: dict[str, list[PendingTurn]] = {}
        # engine/newest_first.py placements per session: where a message that arrived mid-turn is read by the
        # model (local routes). Kept so every later turn reads the same order; pruned to rows still in the chat.
        self._placements: dict[str, list[tuple[Any, Any]]] = {}
        # The last row each turn the person stopped left, per session (engine/newest_first.py STOP_MARK): a local
        # model reads "[The person stopped this task here.]" after it, at the top of the person's next message.
        # In memory, pruned like the placements.
        self._stops: dict[str, list[Any]] = {}
        # Per-session turn serialization (fix: duplicate LCM rows, 2026-08-11
        # survey). The REAL lock lives on the shared SessionManager
        # (turn_lock_for) so bridge turns and telegram turns (inject_turn
        # re-engagement) on the SAME session contend on ONE lock — this local
        # map is only the fallback for bridges wired without a real manager
        # (tests construct WebSocketBridge with session_mgr=None or a stub).
        self._turn_locks: dict[str, asyncio.Lock] = {}
        # Strong refs to fire-and-forget background tasks (session titling).
        # The event loop holds tasks only WEAKLY — a create_task result nobody
        # keeps can be garbage-collected mid-flight, which is the standard
        # asyncio fire-and-forget trap. Done-callbacks discard, so the set
        # stays O(in-flight).
        self._bg_tasks: set[asyncio.Task] = set()

    @property
    def auth_required(self) -> bool:
        """True when a non-empty token is configured (parity with REST)."""
        return bool(self._api_token)

    def _auth_identity(self, raw: str):
        """Resolve a first-frame auth message to a DeviceIdentity, or None.

        {"type":"auth","token":...} — the token may be the global secret or an
        enrolled device token (GRAFT-MOBILE-BRIDGE 1). verify_token compares
        constant-time and consults the device registry; a revoked device is
        None, so its next connect closes 4401. Any parse error, wrong type, or
        missing/incorrect token is a clean None.
        """
        return self._auth_decision(raw)[0]

    def _auth_decision(self, raw: str) -> tuple[Any, str, Any]:
        """``(identity, reason, revoked_device)`` for a first frame (#760).

        ``identity`` is None on rejection, and ``reason`` then says which kind:
        a malformed frame, a frame that is not an auth frame, a missing token,
        a revoked device's token (``revoked_device`` names it), or an unknown
        one. The reason is for the server log; the client is told nothing more
        than "unauthorized".
        """
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return None, "malformed auth frame", None
        if not isinstance(msg, dict) or msg.get("type") != "auth":
            return None, "not an auth frame", None
        token = msg.get("token")
        if not isinstance(token, str) or not token:
            return None, "missing token", None
        from prometheus.config.api_token import verify_token

        identity = verify_token(token, self._api_token, self._device_store)
        if identity is not None and identity.upload_only:
            # The browser extension's credential uploads a recording over REST and nothing else: it is no chat
            # client, so it never gets a WebSocket session.
            return None, _UPLOAD_ONLY_AUTH_REASON, None
        if identity is not None and identity.studio_only:
            # OAra Studio's credential generates media over REST and nothing else: no WebSocket session.
            return None, _STUDIO_ONLY_AUTH_REASON, None
        if identity is not None:
            return identity, "", None
        revoked = None
        lookup_revoked = getattr(self._device_store, "lookup_revoked", None)
        if callable(lookup_revoked):
            try:
                from prometheus.config.device_store import token_digest

                revoked = lookup_revoked(token_digest(token))
            except Exception:
                revoked = None
        return None, ("revoked device" if revoked is not None else "unknown token"), revoked

    def _session_exists(self, session_id: str) -> bool:
        """Is there already a session by this id — live, or with durable rows?"""
        mgr = self.session_mgr
        if mgr is None or not hasattr(mgr, "get"):
            return False
        engine = getattr(mgr, "lcm_engine", None)
        return session_exists(mgr, getattr(engine, "conversation_store", None), session_id)

    def _scope(self, websocket: Any) -> Scope:
        """Whose sessions this socket may touch. Fails CLOSED: with auth on, a socket
        whose identity was never recorded owns nothing."""
        return scope_for(self._ws_identity.get(websocket), auth_required=self.auth_required)

    def _origin_for(self, websocket: Any) -> str | None:
        """The turn's voice origin for a turn this socket starts (permissions/origins.py), from the credential the
        socket authenticated with, exactly as ``POST /api/chat/send`` derives it: a device the operator marked as a
        voice node runs its turns under that origin's held capability profile on EVERY route, this one included.
        None for the operator and for an unmarked scoped device (today's behaviour). Never read from a frame.
        Raises when the mark cannot be read: the caller refuses the turn rather than run it unheld."""
        identity = self._ws_identity.get(websocket)
        if identity is None:
            if self.auth_required:
                # Revoked (or never recorded) while this frame was being handled: never run it without its hold.
                raise PermissionError("the socket's credential is gone")
            return None
        if getattr(identity, "is_operator", False):
            return None
        from prometheus.permissions.origins import origin_for_identity

        lookup = getattr(self._device_store, "device_origin", None)
        marked = lookup(identity.id) if callable(lookup) else None
        return origin_for_identity(identity, marked_origin=marked)

    async def _origin_or_refuse(self, websocket: Any, session_id: str) -> tuple[bool, str | None]:
        """(go on?, origin). A mark that cannot be read refuses the turn with an error frame (fail closed)."""
        try:
            return True, self._origin_for(websocket)
        except Exception:  # noqa: BLE001 - unreadable mark: never run the turn without its hold
            logger.warning("ws: a device's voice origin could not be read; its message was not run", exc_info=True)
            await self._send_one(websocket, {
                "type": "error",
                "timestamp": time.time(),
                "payload": {"session_id": session_id, "message": "this device's settings could not be read; try again",
                            "kind": "unavailable"},
            })
            return False, None

    async def _refuse_session(self, websocket: Any, session_id: str) -> None:
        """The one answer a device gets for a session that is not its own — the same whether
        the session exists or not, so the frame is no oracle for session ids."""
        await self._send_one(websocket, {
            "type": "error",
            "timestamp": time.time(),
            "payload": {
                "session_id": session_id,
                "message": "unknown session",
                "kind": "not_found",
            },
        })

    # -- pairing requests ----------------------------------------------------

    def attach_pairing(self, runtime: Any) -> None:
        """Connect the pairing runtime: its events become frames for the owner's sockets.

        ``pairing_pending`` when a new device asks to join, ``pairing_resolved`` when it is decided,
        withdrawn or runs out (docs/PAIRING-APPROVAL-API.md, 5.1). A connection that arrives later is
        told what is still waiting (:meth:`_backfill_pairing`).
        """
        self._pairing = runtime
        runtime.notifier.subscribe(self._on_pairing_event, audience=lambda: bool(self.operator_sockets()))

    def operator_sockets(self) -> list[Any]:
        """Sockets whose identity is an operator: the global token or an OWNER device (``is_operator``).

        A socket with no recorded identity is not one, even on a daemon with auth on: it fails closed.
        """
        return [ws for ws in tuple(self._clients) if getattr(self._ws_identity.get(ws), "is_operator", False)]

    async def send_to_operators(self, event: dict[str, Any]) -> int:
        """Send *event* to operator sockets only. Returns how many took it.

        NOT ``broadcast``: ``_wants`` only holds back a frame that names a session a device does not
        own, and a pairing frame names none, so a broadcast would put a source address and a match code in
        front of every scoped device on the daemon. And not the SignalBus, whose tail is durable and is
        replayed to any authenticated client. A send that fails drops that socket, as ``broadcast`` does.
        """
        raw = json.dumps(event)
        sent = 0
        for ws in self.operator_sockets():
            try:
                await ws.send(raw)
                sent += 1
            except Exception as exc:
                self._frames_dropped += 1
                self._clients.discard(ws)
                self._clients_discarded += 1
                logger.warning("WS frame DROPPED for client %s (type=%s): %s: %s",
                               _client_label(ws), event.get("type", "?"), type(exc).__name__, exc)
        return sent

    def operator_sockets_watching(self, session_id: str) -> list[Any]:
        """Operator sockets that would be sent a frame about *session_id*: no subscribe filter (the firehose, the
        default) or a filter that names it."""
        out = []
        for ws in self.operator_sockets():
            sessions = self._ws_filters.get(ws)
            if not sessions or session_id in sessions:
                out.append(ws)
        return out

    def operator_watched_sessions(self) -> set[str]:
        """Sessions an operator socket names in its subscribe filter (a socket with no filter watches everything and
        names none)."""
        names: set[str] = set()
        for ws in self.operator_sockets():
            names |= set(self._ws_filters.get(ws) or ())
        return names

    async def send_to_operators_watching(self, event: dict[str, Any], session_id: str) -> int:
        """Send *event* to the operator sockets watching *session_id* and no one else. Not the SignalBus: nothing
        about it is durable or replayed. Returns how many took it; a send that fails drops that socket."""
        raw = json.dumps(event)
        sent = 0
        for ws in self.operator_sockets_watching(session_id):
            try:
                await ws.send(raw)
                sent += 1
            except Exception as exc:
                self._frames_dropped += 1
                self._clients.discard(ws)
                self._clients_discarded += 1
                logger.warning("WS frame DROPPED for client %s (type=%s): %s: %s",
                               _client_label(ws), event.get("type", "?"), type(exc).__name__, exc)
        return sent

    async def _on_pairing_event(self, kind: str, payload: dict[str, Any]) -> bool:
        frame_type = {"pending": "pairing_pending", "resolved": "pairing_resolved"}.get(kind)
        if frame_type is None:
            return False
        sent = await self.send_to_operators({"type": frame_type, "timestamp": time.time(), "payload": payload})
        return sent > 0

    async def _backfill_pairing(self, websocket: Any) -> None:
        """Tell a newly connected operator what is still waiting, oldest first, so opening Beacon after the
        request arrived still shows it. A frame can arrive twice if a request lands mid-connect: clients
        key on ``request_id``."""
        identity = self._ws_identity.get(websocket)
        if self._pairing is None or not getattr(identity, "is_operator", False):
            return
        try:
            await self._pairing.sweep()
            for payload in self._pairing.pending_payloads():
                if await self._send_one(websocket, {"type": "pairing_pending", "timestamp": time.time(),
                                                    "payload": payload}):
                    # Shown to an operator, so the requester's `notified` is true for good, even if they are
                    # gone before its next poll.
                    self._pairing.mark_notified(payload["request_id"])
        except Exception:
            logger.warning("could not backfill pairing requests to %s", _client_label(websocket), exc_info=True)

    def _on_devices_revoked(self, device_ids: list[str]) -> None:
        """The registry's word that these devices were just revoked (after the commit is durable).

        Detaches their sockets AT ONCE, synchronously — nothing is sent to one after this returns, and
        its identity is gone so any command it still manages to send resolves to nobody — then closes
        them 4401 on the running loop. The close is best effort: the sockets are already inert, and a
        failure here must not touch the revocation or the mint that caused it."""
        wanted = set(device_ids)
        for ws, identity in list(self._ws_identity.items()):
            if getattr(identity, "id", None) not in wanted:
                continue
            self._clients.discard(ws)
            self._ws_identity.pop(ws, None)
            self._ws_filters.pop(ws, None)
            close = getattr(ws, "close", None)
            if close is None:
                continue
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                continue  # revoked from a plain thread (a CLI): detached above, the peer will notice
            task = loop.create_task(self._close_revoked(close))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

    @staticmethod
    async def _close_revoked(close: Any) -> None:
        try:
            await close(code=WS_CLOSE_UNAUTHORIZED, reason="unauthorized")
        except Exception:
            logger.debug("closing a revoked device's socket failed", exc_info=True)

    def _token_ok(self, raw: str) -> bool:
        """Boolean form of :meth:`_auth_identity` (kept for callers and tests
        that only need pass/fail)."""
        return self._auth_identity(raw) is not None

    # -- /acp: the ACP agent gateway path (A4-1, experimental) ----------------
    #
    # A new PATH on this listener, not a new port: web.bind, the loopback Host
    # guard and the TLS story apply unchanged. Everything is gated on
    # acp.agent.enabled (literal true); with it off there is no gateway
    # construction, no acp module import and no new surface — /acp answers the
    # same 4401 zero-frame close an unauthorized socket gets.

    @staticmethod
    def _is_acp_path(websocket: Any) -> bool:
        """The handshake's request path is exactly /acp. Both websockets
        generations are read: asyncio exposes ``request.path``, legacy
        exposes ``path``. Unreadable = not /acp."""
        request = getattr(websocket, "request", None)
        path = getattr(request, "path", None)
        if path is None:
            path = getattr(websocket, "path", None)
        return isinstance(path, str) and path.split("?", 1)[0] == "/acp"

    def _acp_gate_on(self) -> bool:
        from prometheus.acp.agent_gate import acp_agent_enabled

        return acp_agent_enabled(self.config)

    async def _acp_handler(self, websocket: Any) -> None:
        """One /acp connection: first-frame auth (the bridge's own machinery),
        the acp-only platform gate, then one AcpConnection reading frames.

        The socket NEVER joins ``_clients``: an ACP client receives only its
        own ACP frames, never the bridge's broadcast firehose. Its identity
        stays in ``_ws_identity`` so ``_on_devices_revoked`` closes it (4401)
        like any device socket, and the gateway re-checks liveness per
        request because that close is async."""
        if not self.auth_required or not self._acp_gate_on():
            await self._close_unauthorized(websocket, "acp gateway unavailable")
            return
        if not await self._authenticate(websocket):
            return
        identity = self._ws_identity.get(websocket)
        # Deferred, like every acp import here: with the gate off nothing in
        # prometheus/acp/ is imported (tests/test_acp_core.py pins that).
        from prometheus.acp.gateway import ACP_PLATFORM_REQUIRED, AcpConnection, platform_allowed

        if not platform_allowed(identity):
            # Named error BEFORE any session surface (Will's reviewer gate):
            # a phone/desktop/owner credential must not reach ACP methods.
            self._ws_identity.pop(websocket, None)
            self._log_rejection(websocket, ACP_PLATFORM_REQUIRED, None)
            try:
                await websocket.send(json.dumps({"error": ACP_PLATFORM_REQUIRED}))
                await websocket.close(code=WS_CLOSE_UNAUTHORIZED, reason=ACP_PLATFORM_REQUIRED)
            except Exception:
                pass
            return
        store = self._acp_store()
        if store is None:
            self._ws_identity.pop(websocket, None)
            await self._close_unauthorized(websocket, "acp gateway has no conversation store")
            return
        # The identity STAYS in _ws_identity for the connection's life so the
        # registry's revoke listener closes this socket too (4401, same as
        # every device socket). The socket never joins _clients, so no
        # broadcast reaches it; the gateway also re-checks liveness per
        # request, because the close is async and a frame may be in flight.

        async def send(raw: str) -> None:
            await websocket.send(raw)

        turn_runner = self._acp_turn_runner_factory()
        ctx_window = (
            (lambda: int(self.detected_context_size or 0))
            if self.detected_context_size
            else None
        )
        conn_kwargs: dict[str, Any] = {
            "identity": identity,
            "devices": lambda: self._device_store,
            "access": self._access,
            "store": store,
            "send": send,
            "turn_runner": turn_runner,
            "approval_queue": self.approval_queue,
            "context_window_size": ctx_window,
            "security_config": (self.config or {}).get("security"),
        }
        if self._acp_permission_timeout_seconds is not None:
            conn_kwargs["permission_timeout_seconds"] = self._acp_permission_timeout_seconds
        conn = AcpConnection(**conn_kwargs)
        acp_conns = getattr(self, "_acp_connections", None)
        if acp_conns is not None:
            acp_conns.add(conn)
        try:
            async for raw in websocket:
                await conn.handle_line(raw)
        except Exception as exc:
            close_code = (
                getattr(getattr(exc, "sent", None), "code", None)
                or getattr(getattr(exc, "rcvd", None), "code", None)
            )
            if close_code in (1000, 1001):
                logger.info("ACP client %s closed the connection (code %s)",
                            _client_label(websocket), close_code)
            else:
                logger.warning("ACP client %s handler ended on %s: %s",
                               _client_label(websocket), type(exc).__name__, exc)
        finally:
            if acp_conns is not None:
                acp_conns.discard(conn)
            self._ws_identity.pop(websocket, None)
            await conn.close()

    def _acp_turn_runner_factory(self) -> Any | None:
        """Build the per-turn stream runner for /acp connections, or None when
        no loop_context/session_mgr is wired (A4-1 insertion-only mode)."""
        override = getattr(self, "_acp_turn_runner_override", None)
        if override is not None:
            return override
        if self.session_mgr is None or self.loop_context is None:
            return None

        async def _run_acp_turn(session_id: str, prompt_text: str):
            from prometheus.engine.agent_loop import run_loop
            from prometheus.engine.messages import ConversationMessage

            if hasattr(self.session_mgr, "rehydrate_if_cold"):
                self.session_mgr.rehydrate_if_cold(session_id)
            session = self.session_mgr.get_or_create(session_id)
            messages = session.get_messages()
            # SessionMap.insert_prompt already wrote the user row into LCM.
            # If the session was warm in memory, append the in-memory message
            # once without re-writing LCM.
            last_msg = messages[-1] if messages else None
            last_text = getattr(last_msg, "text", None) if last_msg is not None else None
            if last_msg is None or getattr(last_msg, "role", None) != "user" or last_text != prompt_text:
                messages.append(ConversationMessage.from_user_text(prompt_text))
            original_len = len(messages)
            try:
                async for event, usage in run_loop(
                    # origin is the voice capability-profile origin (None for ACP);
                    # not a security boundary.
                    self._turn_context(session_id, operator=False, origin=None),
                    messages,
                    mode="chat",
                    session_id=session_id,
                    surface="acp",
                ):
                    yield (event, usage)
            finally:
                if len(messages) > original_len and hasattr(session, "persist_loop_result"):
                    try:
                        session.persist_loop_result(original_len)
                    except Exception:
                        logger.debug("ACP turn persist_loop_result failed for %s", session_id, exc_info=True)

        return _run_acp_turn

    def _acp_store(self) -> Any:
        """The durable conversation store, the same one every surface writes
        through (SessionManager → lcm_engine → conversation_store). None when
        the daemon has no LCM wired — the gateway then refuses, never invents
        a second store."""
        engine = getattr(self.session_mgr, "lcm_engine", None)
        return getattr(engine, "conversation_store", None)

    async def start(self, host: str = DEFAULT_BIND, port: int = 8010, *, ssl: Any = None) -> None:
        """Start the WebSocket server on *host*.

        A loopback *host* also turns on the Host-header check (DNS rebinding);
        any other host is left unrestricted, as before. *ssl* (an
        ``ssl.SSLContext``) starts the home-network WSS listener instead, beside
        the plain one (pairing PR 5): same handler, same clients.
        """
        try:
            import websockets
        except ImportError:
            logger.error("websockets package not installed — pip install websockets")
            return

        # Subscribe to all SignalBus events, once: a second listener (TLS) must
        # not deliver every event twice.
        if self.signal_bus and not getattr(self, "_subscribed", False):
            self.signal_bus.subscribe("*", self._on_signal)
            self._subscribed = True

        _install_auth_frame_filter()
        server = await websockets.serve(  # type: ignore[attr-defined]
            self._handler,
            host,
            port,
            max_size=WS_MAX_FRAME_BYTES,
            process_request=(functools.partial(_loopback_process_request, serve=serve_settings(self.config))
                             if is_loopback_address(host) else None),
            ssl=ssl,
        )
        if ssl is None:
            self._server = server
        else:
            self._tls_server = server
        logger.info("WebSocket bridge listening on %s://%s:%d", "wss" if ssl else "ws", host, port)

    @property
    def bound_port(self) -> int | None:
        """The port this bridge is listening on, read from its socket; ``None`` before ``start()`` or after
        ``stop()``."""
        from prometheus.web.serving import bound_port

        return bound_port(getattr(self, "_server", None))

    @property
    def tls_bound_port(self) -> int | None:
        """The home-network WSS listener's port, or ``None`` when there is none."""
        from prometheus.web.serving import bound_port

        return bound_port(getattr(self, "_tls_server", None))

    async def stop(self) -> None:
        for server in (self._server, getattr(self, "_tls_server", None)):
            if server:
                server.close()
                await server.wait_closed()

    def _is_own_ui_origin(self, websocket: Any, origin: str) -> bool:
        from prometheus.web.cors import own_ui_origin

        local_ip = None
        try:
            addr = getattr(websocket, "local_address", None)
            local_ip = str(addr[0]) if addr else None
        except Exception:  # noqa: BLE001
            local_ip = None
        return own_ui_origin(origin, self.config, local_ip=local_ip)

    def _is_loopback_socket(self, ws: Any) -> bool:
        """Was *ws* let in only through ``web.cors.allow_loopback_ports``? A socket gets into the set only through
        the add in ``_handler``, which needs the set to exist, so a bridge without one has no such socket: it reads
        as empty here, and a native client never depends on it."""
        return ws in getattr(self, "_ws_loopback_origins", ())

    def _cors_policy(self) -> Any:
        """The web.cors allow-list, built once from this bridge's config (the REST layer's rule, the same module)."""
        policy = getattr(self, "_cors", None)
        if policy is None:
            from prometheus.web.cors import CorsPolicy

            store = self._device_store
            registered = getattr(store, "uploader_extension_ids", None)
            policy = self._cors = CorsPolicy.from_config(self.config, registered_extension_ids=registered)
        return policy

    async def _handler(self, websocket: Any) -> None:
        """Handle a single WebSocket client connection.

        First-frame auth: when a token is configured, the socket must send
        ``{"type":"auth","token":...}`` within ``AUTH_FRAME_TIMEOUT_SECONDS``
        as its FIRST frame. Until that succeeds the server sends NOTHING — not
        even the ``connected`` welcome — so an unauthenticated client receives
        zero frames before the 4401 close. (See the Phase-0 survey: a browser
        client exists and cannot set an upgrade header, so auth is in-band.)
        """
        # A web page may not drive the bridge or the /acp gateway, with auth on or off (with auth off there is no
        # first frame to stop it): a handshake that carries an Origin is let through only when web.cors allows that
        # origin. No Origin (Beacon's main process, iOS, the CLI, the `prometheus acp` editor shim) is unchanged;
        # `null` and an unlisted page are refused. An extension origin is never allowed here: its one route is the
        # REST upload. The page the daemon itself serves (the dashboard on web.api_port) is let in without being
        # listed (web/cors.own_ui_origin).
        # /acp is for the `prometheus acp` editor shim, which sends no Origin: ANY Origin there is refused, a
        # listed one and the daemon's own dashboard included.
        origin = _handshake_origin(websocket)
        loopback_only_origin = False
        if origin is not None:
            # Built only when there is an Origin to judge: a native client (no Origin) never needs the
            # allow-list, so a bridge without a device store still serves it.
            policy = self._cors_policy()
            if self._is_acp_path(websocket):
                logger.warning("refused a WebSocket handshake from a web page: Origin %r is not allowed on this path",
                               origin[:100])
                try:
                    await websocket.close(code=WS_CLOSE_ORIGIN_REFUSED, reason="origin not allowed")
                except Exception:  # noqa: BLE001 - the peer is gone either way
                    pass
                return
            # Precedence: explicitly listed allowed_origins and the daemon's own dashboard (own_ui_origin)
            # keep their normal behaviour and are never downgraded to loopback-only restrictions.
            explicit_or_own = policy.allows_explicit(origin, "/ws") or self._is_own_ui_origin(websocket, origin)
            if not explicit_or_own:
                if policy.allows(origin, "/ws"):
                    loopback_only_origin = True
                else:
                    logger.warning("refused a WebSocket handshake from a web page: Origin %r is not allowed on this path",
                                   origin[:100])
                    try:
                        await websocket.close(code=WS_CLOSE_ORIGIN_REFUSED, reason="origin not allowed")
                    except Exception:  # noqa: BLE001 - the peer is gone either way
                        pass
                    return
        if self._is_acp_path(websocket):
            await self._acp_handler(websocket)
            return
        # Fail-closed: loopback-port browser origins require an authenticated scoped device token.
        # When daemon auth is disabled (no token / open mode), refuse with 4403 before sending any frame.
        if loopback_only_origin and not self.auth_required:
            logger.warning("refused a WebSocket from loopback-port origin %r: daemon auth is disabled "
                           "(scoped device token required)", (origin or "")[:100])
            try:
                await websocket.close(
                    code=WS_CLOSE_ORIGIN_REFUSED,
                    reason="loopback origin requires scoped device auth",
                )
            except Exception:  # noqa: BLE001 - the peer is gone either way
                pass
            return
        if self.auth_required and not await self._authenticate(websocket, loopback_only_origin=loopback_only_origin):
            return  # _authenticate already closed the socket (4401, or 4403 for upload_only on loopback origin)
        # An ACP device's credential is for /acp ONLY (the platform gate's
        # mirror): on the bridge path it is refused before any session surface.
        identity = self._ws_identity.get(websocket)
        _ws_plat = str(getattr(identity, "platform", "") or "").strip().lower() if identity is not None else ""
        if _ws_plat == "acp" or _ws_plat.startswith("pillar:"):
            self._ws_identity.pop(websocket, None)
            if loopback_only_origin:
                try:
                    await websocket.close(
                        code=WS_CLOSE_ORIGIN_REFUSED,
                        reason="loopback origin requires scoped device token",
                    )
                except Exception:  # noqa: BLE001 - the peer is gone either way
                    pass
            else:
                await self._close_unauthorized(websocket, f"{_ws_plat} credential refused on the bridge path")
            return
        # Loopback-port browser origins accept ONLY an authenticated scoped device token —
        # NEVER the main/global API key or an owner device (upload-only tokens are already closed
        # 4403 in _authenticate above).
        if loopback_only_origin and (identity is None or identity.is_operator):
            self._ws_identity.pop(websocket, None)
            logger.warning("refused a WebSocket from loopback-port origin %r: scoped device token required",
                           (origin or "")[:100])
            try:
                await websocket.close(
                    code=WS_CLOSE_ORIGIN_REFUSED,
                    reason="loopback origin requires scoped device token",
                )
            except Exception:  # noqa: BLE001 - the peer is gone either way
                pass
            return

        if loopback_only_origin:
            self._ws_loopback_origins.add(websocket)
        self._clients.add(websocket)
        logger.info("Client connected (%d total)", len(self._clients))

        # Welcome is sent only AFTER auth — never to an unauthenticated socket.
        await self._send_one(websocket, {
            "type": "connected",
            "timestamp": time.time(),
            "payload": {"version": package_version()},
        })
        await self._backfill_pairing(websocket)

        try:
            async for raw in websocket:
                await self._handle_client_message(websocket, raw)
        except Exception as exc:
            # A frame past WS_MAX_FRAME_BYTES never reaches the loop body: the
            # library closes 1009 and the iterator raises. Swallowing that
            # bare was how oversized chat_uploads vanished without a trace —
            # at minimum the operator log must say what happened and to whom.
            # The 1009 lives on `sent` (we initiated the close); `rcvd` is
            # checked too for a peer that echoes it back first. (Not the bare
            # `.code` property — deprecated since websockets 13.1.)
            if 1009 in {
                getattr(getattr(exc, "sent", None), "code", None),
                getattr(getattr(exc, "rcvd", None), "code", None),
            }:
                logger.warning(
                    "Client %s sent a frame over the %d-byte limit — closed 1009 "
                    "(message too big); the frame was never processed",
                    _client_label(websocket), WS_MAX_FRAME_BYTES,
                )
            else:
                # EVERY OTHER EXCEPTION USED TO END HERE IN SILENCE.
                #
                # The 1009 branch was added because oversized uploads vanished
                # without a trace — but only 1009 was given a voice. An ordinary
                # close (1000/1001) arrives here too, and so does a genuine
                # fault in _handle_client_message: a malformed frame, a bug in a
                # command handler, a serialisation error. All of them looked
                # identical from the outside, namely a client that quietly
                # stopped being handled.
                #
                # Level is deliberately split. A clean close is routine and logs
                # at INFO; anything else is a fault and logs at WARNING with a
                # traceback, because that is the case where someone needs the
                # stack rather than a sentence.
                close_code = (
                    getattr(getattr(exc, "sent", None), "code", None)
                    or getattr(getattr(exc, "rcvd", None), "code", None)
                )
                if close_code in (1000, 1001):
                    logger.info(
                        "Client %s closed the connection (code %s)",
                        _client_label(websocket), close_code,
                    )
                else:
                    logger.warning(
                        "Client %s handler ended on an unhandled %s: %s "
                        "(close code %s)",
                        _client_label(websocket), type(exc).__name__, exc,
                        close_code,
                        exc_info=True,
                    )
        finally:
            self._clients.discard(websocket)
            if loopback_only_origin:  # mirrors the add: only a loopback-port socket was put in the set
                self._ws_loopback_origins.discard(websocket)
            self._ws_identity.pop(websocket, None)
            self._ws_filters.pop(websocket, None)
            self._ws_caps.pop(websocket, None)
            logger.info("Client disconnected (%d remain)", len(self._clients))

    async def _authenticate(self, websocket: Any, *, loopback_only_origin: bool = False) -> bool:
        """Await + validate the first-frame auth token. Closes 4401 on failure (or 4403 for
        non-scoped ``upload_only`` tokens on a loopback-port-only browser origin).

        Returns True only when a well-formed ``{"type":"auth","token":...}``
        frame with the correct token arrives within the timeout. The socket is
        NOT added to ``_clients`` and NO frame is sent until this returns True,
        so a rejected client provably receives nothing.
        """
        try:
            raw = await asyncio.wait_for(
                websocket.recv(), timeout=AUTH_FRAME_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            await self._close_unauthorized(websocket, "auth frame timeout")
            return False
        except Exception:
            # Connection dropped/closed before sending anything.
            return False

        identity, reason, revoked = self._auth_decision(raw)
        if identity is not None:
            # Recorded for per-device liveness (Piece 2 reads this); cleaned
            # up in _handler's finally alongside _clients.
            self._ws_identity[websocket] = identity
            return True
        if loopback_only_origin and reason in (_UPLOAD_ONLY_AUTH_REASON, _STUDIO_ONLY_AUTH_REASON):
            self._log_rejection(websocket, reason, revoked)
            try:
                await websocket.close(
                    code=WS_CLOSE_ORIGIN_REFUSED,
                    reason="loopback origin requires scoped device token",
                )
            except Exception:  # noqa: BLE001 - the peer is gone either way
                pass
            return False
        await self._close_unauthorized(websocket, reason, revoked=revoked)
        return False

    async def _close_unauthorized(
        self, websocket: Any, reason: str, *, revoked: Any = None,
    ) -> None:
        # Generic client-facing reason (no token echo, ever); the specific
        # cause stays in the server log only.
        self._log_rejection(websocket, reason, revoked)
        try:
            await websocket.close(code=WS_CLOSE_UNAUTHORIZED, reason="unauthorized")
        except Exception:
            pass

    def _log_rejection(self, websocket: Any, reason: str, revoked: Any) -> None:
        """One line saying who was rejected and why (#760) — never token material.

        Peer address, the specific reason, the revoked device's id and name
        when the token was one, and the handshake's Origin / User-Agent. The
        same peer host and reason within :data:`REJECT_SUMMARY_SECONDS` are
        counted, not logged; the next one after the window logs the count.
        """
        peer = _client_label(websocket)
        host = peer.rsplit(":", 1)[0]
        now = _reject_clock()
        seen = getattr(self, "_rejections_seen", None)
        if seen is None:
            seen = self._rejections_seen = {}
        key = (host, reason)
        entry = seen.get(key)
        if entry is not None and now - entry[0] < REJECT_SUMMARY_SECONDS:
            entry[1] += 1
            return
        suppressed = entry[1] if entry is not None else 0
        seen[key] = [now, 0]
        parts = [f"WS auth rejected ({reason}) from {peer}"]
        if revoked is not None:
            parts.append(
                f"device {getattr(revoked, 'id', '?')} "
                f"\"{getattr(revoked, 'name', '?')}\" (revoked)"
            )
        origin = _handshake_header(websocket, "Origin")
        agent = _handshake_header(websocket, "User-Agent")
        if origin:
            parts.append(f"origin={origin}")
        if agent:
            parts.append(f"user-agent={agent}")
        if suppressed:
            parts.append(f"and {suppressed} more from {host} since the last line")
        logger.info("; ".join(parts))

    async def _handle_client_message(self, websocket: Any, raw: str) -> None:
        """Process a command from the browser client."""
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return

        cmd_type = msg.get("type", "")
        payload = msg.get("payload", {})

        if cmd_type == "subscribe":
            # GRAFT Piece 4: a REAL filter now. `sessions` absent or [] → the
            # firehose (every existing client unchanged, including those still
            # sending the legacy ack-only `channels` shape). A list REPLACES
            # any previous filter — re-subscribing narrows or widens, never
            # appends. Non-string entries are dropped, not errored: a filter
            # is a preference, and the safe failure is over-delivery.
            raw_sessions = payload.get("sessions")
            sessions = {s for s in raw_sessions if isinstance(s, str) and s} \
                if isinstance(raw_sessions, list) else set()
            if sessions:
                self._ws_filters[websocket] = sessions
            else:
                self._ws_filters.pop(websocket, None)
            # PR 6b: capabilities arrive on the same frame. Like the session
            # filter, a list REPLACES any previous set — re-subscribing is a
            # restatement of what this client can handle, not an accumulation.
            # A client that drops `computer-thumbnails` from a later subscribe
            # stops receiving pictures; that is the point of replacing.
            raw_caps = payload.get("capabilities")
            caps = {c for c in raw_caps if isinstance(c, str) and c} \
                if isinstance(raw_caps, list) else set()
            if caps:
                self._ws_caps[websocket] = caps
            else:
                self._ws_caps.pop(websocket, None)
            await self._send_one(websocket, {
                "type": "subscribed",
                "timestamp": time.time(),
                "payload": {
                    "sessions": sorted(sessions),
                    "capabilities": sorted(caps),
                    # What THIS daemon can do for the client, so it offers only what works. `voice_input`: an
                    # audio chat_upload is transcribed (a speech-to-text server, or Whisper and ffmpeg here).
                    "server_capabilities": self._server_capabilities(),
                    # Legacy echo — the old ack-only shape some clients read.
                    "channels": payload.get("channels", []),
                },
            })

        elif cmd_type == "send_message":
            session_id = payload.get("session_id", "")
            content = payload.get("content", "")
            # Device scoping, before anything resolves against the session (references
            # read its workspace; the message is written into it). A brand-new id is
            # claimed by the sender; one that is not the device's is refused.
            if session_id and content and not self._access.admit(
                    self._scope(websocket), session_id):
                await self._refuse_session(websocket, session_id)
                return
            # GRAFT-MOBILE-BRIDGE 8: the correlation handle for the sender's
            # optimistic row. _handle_send_message has echoed it on the user
            # chat_message frame all along (the REST path passes it through);
            # this handler simply never read it, so a socket send always echoed
            # null and the client's re-key could never match. Non-string →
            # None: an arbitrary object must not reach the broadcast payload.
            client_msg_id = payload.get("client_msg_id")
            if not isinstance(client_msg_id, str):
                client_msg_id = None
            from prometheus.memory.lcm_conversation_store import CLIENT_MSG_ID_MAX
            if client_msg_id is not None and len(client_msg_id.strip()) > CLIENT_MSG_ID_MAX:
                await self._send_one(websocket, {
                    "type": "error",
                    "timestamp": time.time(),
                    "payload": {
                        "session_id": session_id,
                        "message": f"client_msg_id is longer than {CLIENT_MSG_ID_MAX} characters",
                        "kind": "bad_request",
                    },
                })
                return
            mode = payload.get("mode") or "agent"  # absent → agent default (never an error)
            if mode not in ("agent", "chat"):
                await self._send_one(websocket, {
                    "type": "error",
                    "timestamp": time.time(),
                    "payload": {
                        "session_id": session_id,
                        "message": f"invalid mode {mode!r} — expected 'agent' or 'chat'",
                        "kind": "bad_request",
                    },
                })
                return
            # force-search: validate an optional per-message tool_choice against the live tool
            # registry; unknown/malformed → error frame (same discipline as malformed mode).
            # Absent → None, so `mode` resolves it downstream.
            from prometheus.api.tool_choice import normalize_tool_choice as _normalize_tc
            _reg = getattr(self.loop_context, "tool_registry", None)
            _valid = {t.name for t in _reg.list_tools()} if (_reg is not None and hasattr(_reg, "list_tools")) else None
            _tc_raw = payload.get("tool_choice")
            try:
                tool_choice = _normalize_tc(_tc_raw, _valid) if _tc_raw is not None else None
            except ValueError as exc:
                await self._send_one(websocket, {
                    "type": "error",
                    "timestamp": time.time(),
                    "payload": {
                        "session_id": session_id,
                        "message": str(exc),
                        "kind": "bad_request",
                    },
                })
                return
            # Item 6 @-references: resolved HERE, before the turn is queued —
            # an unresolvable reference is an error frame, never a dropped chip.
            # A reference never rides a slash command (a command is not a turn).
            blocks: list[Any] | None = None
            refs_raw = payload.get("references")
            if refs_raw is not None:
                from prometheus.memory.session_kind import is_bot_session as _is_bot_session_ref
                from prometheus.web.references import ReferenceRefused, parse_references
                from prometheus.web.slash_router import parse_slash as _parse_slash

                try:
                    if _is_bot_session_ref(str(session_id or "").strip()):
                        raise ReferenceRefused(
                            "bad_request", "file/diff/url references are not supported on bot sessions"
                        )
                    refs = parse_references(refs_raw)
                    if refs and _parse_slash(content) is not None:
                        raise ReferenceRefused(
                            "bad_request", "references cannot be attached to a slash command"
                        )
                    blocks = await self.resolve_references(session_id, refs) if refs else None
                except ReferenceRefused as exc:
                    await self._send_one(websocket, {
                        "type": "error",
                        "timestamp": time.time(),
                        "payload": {
                            "session_id": session_id,
                            "message": str(exc),
                            "kind": exc.kind,
                        },
                    })
                    return
            if session_id and content:
                go, origin = await self._origin_or_refuse(websocket, session_id)
                if not go:
                    return
                await self._handle_send_message(session_id, content, client_msg_id=client_msg_id,
                                                mode=mode, tool_choice=tool_choice, blocks=blocks,
                                                **({} if self._scope(websocket).unrestricted else {"operator": False}),
                                                **({"origin": origin} if origin else {}))

        elif cmd_type == "chat_upload":
            # File upload from Beacon: { type: "chat_upload", payload: {
            #   session_id, filename, content_base64, mime_type, caption? } }
            session_id = payload.get("session_id", "")
            if self._is_loopback_socket(websocket):
                await self._send_one(websocket, {
                    "type": "error",
                    "timestamp": time.time(),
                    "payload": {
                        "session_id": session_id,
                        "message": "file uploads are not allowed from loopback-port browser origins",
                        "kind": "forbidden",
                    },
                })
                return
            filename = payload.get("filename", "file")
            content_b64 = payload.get("content_base64", "")
            mime_type = payload.get("mime_type", "")
            caption = payload.get("caption", "")
            if session_id and content_b64 and not self._access.admit(
                    self._scope(websocket), session_id):
                await self._refuse_session(websocket, session_id)
                return
            if session_id and content_b64:
                go, origin = await self._origin_or_refuse(websocket, session_id)
                if not go:
                    return
                await self._handle_file_upload(
                    session_id, filename, content_b64, mime_type, caption,
                    **({} if self._scope(websocket).unrestricted else {"operator": False}),
                    **({"origin": origin} if origin else {}),
                )

        elif cmd_type == "switch_session":
            session_id = payload.get("session_id", "")
            if session_id and self.session_mgr:
                # Replays the session's whole history to this socket — so it is the
                # owner's (or the operator's), or a brand-new id the device now owns.
                if not self._access.admit(self._scope(websocket), session_id):
                    await self._refuse_session(websocket, session_id)
                    return
                session = self.session_mgr.get_or_create(session_id)
                # Send existing messages for the session
                messages = session.get_messages()
                for i, m in enumerate(messages):
                    await self._send_one(websocket, {
                        "type": "chat_message",
                        "timestamp": time.time(),
                        "payload": {
                            "session_id": session_id,
                            "role": m.role,
                            "content": m.content if isinstance(m.content, str) else str(m.content),
                            "content_json": m.content_json,
                            "message_id": f"hist-{i}",
                        },
                    })

        elif cmd_type == "interrupt":
            # Stop the running turn: { type: "interrupt", payload: { session_id } }.
            # Ack goes to the REQUESTING socket only; every client learns the
            # outcome from the broadcast chat_done{interrupted:true} frame.
            session_id = payload.get("session_id", "")
            # Not the caller's session → the answer a quiet session gives, and nothing stops.
            mine = bool(session_id) and self._access.owns(self._scope(websocket), session_id)
            stopped = self.interrupt_turn(session_id) if mine else False
            await self._send_one(websocket, {
                "type": "interrupt_ack",
                "timestamp": time.time(),
                # held: how many of this session's messages are held, not answered (Stop means stop).
                "payload": {"session_id": session_id, "stopped": stopped,
                            "held": self.held_count(session_id) if mine else 0},
            })

        elif cmd_type == "send_on":
            # The one tap after a Stop: { type: "send_on", payload: { session_id } } -> send_on_ack
            # { session_id, sent }. Each held message runs as the turn it would have been. Not the caller's
            # session → nothing runs, and the answer a session with nothing held gives.
            session_id = payload.get("session_id", "")
            mine = bool(session_id) and self._access.owns(self._scope(websocket), session_id)
            sent = await self.send_on(session_id) if mine else 0
            await self._send_one(websocket, {
                "type": "send_on_ack",
                "timestamp": time.time(),
                "payload": {"session_id": session_id, "sent": sent},
            })

        elif cmd_type == "computer_task_stop":
            # Stop ONE desktop task: { type: "computer_task_stop", payload:
            # { task_id } } -> computer_task_stop_ack { task_id, stopped }.
            # Never refused to an authenticated socket: a stop can only end a
            # task. No new action starts after it; one in flight may land.
            task_id = str(payload.get("task_id") or "")
            runner = getattr(self, "computer_runner", None)
            stopped = bool(runner.stop(task_id)) if (runner and task_id) else False
            await self._send_one(websocket, {
                "type": "computer_task_stop_ack",
                "timestamp": time.time(),
                "payload": {"task_id": task_id, "stopped": stopped},
            })

    async def _handle_file_upload(
        self,
        session_id: str,
        filename: str,
        content_base64: str,
        mime_type: str,
        caption: str,
        *,
        operator: bool = True,
        origin: str | None = None,
    ) -> None:
        """Handle a file upload from Beacon dashboard.

        *operator* is False when a SCOPED device sent it: the message it becomes is then a scoped device's, for the
        slash-command rule and for the turn's trust (see :meth:`_handle_send_message`).

        Routes by type:
          - Images → cache + vision analysis (same as Telegram photos)
          - Audio → media checks + cache + speech-to-text (same as Telegram voice memos)
          - Documents → cache + text extraction (same as Telegram documents)
        """
        import base64

        try:
            data = base64.b64decode(content_base64)
        except Exception:
            logger.warning("Invalid base64 in chat_upload")
            return

        # Size guard: 20 MB
        if len(data) > 20 * 1024 * 1024:
            await self.broadcast({
                "type": "chat_message",
                "timestamp": time.time(),
                "payload": {
                    "session_id": session_id,
                    "role": "system",
                    "content": "File too large (max 20 MB).",
                    "message_id": f"sys-{int(time.time() * 1000)}",
                },
            })
            return

        if mime_type.startswith("audio/"):
            await self._handle_audio_upload(session_id, filename, data, mime_type, caption, operator=operator,
                                            origin=origin)
            return

        from pathlib import Path as _Path
        ext = _Path(filename).suffix.lower()
        notice: str | None = None  # what the person is told, when the model did not see their picture

        if mime_type.startswith("image/"):
            # Image upload → cache + vision
            from prometheus.gateway.media_cache import cache_image_from_bytes, extension_from_file_path
            img_ext = ext if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp") else extension_from_file_path(filename)
            cached_path = cache_image_from_bytes(data, ext=img_ext)
            if cached_path is None:
                # Not cached (low disk / write error). Degrade: the upload is
                # announced to the model, the turn still happens. This used to
                # receive a FABRICATED path and the vision path below failed on
                # a file that was never written.
                logger.warning(
                    "upload: %s was not cached — carrying it as a note only",
                    filename,
                )
                note = unseen_note(NOT_STORED, names=[filename])
                if caption:
                    note = f"{note}\n{caption}"
                await self._handle_send_message(session_id, note, notice=unseen_notice(NOT_STORED, names=[filename]),
                                                **({} if operator else {"operator": False}), **({"origin": origin} if origin else {}))
                return

            # THE GATE. Ask the provider this turn will actually use — see
            # _turn_supports_vision for why that is the override and not the
            # primary. A model that can see gets the picture; one that cannot
            # gets the main model's description of it, or is told it was not seen.
            if self._turn_supports_vision(session_id):
                from prometheus.gateway.image_prep import prepare_image_block

                block = prepare_image_block(cached_path)
                if block is not None:
                    # Marker text, not a paraphrase: cheap, honest, greppable,
                    # and it keeps base64 out of history. The picture itself
                    # rides the turn as a block.
                    # Marker AND caption, never one or the other. The first cut
                    # was `caption or "[Image: …]"`, which read fine and lost the
                    # picture from history the moment anyone typed something: the
                    # wire test's transcript showed a bare "What is in this
                    # screenshot?" with nothing naming a screenshot. The image is
                    # on the turn either way — this is about the row a human (or a
                    # later turn, or search) reads back.
                    user_text = image_block(filename)
                    if caption:
                        user_text = f"{user_text}\n{caption}"
                    logger.info(
                        "upload: %s carried as an image block (session=%s)",
                        filename, session_id,
                    )
                    await self._handle_send_message(session_id, user_text, blocks=[block],
                                                   **({} if operator else {"operator": False}), **({"origin": origin} if origin else {}))
                    return
                # prepare_image_block said no (unreadable / not an image) — fall
                # through to the description path rather than dropping it.
                logger.warning(
                    "upload: %s could not be prepared as a block, describing instead",
                    filename,
                )

            from prometheus.memory.session_kind import is_bot_session as _is_bot_session

            unseen: list[Unseen] = []
            if _is_bot_session(session_id):
                desc = await self._describe_image_for_bot(session_id, cached_path, unseen)
            else:
                desc = await self._describe_image(cached_path, unseen)
            if desc:
                user_text = image_block(desc)
            else:
                why = unseen[0] if unseen else NOT_READ
                user_text = unseen_note(why, names=[filename])
                notice = unseen_notice(why, names=[filename])
            if caption:
                user_text = f"{user_text}\n{caption}"
        else:
            # Document upload → cache + text extraction
            from prometheus.gateway.media_cache import cache_document_from_bytes
            from prometheus.utils.file_extract import extract_text, is_supported, unsupported_message

            if not is_supported(filename):
                await self.broadcast({
                    "type": "chat_message",
                    "timestamp": time.time(),
                    "payload": {
                        "session_id": session_id,
                        "role": "system",
                        "content": unsupported_message(filename),
                        "message_id": f"sys-{int(time.time() * 1000)}",
                    },
                })
                return

            cached_path = cache_document_from_bytes(data, filename)
            if cached_path is None:
                logger.warning(
                    "upload: %s was not cached — carrying it as a note only",
                    filename,
                )
                note = attachment_note(
                    f"The user uploaded {filename}; it could not be stored, so its content was not extracted"
                )
                if caption:
                    note = f"{caption}\n\n{note}"
                await self._handle_send_message(session_id, note, **({} if operator else {"operator": False}), **({"origin": origin} if origin else {}))
                return
            extracted = extract_text(cached_path)
            if extracted:
                user_text = upload_block(filename, extracted)
                if caption:
                    user_text = f"{caption}\n\n{user_text}"
            else:
                user_text = caption or attachment_note(f"The user sent a document: {filename}")

        # Dispatch as a user message (same as _handle_send_message)
        await self._handle_send_message(session_id, user_text, **({"notice": notice} if notice else {}), **({} if operator else {"operator": False}), **({"origin": origin} if origin else {}))

    def _server_capabilities(self) -> list[str]:
        """What the ``subscribed`` ack tells a client this daemon can do (see the ack)."""
        from prometheus.gateway import media_services
        from prometheus.speech.voice import speech_configured

        caps = ["voice_input"] if media_services.voice_input_available(self.config) else []
        caps += ["speech"] if speech_configured(self.config) else []
        # Pushes carry this node's public key (push/dispatcher.py), so a client paired with several Prometheus
        # instances knows which sent one. Listed only when true: push is on and the node has a key. A daemon
        # without it does not send the field, and a client must not wait for it.
        dispatcher = getattr(self, "push_dispatcher", None)
        if dispatcher is not None and dispatcher.node_pub():
            caps.append("push_node_pub")
        # GET /api/approvals/{request_id} exists (server.py): a client may fetch one request instead of the list.
        caps.append("approval_by_id")
        # Push is on, so the job watcher runs (launcher.py): the daemon takes a push-to-start token and starts
        # JobActivityAttributes Live Activities for long jobs (push/job_activity.py).
        if dispatcher is not None:
            caps.append("job_activities")
            # A bot whose ``notify`` is ``news`` (PUT /api/bots/{id}) sends its owner's phones a quiet BOT_NEWS push
            # when a run that nobody is watching ends (push/bot_news.py). Not listed while push is off: the switch
            # would do nothing.
            caps.append("bot_news_push")
        # GET /api/usage: every models[] row and billing_breakdown segment carries `provider` and `plan`, stamped
        # at call time (telemetry/cost.provider_plan_stamp). A client must not wait for them on a daemon without it.
        caps.append("usage_provider")
        caps.append("pause")          # PUT/DELETE /api/pause, `paused` on /api/status (engine/pause.py)
        caps.append("plans")          # subscription plans on /api/providers/keys (providers/plans.py)
        caps.append("soul_write")     # PUT /api/soul: the owner edits or creates SOUL.md (web/soul_routes.py)
        from prometheus.security.git_read import capability_ready

        if capability_ready():        # GET /api/sessions/{id}/git: only where the startup self-test proved the floor
            caps.append("git/1")
        # Every serialized approval request says whether it must be answered in the app (permissions/critical.py),
        # so a client can tell a missing ``critical`` (an older daemon) from ``false``.
        caps.append("approval_critical")
        # GET /api/sessions/{id}/toolsets (web/toolsets_routes.py): which tool groups a chat's next run is offered.
        caps.append("toolsets")
        # Bot local folder triggers (watch_folders) and workspace files explorer (/api/bots/{id}/files*).
        caps.append("bot_folder_triggers")
        caps.append("bot_files")
        # Bot routine wake catch-up (missed_policy/missed_window_hours) and run telemetry (runs_summary/local_queue/recent_runs).
        caps.append("bot_wake_catchup")
        caps.append("bot_run_summaries")
        # GET /api/pillars, PUT /api/pillars/{id} (web/pillars_routes.py): always served; a pillar with no program
        # configured is listed as not_set_up so the client can say how to set it up.
        caps.append("pillars")
        # Owner-only home machines management on /api/backends* (web/backends_routes.py, providers/backend_settings.py).
        caps.append("backend_settings")
        # Stop means stop: turn_waiting frames, `waiting` on a user echo, held messages after a Stop and the
        # one-tap send-on (WS send_on, POST /api/chat/send-on, GET /api/sessions/{id}/waiting).
        caps.append("turn_waiting")
        # GET/PUT /api/model/thinking and /api/backends/{name}/thinking, and the same block in each GET /api/backends
        # row (web/thinking_routes.py): a client shows the switch only where this is.
        caps.append("thinking_switch")
        return [*caps, "projects"]  # chat projects (web/chat_projects_routes.py): always served

    async def _system_note(self, session_id: str, content: str, **extra: Any) -> None:
        """One line for the person in *session_id*'s chat (``role: system``, never stored). *extra* rides the payload
        as is: the drift line adds ``notice: "drift"``, the turn's ``turn_message_id`` and ``consecutive``."""
        await self.broadcast({
            "type": "chat_message",
            "timestamp": time.time(),
            "payload": {
                "session_id": session_id,
                "role": "system",
                "content": content,
                "message_id": f"sys-{int(time.time() * 1000)}",
                **extra,
            },
        })

    async def _handle_audio_upload(
        self, session_id: str, filename: str, data: bytes, mime_type: str, caption: str, *, operator: bool,
        origin: str | None = None,
    ) -> None:
        """A voice message: checked like any inbound media, transcribed, and sent as the user's message.

        The checks are Telegram's (``gateway/media_guard``) under ``gateway.media``: the declared type against the
        audio allowlist, the size against ``max_file_size_mb``, and the bytes' own signature against the declared
        type. A refusal is said in the chat and nothing else happens. The text leads with a marker, so neither the
        transcript nor the caption is ever read as a slash command.
        """
        from prometheus.gateway import media_services
        from prometheus.gateway.media_cache import cache_audio_from_bytes
        from prometheus.gateway.media_guard import (
            MediaRejected,
            check_declared_mime,
            policy_from_config,
            validate_inbound,
        )

        if not media_services.voice_input_available(self.config):
            await self._system_note(session_id, "Voice input isn't available on this computer: no speech-to-text "
                                                "server is set and no local Whisper engine is installed.")
            return
        policy = policy_from_config(self.config)
        try:
            check_declared_mime(mime_type, "audio", policy)
            sniffed = validate_inbound(data=data, declared_mime=mime_type, kind="audio", policy=policy)
        except MediaRejected as exc:
            logger.info("upload: %s refused (%s)", filename, exc)
            await self._system_note(session_id, exc.message)
            return

        ext = {"audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/wav": ".wav", "audio/mp4": ".m4a",
               "audio/webm": ".webm"}.get(sniffed, ".ogg")
        cached_path = cache_audio_from_bytes(data, ext=ext)
        if cached_path is None:
            logger.warning("upload: %s was not cached — carrying it as a note only", filename)
            text = attachment_note(f"The user sent a voice message, {filename}; it could not be stored, so it was not transcribed")
        else:
            notices: list[str] = []
            transcript = await media_services.transcribe_audio(cached_path, config=self.config, notices=notices)
            # The remote speech-to-text server went down or came back: said once, in this chat.
            for notice in notices:
                await self._system_note(session_id, notice)
            if transcript:
                text = f"[Voice message, transcribed]\n{transcript}"
            else:
                text = attachment_note(f"The user sent a voice message, {filename}; it could not be transcribed")
        if caption:
            text = f"{text}\n{caption}"
        await self._handle_send_message(session_id, text, **({} if operator else {"operator": False}), **({"origin": origin} if origin else {}))

    async def _describe_image(self, image_path: str, unseen: list[Unseen] | None = None) -> str | None:
        """Run vision analysis on a cached image file.

        DELEGATES to ``gateway.media_services.describe_image`` — the same
        service Telegram (``telegram.py:2647``) and Discord already call.
        The docstring here used to say "matching Telegram gateway flow"
        while hand-rolling a *fourth* copy of it, and the copy was wrong in
        four ways at once (#230):

          * ``self._config`` does not exist — the attribute is ``self.config``
            (set at ``__init__``). Evaluating it for truthiness in an
            ``if self._config else`` guard IS the AttributeError, so the
            guard could never save it: every upload raised.
          * ``Path(...workspace_root)`` — ``security.workspace_root`` is a
            LIST on any multi-root install, and ``Path(list)`` is a
            TypeError. Masked by the AttributeError above, so fixing only
            the first would have surfaced the second.
          * no ``provider`` — vision needs the model handle, which
            ``media_services`` passes as ``metadata={"provider": ...}``.
            Without it the tool cannot reach a multimodal model at all.
          * no ``question`` — the shared service asks "Describe this image
            in detail."; omitting it changes what comes back.

        Delegating removes the site rather than repairing it. It is also
        the tenth ``workspace_root`` reader deleted rather than added:
        ``resolve_workspace_root`` (``config/shipped_defaults.py``) is the
        canonical resolver, and this was the only bypass without a
        documented exemption. Vision does not need a workspace root — the
        shared service uses ``Path.cwd()`` and confines nothing, because it
        reads one already-cached absolute path.

        No try/except here on purpose: ``describe_image`` owns the failure
        policy for all three surfaces, so a bug fixed there is fixed once.
        *unseen* receives why there is no description.
        """
        from prometheus.gateway.media_cache import cached_image
        from prometheus.gateway.media_services import describe_image

        # Only a picture the bridge stored itself (GHSA-v65x-3634-7pcm): never a path from anywhere else on the
        # machine. The same root GET /api/media serves from.
        resolved = cached_image(image_path)
        if resolved is None:
            logger.warning("upload: refused to describe %r, which is outside the media cache", image_path)
            return None
        return await describe_image(
            str(resolved), provider=self._get_provider(), model=_model_of(self.loop_context), unseen=unseen)

    async def _describe_image_for_bot(
        self, session_id: str, image_path: str, unseen: list[Unseen] | None = None,
    ) -> str | None:
        """Describe an uploaded image inside a bot session's budget proxy (never unmetered)."""
        runner = getattr(self, "bot_session_runner", None)
        if not callable(runner):
            return None
        from prometheus.gateway.media_cache import cached_image
        from prometheus.gateway.media_services import describe_image

        resolved = cached_image(image_path)
        if resolved is None:
            return None

        async def _inner(bot_ctx: Any, _partial_usage: dict[str, Any]) -> tuple[str, Any]:
            prov = getattr(bot_ctx, "provider", None) if bot_ctx is not None else None
            text = await describe_image(str(resolved), provider=prov, model=_model_of(bot_ctx), unseen=unseen)
            return text or "", None

        try:
            res = await runner(session_id, self.loop_context, _inner)
        except Exception as exc:  # noqa: BLE001
            logger.warning("upload: bot vision analysis refused/failed for %s: %s", session_id, exc)
            return None
        text = res[0] if isinstance(res, tuple) and res else ""
        return str(text) or None

    def _get_provider(self):
        """The model provider for vision analysis, off the loop context.

        Mirrors ``TelegramAdapter._get_provider`` (``telegram.py:2659``),
        which reads ``self.agent_loop._provider``; the WS bridge is handed a
        ``LoopContext`` instead, and ``LoopContext.provider`` is the same
        handle. ``None`` is a legitimate answer (no provider wired yet) and
        the shared service treats it as "vision unavailable".
        """
        return getattr(self.loop_context, "provider", None)

    async def dispatch_user_message(
        self, session_id: str, content: str, client_msg_id: str | None = None, mode: str = "agent",
        tool_choice: object | None = None, blocks: list[Any] | None = None, operator: bool = True,
        origin: str | None = None,
    ) -> None:
        """Public dispatch entry point — kicks off the same flow as a WS-borne
        ``send_message`` command.

        Used by the FastAPI ``POST /api/chat/send`` route so Beacon's chat
        surface (and any other HTTP caller) doesn't need to maintain its own
        WebSocket. Returns once the dispatch coroutine is queued; the actual
        agent work runs in a background task and streams back over the
        bridge's broadcast — the HTTP caller's job is to be a WS subscriber
        (which Beacon already is) to receive the response deltas.

        ``client_msg_id`` (optional) is echoed on the user ``chat_message`` frame
        alongside the canonical ``message_id`` (the durable LCM rowid), so a client
        that rendered the message optimistically can correlate its local id to the
        durable one.

        ``blocks`` (optional) are already-resolved content blocks — the REST
        route resolves @-references (``resolve_references``) BEFORE dispatch so
        a bad reference is a 4xx to the caller, not a turn that runs short.
        """
        # ``blocks`` rides only when present — duck-typed handler fakes predate it.
        # ``origin`` likewise: the credential-derived voice origin (permissions/origins.py),
        # set by the route from the authenticated identity, never by the caller's body.
        await self._handle_send_message(
            session_id, content, client_msg_id=client_msg_id, mode=mode,
            tool_choice=tool_choice, **({"blocks": blocks} if blocks else {}),
            **({} if operator else {"operator": False}),
            **({"origin": origin} if origin else {}),
        )

    async def resolve_references(self, session_id: str, refs: list[Any]) -> list[Any]:
        """Resolve parsed @-references into content blocks for ``session_id``.

        Scope follows the session: its workspace when bound (item W), else the
        ``/api/files`` browse root. Raises ``ReferenceRefused`` with the kind
        and reason — the REST route and the WS handler turn that into a 4xx /
        error frame. Shared by both surfaces so they cannot drift.
        """
        if self.reference_resolver is None:
            from prometheus.web.references import ReferenceResolver

            self.reference_resolver = ReferenceResolver(
                security_cfg=(self.config or {}).get("security"),
                workspace_resolver=getattr(self.loop_context, "workspace_resolver", None),
            )
        return await self.reference_resolver.resolve(session_id, refs)

    async def run_turn_awaited(self, session_id: str, content: str, *, author: str | None = None) -> tuple[str, Any]:
        """Run ONE agent turn in ``session_id`` and await its completion.

        Machine-caller counterpart to ``dispatch_user_message`` (which is
        fire-and-forget for chat surfaces): the Paperclip gateway needs the
        final assistant text AND the turn's token usage to report back to its
        orchestrator. The turn still goes through the exact same flow as a
        Beacon chat message — session persistence, LCM, and live WS broadcast
        — so a heartbeat renders in Beacon like any other conversation.

        No slash-command routing and no image preprocessing: content here is a
        machine-built work prompt, never a user chat message.

        Returns ``(final_text, usage)`` where usage is the last
        ``UsageSnapshot`` run_loop yielded (None if the loop produced none).
        Raises on agent failure instead of swallowing (fail loud to the
        caller, which owns external error reporting).
        """
        if not self.session_mgr or not self.loop_context:
            raise RuntimeError(
                "bridge not fully wired (session_mgr/loop_context missing) — "
                "cannot run an awaited turn"
            )
        # feat/session-rehydrate: a cold session (daemon restarted since it
        # last spoke) gets its recent durable tail restored before the turn
        # runs, so the model resumes with context instead of amnesia. No-op
        # when disabled, warm, ephemeral, or tombstoned.
        if hasattr(self.session_mgr, "rehydrate_if_cold"):
            self.session_mgr.rehydrate_if_cold(session_id)
        session = self.session_mgr.get_or_create(session_id)
        # *author* names a caller that is not the owner (the Paperclip gateway: engine.messages.NOT_THE_OWNER), so
        # its prompt teaches nothing.
        turn_index = session.add_user_message(content, **({"author": author} if author else {}))
        row_id = session.last_persisted_row_id()
        ts = time.time()
        await self.broadcast({
            "type": "chat_message",
            "timestamp": ts,
            "payload": {
                "session_id": session_id,
                "role": "user",
                "content": content,
                "content_json": json.dumps([{"type": "text", "text": content}]),
                "message_id": row_id,
                "ordinal": turn_index,
                "client_msg_id": None,
                "created_at": ts,
            },
        })
        return await self._run_agent(session_id, session, raise_on_error=True)

    async def inject_turn(
        self, session_id: str, content: str, *,
        provenance: str = "task_supervisor", is_trusted: bool = False,
    ) -> str:
        """Run a NON-USER turn in ``session_id`` and show it live (#704).

        The web half of task re-engagement (tasks/reengage.py): a worker's
        result reaches the Beacon conversation that spawned it, recorded with
        its own provenance — untrusted by default, so the model reads it as
        data, never as the user's instruction — and broadcast like any turn so
        an open conversation renders it. Telegram's ``inject_turn`` is the same
        primitive for ``telegram:*`` chats. Returns the reply text.
        """
        if not self.session_mgr or not self.loop_context:
            raise RuntimeError(
                "bridge not fully wired (session_mgr/loop_context missing) — "
                "cannot inject a turn"
            )
        if hasattr(self.session_mgr, "rehydrate_if_cold"):
            self.session_mgr.rehydrate_if_cold(session_id)
        session = self.session_mgr.get_or_create(session_id)
        turn_index = session.add_user_message(
            content, provenance=provenance, is_trusted=is_trusted)
        row_id = session.last_persisted_row_id()
        ts = time.time()
        await self.broadcast({
            "type": "chat_message",
            "timestamp": ts,
            "payload": {
                "session_id": session_id,
                "role": "user",
                "content": content,
                "content_json": json.dumps([{"type": "text", "text": content}]),
                "message_id": row_id,
                "ordinal": turn_index,
                "client_msg_id": None,
                "created_at": ts,
                # Not the user's words: a client can render it as such.
                "provenance": provenance,
                "is_trusted": is_trusted,
            },
        })
        text, _usage = await self._run_agent(session_id, session, raise_on_error=True)
        return text

    def running_turns(self) -> list[tuple[str, float, dict[str, Any]]]:
        """``(session_id, started_at, progress)`` for every turn running now: what the job watcher reads
        (push/job_activity.py). ``progress`` is a copy of the turn's live shape (phase, tool name, round, chars,
        tool calls); the tool's inputs are never in it."""
        return [(session_id, started_at, dict(progress))
                for session_id, (started_at, progress) in list(self._turn_progress.items())]

    def interrupt_turn(self, session_id: str) -> bool:
        """Stop the running agent turn in ``session_id`` (the chat Stop button).

        Flags the session as deliberately interrupted, THEN cancels the turn's
        task — order matters, so ``_run_agent``'s CancelledError handler always
        sees the flag and can distinguish a user stop from a system cancel.
        Returns False when no turn is running (idempotent — stopping a quiet
        session is not an error, the caller just gets ``stopped: false``).
        """
        # A DESKTOP TASK FIRST (computer-use v1.1 §5.1.7). It does not own
        # the chat turn's slot, so a chat message sent during a task neither
        # hides the task from Stop nor gets cancelled in its place: both stop.
        stopped_task = False
        runner = getattr(self, "computer_runner", None)
        if runner is not None:
            try:
                stopped_task = bool(runner.stop_session(session_id))
            except Exception:  # noqa: BLE001 - a broken runner must not block Stop
                logger.warning("desktop task stop failed", exc_info=True)
        # STOP MEANS STOP: a message waiting behind this turn does not start by itself once the turn is stopped.
        # Each is held: it stays in the chat, not answered, and the person sends it on with one tap (send_on).
        # Before the cancel below, so nothing that waited can take the session in between. Other sessions are not
        # touched: only this session's waiting messages are held.
        self._hold_pending(session_id)
        task = self._turn_tasks.get(session_id)
        if task is None or task.done():
            return stopped_task
        self._interrupted.add(session_id)
        task.cancel()
        return True

    # ------------------------------------------------------------------
    # STOP MEANS STOP: waiting and held messages
    # ------------------------------------------------------------------

    def _pending_for(self, session_id: str) -> list[PendingTurn]:
        pending = getattr(self, "_pending", None)
        if pending is None:
            pending = self._pending = {}
        return pending.setdefault(session_id, [])

    def _held_for(self, session_id: str) -> list[PendingTurn]:
        held = getattr(self, "_held", None)
        if held is None:
            held = self._held = {}
        return held.setdefault(session_id, [])

    def _stops_for(self, session_id: str) -> list[Any]:
        stops = getattr(self, "_stops", None)
        if stops is None:
            stops = self._stops = {}
        return stops.setdefault(session_id, [])

    def _record_stop(self, session_id: str, session: Any) -> None:
        """A person's Stop ended this session's turn: keep the last row it left, for the line after it."""
        from prometheus.engine import newest_first as _nf

        try:
            messages = session.get_messages() if hasattr(session, "get_messages") else session.messages
            row = _nf.stop_row(messages, self._hidden_messages(session_id))
        except Exception:  # noqa: BLE001 - the line is a help; a Stop must end cleanly without it
            logger.warning("newest_first: could not record a stop for session=%s", session_id, exc_info=True)
            return
        stops = self._stops_for(session_id)
        if row is not None and all(row is not s for s in stops):
            stops.append(row)
            del stops[:-STOPS_KEPT]

    def _placements_for(self, session_id: str) -> list[tuple[Any, Any]]:
        placements = getattr(self, "_placements", None)
        if placements is None:
            placements = self._placements = {}
        return placements.setdefault(session_id, [])

    def _turn_busy(self, session_id: str) -> bool:
        """Will a message sent to *session_id* now wait? A turn runs there, or another message is ahead of it."""
        task = getattr(self, "_turn_tasks", {}).get(session_id)
        if task is not None and not task.done():
            return True
        if self._pending_for(session_id):
            return True
        try:
            return self._turn_lock_for(session_id).locked()
        except Exception:  # noqa: BLE001 - a question; a wrong "no" costs only the count
            return False

    def waiting_state(self, session_id: str) -> dict[str, Any]:
        """What clients are told about *session_id*'s messages that have no answer yet (the ``turn_waiting`` frame).

        ``waiting``: how many are queued behind a running turn (Beacon's "1 message waiting"). ``held``: the row
        ids of those a Stop held back, oldest first, each one tap from being sent on. ``running``: a turn runs.
        """
        task = getattr(self, "_turn_tasks", {}).get(session_id)
        return {
            "session_id": session_id,
            "running": bool(task is not None and not task.done()),
            "waiting": sum(1 for p in self._pending_for(session_id) if p.queued and not p.held),
            "held": [p.row_id for p in self._held_for(session_id)],
        }

    def held_count(self, session_id: str) -> int:
        return len(self._held_for(session_id))

    async def _broadcast_waiting(self, session_id: str) -> None:
        await self.broadcast({
            "type": "turn_waiting",
            "timestamp": time.time(),
            "payload": self.waiting_state(session_id),
        })

    def _schedule_waiting_broadcast(self, session_id: str) -> None:
        """``turn_waiting`` from a synchronous caller (Stop). Kept referenced until sent, like the title task."""
        try:
            task = asyncio.get_running_loop().create_task(self._broadcast_waiting(session_id))
        except RuntimeError:
            return
        bg = getattr(self, "_bg_tasks", None)
        if bg is None:
            bg = self._bg_tasks = set()
        bg.add(task)
        task.add_done_callback(bg.discard)

    def _hold_pending(self, session_id: str) -> int:
        """Hold every message of *session_id* whose turn has not started. Returns how many were held."""
        pending = self._pending_for(session_id)
        if not pending:
            return 0
        held = self._held_for(session_id)
        moved = 0
        for p in list(pending):
            p.held = True
            if p.heartbeat is not None:
                # It would go on pulsing "thinking" for a turn that is not going to run.
                p.heartbeat.cancel()
            held.append(p)
            moved += 1
        pending.clear()
        del held[:-HELD_TURNS_MAX]
        logger.info("Stop held %d waiting message(s) (session=%s)", moved, session_id)
        self._schedule_waiting_broadcast(session_id)
        return moved

    def _hidden_messages(self, session_id: str) -> list[Any]:
        """Messages the running turn must not read yet (engine/newest_first.py): waiting for a later turn, or held."""
        return [p.message for p in (*self._pending_for(session_id), *self._held_for(session_id))]

    async def send_on(self, session_id: str) -> int:
        """Send on every message a Stop held in *session_id*: the one tap. Returns how many were sent on.

        Each runs as the turn it would have been, in order, with what it was sent with; none is added to the chat
        again (it is there already). A turn running now is not disturbed: they queue behind it, and count as
        waiting. Nothing held: 0, and nothing runs.
        """
        from prometheus.engine import pause as _pause

        held = self._held_for(session_id)
        if not held or not self.session_mgr or not self.loop_context:
            return 0
        if _pause.current() is not None:
            # Paused: nothing new runs. They stay held, and can be sent on after a person resumes.
            return 0
        session = self.session_mgr.get(session_id) if hasattr(self.session_mgr, "get") else None
        if session is None:
            held.clear()
            return 0
        # Only what is still this session's conversation: a session rebuilt since (a cold restore) holds other
        # objects for the same rows, and a turn for a message the list no longer has would answer nothing.
        present = {id(m) for m in session.get_messages()}
        turns = [p for p in held if id(p.message) in present]
        held.clear()
        if not turns:
            await self._broadcast_waiting(session_id)
            return 0
        busy = self._turn_busy(session_id)
        pending = self._pending_for(session_id)
        # A NEW PendingTurn for each, never the held one un-held: the turn that was waiting when Stop held it may
        # still be waiting for the session (a send-on tapped before the stopped turn has let go). It holds the old
        # object, which stays held for good, so it leaves without running, and only the new turn runs the message.
        fresh = [dataclasses.replace(p, held=False, heartbeat=None, queued=busy or i > 0)
                 for i, p in enumerate(turns)]
        pending.extend(fresh)
        await self._broadcast_waiting(session_id)
        for p in fresh:
            asyncio.create_task(self._run_agent(
                session_id, session, mode=p.mode, tool_choice=p.tool_choice,
                **({} if p.operator else {"operator": False}),
                **({"origin": p.origin} if p.origin else {}),
                pending=p,
            ))
        return len(turns)

    def _turn_supports_vision(self, session_id: str) -> bool:
        """Can the provider THIS TURN will use accept an image?

        THE #74 TRAP LIVES HERE. The per-session override is what decides which
        provider serves the next turn; reading the process primary instead would
        answer for a model that is not going to run, and the failure is silent —
        an image prepared for a model that cannot read it, or a description
        generated for one that could have seen the picture.

        Two conditions, both required, neither inferred:

          * the resolved model DECLARES vision (`vision` on the preset, absent
            meaning False — spec Q2), and
          * the provider's class can actually serialise an image.

        No side effects. Deliberately NOT `router.route(...)`: that builds and
        caches a provider, and under `overrides.sticky = false` it CONSUMES the
        override — asking a question would answer it.
        """
        router = getattr(self.loop_context, "model_router", None)
        if router is None:
            return False
        override = router.get_override_for_session(session_id)
        if override is None:
            # The configured primary: the one provider that already EXISTS, so
            # the question is answered by the instance itself — `supports_vision`
            # as detected at boot (llama.cpp `/props` modalities) or declared by
            # the class. This branch was a literal `False` ("Phase 1") for a
            # release cycle while the boot log said "Vision: enabled" — the same
            # defect as the 24000 in /api/lcm: a constant where a detected value
            # existed. #387. The catalog's `local` row reads the same predicate.
            from prometheus.providers.registry import provider_supports_vision

            return provider_supports_vision(
                getattr(self.loop_context, "provider", None)
            )
        cfg = override.provider_config or {}
        if not bool(cfg.get("vision", False)):
            return False

        from prometheus.providers.registry import provider_class_supports_vision

        return provider_class_supports_vision(str(cfg.get("provider", "")))

    async def _handle_send_message(
        self, session_id: str, content: str, client_msg_id: str | None = None, mode: str = "agent",
        tool_choice: object | None = None, blocks: list[Any] | None = None, operator: bool = True,
        origin: str | None = None, notice: str | None = None,
    ) -> None:
        """Process a user message — add to session and run agent loop if context available.

        *notice* is a line for the person about this message (a picture nobody saw). It goes to the chat after the
        message and before the reply, and only if the message was taken.

        *operator* is False when a SCOPED device typed it: a slash command then runs only if it is one a scoped
        device may use (``web/route_access.SCOPED_SLASH_COMMANDS``). It defaults to True so every internal
        caller (notes, uploads, Paperclip) is unchanged.

        A leading-slash message is a command (web parity for Telegram's
        CommandHandler): it's handled here and broadcast back, NOT added to the
        session or run through the agent. See prometheus.web.slash_router.

        Text is never read as a reference to a file: an image reaches the turn only as an attachment the bridge
        received and stored (``chat_upload``), never because a message names a path.
        """
        # Paused (engine/pause.py): a message starts no turn and is not kept to run on resume, and no slash command
        # runs either (some start model work, such as /compact). Reads go through REST.
        from prometheus.engine import pause as _pause

        if isinstance(session_id, str):
            session_id = session_id.strip()
        if (_paused := _pause.current()) is not None:
            await self.broadcast({"type": "error", "timestamp": time.time(), "payload": {
                "session_id": session_id, "client_msg_id": client_msg_id, "kind": "paused",
                "message": "Prometheus is paused; nothing new runs until a person resumes it.",
                "since": _paused.since}})
            return
        from prometheus.memory.session_kind import is_bot_session as _is_bot_session

        if _is_bot_session(session_id):
            if not operator:
                await self.broadcast({"type": "error", "timestamp": time.time(), "payload": {
                    "session_id": session_id, "client_msg_id": client_msg_id, "kind": "operator_only",
                    "message": "Bot sessions are owner-only."}})
                return
            from prometheus.web.slash_router import parse_slash as _bot_parse_slash

            if not blocks and _bot_parse_slash(content) is not None:
                await self.broadcast({"type": "error", "timestamp": time.time(), "payload": {
                    "session_id": session_id, "client_msg_id": client_msg_id, "kind": "bot_slash_refused",
                    "message": "Slash commands are disabled on bot sessions."}})
                return
        # Slash commands first — they never become conversation turns. Resolve
        # the active session (non-creating) for /steer & friends, and pass a
        # get_or_create factory for /queue (which fires on a quiet chat).
        from prometheus.web.slash_router import build_command_context, parse_slash, route_slash

        # A CAPTION IS NOT A COMMAND. Before blocks existed the caption was
        # appended AFTER "[Image: …]", so it could never lead and could never be
        # parsed as a slash command. Carrying the picture in a block makes the
        # caption the whole message, so "/status" typed under a screenshot would
        # silently become a command and the screenshot would vanish with it —
        # a behaviour change created by a refactor that looks purely structural.
        # An upload is never a command.
        if blocks:
            outcome = None
        else:
            active_session = self.session_mgr.get(session_id) if self.session_mgr else None
            ensure_session = (
                (lambda: self.session_mgr.get_or_create(session_id))
                if self.session_mgr
                else None
            )
            outcome = await route_slash(
                content,
                build_command_context(
                    self.loop_context,
                    self.config,
                    session=active_session,
                    ensure_session=ensure_session,
                    session_id=session_id,
                    approval_queue=self.approval_queue,
                    local_model=self.local_model,
                    detected_limit=self.detected_context_size,
                    session_manager=self.session_mgr,
                    computer_runner=self.computer_runner,
                ),
                # Only when False, so a router double that predates the keyword still works.
                **({} if operator else {"operator": False}),
            )
        if outcome is not None and outcome.handled:
            await self._broadcast_command_reply(
                session_id, content, outcome.reply or "", client_msg_id,
                name=(parse_slash(content) or ("", ""))[0],
            )
            return

        if not self.session_mgr:
            return

        # No text becomes a file read (GHSA-v65x-3634-7pcm). This used to search the whole message for
        # "[Image: /path]" and describe whatever file it named: from a scoped device, from an uploaded document's
        # text, from a vision description that began with "/". A picture is analysed only where the bridge received
        # it as an attachment and stored it itself (_handle_file_upload).

        # feat/session-rehydrate — same cold-start restore as run_turn_awaited.
        if hasattr(self.session_mgr, "rehydrate_if_cold"):
            self.session_mgr.rehydrate_if_cold(session_id)
        session = self.session_mgr.get_or_create(session_id)
        # #339 Phase 3b: blocks are persisted WITH the user turn (reference
        # only — for_storage keeps base64 out of history), so the stored row
        # carries the image and GET /api/media can serve its bytes back.
        # Before this they were attached AFTER the persist, so the durable
        # row never knew an image existed. The kwarg rides only when blocks
        # exist — duck-typed session fakes predate it.
        # Telemetry v2 outcomes (WP-X.54 T-4): this message is the user's
        # signal on the turn before it. HERE, on arrival and before the turn
        # lock, so a message sent mid-turn is seen as mid-turn and never labels
        # the running turn. Queued; never raises.
        from prometheus.sentinel import activity
        from prometheus.telemetry import outcomes

        # WP-X.56: a person is using Prometheus. The heartbeat ends idle on
        # its next tick, so AutoDream pauses. Never raises.
        activity.note_user_activity()
        outcomes.note_user_message(session_id, content)
        # A scoped device is not the owner: its message is marked as its own, so it teaches nothing.
        from prometheus.engine.messages import SCOPED_DEVICE_AUTHOR
        _author = {} if operator else {"author": SCOPED_DEVICE_AUTHOR}
        # STOP MEANS STOP: will this message wait behind a turn? Asked before it is added, and the message is
        # registered right after, with no await between, so a second message sent a moment later waits behind
        # this one and counts.
        will_wait = bool(self.loop_context) and self._turn_busy(session_id)
        if blocks:
            turn_index = session.add_user_message(content, blocks=blocks, **_author)
        else:
            turn_index = session.add_user_message(content, **_author)
        row_id = session.last_persisted_row_id()
        pending: PendingTurn | None = None
        if self.loop_context:
            pending = PendingTurn(
                message=session.messages[-1] if getattr(session, "messages", None) else None,
                row_id=row_id, client_msg_id=client_msg_id, mode=mode, tool_choice=tool_choice,
                operator=operator, origin=origin, queued=will_wait,
            )
            self._pending_for(session_id).append(pending)

        # Record the correlation id against the durable rowid (audit P9.6 / Beacon#144). Both halves
        # are in hand exactly here and nowhere else: the id came in on the request, the rowid came
        # out of the persist. Without it, a client that MISSES the WS echo below -- a socket drop
        # between the send returning 200 and the echo, or a client restart in that window -- can
        # never retire its optimistic row: reconcile inserts the confirmed row under str(row_id), a
        # different primary key, so both persist and the duplicate renders forever. Returning it on
        # GET history lets the client do that retirement deterministically.
        #
        # Best-effort, like every other write on this path: a failure costs a stranded-row cleanup,
        # never the user's turn. The store is reached the same duck-typed way as the title writer,
        # because a session fake may have no lcm_engine at all.
        #
        # NOT in run_turn_awaited, which also persists a user turn and also has a row_id: that
        # method takes no client_msg_id, so there is nothing to correlate. This block belongs only
        # where a client id actually arrived.
        try:
            _store = getattr(getattr(session, "lcm_engine", None), "conversation_store", None)
            if _store is not None and client_msg_id and row_id is not None:
                _store.set_message_client_id(session_id, row_id, client_msg_id)
        except Exception:
            logger.debug("client_msg_id correlation write failed", exc_info=True)

        # Broadcast the user message. message_id is the durable, restart-stable LCM rowid
        # — the SAME canonical id GET /api/sessions/{id}/messages reports — so a client can
        # correlate its optimistic client_msg_id to the real row. ordinal (turn_index) is the
        # prompt position (unique per session): a display order, not an identity.
        ts = time.time()
        await self.broadcast({
            "type": "chat_message",
            "timestamp": ts,
            "payload": {
                "session_id": session_id,
                "role": "user",
                "content": content,

                # not a hand-built text-only fiction — this frame must match what a
                # later history fetch shows.
                # The REAL persisted shape (a media block rides as a
                # reference) — not a hand-built text-only fiction: this
                # frame must match what a later history fetch shows.
                # getattr-guarded because duck-typed session fakes keep
                # plain strings in .messages; they get the old text shape.
                "content_json": (
                    getattr(
                        session.messages[-1] if session.messages else None,
                        "content_json", None,
                    )
                    or json.dumps([{"type": "text", "text": content}])
                ),
                "message_id": row_id,
                "ordinal": turn_index,
                "client_msg_id": client_msg_id,
                "created_at": ts,
                # Additive, only when true: this message waits behind a running turn (turn_waiting has the count).
                **({"waiting": True} if will_wait else {}),
            },
        })
        if will_wait:
            await self._broadcast_waiting(session_id)

        if notice:
            await self._system_note(session_id, notice)

        # If we have a loop context, run the agent
        if self.loop_context:
            asyncio.create_task(self._run_agent(session_id, session, mode=mode, tool_choice=tool_choice,
                                                **({} if operator else {"operator": False}),
                                                **({"origin": origin} if origin else {}),
                                                pending=pending))

    async def _broadcast_command_reply(
        self,
        session_id: str,
        command_text: str,
        reply: str,
        client_msg_id: str | None = None,
        name: str = "",
    ) -> None:
        """Broadcast a slash-command exchange as transient chat messages.

        Echoes the command (role user) then its result (role assistant) so every
        connected client renders the exchange, mirroring the normal send path's
        frames — minus LCM persistence, since commands aren't conversation turns
        (parity with Telegram, which never adds command turns to the session).
        The synthetic ``cmd-*`` ids and ``transient`` flag mark them as ephemeral.
        """
        ts = time.time()
        marker = int(ts * 1000)
        await self.broadcast({
            "type": "chat_message",
            "timestamp": ts,
            "payload": {
                "session_id": session_id,
                "role": "user",
                "content": command_text,
                "content_json": json.dumps([{"type": "text", "text": command_text}]),
                "message_id": f"cmd-user-{marker}",
                "client_msg_id": client_msg_id,
                "created_at": ts,
                "transient": True,
            },
        })
        await self.broadcast({
            "type": "chat_message",
            "timestamp": ts,
            "payload": {
                "session_id": session_id,
                "role": "assistant",
                "content": reply,
                "content_json": json.dumps([{"type": "text", "text": reply}]),
                "message_id": f"cmd-asst-{marker}",
                "created_at": ts,
                "transient": True,
                "command": True,
            },
        })
        # TERMINAL FRAME for the exchange (SPRINT-WEB-PARITY).
        #
        # A command reply is a COMPLETE exchange, and until now nothing said so:
        # the two frames above are the whole response, and a client cannot tell
        # them from the first frames of a turn still in flight. Beacon's reply
        # watchdog is mechanical — any assistant-activity frame stands it down
        # and RE-ARMS unless the frame is terminal — so a command reply restarted
        # its 30s clock and nothing ever closed it. Every command whose entire
        # response is a command reply therefore false-stalled with "the turn may
        # have died": all 17 web-handled formatter commands and all 25 boundary
        # replies, /help and /status included.
        #
        # DELIBERATELY NOT ``chat_done``. That frame means "the assistant turn
        # identified by message_id has finished", and a command reply is not a
        # turn — it has only a synthetic transient id that reconciles to no LCM
        # row. Worse, /steer and /queue are dispatched WHILE a turn streams, so a
        # chat_done here would stand a client's watchdog down for a turn that is
        # still running and could still die silently — strictly worse than the
        # defect. A distinct type is inert in clients that don't know it (no
        # regression) and unambiguous in those that do.
        # ``command_name``, NOT ``command``. The assistant chat_message above
        # already carries ``command: true`` — a BOOLEAN marking the frame as a
        # command reply. Reusing the key here for the command's NAME would put
        # two different types behind one key in adjacent frames of the same
        # exchange, and a consumer reading payload.command without first
        # switching on payload type would get True where it expected "help".
        # Renamed before anything depends on it; nothing consumes it yet.
        await self.broadcast({
            "type": "command_done",
            "timestamp": ts,
            "payload": {
                "session_id": session_id,
                "message_id": f"cmd-asst-{marker}",
                "command_name": name,
                "transient": True,
            },
        })

    def _turn_lock_for(self, session_id: str) -> asyncio.Lock:
        """Return the per-session turn lock — shared across surfaces.

        Delegates to :meth:`SessionManager.turn_lock_for`, THE serialization
        point for turns on one session, so a live bridge turn cannot
        interleave with a telegram-side re-engagement (``inject_turn``
        targeting a ``desktop:*`` session) on the same ChatSession — two
        surface-local maps only ever serialized within a surface.

        Back-compat (mirror of the telegram shim): bridges built via
        ``__new__``, with ``session_mgr=None``, or with a stub manager keep
        the old bridge-local map, lazily initialized — the within-surface
        guarantee is unchanged.
        """
        from prometheus.engine.session import SessionManager

        mgr = getattr(self, "session_mgr", None)
        if isinstance(mgr, SessionManager):
            return mgr.turn_lock_for(session_id)
        locks = getattr(self, "_turn_locks", None)
        if locks is None:
            locks = {}
            self._turn_locks = locks
        lock = locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            locks[session_id] = lock
        return lock

    async def _run_agent(
        self, session_id: str, session: Any, mode: str = "agent", tool_choice: object | None = None,
        raise_on_error: bool = False, operator: bool = True, origin: str | None = None,
        pending: PendingTurn | None = None,
    ) -> tuple[str, Any]:
        """Run the agent loop and stream results over WebSocket. `mode` ('agent'|'chat')
        is threaded as a per-call run_loop arg — NEVER stored on the shared loop_context —
        so concurrent turns can't cross-talk (Sprint B / Piece 2).

        Turns on ONE session are serialized by a per-session lock (parity
        with the telegram gateway's M6 lock; 2026-08-11 duplicate-rows fix).
        Without it, rapid-fire sends spawned N concurrent ``run_loop``s all
        appending in place to the SAME ``session.messages`` list — model
        rounds interleaved across turns, and each finishing turn re-persisted
        every other in-flight turn's tail to LCM (up to N copies per row).
        The lock is held from ``original_len`` capture through the tail
        persist, which is exactly the invariant ``persist_loop_result``
        needs. Different sessions still run concurrently.

        Returns ``(accumulated_text, last_usage)`` for awaited callers
        (``run_turn_awaited``); the fire-and-forget chat path ignores it.
        ``raise_on_error=True`` re-raises after the fail-loud logging/broadcast
        instead of swallowing (the awaited caller reports errors externally).

        ``pending`` is the person's message this turn answers, when a chat send
        (or a send-on) started it. A Stop while it waits HOLDS it: the turn then
        returns as soon as it takes the session, without running, and the
        message stays in the chat not answered (Stop means stop)."""
        # Update state. session_id rides every agent_state frame: with more than
        # one session alive, "thinking" is meaningless unless a client can tell
        # WHICH conversation it belongs to (Beacon could not, so it could not
        # scope a per-chat indicator).
        if self.agent_state_ref:
            self.agent_state_ref["state"] = "thinking"
        await self.broadcast({
            "type": "agent_state",
            "timestamp": time.time(),
            "payload": {"state": "thinking", "session_id": session_id},
        })

        msg_id = f"asst-{int(time.time() * 1000)}"

        # Live turn shape, mutated as events stream and sampled by the
        # heartbeat task. A plain dict (not locals) so the heartbeat sees
        # updates without threading state through every branch.
        progress = {
            "phase": "thinking",   # thinking → compacting → generating → tool → …
            "tool_name": None,
            "round": 1,            # model calls so far, 1-based (round N in flight)
            "chars": 0,            # assistant characters streamed this turn
            "tool_calls": 0,
        }
        # The watchdog samples loop lateness daemon-wide; publishing the live
        # dict lets a lag spike name the phase it happened in. Cleared in the
        # finally below so an idle stall reports "idle" rather than the last
        # turn's phase, which would be a stale annotation on a fresh spike.
        _loop_watchdog.publish_progress(progress)
        turn_started_at = time.time()
        heartbeat = asyncio.create_task(
            self._emit_progress(session_id, msg_id, progress, turn_started_at)
        )
        if pending is not None:
            # So a Stop while this turn waits can end its pulse at once (_hold_pending).
            pending.heartbeat = heartbeat
            if pending.held:
                heartbeat.cancel()

        _task = asyncio.current_task()
        # Whether THIS task registered as the session's running turn. Only that task may clear the session's
        # interrupt flag on its way out: a held turn leaving (it never ran) must not clear a flag the stopped
        # turn has yet to read, or the stop would be taken for a system cancel.
        registered = False

        try:
            # Serialize turns per session. The heartbeat above keeps pulsing
            # "thinking" for a queued turn — honest UX, the turn IS pending.
            # A cancel landing while we WAIT here propagates out (there is
            # nothing to persist and the task was never registered, so
            # interrupt_turn cannot have targeted it); the outer finally
            # still reaps the heartbeat.
            async with self._turn_lock_for(session_id):
                # STOP MEANS STOP: this turn's message stops waiting now. If a
                # Stop held it while it waited, the turn ends here without
                # running: the message stays in the chat, not answered, until
                # the person sends it on.
                if pending is not None:
                    was_queued = self._take_pending(session_id, pending)
                    if pending.held:
                        return "", None
                    if was_queued:
                        await self._broadcast_waiting(session_id)
                # Register THIS task as the session's running turn so
                # interrupt_turn() can cancel it. asyncio.current_task()
                # covers both entry paths (create_task from
                # _handle_send_message AND the awaited Paperclip call).
                # Registration happens INSIDE the lock: the Stop button
                # targets the turn that is actually running. A queued turn is
                # not cancelled by Stop: it is HELD (interrupt_turn), and never
                # starts by itself.
                if _task is not None:
                    self._turn_tasks[session_id] = _task
                    registered = True
                self._turn_progress[session_id] = (turn_started_at, progress)
                # Beacon #283: a compaction pass inside THIS turn reports here,
                # and only here (a ContextVar: it follows this turn and no other).
                from prometheus.context.compactor import COMPACTION_REPORTER

                reporter = COMPACTION_REPORTER.set(
                    self._compaction_reporter(session_id, msg_id, progress))
                try:
                    from prometheus.memory.session_kind import is_bot_session as _is_bot_session

                    clean_sid = session_id.strip() if isinstance(session_id, str) else session_id
                    if _is_bot_session(clean_sid):
                        if not operator:
                            raise PermissionError("bot sessions are owner-only")
                        if self.bot_session_runner is None:
                            raise RuntimeError("bot session guard is not wired; refusing unguarded bot turn")

                        # The bot session runner marks this turn interactive on the local model when the
                        # bot's model is local (a bot chat on a cloud model does not hold back local bots).
                        async def _run_guarded_bot(
                            bot_ctx: Any,
                            usage_acc: dict[str, Any] | None = None,
                        ) -> tuple[str, Any]:
                            return await self._run_agent_locked(
                                clean_sid, session, mode=mode, tool_choice=tool_choice,
                                raise_on_error=raise_on_error, msg_id=msg_id,
                                progress=progress, operator=operator, origin=origin,
                                override_context=bot_ctx,
                                usage_accumulator=usage_acc,
                                **({"pending": pending} if pending is not None else {}),
                            )

                        try:
                            return await self.bot_session_runner(
                                clean_sid, self.loop_context, _run_guarded_bot,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as bot_exc:
                            logger.warning(
                                "guarded bot session turn refused (session=%s): %s",
                                session_id, bot_exc,
                            )
                            await self.broadcast({
                                "type": "error",
                                "timestamp": time.time(),
                                "payload": {
                                    "session_id": session_id,
                                    "message": str(bot_exc),
                                    "kind": "bot_guard_refused",
                                },
                            })
                            if raise_on_error:
                                raise
                            return "", None

                    from contextlib import nullcontext

                    local_gate = getattr(self, "local_inference_gate", None)
                    gate_cm = (
                        local_gate.interactive()
                        if local_gate is not None and hasattr(local_gate, "interactive")
                        else nullcontext()
                    )
                    async with gate_cm:
                        return await self._run_agent_locked(
                            session_id, session, mode=mode, tool_choice=tool_choice,
                            raise_on_error=raise_on_error, msg_id=msg_id,
                            progress=progress, operator=operator, origin=origin,
                            **({"pending": pending} if pending is not None else {}),
                        )
                finally:
                    COMPACTION_REPORTER.reset(reporter)
        finally:
            # Stop the liveness pulse FIRST — a heartbeat outliving its turn
            # would tell clients a finished turn is still running. Cancel
            # without awaiting: this runs on the cancellation path too, where
            # awaiting could re-raise before the frames below are sent.
            heartbeat.cancel()
            # Stop annotating watchdog warnings with a finished turn's phase.
            # Only if the slot still points at OUR dict: a concurrent turn may
            # have published its own, and clearing that would blind it.
            if _loop_watchdog.current_progress() is progress:
                _loop_watchdog.publish_progress(None)
            # Unregister only if the slot still points at THIS task (a newer
            # concurrent turn may have overwritten it). Clearing the interrupt
            # flag here bounds any stale flag from a cancel that lost the race
            # with normal completion.
            if self._turn_tasks.get(session_id) is asyncio.current_task():
                self._turn_tasks.pop(session_id, None)
            if (self._turn_progress.get(session_id) or (None, None))[1] is progress:
                self._turn_progress.pop(session_id, None)
            if registered:
                self._interrupted.discard(session_id)
                if self._held_for(session_id):
                    # The frame Stop sent said a turn was running (it was, until the cancel landed): the last word
                    # clients get is that none is, and which messages wait for a tap.
                    await self._broadcast_waiting(session_id)
            if pending is not None and not pending.held:
                # A turn that never took the session (a system cancel while it waited, a failure before the
                # lock) must not leave its message counted as waiting for ever.
                self._take_pending(session_id, pending)
            if self.agent_state_ref:
                self.agent_state_ref["state"] = "idle"
            await self.broadcast({
                "type": "agent_state",
                "timestamp": time.time(),
                "payload": {"state": "idle", "session_id": session_id},
            })

    def _turn_context(self, session_id: str, operator: bool, origin: str | None = None) -> Any:
        """The loop context a turn runs on.

        The shared context's session id is the literal ``"web"``, which the permission gate reads as the owner at
        the keyboard (origin ``user``): the exfiltration check and the network/install approval patterns are
        relaxed for it. A SCOPED device's turn is not the owner's, so it runs on a copy whose session id is the
        turn's own session. The gate then classes it ``system`` (untrusted), and the tools that read the session
        (the message tool's destination check) see the device's conversation, not ``"web"``. A device cannot
        claim an id the gate would read as a person present (web/session_scope.py), so the copy's id is never
        that. Per turn and never stored: concurrent turns cannot cross.

        A credential-derived VOICE origin (permissions/origins.py) additionally holds the run to its capability
        profile: the resolver the loop already reads returns the origin's held profile for this session, so the
        advertised schema AND the call path are cut to it, with no fallback that widens it. The origin rides the
        per-run copy only — never the shared context, never a request body.
        """
        if self.loop_context is None:
            return self.loop_context
        if origin:
            from prometheus.permissions.origins import capability_profile

            profile = capability_profile(origin)
            if profile is not None:
                return dataclasses.replace(
                    self.loop_context, session_id=session_id,
                    profile_resolver=lambda *a, _p=profile: _p,
                )
        if operator:
            return self.loop_context
        return dataclasses.replace(self.loop_context, session_id=session_id)

    async def _run_agent_locked(
        self, session_id: str, session: Any, *, mode: str,
        tool_choice: object | None, raise_on_error: bool,
        msg_id: str, progress: dict, operator: bool = True, origin: str | None = None,
        override_context: Any | None = None,
        usage_accumulator: dict[str, Any] | None = None,
        pending: PendingTurn | None = None,
    ) -> tuple[str, Any]:
        """Serialized core of :meth:`_run_agent` (holds the session's turn
        lock — same split as the telegram gateway's ``_run_agent_turn`` /
        ``_run_agent_turn_locked``). ``original_len`` capture, the in-place
        ``run_loop`` appends, and the LCM tail persist all happen under the
        lock, on BOTH the normal and the interrupted exit paths."""
        from prometheus.engine.agent_loop import MaxTurnsExhausted, run_loop

        accumulated = ""
        # Where the current round's streamed text starts in ``accumulated`` —
        # what a RoundDiscarded (#772) cuts back to.
        round_start = 0
        # Why the LOOP ended the turn (AssistantTurnComplete.stop_reason), or
        # None when the model chose to stop. Sent on chat_done.
        stop_reason: str | None = None
        # The model that answered the turn's last answered round
        # (AssistantTurnComplete.served_model). Sent on chat_done as served_by.
        served_by: str | None = None
        last_usage: Any = None
        original_len: int | None = None
        messages: list | None = None
        from prometheus.engine import newest_first as _newest_first

        _view_token = None
        try:
            messages = session.get_messages()
            original_len = len(messages)
            _effective_ctx = (
                override_context
                if override_context is not None
                else self._turn_context(session_id, operator, origin)
            )
            # NEWEST MESSAGE FIRST (engine/newest_first.py): what this turn answers and what waits for a later
            # one, for the loop to apply on a local route. Request-only; nothing stored changes.
            _view_token = _newest_first.TURN_VIEW.set(self._turn_view(session_id, messages, pending))
            async for event, _usage in run_loop(
                _effective_ctx, messages, mode=mode, session_id=session_id,
                tool_choice=tool_choice, surface="beacon",
            ):
                if _usage is not None:
                    last_usage = _usage
                event_type = type(event).__name__

                if event_type == "AssistantTurnComplete":
                    if usage_accumulator is not None and _usage is not None:
                        usage_accumulator["input_tokens"] = (
                            int(usage_accumulator.get("input_tokens") or 0)
                            + max(0, int(getattr(_usage, "input_tokens", 0) or 0))
                        )
                        usage_accumulator["output_tokens"] = (
                            int(usage_accumulator.get("output_tokens") or 0)
                            + max(0, int(getattr(_usage, "output_tokens", 0) or 0))
                        )
                        if getattr(event, "served_model", None):
                            usage_accumulator["model"] = str(event.served_model)
                    # An ending the LOOP writes (the repeat guard, the iteration
                    # cap, an empty reply twice, the context pre-flight, ...) is
                    # appended to history and yielded here without a single text
                    # delta. Only deltas reach the client, so those endings were
                    # saved but never seen live (audit 2026-10-16, gate item d).
                    # Send whatever of the final text this round did not stream:
                    # the whole text when nothing streamed, the rest when the
                    # streamed text is its start, nothing when the final text was
                    # rewritten (a tool-markup strip) and the stream already
                    # showed the words. openai_api.py does the same.
                    final_text = _final_text(event)
                    streamed = accumulated[round_start:]
                    rest = ""
                    if final_text and not streamed:
                        rest = final_text
                    elif final_text and final_text.startswith(streamed) and len(final_text) > len(streamed):
                        rest = final_text[len(streamed):]
                    if rest:
                        accumulated += rest
                        progress["chars"] = len(accumulated)
                        await self.broadcast({
                            "type": "chat_delta",
                            "timestamp": time.time(),
                            "payload": {"session_id": session_id, "content": rest, "message_id": msg_id},
                        })
                    stop_reason = getattr(event, "stop_reason", None) or None
                    served_by = getattr(event, "served_model", None) or served_by
                    # One model call finished; anything further is a new round.
                    progress["round"] = int(progress["round"]) + 1
                    round_start = len(accumulated)

                if event_type == "RoundDiscarded":
                    # #772: the degenerate-output guard dropped the round whose
                    # text was just streamed. Cut it from what this turn keeps
                    # (the push summary, inject_turn's return, the interrupt
                    # fallback that SAVES ``accumulated``), and tell clients so
                    # a bubble can drop it too. ``keep_chars`` is how much of
                    # this message's streamed text is still the turn's.
                    accumulated = accumulated[:round_start]
                    progress["chars"] = len(accumulated)
                    await self.broadcast({
                        "type": "chat_discard",
                        "timestamp": time.time(),
                        "payload": {
                            "session_id": session_id,
                            "message_id": msg_id,
                            "keep_chars": round_start,
                            "reason": getattr(event, "reason", None),
                        },
                    })

                if event_type == "AssistantTextDelta":
                    accumulated += event.text
                    progress["phase"] = "generating"
                    progress["chars"] = len(accumulated)
                    await self.broadcast({
                        "type": "chat_delta",
                        "timestamp": time.time(),
                        "payload": {
                            "session_id": session_id,
                            "content": event.text,
                            "message_id": msg_id,
                        },
                    })

                elif event_type == "DriftNotice":
                    # SAY WHEN IT DRIFTS: one plain line in the chat, from the divergence check (local routes,
                    # once per turn). Nothing stops; the chat's Stop is the person's. Not stored, like every note.
                    await self._system_note(
                        session_id, getattr(event, "text", "") or "",
                        notice="drift", turn_message_id=msg_id,
                        consecutive=int(getattr(event, "consecutive", 0) or 0),
                    )

                elif event_type == "ProviderDegraded":
                    # A non-chat client renders frames, not reply prose, so without this it would
                    # show a normal answer from a model nobody chose. requested vs served stay
                    # SEPARATE on the wire — collapsing them is what made "why did my model
                    # change?" unanswerable.
                    await self.broadcast({
                        "type": "provider_degraded",
                        "timestamp": time.time(),
                        "payload": {
                            "session_id": session_id,
                            "requested_model": event.requested_model,
                            "served_model": event.served_model,
                            "provider": event.provider_name,
                            "reason": event.reason,
                        },
                    })

                elif event_type == "PicturesUnseen":
                    await self._system_note(session_id, event.notice)

                elif event_type == "ToolExecutionStarted":
                    progress["phase"] = "tool"
                    progress["tool_name"] = event.tool_name
                    progress["tool_calls"] = int(progress["tool_calls"]) + 1
                    await self.broadcast({
                        "type": "tool_call_start",
                        "timestamp": time.time(),
                        "payload": {
                            # session_id so a client can attribute the tool call
                            # to a conversation. broadcast() fans out to every
                            # client and _run_agent serializes per session, so
                            # without this a tool frame cannot be scoped
                            # (GRAFT-MOBILE-BRIDGE 3a). Additive — existing
                            # clients ignore the new field.
                            "session_id": session_id,
                            "call_id": event.tool_use_id,
                            "tool_name": event.tool_name,
                            "inputs": event.tool_input,
                        },
                    })

                elif event_type == "ToolExecutionCompleted":
                    # Tool done → the model is thinking again until it emits.
                    progress["phase"] = "thinking"
                    progress["tool_name"] = None
                    await self.broadcast({
                        "type": "tool_call_end",
                        "timestamp": time.time(),
                        "payload": {
                            # session_id: same attribution fix as tool_call_start
                            # (GRAFT-MOBILE-BRIDGE 3a).
                            "session_id": session_id,
                            "call_id": event.tool_use_id,
                            "tool_name": event.tool_name,
                            "success": not event.is_error,
                            "result": event.output[:2000] if event.output else "",
                        },
                    })

            # Persist the assistant turn that run_loop appended in place onto
            # session.messages (parity with the Telegram/Slack gateways). Without
            # this the web/Beacon assistant half never reaches LCM/memory.
            row_id = session.persist_loop_result(original_len)

            # Stream done. row_id is the assistant turn's durable rowid
            # (GRAFT-MOBILE-BRIDGE 3b) — with it a client re-keys its streamed
            # bubble to the durable id without a ?since= re-read. Omitted, not
            # null, when persistence surfaced none, so older clients and the
            # decode contract are unchanged.
            done_payload = {"session_id": session_id, "message_id": msg_id}
            if row_id is not None:
                done_payload["row_id"] = row_id
            if stop_reason:
                # Additive, like the round cap's: why the loop ended the turn.
                done_payload["stop_reason"] = stop_reason
            if served_by:
                # Additive too: the model that answered, which a fallback makes
                # differ from the configured one.
                done_payload["served_by"] = served_by
            await self.broadcast({
                "type": "chat_done",
                "timestamp": time.time(),
                "payload": done_payload,
            })
            await self._end_live_activity(session_id, done_payload)
            await self._emit_turn_completed(session_id, accumulated)
            self._schedule_session_title(session_id, session)
            return accumulated, last_usage

        except asyncio.CancelledError:
            # A cancel is a user interrupt ONLY when interrupt_turn() flagged
            # this session; anything else (daemon shutdown, task GC) must keep
            # propagating or teardown would hang on a swallowed cancel.
            if session_id not in self._interrupted:
                raise
            self._interrupted.discard(session_id)
            logger.info("turn interrupted by user (session=%s)", session_id)
            # Keep what the turn produced. Completed rounds are already on
            # session.messages (run_loop appends in place) — persist that
            # tail. A mid-generation stop (nothing appended yet, but text
            # already streamed to every client) is kept as a partial
            # assistant turn so the visible bubble survives a reload. A stop
            # mid-round-N>1 drops only round N's in-flight tail — the
            # completed rounds carry the substance. "Nothing appended yet"
            # counts the turn's OWN rows: a message that came in while it ran
            # (waiting) is not one, and the partial goes in front of it, so the
            # waiting message is still read last when it is sent on.
            interrupted_row_id: int | None = None
            if original_len is not None:
                if accumulated:
                    from prometheus.engine.agent_loop import _make_assistant_msg
                    keep_stopped_reply = getattr(session, "keep_stopped_reply", None)
                    if keep_stopped_reply is not None:
                        # Only into the chat this turn ran on: a /reset while it
                        # wrote gave the session a new list, and the old turn's
                        # words are not that chat's.
                        if session.get_messages() is messages:
                            keep_stopped_reply(original_len, _make_assistant_msg(accumulated))
                    elif len(session.messages) == original_len:
                        session.messages.append(_make_assistant_msg(accumulated))
                interrupted_row_id = session.persist_loop_result(original_len)
            # The rows it left are kept: a local model reads, right after the last one, that the person stopped
            # here (engine/newest_first.py STOP_MARK).
            self._record_stop(session_id, session)
            done_payload = {
                "session_id": session_id,
                "message_id": msg_id,
                "interrupted": True,
            }
            # The partial assistant turn is still durable and still worth a
            # cursor (3b) — a client reloading after an interrupt reconciles to
            # the same row the stream left it on.
            if interrupted_row_id is not None:
                done_payload["row_id"] = interrupted_row_id
            if served_by:
                done_payload["served_by"] = served_by
            await self.broadcast({
                "type": "chat_done",
                "timestamp": time.time(),
                "payload": done_payload,
            })
            await self._end_live_activity(session_id, done_payload)
            # NO turn_completed here, deliberately (#346). This is the INTERRUPT path: the Live
            # Activity must still end, but "Turn complete" is false for a turn the user stopped,
            # and whoever pressed stop is by definition at a live client. The asymmetry is the
            # point — emitting here would push a completion notice for something that did not
            # complete.
            return accumulated, last_usage

        except MaxTurnsExhausted as cap:
            # #774: the ROUND CAP is a budget stop, not a failure — keep and save
            # the turn, like the user-stop path above. Before this handler the
            # generic except below rolled it back, and because this path saves a
            # turn's rows only at its END, none of them ever reached LCM: on
            # 2026-10-13 a 200-round / 223-call turn vanished (discarded=400) and
            # the next turn did not know it had done any of it. The loop has
            # already answered every tool call and ended the list on cap.notice.
            logger.warning(
                "turn reached the round cap (session=%s, max_turns=%d) — keeping "
                "and saving its work", session_id, cap.max_turns,
            )
            notice = ("\n\n" if accumulated else "") + cap.notice
            accumulated += notice
            await self.broadcast({
                "type": "chat_delta",
                "timestamp": time.time(),
                "payload": {"session_id": session_id, "content": notice, "message_id": msg_id},
            })
            capped_row_id: int | None = None
            if original_len is not None:
                capped_row_id = session.persist_loop_result(original_len)
            done_payload = {
                "session_id": session_id,
                "message_id": msg_id,
                # Additive: older clients ignore it, newer ones can say why.
                "stop_reason": "max_turns_exhausted",
                "max_turns": cap.max_turns,
            }
            if capped_row_id is not None:
                done_payload["row_id"] = capped_row_id
            if served_by:
                done_payload["served_by"] = served_by
            await self.broadcast({
                "type": "chat_done",
                "timestamp": time.time(),
                "payload": done_payload,
            })
            await self._end_live_activity(session_id, done_payload)
            # Unlike a user stop, nobody is necessarily watching a turn that ran
            # into its limit, so it is announced like any finished turn.
            await self._emit_turn_completed(session_id, accumulated)
            self._schedule_session_title(session_id, session)
            return accumulated, last_usage

        except Exception as e:
            # DISCARD THE FAILED TURN'S TAIL — before anything else, so no later
            # path can observe the half-turn. run_loop appends in place, so a turn
            # that dies has already put its assistant + tool-result rows on
            # session.messages; this used to return without touching them. Keeping
            # them is not neutral: the NEXT message rebuilds a prompt containing
            # whatever killed this one. On 2026-08-17 a bash result carrying
            # llama.cpp's per-process media marker (a curl of /props) made the
            # backend reject the prompt, the rows stayed, and every subsequent
            # message took the same 400 — unrecoverable, because the web surface
            # has no /reset. Note the deliberate asymmetry with the interrupt path
            # above, which KEEPS its tail: a user stop means "keep what you got",
            # a failure means the opposite. Only the turn's OWN rows go: a message
            # that came in while it ran (one waiting for its turn) stays, in order,
            # and its turn then reads it last (ChatSession.rollback_to/turn_rows).
            discarded = 0
            if original_len is not None:
                rollback_to = getattr(session, "rollback_to", None)
                if rollback_to is not None:
                    discarded = rollback_to(original_len)
                elif messages is not None:
                    # No session-level rollback (a bare messages-list double):
                    # still truncate, or the discard silently does not happen.
                    discarded = max(0, len(messages) - original_len)
                    del messages[original_len:]
            # FAIL LOUD (#74-adjacent follow-up): this except used to emit only a WS
            # error frame — invisible in the journal unless a client happened to
            # render it. That masked the wire-contract interface drift (a TypeError
            # from a run_loop signature change surfaced as "the turn silently
            # produced nothing") for the life of #74-on-main. Log the full traceback
            # server-side and record a silent_failure telemetry row, THEN broadcast.
            # The discard is part of that record: dropping a turn's work silently
            # would be its own version of the bug this handler exists to prevent.
            logger.exception(
                "_run_agent failed (session=%s, mode=%s, discarded=%d): %s",
                session_id, mode, discarded, e,
            )
            try:
                from prometheus.telemetry.tracker import (
                    get_telemetry_handle,
                    silent_failure_recorded,
                )
                handle = get_telemetry_handle()
                # Each failure once. A provider error already has its row from
                # the loop's envelope (agent_loop/loop_round), and this used to
                # write it again: 92 of 95 web_bridge rows were such pairs. A
                # failure nothing recorded yet (the loop's own errors, a wiring
                # TypeError) is still written here.
                if (handle is not None and hasattr(handle, "record_silent_failure")
                        and not silent_failure_recorded(e)):
                    handle.record_silent_failure(
                        "web_bridge", "_run_agent", e, context={"session_id": session_id, "mode": mode}
                    )
            except Exception:
                logger.warning("telemetry record for _run_agent failure itself failed", exc_info=True)
            # session_id lets a client render this INLINE in the right chat
            # instead of filing it in a side panel; the structured fields turn
            # "Client error '400 Bad Request'" into a cause and a next step.
            # `message` is kept as the top-level key it has always been, so
            # existing clients keep working unchanged.
            from prometheus.api.turn_errors import classify_turn_error
            detail = classify_turn_error(e)
            await self.broadcast({
                "type": "error",
                "timestamp": time.time(),
                "payload": {
                    "session_id": session_id,
                    "message": detail["message"],
                    "kind": detail["kind"],
                    "provider": detail["provider"],
                    "status": detail["status"],
                    "hint": detail["hint"],
                },
            })
            # A failed turn ends its Live Activity too (Piece 18: the final state says how it ended). It used to be
            # left showing its last update until it went stale.
            await self._end_live_activity(session_id, {"session_id": session_id, "message_id": msg_id,
                                                       "failed": True})
            if raise_on_error:
                raise
            return accumulated, last_usage
        finally:
            if _view_token is not None:
                _newest_first.TURN_VIEW.reset(_view_token)

    def _take_pending(self, session_id: str, pending: PendingTurn) -> bool:
        """Take *pending* off the session's waiting list. True when it had been counted as waiting."""
        waiting = self._pending_for(session_id)
        for i, p in enumerate(waiting):
            if p is pending:
                del waiting[i]
                return p.queued
        return False

    def _turn_view(self, session_id: str, messages: list[Any], pending: PendingTurn | None) -> Any:
        """The engine/newest_first.py view for the turn starting now on *session_id* (the turn lock is held).

        Its own message is *pending*'s, or (a turn nobody typed into the chat, an awaited or injected one) the
        person's message that ends the list, if one does. If rows landed below its own message while it waited,
        a placement is kept for the session: the model reads it after them, and so does every later turn.
        """
        from prometheus.engine import newest_first as _nf

        if pending is not None and pending.message is not None:
            own: tuple[Any, ...] = (pending.message,)
        elif messages and _nf.is_person_message(messages[-1]):
            own = (messages[-1],)
        else:
            own = ()
        present = {id(m) for m in messages}
        placements = self._placements_for(session_id)
        placements[:] = [(m, a) for m, a in placements if id(m) in present and id(a) in present]
        stops = self._stops_for(session_id)
        stops[:] = [m for m in stops if id(m) in present]
        try:
            placements.extend(_nf.placement_for(messages, own, self._hidden_messages(session_id)))
        except Exception:  # noqa: BLE001 - the order is a help, never the reason a turn fails
            logger.warning("newest_first: no placement for session=%s", session_id, exc_info=True)
        return _nf.TurnView(
            own=own,
            hidden=lambda: self._hidden_messages(session_id),
            placements=tuple(placements),
            stops=tuple(stops),
        )

    def _compaction_reporter(
        self, session_id: str, message_id: str, progress: dict[str, Any],
    ) -> Any:
        """Beacon #283: the turn's ear for its compaction pass.

        Each report becomes a session-scoped ``context_compaction`` frame
        (``stage``: start / progress / done / failed / noop), tied to the turn's
        assistant bubble by ``message_id`` and named by THIS turn's session (a
        nested run's pass, a subagent's, is shown in the chat waiting on it).
        While a pass runs the pulse says ``compacting``, not ``thinking``: a long
        chunked pass is many summarizer calls before the model call, and
        "thinking" for minutes reads as a stall.
        The SignalBus ``context_compaction*`` events are unchanged; they are the
        telemetry, this is the live view.
        """
        # The phase the pass interrupted, put back when it ends. Usually
        # "thinking" (the loop compacts just before a model call), but a nested
        # run (a subagent inside a tool call) compacts while the turn says "tool".
        before: dict[str, Any] = {"phase": None}

        async def report(stage: str, payload: dict[str, Any]) -> None:
            if stage == "start":
                before["phase"] = progress["phase"]
                progress["phase"] = "compacting"
            elif stage in ("done", "failed") and progress["phase"] == "compacting":
                progress["phase"] = before["phase"] or "thinking"
            await self.broadcast({
                "type": "context_compaction",
                "timestamp": time.time(),
                "payload": {
                    **payload,
                    # The turn's own ids: these are what the frame is scoped by.
                    "session_id": session_id,
                    "message_id": message_id,
                    "stage": stage,
                },
            })

        return report

    async def _emit_progress(
        self,
        session_id: str,
        message_id: str,
        progress: dict[str, Any],
        started_at: float,
        interval: float | None = None,
    ) -> None:
        """Pulse ``agent_progress`` every ``interval`` seconds while a turn runs.

        Started and cancelled by :meth:`_run_agent`. Samples the live
        ``progress`` dict rather than owning state, so it reports what the turn
        is ACTUALLY doing (which tool, which round, how much text so far)
        instead of a bare "still alive".

        Never raises: a broadcast failure here must not kill the turn or leave
        an unretrieved exception on a task nobody awaits.

        ``interval`` resolves from the module global at CALL time (not as a
        bound default), so the cadence stays patchable for tests.
        """
        if interval is None:
            interval = PROGRESS_INTERVAL_SECONDS
        while True:
            try:
                await asyncio.sleep(interval)
                pulse_payload = {
                    "session_id": session_id,
                    "message_id": message_id,
                    "phase": progress["phase"],
                    "tool_name": progress["tool_name"],
                    "round": progress["round"],
                    "chars": progress["chars"],
                    "tool_calls": progress["tool_calls"],
                    "elapsed_s": round(time.time() - started_at, 1),
                }
                await self.broadcast({
                    "type": "agent_progress",
                    "timestamp": time.time(),
                    "payload": pulse_payload,
                })
                # GRAFT Piece 2: the pulse is also the Live Activity update
                # source; the dispatcher throttles (Apple rate-limits
                # liveactivity pushes — the 3s cadence is for live sockets).
                dispatcher = getattr(self, "push_dispatcher", None)
                if dispatcher is not None:
                    await dispatcher.on_agent_progress(session_id, pulse_payload)
            except asyncio.CancelledError:
                raise  # normal teardown — the turn ended
            except Exception:
                logger.debug("agent_progress emit failed", exc_info=True)

    async def _end_live_activity(self, session_id: str, done_payload: dict) -> None:
        """GRAFT Piece 2: a turn's end ends its Live Activity — one final push,
        then the token row drops. Never raises; a push failure must not touch
        the turn's own completion path."""
        dispatcher = getattr(self, "push_dispatcher", None)
        if dispatcher is None:
            return
        try:
            # Which turn ended: its start, so the job watcher remembers THIS turn (push/job_activity.py). A copy:
            # the broadcast frame is unchanged.
            started = (self._turn_progress.get(session_id) or (None, None))[0]
            payload = {**done_payload, "turn_started_at": started} if started is not None else done_payload
            await dispatcher.on_chat_done(session_id, payload)
        except Exception:
            logger.debug("live activity end push failed", exc_info=True)

    async def _emit_turn_completed(self, session_id: str, summary: str) -> None:
        """Emit ``turn_completed`` for a turn that finished HERE (#346).

        Before this it was emitted in exactly one place — ``gateway/telegram.py`` — so a turn
        started from Beacon, the REST endpoint, or any WS client completed and raised nothing.
        The push dispatcher maps ``turn_completed → TURN`` and delivers it to devices with no
        live socket, which is precisely the backgrounded-phone case; with no signal it had
        nothing to deliver, and there was no error anywhere because nothing had failed. A user
        with a correctly paired phone got silence from every desktop turn.

        ``summary`` is the reply's first line. The push body prefers it over the session id
        (``_push_quiet``), so the phone can say what finished rather than which row it was.

        Never raises: a broken bus must not break the reply path — the same rule the Telegram
        emitter follows.
        """
        bus = getattr(self, "signal_bus", None)
        if bus is None:
            return
        try:
            from prometheus.sentinel.signals import ActivitySignal

            await bus.emit(ActivitySignal(
                kind="turn_completed",
                source="web",
                payload={
                    "session_id": session_id,
                    "summary": (summary or "").strip().splitlines()[0][:200] if (summary or "").strip() else "",
                    "provenance": "web",
                },
            ))
        except Exception:
            logger.debug("turn_completed emit failed", exc_info=True)

    async def _on_signal(self, signal: Any) -> None:
        """Forward a SignalBus event to all connected clients."""
        event = {
            "type": "sentinel_signal",
            "timestamp": signal.timestamp,
            "payload": {
                "kind": signal.kind,
                "payload": signal.payload,
                "source": signal.source,
            },
        }

        # Map specific signal kinds to dedicated event types
        if signal.kind == "dream_start":
            event["type"] = "dream_start"
            event["payload"] = signal.payload
        elif signal.kind == "dream_phase":
            event["type"] = "dream_phase"
            event["payload"] = signal.payload
        elif signal.kind == "dream_complete":
            event["type"] = "dream_complete"
            event["payload"] = signal.payload
        # Sprint S1 Stream 2: first-class event types for visible memory &
        # skill activity, matching the dream_* pattern so Beacon's
        # frontend can route them to dedicated UI panes (Sprint 3 polish).
        elif signal.kind == "turn_completed":
            event["type"] = "turn_completed"
            event["payload"] = signal.payload
        elif signal.kind == "skill_created":
            event["type"] = "skill_created"
            event["payload"] = signal.payload
        # Approval lifecycle push (feat/approval-push): first-class frame
        # types so Beacon routes them without parsing sentinel_signal. The
        # pending payload is ApprovalQueue.serialize_pending's dict — the
        # same shape GET /api/approvals returns.
        elif signal.kind == "approval_pending":
            event["type"] = "approval_pending"
            event["payload"] = signal.payload
            acp_conns = getattr(self, "_acp_connections", None)
            if acp_conns:
                for conn in list(acp_conns):
                    try:
                        await conn.on_approval_pending(signal.payload)
                    except Exception:
                        logger.debug("ACP approval_pending dispatch failed", exc_info=True)
        elif signal.kind == "approval_resolved":
            event["type"] = "approval_resolved"
            event["payload"] = signal.payload
            acp_conns = getattr(self, "_acp_connections", None)
            if acp_conns:
                req_id = signal.payload.get("request_id") if isinstance(signal.payload, dict) else None
                res_kind = signal.payload.get("resolution", "") if isinstance(signal.payload, dict) else ""
                if isinstance(req_id, str):
                    for conn in list(acp_conns):
                        try:
                            await conn.on_approval_resolved(req_id, str(res_kind))
                        except Exception:
                            logger.debug("ACP approval_resolved dispatch failed", exc_info=True)
        elif signal.kind == "skill_refined":
            event["type"] = "skill_refined"
            event["payload"] = signal.payload
        elif signal.kind == "memory_updated":
            event["type"] = "memory_updated"
            event["payload"] = signal.payload
        elif signal.kind == "curator_report":
            event["type"] = "curator_report"
            event["payload"] = signal.payload
        # Coding live-stream (feat/coding-livestream): per-round progression, per-tool frames,
        # the ground-truth acceptance verdict, the terminal verdict, and a non-fatal
        # stream-interruption marker. Same first-class-type pattern so Beacon's Live view routes
        # them; the payload carries session_id for client-side run scoping (these, like every
        # signal event, broadcast to all authed clients).
        #
        # The membership test reads the EMITTER's own declaration rather than a list copied to
        # here. This line used to name three kinds while livestream.py emitted five, so
        # coding_acceptance and coding_tool left as generic sentinel_signal and every Beacon gate
        # keyed on ev.type missed them — the identical defect the #494 comment below diagnoses for
        # task_completed/task_failed, sitting one screen above it the whole time. A hardcoded list
        # here can drift from its producer; CODING_FRAME_KINDS cannot.
        elif signal.kind in _coding_frame_kinds():
            event["type"] = signal.kind
            event["payload"] = signal.payload
        # The desktop action log (computer-use v1.1 PR 6), from the emitter's
        # own declaration. Each payload carries the chat session_id.
        elif signal.kind in _computer_frame_kinds():
            event["type"] = signal.kind
            event["payload"] = signal.payload
        # Background-task lifecycle (audit P9.7 / Beacon#128). The manager HAS emitted these since
        # the managed-tasks sprint (tasks/manager.py::_emit_completion), and Beacon has listened for
        # both names the whole time (main/index.ts::maybeNotifyTask gates on exactly these; the
        # Mission Control ticker branches on `type === 'task_failed'`). But without an entry here the
        # frame left as the generic `sentinel_signal` with the kind nested in `payload.kind`, so
        # Beacon's gate matched nothing and the path had NEVER fired — for any real frame, ever.
        #
        # That silence is why this needs a test rather than a comment: an empty ticker reads as "no
        # tasks running", which is a plausible state, so nothing downstream ever complained. Each
        # repo's tests passed while the feature did nothing — Beacon's could assert the handler's
        # behaviour GIVEN a task_completed frame, and ours could assert the manager emits the signal,
        # and neither could see the missing promotion between them (RECURRING §4h: verify the
        # consumed layer, not the changed one).
        #
        # Promoting here is safe for the in-process consumers, and that is worth stating because it
        # is the part that is easy to get wrong: tasks/completion_handler.py and
        # coding/livestream.py subscribe to the SignalBus BY KIND, which is upstream of this method.
        # This only renames the frame handed to WS clients, so re-engagement and the coding
        # livestream are untouched.
        elif signal.kind in ("task_completed", "task_failed"):
            event["type"] = signal.kind
            event["payload"] = signal.payload

        await self.broadcast(event)

    def _schedule_session_title(self, session_id: str, session: Any) -> None:
        """GRAFT-MOBILE-BRIDGE 7: name the session from its first exchange.

        Fire-and-forget after ``chat_done`` — the turn is already delivered, a
        title is a nicety, and every failure path inside degrades to "no
        title" (clients fall back to their first-user-message snippet).
        Generation fills ABSENCE only, so a manual rename or an earlier
        generation is never overwritten. The messages list is snapshotted so a
        concurrent next turn cannot mutate it mid-read.
        """
        try:
            from prometheus.engine import session_titles as _titles

            # Retention + GC-trap handling live in _titles.schedule — one
            # implementation shared with the Telegram gateway.
            _titles.schedule(
                self._bg_tasks,
                store=getattr(getattr(session, "lcm_engine", None),
                              "conversation_store", None),
                provider=getattr(self.loop_context, "provider", None),
                model=getattr(self.loop_context, "model", "default"),
                session_id=session_id,
                messages=getattr(session, "messages", []) or [],
            )
        except Exception:
            logger.debug("session title scheduling failed", exc_info=True)

    # GRAFT-MOBILE-BRIDGE 4: the frame types a subscribe filter applies to.
    # TURN frames only — session-scoped by construction (Piece 3 put
    # session_id on the tool frames, which is why this lands after it: without
    # that, tool frames silently escape the filter). Signal-bus frames
    # (approval_pending, sentinel_signal, dream_*) are NEVER filtered: they
    # are not session-scoped and the phone wants them all.
    _SESSION_SCOPED_TYPES = frozenset({
        "chat_message", "chat_delta", "chat_discard", "chat_done", "command_done",
        "agent_progress", "tool_call_start", "tool_call_end",
        "provider_degraded", "error", "context_compaction",
    })

    def _approval_frame_visible(self, ws: Any, event: dict[str, Any]) -> bool:
        """May this socket be told about this approval request? The one rule, shared with the stored
        feeds: ``SessionAccess.approval_visible``."""
        return self._access.approval_visible(self._scope(ws), event, self.approval_queue)

    def _wants(self, ws: Any, event: dict[str, Any]) -> bool:
        """Does this socket's subscribe filter admit this event?

        No filter (the default, and `sessions: []`) → everything, today's
        firehose. A frame outside _SESSION_SCOPED_TYPES, or one carrying no
        session_id, is always delivered."""
        # Loopback-port browser origins are excluded from all approval surfaces,
        # including live approval_pending / approval_resolved lifecycle pushes.
        if self._is_loopback_socket(ws) and event.get("type") in _APPROVAL_FRAMES:
            return False
        # Ownership comes first and is not the client's to widen: a device socket
        # receives a frame that names a session only if its device owns that session
        # (any frame type, flat or nested — see event_session_id), whatever it
        # subscribed to. The operator's socket passes unchanged.
        try:
            if not self._access.frame_visible(self._scope(ws), event):
                return False
            if (event.get("type") in _APPROVAL_FRAMES and event_session_id(event) is None
                    and not self._approval_frame_visible(ws, event)):
                return False
        except Exception:
            # Fail CLOSED, and never raise: this runs inside broadcast(), and an exception
            # here would unwind into the agent turn that emitted the frame.
            logger.warning("device scoping could not decide a frame for %s — withheld",
                           _client_label(ws), exc_info=True)
            return False
        sessions = self._ws_filters.get(ws)
        if not sessions:
            return True
        if event.get("type") not in self._SESSION_SCOPED_TYPES:
            return True
        sid = (event.get("payload") or {}).get("session_id")
        if not sid:
            return True
        return sid in sessions

    async def broadcast(self, event: dict[str, Any]) -> None:
        """Send an event to all connected clients.

        A send that raises means the frame is GONE — not retried, not queued.
        This used to swallow that with a bare ``except`` and no log at any
        level, so the daemon could drop every frame of a turn and leave no
        record anywhere. Worse than the ``agent_progress`` emitter, which at
        least logs its failures at debug (and that debug level is exactly why
        42 client disconnects produced zero visible evidence).

        WARNING, not debug, and counted: the counters are what let an operator
        answer "is this daemon losing frames?" without attaching a WebSocket
        client, which was the only way anything was established about this
        seam.

        ⚠ HONEST LIMIT — this cannot see the half-open case at the moment it
        bites. A peer that called ``terminate()`` leaves a socket the OS still
        accepts writes into, so ``send`` returns cleanly and nothing here
        fires. What closes that gap is the library's own keepalive
        (``ping_interval=20``, ``ping_timeout=20`` by default), which fails
        the connection within roughly 20-40s; every send AFTER that raises and
        is counted here. So the blind window is bounded at ~40s, or ~13
        undetected frames at the 3s progress cadence — not unbounded, but not
        zero either. See the PR body for what detecting it sooner would cost.
        """
        for observe in getattr(self, "frame_observers", ()):
            try:
                observe(event)
            except Exception:  # a raise here would roll the turn back
                logger.warning("frame observer failed on %s", event.get("type", "?"), exc_info=True)
        if not self._clients:
            return
        raw = json.dumps(event)
        # An approval card (an Extension's call, checker.build_approval_card) is the owner's, as on GET
        # /api/approvals: a scoped socket gets the frame without it.
        payload = event.get("payload")
        raw_scoped = (json.dumps({**event, "payload": {k: v for k, v in payload.items() if k != "card"}})
                      if event.get("type") == "approval_pending" and isinstance(payload, dict) and "card" in payload
                      else raw)
        dead: list[Any] = []
        # SNAPSHOT. `await ws.send(...)` below yields to the event loop, and
        # `_handler` mutates this very set on both sides of a connection's
        # life: `self._clients.add(websocket)` when one connects (line ~226)
        # and `self._clients.discard(websocket)` in its `finally` when one goes
        # away (line ~257). Either, landing mid-fan-out, made this loop raise
        #     RuntimeError: Set changed size during iteration
        # which propagated out of broadcast() into the turn. The caller catches
        # broadly, so the turn ROLLED BACK and the user got an error frame —
        # because somebody else opened a browser tab.
        #
        # A snapshot is also the right SEMANTICS, not merely a way to stop the
        # raise: the recipients of an event are the clients connected when it
        # was emitted. A client that connects halfway through a fan-out has not
        # missed anything it was owed, and one that left is not owed anything.
        for ws in tuple(self._clients):
            if not self._wants(ws, event):
                continue  # subscribed elsewhere — a skip, never a drop
            frame = raw
            if raw_scoped is not raw:
                try:
                    frame = raw if self._scope(ws).unrestricted else raw_scoped
                except Exception:                          # noqa: BLE001 - unknown scope: the narrower frame
                    frame = raw_scoped
            try:
                await ws.send(frame)
            except Exception as exc:
                dead.append(ws)
                self._frames_dropped += 1
                logger.warning(
                    "WS frame DROPPED for client %s (type=%s): %s: %s",
                    _client_label(ws), event.get("type", "?"),
                    type(exc).__name__, exc,
                )
        for ws in dead:
            self._clients.discard(ws)
            self._clients_discarded += 1
            logger.warning(
                "WS client DISCARDED after a failed send: %s (%d client(s) left)",
                _client_label(ws), len(self._clients),
            )

    def delivery_stats(self) -> dict[str, int]:
        """Monotonic since boot. Read by /api/status.

        Monotonic on purpose: a gauge that resets tells an operator nothing
        about a drop that happened ten minutes ago, and the question being
        answered is "has this daemon EVER lost frames", not "is it losing them
        this second".
        """
        return {
            "clients": len(self._clients),
            "frames_dropped": self._frames_dropped,
            "clients_discarded": self._clients_discarded,
        }

    async def _send_one(self, websocket: Any, event: dict[str, Any]) -> bool:
        """Send one event to one socket. True when it went; a socket that cannot take it is dropped."""
        try:
            await websocket.send(json.dumps(event))
        except Exception:
            self._clients.discard(websocket)
            return False
        return True

    # ── computer-use v1.1 PR 6b: the ThumbnailSink ────────────────────────
    # The runner (computer/thumbnails.ThumbnailSink) calls these. They are the
    # ONLY path a desktop screenshot takes, and that path is deliberately not
    # broadcast(): every socket is not every ELIGIBLE socket.
    #
    # Four conditions, all required, all failing closed:
    #   1. authenticated with a DEVICE token — never the global token. The
    #      global secret sits in a plain file the always-loaded bash tool can
    #      read (D15), so a model holding it must not be able to watch the
    #      screen through a socket it opened.
    #   2. that device is marked for computer use — the door's own W3 ruling,
    #      already in force for starting tasks; watching is the same grant.
    #   3. it declared `computer-thumbnails` on its subscribe frame. A client
    #      that did not would render an unknown kind's whole payload into its
    #      exportable Activity feed — a picture of a desktop in a file a
    #      person can copy off the machine.
    #   4. the device OWNS this task's session (web/session_scope.py: an owner
    #      device is the operator and owns every one), and the socket is
    #      attached to it or on the firehose. No filter is the device's own
    #      sessions, not every session; a filter is the client's list, and
    #      naming a session is not owning it.

    def _thumbnail_eligible(self, ws: Any, session_id: str) -> bool:
        if self._is_loopback_socket(ws):
            return False
        identity = self._ws_identity.get(ws)
        if identity is None or getattr(identity, "is_global", True):
            return False
        if "computer-thumbnails" not in (self._ws_caps.get(ws) or ()):
            return False
        store = self._device_store
        if store is None:
            # No device registry means no device was ever marked for computer
            # use, so there is no eligible viewer. Not an error — an answer.
            return False
        try:
            if not store.computer_allowed(identity.id):
                return False
        except Exception:  # noqa: BLE001 - fail closed on any doubt
            logger.debug("computer thumbnail eligibility check failed",
                         exc_info=True)
            return False
        # Condition 4, done here rather than through _wants: that method
        # admits any frame whose type is not in _SESSION_SCOPED_TYPES, and
        # this kind deliberately is not there (it is not a turn frame, and it
        # never goes through broadcast). Reusing it would have looked like a
        # session check while always answering True.
        try:
            if not self._access.owns(self._scope(ws), session_id):
                return False
        except Exception:  # noqa: BLE001 - fail closed on any doubt
            logger.debug("computer thumbnail ownership check failed", exc_info=True)
            return False
        sessions = self._ws_filters.get(ws)
        return not sessions or session_id in sessions

    def viewer_count(self, session_id: str) -> int:
        """How many sockets may receive this session's thumbnails.

        Asked BEFORE the runner captures, so a task nobody is watching never
        calls the driver at all — the picture exists only to be watched.
        """
        return sum(1 for ws in list(self._clients)
                   if self._thumbnail_eligible(ws, session_id))

    async def send_thumbnail(self, session_id: str,
                             frame: dict[str, Any]) -> None:
        """Send one `computer_step_thumbnail` frame to eligible sockets only.

        Direct-only by construction: this kind is outside COMPUTER_FRAME_KINDS,
        so it never reaches SignalBus, signal_events, /api/events/recent or a
        backfill. A failed send is a dropped picture, and that is the right
        cost — never a retry, never a queue, never a reason to end a task.
        """
        event = {"type": "computer_step_thumbnail", "timestamp": time.time(),
                 "payload": frame}
        # Snapshot: _clients mutates as connections come and go, and awaiting
        # a send yields to the loop (the RuntimeError broadcast() documents).
        for ws in list(self._clients):
            if not self._thumbnail_eligible(ws, session_id):
                continue
            try:
                await ws.send(json.dumps(event))
            except Exception:
                self._clients.discard(ws)
                self._ws_identity.pop(ws, None)
                self._ws_caps.pop(ws, None)
                self._frames_dropped += 1
