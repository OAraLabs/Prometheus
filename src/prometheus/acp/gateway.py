"""The ACP agent gateway: the daemon's ACP v2 endpoint on the existing WS bridge.

One connection = one paired ``acp``-platform device, authenticated by the
bridge's first-frame auth before this class ever sees the socket. The gateway
owns the ACP agent role for the methods A4-1 wires:

- ``initialize``       — v2-only negotiation (acp.negotiation, the pinned core)
- ``session/new``      — mints ``acp:<uuid>`` and claims it for THIS device
                         (SessionAccess.mint — server-generated id path)
- ``session/list``     — SessionMap.list_sessions filtered to the device's
                         owned sessions (device-scoping rule: not-yours is
                         not-there)
- ``session/resume``   — replay ordering per the pin: history updates, then
                         the ``replay_complete`` marker, then the response;
                         live updates for the session are held until the
                         marker is out
- ``session/delete``   — tombstone through SessionMap
- ``session/prompt``   — INSERTION ONLY (SessionMap.insert_prompt): the
                         response acknowledges the inserted user message per
                         the schema. NO TURN RUNS in A4-1 — turn execution,
                         streaming and cancel land in A4-2. This is stated
                         here and in the changelog, not hidden.
- ``session/cancel``   — accepted and acknowledged as a no-op: with no turns
                         there is nothing to cancel yet (A4-2 wires the real
                         cancellation). Honest, not a fake stop.

Everything else answers -32601 (method not found), including ``session/close``
and any permission method: permission routing is A4-3 and NOT built here.

Security rules enforced here (in addition to the bridge's auth):

- PLATFORM GATE: only devices whose registry platform is ``acp`` are served.
  Any other platform is refused with the named error ``acp_platform_required``
  BEFORE any session surface exists for the socket.
- LIVENESS PER REQUEST: every request re-checks the device registry. The
  revoke listener closes sockets asynchronously; a frame already in flight
  must not execute after revoke.
- OWNERSHIP BEFORE EXISTENCE: a sessionId the device does not own answers
  -32002 before any store lookup that could leak whether it exists.

Recorded decisions for A4-3 (Will's reviewer, 2026-11-26 — binding, built in
A4-3, recorded here so the gateway's shape already respects them):

- reject → deny; silence → the request stays pending in Beacon (queue
  timeout), never auto-denied; socket death → CANCEL the session's turn and
  WITHDRAW its ordinary pending requests (never deny). Critical requests are
  never denied by silence or disconnect. Turn fate on disconnect: cancelled,
  never headless.
- Before calling ApprovalQueue.approve(), the gateway ASSERTS the action's
  session is owned by the connected client — defense in depth beyond the
  notification filter.

Source: novel code for Prometheus, 2026-11-27.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Awaitable, Callable

from prometheus.acp import framing
from prometheus.acp.framing import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    FrameError,
    Notification,
    Request,
    Response,
    error_response,
    render,
)
from prometheus.acp.negotiation import negotiate
from prometheus.acp.sessions import (
    SessionMap,
    _params_error,
    is_acp_session,
    new_session_id,
    replay_complete_update,
)
from prometheus.version import package_version
from prometheus.web.session_scope import Scope, SessionAccess, scope_for

logger = logging.getLogger(__name__)

#: The named refusal for a non-``acp`` platform on /acp (Will's reviewer gate).
ACP_PLATFORM_REQUIRED = "acp_platform_required"

#: The only registry platform this gateway serves.
ACP_PLATFORM = "acp"


class AcpConnection:
    """One authenticated /acp socket. ``send`` writes one text message.

    ``devices`` returns the DeviceStore (called per request, like
    SessionAccess); ``identity`` is the DeviceIdentity the bridge's auth
    resolved; ``access`` is the SAME SessionAccess the bridge uses.
    """

    def __init__(
        self,
        *,
        identity: Any,
        devices: Callable[[], Any],
        access: SessionAccess,
        store: Any,
        send: Callable[[str], Awaitable[None]],
    ) -> None:
        self._identity = identity
        self._devices = devices
        self._access = access
        self._store = store
        self._map = SessionMap(store)
        self._send = send
        self._scope: Scope = scope_for(identity, auth_required=True)
        #: Sessions whose replay marker has not gone out yet: live updates for
        #: them are buffered here and flushed after the marker (schema rule).
        self._replaying: dict[str, list[dict[str, Any]]] = {}
        #: Connection state per the initialize contract: no session work
        #: before a successful initialize (-32600, ACP-ERROR-005/INIT-207);
        #: initialize may repeat (and a failed one be retried) until another
        #: request follows a SUCCESSFUL initialize — that repeat is -32600
        #: (ACP-INIT-211/212/213/215).
        self._initialized = False
        self._saw_other_request = False

    # -- entry points --------------------------------------------------------

    async def handle_line(self, raw: str | bytes) -> None:
        """Parse ONE wire line authoritatively and answer it. A malformed
        frame gets the JSON-RPC error the framing layer names; nothing else
        about the connection changes."""
        try:
            frame = framing.parse_frame(raw)
        except FrameError as exc:
            await self._send(render(error_response(exc.request_id, exc.code, exc.message, exc.data)))
            return
        if isinstance(frame, Request):
            await self._handle_request(frame)
        elif isinstance(frame, Notification):
            await self._handle_notification(frame)
        # A Response from the client answers an agent→client request. The
        # gateway makes none in A4-1 (permission requests are A4-3), so there
        # is nothing to correlate; ignoring it is honest.

    async def live_update(self, session_id: str, update: dict[str, Any]) -> None:
        """A live session update for this connection (A4-2's turn stream will
        call this). Held while the session's replay marker is outstanding."""
        if session_id in self._replaying:
            self._replaying[session_id].append(update)
            return
        await self._send_update(session_id, update)

    # -- requests ------------------------------------------------------------

    async def _handle_request(self, req: Request) -> None:
        # Liveness BEFORE anything: a revoked device's in-flight frame must
        # not execute (the socket close is async).
        if not self._live():
            await self._send(render(error_response(
                req.id, INTERNAL_ERROR, "device credential is no longer live")))
            return
        try:
            result = await self._dispatch(req)
        except FrameError as exc:
            await self._send(render(error_response(req.id, exc.code, exc.message, exc.data)))
            return
        except Exception:
            logger.exception("ACP gateway: %s failed", req.method)
            await self._send(render(error_response(req.id, INTERNAL_ERROR, "internal error")))
            return
        if result is not None:
            await self._send(render(Response(id=req.id, result=result)))

    async def _dispatch(self, req: Request) -> dict[str, Any] | None:
        params = req.params if req.params is not None else {}
        if req.method == "initialize":
            if self._initialized and self._saw_other_request:
                # A repeat AFTER another request following a successful
                # initialize is an invalid request; the previous
                # initialization stays in effect.
                raise FrameError(INVALID_REQUEST, "initialize repeated after another request")
            resp = negotiate(params, agent_name="prometheus", agent_version=package_version(),
                             agent_capabilities={"session": {"delete": {}}})
            self._initialized = True
            return resp.model_dump(by_alias=True, exclude_none=True)
        self._saw_other_request = True
        if req.method.startswith("_"):
            # Extensibility: an unknown _-prefixed method gets -32601 like
            # any unknown method, even before initialize (ACP-EXT-001 — the
            # not-initialized rule is for STANDARD methods, ACP-ERROR-005).
            raise FrameError(METHOD_NOT_FOUND, f"method not found: {req.method}")
        if not self._initialized:
            # A version-mismatch error does not initialize the connection:
            # session work before a successful initialize is -32600.
            raise FrameError(INVALID_REQUEST, "connection is not initialized")
        if req.method == "session/new":
            # Validate FIRST (no store write on bad params), then mint the id
            # and CLAIM it before any durable row: a scope that owns nothing
            # (NOBODY) must leave no orphan workspace row behind.
            from pydantic import ValidationError

            from prometheus.acp import types

            try:
                new_req = types.NewSessionRequest.model_validate(params)
            except ValidationError as exc:
                raise _params_error("session/new", exc) from exc
            if not os.path.isabs(new_req.cwd):
                raise FrameError(INVALID_PARAMS, "cwd must be an absolute path")
            if new_req.mcp_servers:
                raise FrameError(INVALID_PARAMS,
                                 "mcpServers: no MCP transport is supported by this agent")
            sid = new_session_id()
            if not self._access.mint(self._scope, sid):
                raise FrameError(INTERNAL_ERROR, "could not claim the new session")
            new = self._map.new_session({"cwd": new_req.cwd}, session_id=sid)
            return new.model_dump(by_alias=True, exclude_none=True)
        if req.method == "session/list":
            listed = self._map.list_sessions(params)
            owned = self._access.owned_ids(self._scope)
            if owned is not None:
                listed.sessions = [s for s in listed.sessions if s.session_id in owned]
            return listed.model_dump(by_alias=True, exclude_none=True)
        if req.method == "session/resume":
            # _resume sends the replay updates, the marker and the response
            # itself (the pin's ordering); None tells _handle_request not to
            # send a second response.
            await self._resume(req.id, params)
            return None
        if req.method == "session/delete":
            if isinstance(params, dict) and isinstance(params.get("sessionId"), str):
                sid = params["sessionId"]
                if self._access.owns(self._scope, sid):
                    return self._map.delete_session(params).model_dump(by_alias=True, exclude_none=True)
                if not is_acp_session(sid) or not self._access.exists(sid):
                    # Off-namespace or never-existent: delete succeeds
                    # silently (the SHOULD, TCK ACP-DELETE-002) — success
                    # confirms nothing. An EXISTING foreign session still
                    # gets -32002: success there would confirm existence.
                    from prometheus.acp import types

                    return types.DeleteSessionResponse().model_dump(by_alias=True, exclude_none=True)
                raise FrameError(-32002, f"session not found: {sid}", data={"sessionId": sid})
            return self._map.delete_session(params).model_dump(by_alias=True, exclude_none=True)
        if req.method == "session/prompt":
            self._owned_or_404(params)
            # INSERTION ONLY — no turn execution in A4-1 (see module docstring).
            ins = self._map.insert_prompt(params)
            return {"messageId": ins.message_id}
        raise FrameError(METHOD_NOT_FOUND, f"method not found: {req.method}")

    async def _resume(self, request_id: framing.RequestId, params: dict[str, Any]) -> None:
        """Replay per the pin: history updates → replay_complete → response.
        The response is sent here (None tells _handle_request not to send one)."""
        self._owned_or_404(params)
        sid = params.get("sessionId")
        resp, replay = self._map.resume_session(params)
        assert isinstance(sid, str)  # resume_session validated it
        replaying = bool(params.get("replayFrom") is not None)
        if replaying:
            self._replaying.setdefault(sid, [])
        try:
            for update in replay:
                await self._send_update(sid, update)
            if replaying:
                await self._send_update(sid, replay_complete_update())
        finally:
            buffered = self._replaying.pop(sid, [])
        await self._send(render(Response(id=request_id,
                                         result=resp.model_dump(by_alias=True, exclude_none=True))))
        for update in buffered:
            await self._send_update(sid, update)

    async def _handle_notification(self, note: Notification) -> None:
        if not self._live():
            return
        if note.method == "session/cancel":
            # A4-1 runs no turns, so there is nothing to cancel. Accepted,
            # no-op, honest (real cancellation lands with A4-2's turn tasks).
            return
        logger.debug("ACP gateway: ignoring notification %s", note.method)

    # -- guards --------------------------------------------------------------

    def _live(self) -> bool:
        """The registry still has this device, unrevoked. Checked per request."""
        device_id = getattr(self._identity, "id", None)
        if not device_id:
            return False
        store = self._devices()
        if store is None:
            return False
        return any(d.id == device_id and d.revoked_at is None for d in store.list_devices())

    def _owned_or_404(self, params: dict[str, Any]) -> None:
        """Ownership BEFORE any existence-leaking lookup: a session this
        device does not own is -32002 whether or not it exists. A non-``acp:``
        id is -32002 too — this surface only knows its own namespace."""
        sid = params.get("sessionId")
        if not isinstance(sid, str) or not sid:
            raise FrameError(INVALID_PARAMS, "sessionId is required")
        if not is_acp_session(sid) or not self._access.owns(self._scope, sid):
            raise FrameError(-32002, f"session not found: {sid}", data={"sessionId": sid})

    async def _send_update(self, session_id: str, update: dict[str, Any]) -> None:
        await self._send(render(Notification(
            method="session/update",
            params={"sessionId": session_id, "update": update},
        )))


def platform_allowed(identity: Any) -> bool:
    """The /acp platform gate: ONLY registry platform ``acp``. The global
    token and owner devices are refused too — an ACP client is a scoped
    device with its own credential (D14), never the operator's."""
    return getattr(identity, "platform", None) == ACP_PLATFORM