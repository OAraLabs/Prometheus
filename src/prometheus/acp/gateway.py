"""The ACP agent gateway: the daemon's ACP v2 endpoint on the existing WS bridge.

One connection = one paired ``acp``-platform device, authenticated by the
bridge's first-frame auth before this class ever sees the socket. The gateway
owns the ACP agent role across A4-1, A4-2, and A4-3:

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
- ``session/prompt``   — durable idempotent insertion (SessionMap.insert_prompt)
                         followed by per-session FIFO turn execution when a
                         ``turn_runner`` is wired (A4-2). Streams
                         ``state_update``, ``agent_message_chunk``,
                         ``tool_call_update``, and ``usage_update`` updates.
- ``session/cancel``   — cancels the active turn and clears queued prompts for
                         an owned session, withdrawing ordinary pending
                         approvals (A4-2).
- ``session/request_permission`` (agent → client, A4-3) — routes pending
                         ``ApprovalQueue`` requests for owned sessions to the
                         connected ACP client per D13 and §5:
                         - ordinary actions offer ``allow_once`` + ``reject_once``
                           only (never ``allow_always``; once-only, no grants);
                         - critical actions offer reject-only and stay pending
                           for a paired Beacon device;
                         - reject → ``queue.deny``; silence (timeout) or
                           cancelled outcome → request stays pending in Beacon;
                         - socket disconnect → cancels active turns (never
                           headless) and WITHDRAWS ordinary pending requests
                           (never denies; critical requests never denied);
                         - defense-in-depth ownership assertion before
                           ``ApprovalQueue.approve()``.

Security rules enforced here (in addition to the bridge's auth):

- PLATFORM GATE: only devices whose registry platform is ``acp`` are served.
  Any other platform is refused with the named error ``acp_platform_required``
  BEFORE any session surface exists for the socket.
- LIVENESS PER REQUEST: every request (and every permission approval answer)
  re-checks the device registry. The revoke listener closes sockets
  asynchronously; a frame already in flight must not execute after revoke.
- OWNERSHIP BEFORE EXISTENCE: a sessionId the device does not own answers
  -32002 before any store lookup that could leak whether it exists.

Source: novel code for Prometheus, 2026-11-27 (A4-1); extended 2026-12-05 (A4-2/A4-3).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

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

#: Default time (seconds) the gateway waits for an ACP client to answer a
#: ``session/request_permission`` prompt before giving up on the client and
#: leaving the request pending in Beacon. Silence is NEVER a denial.
DEFAULT_PERMISSION_WAIT_SECONDS = 60.0


def _infer_tool_kind(tool_name: str) -> str:
    """Best-effort ACP v2 tool kind from a Prometheus tool name."""
    low = (tool_name or "").lower()
    if any(k in low for k in ("read", "cat", "view", "list", "glob")):
        return "read"
    if any(k in low for k in ("write", "edit", "replace", "patch")):
        return "edit"
    if any(k in low for k in ("delete", "remove", "rm")):
        return "delete"
    if any(k in low for k in ("move", "rename")):
        return "move"
    if any(k in low for k in ("grep", "search", "find")):
        return "search"
    if any(k in low for k in ("bash", "shell", "exec", "run", "code_run")):
        return "execute"
    if any(k in low for k in ("fetch", "web", "http", "curl")):
        return "fetch"
    return "other"


def _map_stop_reason(raw: str | None) -> str:
    """Map Prometheus loop stop_reason values to ACP v2 idle stopReason literals."""
    if not raw:
        return "end_turn"
    low = str(raw).strip().lower()
    if low in ("end_turn", "stop", "complete", "completed"):
        return "end_turn"
    if low in ("max_tokens", "output_limit", "context_limit", "context_preflight"):
        return "max_tokens"
    if low in ("max_iterations", "max_turn_requests", "iteration_cap", "max_rounds"):
        return "max_turn_requests"
    if low in ("refusal", "refused"):
        return "refusal"
    if low in ("cancelled", "canceled", "interrupted", "paused"):
        return "cancelled"
    return "end_turn"


def _extract_usage_fields(usage: Any) -> tuple[int, int, int] | None:
    """Extract ``(input_tokens, output_tokens, total_tokens)`` from a UsageSnapshot or dict."""
    if usage is None:
        return None
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
    else:
        inp = int(getattr(usage, "input_tokens", 0) or 0)
        out = int(getattr(usage, "output_tokens", 0) or 0)
        tot = int(getattr(usage, "total_tokens", 0) or (inp + out))
    if inp <= 0 and out <= 0 and tot <= 0:
        return None
    return inp, out, max(tot, inp + out)


def _final_text_from_complete(event: Any) -> str:
    message = getattr(event, "message", None)
    text = getattr(message, "text", "") if message is not None else ""
    return text if isinstance(text, str) else ""


class AcpConnection:
    """One authenticated /acp socket. ``send`` writes one text message.

    ``devices`` returns the DeviceStore (called per request, like
    SessionAccess); ``identity`` is the DeviceIdentity the bridge's auth
    resolved; ``access`` is the SAME SessionAccess the bridge uses.

    Optional A4-2/A4-3 dependencies:
    - ``turn_runner``: ``(session_id, prompt_text) -> AsyncIterator`` yielding
      ``(event, usage)`` tuples (matching ``run_loop``) or bare ``StreamEvent``s.
      When ``None``, ``session/prompt`` performs durable insertion only (A4-1).
    - ``approval_queue``: live ``ApprovalQueue`` / ``CompositeApprovalQueue``.
    - ``context_window_size``: optional callable returning the active model's
      context window token limit for ``usage_update`` notifications.
    - ``permission_timeout_seconds``: how long to wait for the ACP client to
      answer ``session/request_permission`` before leaving it pending in Beacon.
    """

    def __init__(
        self,
        *,
        identity: Any,
        devices: Callable[[], Any],
        access: SessionAccess,
        store: Any,
        send: Callable[[str], Awaitable[None]],
        turn_runner: Callable[[str, str], AsyncIterator[Any]] | None = None,
        approval_queue: Any | None = None,
        context_window_size: Callable[[], int] | None = None,
        permission_timeout_seconds: float = DEFAULT_PERMISSION_WAIT_SECONDS,
        security_config: dict[str, Any] | None = None,
    ) -> None:
        self._identity = identity
        self._devices = devices
        self._access = access
        self._store = store
        self._map = SessionMap(store, security_config=security_config)
        self._send = send
        self._turn_runner = turn_runner
        self._approval_queue = approval_queue
        self._context_window_size = context_window_size
        self._permission_timeout_seconds = max(0.05, float(permission_timeout_seconds))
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
        #: A4-2 per-session FIFO queues and active turn / worker tasks.
        self._pending_prompts: dict[str, deque[tuple[str, str]]] = {}
        self._session_workers: dict[str, asyncio.Task[None]] = {}
        self._active_turns: dict[str, asyncio.Task[None]] = {}
        #: A4-3 outbound agent → client permission RPC correlation.
        self._pending_perm_rpcs: dict[framing.RequestId, asyncio.Future[Response]] = {}
        self._active_perm_tasks: dict[str, asyncio.Task[None]] = {}
        self._perm_sessions: dict[str, str] = {}
        #: Sessions created, resumed, prompted, or prompted-for-permission on
        #: THIS socket so multi-window disconnect only withdraws approvals for
        #: sessions this socket actually touched.
        self._touched_sessions: set[str] = set()
        self._closing = False
        self._unregister_pause: Callable[[], None] | None = None
        if self._turn_runner is not None:
            from prometheus.engine import pause

            self._unregister_pause = pause.register_on_pause(self._on_pause_everything)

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
        elif isinstance(frame, Response):
            self._handle_response(frame)

    async def live_update(self, session_id: str, update: dict[str, Any]) -> None:
        """A live session update for this connection. Held while the session's
        replay marker is outstanding."""
        if self._closing:
            return
        if session_id in self._replaying:
            self._replaying[session_id].append(update)
            return
        await self._send_update(session_id, update)

    async def close(self) -> None:
        """Tear down the connection on socket death (binding §5(c)):

        - Cancel all running turns and discard queued prompts (turn fate on
          disconnect: cancelled, never headless).
        - Cancel all outstanding agent → client permission RPC waiters.
        - WITHDRAW (never deny) all ordinary pending approvals for sessions
          owned by this connection. Critical requests are never denied.
        """
        if self._closing:
            return
        self._closing = True
        if self._unregister_pause is not None:
            try:
                self._unregister_pause()
            except Exception:
                pass
            self._unregister_pause = None

        # Clear queued prompts so no new turn can start during teardown.
        self._pending_prompts.clear()

        # Cancel active turns, session workers, and permission RPC tasks.
        tasks: list[asyncio.Task[Any]] = []
        for task in list(self._active_turns.values()):
            if not task.done():
                task.cancel()
            tasks.append(task)
        for task in list(self._session_workers.values()):
            if not task.done():
                task.cancel()
            tasks.append(task)
        for task in list(self._active_perm_tasks.values()):
            if not task.done():
                task.cancel()
            tasks.append(task)
        for fut in list(self._pending_perm_rpcs.values()):
            if not fut.done():
                fut.cancel()
        self._pending_perm_rpcs.clear()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self._active_turns.clear()
        self._session_workers.clear()
        self._active_perm_tasks.clear()
        self._perm_sessions.clear()

        # Withdraw ordinary pending approvals belonging to sessions touched on
        # this socket (never deny; leave critical requests untouched for Beacon
        # and leave another editor window's untouched sessions alone).
        touched = set(self._touched_sessions)
        if touched:
            await self._withdraw_owned_ordinary_pending(
                why="acp client disconnected",
                sessions=touched,
            )

    async def _on_pause_everything(self) -> None:
        """Pause Everything callback: drain queued prompts, cancel active turns,
        and withdraw ordinary pending approvals for sessions on this socket."""
        if self._closing:
            return
        self._pending_prompts.clear()
        to_wait: list[asyncio.Task[Any]] = []
        for sid in list(self._active_turns.keys()):
            task = self._active_turns.pop(sid, None)
            if task is not None and not task.done():
                task.cancel()
                to_wait.append(task)
        for sid in list(self._session_workers.keys()):
            worker = self._session_workers.pop(sid, None)
            if worker is not None and not worker.done():
                worker.cancel()
                to_wait.append(worker)
        if to_wait:
            await asyncio.gather(*to_wait, return_exceptions=True)
        touched = set(self._touched_sessions)
        if touched:
            await self._withdraw_owned_ordinary_pending(
                why="daemon paused",
                sessions=touched,
            )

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
        if self._initialized:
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
            # Validate cwd through context/workspace.validate_workspace_path
            # BEFORE minting ownership so a refused cwd leaves zero orphan rows.
            self._map.validate_cwd(new_req.cwd)
            if new_req.mcp_servers:
                raise FrameError(INVALID_PARAMS,
                                 "mcpServers: no MCP transport is supported by this agent")
            sid = new_session_id()
            if not self._access.mint(self._scope, sid):
                raise FrameError(INTERNAL_ERROR, "could not claim the new session")
            new = self._map.new_session({"cwd": new_req.cwd}, session_id=sid)
            self._touched_sessions.add(sid)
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
            # Ownership BEFORE existence: never branch on SessionAccess.exists()
            # for unowned ids — returning {} for nonexistent and -32002 for
            # foreign sessions would be an existence oracle. Every unowned id
            # (foreign, nonexistent, or off-namespace) gets the exact same
            # -32002 without touching the store.
            self._owned_or_404(params)
            sid = params["sessionId"]
            await self._cancel_session(sid, why="acp session deleted")
            self._touched_sessions.discard(sid)
            return self._map.delete_session(params).model_dump(by_alias=True, exclude_none=True)
        if req.method == "session/prompt":
            self._owned_or_404(params)
            from prometheus.engine import pause

            # Refuse BEFORE durable insert so a paused daemon neither mutates
            # LCM history nor poisons the client's idempotencyKey.
            if pause.current() is not None:
                raise FrameError(INTERNAL_ERROR, "daemon is paused; resume before running turns")
            ins = self._map.insert_prompt(params)
            self._touched_sessions.add(ins.session_id)
            if self._turn_runner is not None and not ins.duplicate and not self._closing:
                self._enqueue_turn(ins.session_id, ins.text, ins.message_id)
            return {"messageId": ins.message_id}
        raise FrameError(METHOD_NOT_FOUND, f"method not found: {req.method}")

    async def _resume(self, request_id: framing.RequestId, params: dict[str, Any]) -> None:
        """Replay per the pin: history updates → replay_complete → response.
        The response is sent here (None tells _handle_request not to send one)."""
        self._owned_or_404(params)
        sid = params.get("sessionId")
        resp, replay = self._map.resume_session(params)
        assert isinstance(sid, str)  # resume_session validated it
        self._touched_sessions.add(sid)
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
            params = note.params if isinstance(note.params, dict) else {}
            sid = params.get("sessionId")
            if isinstance(sid, str) and is_acp_session(sid) and self._access.owns(self._scope, sid):
                await self._cancel_session(sid, why="acp session cancelled")
            return
        logger.debug("ACP gateway: ignoring notification %s", note.method)

    def _handle_response(self, resp: Response) -> None:
        """Resolve an outbound agent → client RPC (e.g. session/request_permission)."""
        if resp.id is None:
            return
        fut = self._pending_perm_rpcs.pop(resp.id, None)
        if fut is not None and not fut.done():
            fut.set_result(resp)

    # -- A4-2: per-session FIFO turn execution & cancel ----------------------

    def _enqueue_turn(self, session_id: str, prompt_text: str, user_message_id: str) -> None:
        queue = self._pending_prompts.setdefault(session_id, deque())
        queue.append((prompt_text, user_message_id))
        worker = self._session_workers.get(session_id)
        if worker is None or worker.done():
            self._session_workers[session_id] = asyncio.create_task(
                self._session_worker(session_id),
                name=f"acp-worker-{session_id}",
            )

    async def _session_worker(self, session_id: str) -> None:
        try:
            while not self._closing:
                queue = self._pending_prompts.get(session_id)
                if not queue:
                    return
                prompt_text, _user_msg_id = queue.popleft()
                if not self._live():
                    return
                turn_task = asyncio.create_task(
                    self._run_single_turn(session_id, prompt_text),
                    name=f"acp-turn-{session_id}",
                )
                self._active_turns[session_id] = turn_task
                try:
                    await turn_task
                except asyncio.CancelledError:
                    # _cancel_session / _on_pause_everything / close() already
                    # drained pre-cancel queued prompts before cancelling this
                    # worker. Do NOT pop _pending_prompts[session_id] here, so
                    # a new session/prompt queued after cancel is never lost.
                    return
                finally:
                    if self._active_turns.get(session_id) is turn_task:
                        self._active_turns.pop(session_id, None)
        finally:
            current = asyncio.current_task()
            if self._session_workers.get(session_id) is current:
                self._session_workers.pop(session_id, None)
                if not self._pending_prompts.get(session_id):
                    self._pending_prompts.pop(session_id, None)

    async def _run_single_turn(self, session_id: str, prompt_text: str) -> None:
        assert self._turn_runner is not None
        from prometheus.engine import pause

        # Register BEFORE checking pause.current() and BEFORE any await so
        # pause_everything() cannot miss this task in the window between check
        # and registration.
        tracked_task = pause.track_current_task_as_turn()
        try:
            if pause.current() is not None:
                self._pending_prompts.pop(session_id, None)
                await self._withdraw_owned_ordinary_pending(
                    why="daemon paused",
                    session_id=session_id,
                )
                await self.live_update(session_id, {
                    "sessionUpdate": "state_update",
                    "state": "idle",
                    "stopReason": "error",
                    "error": {
                        "code": INTERNAL_ERROR,
                        "message": "daemon is paused; resume before running turns",
                    },
                })
                return

            msg_id = f"acp-msg-{uuid.uuid4().hex[:12]}"
            accumulated = ""
            round_start = 0
            stop_reason = "end_turn"
            last_usage: Any = None
            seen_tool_calls: dict[str, str] = {}

            await self.live_update(session_id, {
                "sessionUpdate": "state_update",
                "state": "running",
            })

            async for item in self._turn_runner(session_id, prompt_text):
                if isinstance(item, tuple) and len(item) == 2:
                    event, usage = item
                else:
                    event, usage = item, getattr(item, "usage", None)
                if usage is not None:
                    last_usage = usage

                etype = type(event).__name__
                if etype == "AssistantTextDelta":
                    text = getattr(event, "text", "")
                    if text:
                        accumulated += text
                        await self.live_update(session_id, {
                            "sessionUpdate": "agent_message_chunk",
                            "messageId": msg_id,
                            "content": {"type": "text", "text": text},
                        })
                elif etype == "ToolExecutionStarted":
                    tool_name = str(getattr(event, "tool_name", "") or "tool")
                    call_id = str(getattr(event, "tool_use_id", "") or f"tc-{uuid.uuid4().hex[:8]}")
                    seen_tool_calls[tool_name] = call_id
                    update: dict[str, Any] = {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": call_id,
                        "name": tool_name,
                        "title": tool_name,
                        "kind": _infer_tool_kind(tool_name),
                        "status": "in_progress",
                    }
                    raw_in = getattr(event, "tool_input", None)
                    if raw_in is not None:
                        update["rawInput"] = raw_in
                    await self.live_update(session_id, update)
                elif etype == "ToolExecutionCompleted":
                    tool_name = str(getattr(event, "tool_name", "") or "tool")
                    call_id = str(
                        getattr(event, "tool_use_id", "")
                        or seen_tool_calls.get(tool_name)
                        or f"tc-{uuid.uuid4().hex[:8]}"
                    )
                    is_error = bool(getattr(event, "is_error", False))
                    output = getattr(event, "output", "")
                    await self.live_update(session_id, {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": call_id,
                        "name": tool_name,
                        "status": "failed" if is_error else "completed",
                        "rawOutput": output,
                    })
                elif etype == "RoundDiscarded":
                    accumulated = accumulated[:round_start]
                elif etype == "AssistantTurnComplete":
                    final_text = _final_text_from_complete(event)
                    streamed = accumulated[round_start:]
                    rest = ""
                    if final_text and not streamed:
                        rest = final_text
                    elif final_text and final_text.startswith(streamed) and len(final_text) > len(streamed):
                        rest = final_text[len(streamed):]
                    if rest:
                        accumulated += rest
                        await self.live_update(session_id, {
                            "sessionUpdate": "agent_message_chunk",
                            "messageId": msg_id,
                            "content": {"type": "text", "text": rest},
                        })
                    round_start = len(accumulated)
                    stop_reason = _map_stop_reason(getattr(event, "stop_reason", None))
                    ev_usage = getattr(event, "usage", None) or last_usage
                    if ev_usage is not None:
                        last_usage = ev_usage
                        extracted = _extract_usage_fields(ev_usage)
                        if extracted is not None:
                            inp, _out, tot = extracted
                            used = inp if inp > 0 else tot
                            size = self._context_window_size() if self._context_window_size else 0
                            if size < used:
                                size = used
                            await self.live_update(session_id, {
                                "sessionUpdate": "usage_update",
                                "used": used,
                                "size": size,
                            })

            idle_update: dict[str, Any] = {
                "sessionUpdate": "state_update",
                "state": "idle",
                "stopReason": stop_reason,
            }
            extracted = _extract_usage_fields(last_usage)
            if extracted is not None:
                inp, out, tot = extracted
                idle_update["usage"] = {
                    "inputTokens": inp,
                    "outputTokens": out,
                    "totalTokens": tot,
                }
            await self.live_update(session_id, idle_update)
        except asyncio.CancelledError:
            await self._withdraw_owned_ordinary_pending(
                why="acp session cancelled",
                session_id=session_id,
            )
            if not self._closing:
                try:
                    await self.live_update(session_id, {
                        "sessionUpdate": "state_update",
                        "state": "idle",
                        "stopReason": "cancelled",
                    })
                except Exception:
                    pass
            raise
        except Exception:
            logger.exception("ACP gateway: turn failed for %s", session_id)
            await self._withdraw_owned_ordinary_pending(
                why="acp turn failed",
                session_id=session_id,
            )
            if not self._closing:
                try:
                    await self.live_update(session_id, {
                        "sessionUpdate": "state_update",
                        "state": "idle",
                        "stopReason": "error",
                        "error": {"code": INTERNAL_ERROR, "message": "internal error"},
                    })
                except Exception:
                    pass
        finally:
            if tracked_task is not None:
                pause.untrack(tracked_task)

    async def _cancel_session(self, session_id: str, *, why: str) -> None:
        """Cancel any active turn/worker for *session_id* and await full
        teardown before returning, so neither ``session/delete`` (LCM tombstone)
        nor an immediate follow-up ``session/prompt`` can race with cleanup."""
        self._pending_prompts.pop(session_id, None)
        to_wait: list[asyncio.Task[Any]] = []
        turn_task = self._active_turns.pop(session_id, None)
        if turn_task is not None and not turn_task.done():
            turn_task.cancel()
            to_wait.append(turn_task)
        worker = self._session_workers.pop(session_id, None)
        if worker is not None and not worker.done():
            worker.cancel()
            to_wait.append(worker)
        if to_wait:
            await asyncio.gather(*to_wait, return_exceptions=True)
        await self._withdraw_owned_ordinary_pending(why=why, session_id=session_id)

    # -- A4-3: approval routing & disconnect withdrawal ----------------------

    async def on_approval_pending(self, action_or_payload: Any) -> None:
        """Route a pending ``ApprovalQueue`` action to this ACP client if it
        belongs to a session owned by this connection."""
        if (
            self._closing
            or not self._initialized
            or self._approval_queue is None
            or not self._live()
        ):
            return
        action = self._resolve_pending_action(action_or_payload)
        if action is None:
            return
        sid = getattr(action, "session_id", None)
        if not isinstance(sid, str) or not is_acp_session(sid):
            return
        if not self._access.owns(self._scope, sid):
            return
        req_id = getattr(action, "request_id", None)
        if not isinstance(req_id, str) or req_id in self._active_perm_tasks:
            return

        self._touched_sessions.add(sid)
        self._perm_sessions[req_id] = sid
        task = asyncio.create_task(
            self._request_permission(action, sid),
            name=f"acp-perm-{req_id}",
        )
        self._active_perm_tasks[req_id] = task

    async def on_approval_resolved(self, request_id: str, resolution: str = "") -> None:
        """Stop waiting on an ACP permission prompt once the request resolves
        elsewhere (e.g., approved/denied in Beacon, expired, or withdrawn)."""
        task = self._active_perm_tasks.pop(request_id, None)
        sid = self._perm_sessions.pop(request_id, None)
        current = asyncio.current_task()
        if task is not None and task is not current and not task.done():
            task.cancel()
        turn_task = self._active_turns.get(sid) if sid is not None else None
        if (
            not self._closing
            and resolution in ("approved", "denied")
            and sid is not None
            and turn_task is not None
            and not turn_task.done()
            and not turn_task.cancelling()
        ):
            try:
                await self.live_update(sid, {
                    "sessionUpdate": "state_update",
                    "state": "running",
                })
            except Exception:
                pass

    def _resolve_pending_action(self, action_or_payload: Any) -> Any | None:
        if action_or_payload is None:
            return None
        if isinstance(action_or_payload, dict):
            req_id = action_or_payload.get("request_id")
            if not isinstance(req_id, str):
                return None
            pending = getattr(self._approval_queue, "pending", None)
            return pending.get(req_id) if isinstance(pending, dict) else None
        return action_or_payload

    async def _request_permission(self, action: Any, session_id: str) -> None:
        from pydantic import ValidationError

        from prometheus.acp import types
        from prometheus.permissions.approver import acp_client
        from prometheus.permissions.critical import is_critical

        req_id = str(action.request_id)
        critical = bool(is_critical(action))
        options: list[dict[str, Any]]
        if critical:
            # D13 / §5: critical requests are offered with reject-only options
            # and stay pending for a person in Beacon.
            options = [
                {
                    "optionId": "reject_once",
                    "name": "Reject (critical — approve in Beacon)",
                    "kind": "reject_once",
                },
            ]
        else:
            # D13: ordinary ACP approvals are ONCE ONLY — never offer allow_always.
            options = [
                {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
            ]

        tool_name = str(getattr(action, "tool_name", "") or "action")
        description = str(getattr(action, "description", "") or "")
        params: dict[str, Any] = {
            "sessionId": session_id,
            "title": f"Allow {tool_name}?",
            "description": description or f"Approve {tool_name} once",
            "options": options,
            "subject": {
                "type": "tool_call",
                "toolCall": {
                    "toolCallId": req_id,
                    "name": tool_name,
                    "title": tool_name,
                    "kind": _infer_tool_kind(tool_name),
                    "status": "paused",
                    "rawInput": getattr(action, "arguments", None),
                },
            },
        }

        rpc_id = f"perm-{req_id}-{uuid.uuid4().hex[:6]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Response] = loop.create_future()
        self._pending_perm_rpcs[rpc_id] = fut

        try:
            await self.live_update(session_id, {
                "sessionUpdate": "state_update",
                "state": "requires_action",
            })
            await self._send(render(Request(
                id=rpc_id,
                method="session/request_permission",
                params=params,
            )))
            resp = await asyncio.wait_for(fut, timeout=self._permission_timeout_seconds)
        except asyncio.TimeoutError:
            # §5(c): Client silent while socket is alive → stop waiting on the
            # client and leave the request PENDING in Beacon (keep _perm_sessions
            # mapped so when Beacon resolves it, on_approval_resolved restores
            # state="running"). Silence is never a denial.
            logger.info("ACP client silent on permission %s; leaving pending in Beacon", req_id)
            return
        except asyncio.CancelledError:
            return
        except Exception:
            self._perm_sessions.pop(req_id, None)
            logger.debug("ACP permission prompt %s failed to send", req_id, exc_info=True)
            return
        finally:
            self._pending_perm_rpcs.pop(rpc_id, None)
            self._active_perm_tasks.pop(req_id, None)

        if resp.error is not None or not isinstance(resp.result, dict):
            return
        try:
            parsed = types.RequestPermissionResponse.model_validate(resp.result)
        except ValidationError:
            logger.warning("ACP client returned malformed permission response for %s", req_id)
            return

        outcome = parsed.outcome
        outcome_kind = getattr(outcome, "outcome", None)
        if outcome_kind != "selected":
            # Cancelled or unrecognized outcome → leave pending in Beacon (never deny).
            return

        # Re-check liveness before acting on the client's decision.
        if not self._live() or self._approval_queue is None:
            return

        live_action = self._resolve_pending_action({"request_id": req_id})
        if live_action is None:
            return  # Already resolved (e.g., answered in Beacon).

        # §5(d) Defense-in-depth ownership assert BEFORE calling approve/deny.
        live_sid = getattr(live_action, "session_id", None)
        if not isinstance(live_sid, str) or not is_acp_session(live_sid) or not self._access.owns(self._scope, live_sid):
            logger.warning(
                "ACP gateway refused permission answer for %s: session %r not owned by device %s",
                req_id, live_sid, getattr(self._identity, "id", None),
            )
            return

        option_id = str(getattr(outcome, "option_id", "") or "")
        by = acp_client(
            str(getattr(self._identity, "id", "") or ""),
            str(getattr(self._identity, "name", "") or ""),
        )

        if option_id == "allow_once":
            # D13: defense-in-depth critical guard in the gateway (ApprovalQueue
            # also enforces this unconditionally for by.kind == ACP).
            if is_critical(live_action):
                logger.warning(
                    "ACP client attempted to approve critical request %s; leaving pending for Beacon",
                    req_id,
                )
                return
            # Once-only, zero grants. ApprovalQueue.approve remains the ONE
            # enforcement site that refuses critical requests and lasting scopes.
            await self._approval_queue.approve(req_id, by=by, scope="once")
        elif option_id == "reject_once" or option_id.startswith("reject"):
            await self._approval_queue.deny(req_id, by=by)
        else:
            logger.warning("ACP client selected unknown permission option %r for %s", option_id, req_id)

    async def _withdraw_owned_ordinary_pending(
        self,
        *,
        why: str,
        session_id: str | None = None,
        sessions: set[str] | None = None,
    ) -> list[str]:
        """Withdraw ordinary pending approvals for owned sessions (never deny;
        critical requests are NEVER denied or withdrawn by disconnect)."""
        queue = self._approval_queue
        if queue is None:
            return []
        from prometheus.permissions.critical import is_critical

        pending = getattr(queue, "pending", None)
        if not isinstance(pending, dict):
            return []
        withdraw_fn = getattr(queue, "withdraw", None)
        if not callable(withdraw_fn):
            return []

        withdrawn: list[str] = []
        for req_id, action in list(pending.items()):
            sid = getattr(action, "session_id", None)
            if not isinstance(sid, str) or not is_acp_session(sid):
                continue
            if session_id is not None and sid != session_id:
                continue
            if sessions is not None and sid not in sessions:
                continue
            if not self._access.owns(self._scope, sid):
                continue
            if is_critical(action):
                # §5(c): critical requests are never denied or dropped by
                # ACP silence or disconnect.
                continue
            if await withdraw_fn(req_id, why=why):
                withdrawn.append(req_id)
        return withdrawn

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
    """The /acp platform gate: ONLY registry platform ``acp`` (and never an
    operator/owner identity). The global token and owner devices are refused
    too — an ACP client is a scoped device with its own credential (D14),
    never the operator's."""
    return (
        getattr(identity, "platform", None) == ACP_PLATFORM
        and not getattr(identity, "is_operator", False)
    )
