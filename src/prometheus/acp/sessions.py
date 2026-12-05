"""The mapping between ACP sessions and Prometheus sessions.

An ACP sessionId is opaque to the client. Prometheus session ids are
``<surface>:<uuid>`` (engine/session.py); an ACP session maps to one of those
under the ``acp:`` surface, so its rows, titles and tombstones live in the same
LCM store as every other conversation and NOTHING internal changes shape.

The map is durable-by-construction: the ACP sessionId IS the Prometheus
session id (``acp:<uuid>``), so a daemon restart needs no mapping table — the
store already remembers the session. ``session/resume`` rehydrates through the
same ``SessionManager.rehydrate_if_cold`` path every surface uses.

What this module owns:
- new/list/resume/delete bookkeeping against the store (titles, tombstones);
- prompt idempotency: (sessionId, idempotencyKey) -> the message it inserted,
  durable in the store's ``message_client_ids`` side table (the same mechanism
  the REST send path uses — one dedup vocabulary, not two);
- replay: history pages from the store, ending with the schema's
  ``ReplayComplete`` marker, live updates held while a replay runs.

What it deliberately does NOT own: running turns, permissions, tool gating.
Those stay in the bridge and the gate; wiring an ACP prompt to a turn is later
work, blocked on the undecided approval rule. This core is the shared vocabulary
both directions will use.

Source: novel code for Prometheus, 2026-11-25.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from prometheus.acp import types
from prometheus.acp.framing import INVALID_PARAMS, FrameError

#: The surface prefix for ACP sessions. Same ``<surface>:<id>`` grammar the
#: gateway ids use, so list_sessions, tombstones and scoping all just work.
SURFACE = "acp"

#: Schema IdempotencyKey: opaque, 1..255 chars, session-scoped. The claim is
#: stored WITH the "acp-key:" prefix; the store's writer guard caps the stored
#: claim at CLIENT_ID_STORAGE_MAX = 263 (memory/lcm_conversation_store, D15 —
#: a plain TEXT column, the guard IS the migration), so the full 255-char
#: schema key round-trips: 255 + 8 = 263. A longer key is refused by name at
#: the edge — never truncated (truncation would merge distinct submissions),
#: and never accepted-then-silently-dropped by the store's own length guard.
IDEMPOTENCY_KEY_MAX = 255
_CLAIM_PREFIX = "acp-key:"


def new_session_id() -> str:
    return f"{SURFACE}:{uuid.uuid4()}"


def is_acp_session(session_id: str) -> bool:
    return session_id.startswith(f"{SURFACE}:")


class SessionNotFound(FrameError):
    """The sessionId names no session this agent knows (schema -32002).

    ``data.sessionId`` carries the requested id — the schema's named shape
    for this error (TCK ACP-ERROR-003/004, DELETE-205)."""

    def __init__(self, session_id: str) -> None:
        super().__init__(-32002, f"session not found: {session_id}", None,
                         data={"sessionId": session_id})
        self.session_id = session_id


def _params_error(method: str, exc: ValidationError) -> FrameError:
    """A -32602 whose message is ONE line (TCK ACP-ERROR-001): pydantic's
    multi-line rendering is flattened, never sent raw."""
    detail = "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'params'}: {e['msg']}"
        for e in exc.errors()
    )
    return FrameError(INVALID_PARAMS, f"invalid {method} params: {detail}")


@dataclass
class PromptInsertion:
    """What ``session/prompt`` answers with: the INSERTED user message's id.

    Per the schema, PromptResponse acknowledges insertion, not completion.
    Processing is reported through state updates; this record is the durable
    half of that contract. ``duplicate`` is True when an idempotencyKey retry
    returned an existing row (so the caller does not enqueue a second turn).
    """

    session_id: str
    message_id: str
    idempotency_key: str | None = None
    text: str = ""
    duplicate: bool = False


@dataclass
class SessionMap:
    """ACP session bookkeeping over the LCM conversation store.

    ``store`` is a ``memory.lcm_conversation_store.LCMConversationStore`` (or a
    test double with the same surface). No daemon globals are read here.
    """

    store: Any
    #: Sessions created or resumed through THIS connection, with their cwd.
    #: The store is the durable truth; this is the connection's working set.
    _known: dict[str, str] = field(default_factory=dict)

    # -- session/new ---------------------------------------------------------

    def new_session(self, params: dict[str, Any], *, session_id: str | None = None) -> types.NewSessionResponse:
        """Create a session. *session_id* lets the caller supply an id it has
        ALREADY claimed for a device (the gateway mints ownership before any
        store write); None keeps the map's own mint. Either way the id is
        server-generated — never a client-chosen one."""
        try:
            req = types.NewSessionRequest.model_validate(params)
        except ValidationError as exc:
            raise _params_error("session/new", exc) from exc
        if not os.path.isabs(req.cwd):
            # "Agents reject a request with a relative cwd" (TCK ACP-SESSION-204).
            raise FrameError(INVALID_PARAMS, "cwd must be an absolute path")
        if req.mcp_servers:
            # No MCP transport is supported or advertised in A4-1; an
            # unadvertised transport MUST be -32602, never silently ignored
            # (TCK ACP-MCP-203). MCP wiring is later work.
            raise FrameError(INVALID_PARAMS, "mcpServers: no MCP transport is supported by this agent")
        session_id = session_id or new_session_id()
        self._known[session_id] = req.cwd
        # The cwd is durable too (session_workspaces), so session/list can
        # report a real cwd after a restart — SessionInfo requires it.
        self.store.set_session_workspace(session_id, req.cwd, set_by="acp")
        return types.NewSessionResponse(session_id=session_id)

    # -- session/list --------------------------------------------------------

    def list_sessions(self, params: dict[str, Any]) -> types.ListSessionsResponse:
        try:
            req = types.ListSessionsRequest.model_validate(params)
        except ValidationError as exc:
            raise _params_error("session/list", exc) from exc
        if req.cursor is not None:
            # No pagination is implemented, so no cursor was ever issued;
            # a token the agent never issued is -32602 (TCK ACP-LIST-003).
            raise FrameError(INVALID_PARAMS, "cursor was never issued by this agent")
        if req.cwd is not None and not os.path.isabs(req.cwd):
            raise FrameError(INVALID_PARAMS, "cwd filter must be an absolute path")
        want = os.path.normpath(req.cwd) if req.cwd is not None else None
        infos: list[types.SessionInfo] = []
        for row in self.store.list_sessions():
            sid = row.get("session_id", "")
            if not is_acp_session(sid):
                continue
            cwd = self._known.get(sid) or self.store.get_session_workspace(sid) or ""
            if want is not None and os.path.normpath(cwd) != want:
                # Only the SAME directory matches — subdirectories don't, and
                # a session with no recorded cwd never matches a filter
                # (TCK ACP-LIST-002/203).
                continue
            infos.append(types.SessionInfo(
                session_id=sid,
                cwd=cwd,
                title=row.get("title") or None,
            ))
        return types.ListSessionsResponse(sessions=infos)

    # -- session/prompt (insertion + idempotency only; running the turn is later work) -

    def insert_prompt(self, params: dict[str, Any]) -> PromptInsertion:
        """Validate a prompt and INSERT its user message, idempotently.

        A repeat of (sessionId, idempotencyKey) returns the FIRST insertion's
        message id and inserts nothing — the schema's retry contract. The
        durable claim lives in ``message_client_ids`` under the key
        ``acp-key:<idempotencyKey>``. Lookup, insert and claim record run in
        ONE store transaction: two concurrent prompts with the same key
        cannot both pass the lookup, and a crash mid-unit rolls back the
        insert with it — a restart cannot double-insert.
        """
        try:
            req = types.PromptRequest.model_validate(params)
        except ValidationError as exc:
            raise _params_error("session/prompt", exc) from exc
        session_id = req.session_id
        if not is_acp_session(session_id):
            raise SessionNotFound(session_id)
        key_obj = req.idempotency_key
        # The generated type is a RootModel[str]; the wire value is .root.
        key: str | None = key_obj.root if key_obj is not None else None
        text = "\n".join(b.text for b in req.prompt if getattr(b, "text", None))
        with self.store.transaction():
            if self._deleted(session_id) or not self._exists(session_id):
                raise SessionNotFound(session_id)
            if key is not None and not (1 <= len(key) <= IDEMPOTENCY_KEY_MAX):
                raise FrameError(INVALID_PARAMS, "idempotencyKey must be 1..255 characters")
            if key is not None:
                stored = self.store.get_message_client_ids(session_id)
                for row_id, cid in stored.items():
                    if cid == f"{_CLAIM_PREFIX}{key}":
                        return PromptInsertion(
                            session_id, str(row_id), key, text=text, duplicate=True,
                        )
            row_id = self._insert_user_row(session_id, text)
            if key is not None:
                self.store.set_message_client_id(session_id, row_id, f"{_CLAIM_PREFIX}{key}")
        return PromptInsertion(session_id, str(row_id), key, text=text, duplicate=False)

    def _insert_user_row(self, session_id: str, text: str) -> int:
        """One user row through the store's own insert (ids, redaction, FTS)."""
        from prometheus.memory.lcm_types import MessagePart

        part = MessagePart(
            session_id=session_id,
            role="user",
            content=text,
            timestamp=time.time(),
            provenance="user",
            is_trusted=True,
        )
        self.store.insert_message(part, append=True)
        return int(part.row_id)

    # -- session/resume (replay; live updates held by the caller) ------------

    def resume_session(self, params: dict[str, Any]) -> tuple[types.ResumeSessionResponse, list[dict[str, Any]]]:
        """Validate a resume and produce the replay payload.

        Returns the response and the ordered history updates (user/agent
        message updates keyed by durable rowid). The CALLER sends the updates,
        then the ``replay_complete`` marker, then the response — and holds live
        updates for the session until the marker is out (schema ReplayComplete).
        """
        try:
            req = types.ResumeSessionRequest.model_validate(params)
        except ValidationError as exc:
            raise _params_error("session/resume", exc) from exc
        session_id = req.session_id
        if not is_acp_session(session_id) or self._deleted(session_id) \
                or not self._exists(session_id):
            raise SessionNotFound(session_id)
        if not os.path.isabs(req.cwd):
            raise FrameError(INVALID_PARAMS, "cwd must be an absolute path")
        if req.mcp_servers:
            raise FrameError(INVALID_PARAMS, "mcpServers: no MCP transport is supported by this agent")
        if req.replay_from is not None:
            # Validate replayFrom BEFORE mutating workspace so a malformed
            # cursor (-32602) leaves stored state untouched.
            # The generated union coerces {} to the default-bearing "start"
            # variant; the WIRE shape is what judges malformation. Only an
            # explicit {"type": "start"} (plus optional _meta) replays;
            # anything else is malformed or unsupported and MUST be -32602
            # (TCK ACP-RESUME-208) — never silently resumed without replay.
            raw_cursor = params.get("replayFrom")
            if not isinstance(raw_cursor, dict) or raw_cursor.get("type") != "start":
                raise FrameError(INVALID_PARAMS, "malformed or unsupported replayFrom cursor")
        self._known[session_id] = req.cwd
        self.store.set_session_workspace(session_id, req.cwd, set_by="acp")
        replay: list[dict[str, Any]] = []
        if req.replay_from is not None:
            # messages_after_id SELECTs rowid AS row_id — the durable wire id.
            # (get_all_messages deliberately returns row_id=0; never key on it.)
            parts = self.store.messages_after_id(0, session_id=session_id)
            for part in sorted(parts, key=lambda p: (p.turn_index, p.row_id)):
                replay.append(message_update(part))
        return types.ResumeSessionResponse(), replay

    # -- session/delete ------------------------------------------------------

    def delete_session(self, params: dict[str, Any]) -> types.DeleteSessionResponse:
        try:
            req = types.DeleteSessionRequest.model_validate(params)
        except ValidationError as exc:
            raise _params_error("session/delete", exc) from exc
        session_id = req.session_id
        if not is_acp_session(session_id):
            raise SessionNotFound(session_id)
        with self.store.transaction():
            if self._deleted(session_id) or not self.store.has_session_rows(session_id):
                raise SessionNotFound(session_id)
            self.store.tombstone_session(session_id)
        self._known.pop(session_id, None)
        return types.DeleteSessionResponse()

    def _exists(self, session_id: str) -> bool:
        """The session exists: message rows, or a workspace binding made
        before its first message (session/new writes one). Same rule the
        store's has_session_rows uses."""
        return bool(self.store.has_session_rows(session_id))

    def _deleted(self, session_id: str) -> bool:
        """True when the session was TOMBSTONED and has not spoken since.
        The store's tombstone is a watermark: a session with MESSAGE rows
        that list_sessions hides is tombstoned-and-quiet (the listing's only
        suppression rule); a session that never spoke needs the tombstone
        row itself (is_session_tombstoned). No second tombstone vocabulary
        is invented here (TCK ACP-DELETE-205)."""
        if self.store.max_rowid(session_id) > 0:
            return not any(r.get("session_id") == session_id for r in self.store.list_sessions())
        checker = getattr(self.store, "is_session_tombstoned", None)
        return bool(checker(session_id)) if callable(checker) else False


def message_update(part: Any) -> dict[str, Any]:
    """One stored row as an ACP session update (user_message / agent_message).

    Keyed by the DURABLE rowid — never a positional id — so a client's upserts
    reconcile with live updates and later replays alike (A1 rule 1/2).
    """
    role = getattr(part, "role", "user")
    kind = "user_message" if role == "user" else "agent_message"
    return {
        "sessionUpdate": kind,
        "messageId": str(part.row_id),
        "content": [{"type": "text", "text": getattr(part, "content", "")}],
    }


def replay_complete_update() -> dict[str, Any]:
    """The schema's end-of-replay marker, as a session/update payload.

    The wire shape is a SessionUpdate variant with the ``replay_complete``
    discriminator wrapping the (empty) ReplayComplete body.
    """
    return {"sessionUpdate": "replay_complete",
            **types.ReplayComplete().model_dump(by_alias=True, exclude_none=True)}