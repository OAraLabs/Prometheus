"""A turn that fails, or is stopped, keeps every message that arrived while it ran.

Seen on 0.10.12, 4 runs of 4: turn 1 is running, a second message arrives and waits, turn 1 fails with a provider
error (400 or 500). The second message was removed from the chat, and its own turn then asked the FIRST message
again. The failure path cut the list back to where turn 1 started, and kept only rows already written to the store,
so without a store (or with a write that did not land) the waiting message went with the failed turn's rows.

The Stop path had the same counting problem: it kept the streamed part of the answer only when the list was exactly
as long as when the turn started, which a waiting message makes false, so the words already shown were lost.

These drive the REAL web path (``_handle_send_message`` -> ``_run_agent`` -> ``run_loop``) on a real
``SessionManager``, with and without a real LCM store; only the model is a stand-in, and it records every request.
What they pin, on a local and a cloud route, with one and two waiting messages, a failure before and after a tool
call, 400 and 500:

* only the failed turn's own rows go (its answer, tool calls, tool results); every message someone sent stays, in
  the order it was sent, in memory and in the store;
* each waiting message then runs once, and its turn reads it last; nothing asks the first message again;
* the chat reads the same after a reload (the REST history a client reads) and after a restart (rehydrate);
* a Stop with a message waiting keeps the part of the answer already shown, before the waiting message, so the
  waiting message is still read last when it is sent on.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import BaseModel

from prometheus.engine import newest_first
from prometheus.engine.agent_loop import LoopContext
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.session import SessionManager
from prometheus.engine.usage import UsageSnapshot
from prometheus.memory.lcm_engine import LCMEngine
from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent, ModelProvider
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult
from prometheus.web.ws_server import WebSocketBridge

FIRST = "first question"
WAITING = ("second question", "third question")
PARTIAL = "Here is the first part of the"


class _Args(BaseModel):
    path: str = ""


class _ReadNote(BaseTool):
    name = "read_note"
    description = "Read one note file."
    input_model = _Args

    async def execute(self, arguments, context):
        return ToolResult(output=f"contents of {arguments.path}")


class _Model(ModelProvider):
    """A stand-in model: one script entry per call; ``gate(n)`` parks call n until released.

    ``("fail", status)`` raises the provider's HTTP error, ``("tool", name, args)`` asks for a tool, ``("text", t)``
    answers, ``("stream", t)`` streams ``t`` and parks (when gated) before the round completes, as a reply being
    written does. ``local=True`` names it llama_cpp, the owner's own server; without it the route is hosted.
    """

    def __init__(self, script, *, local: bool) -> None:
        if local:
            self.provider_name = "llama_cpp"
        self.script = list(script)
        self.requests: list = []
        self.gates: dict[int, asyncio.Event] = {}
        self.entered: dict[int, asyncio.Event] = {}

    def gate(self, n: int) -> asyncio.Event:
        self.gates[n] = asyncio.Event()
        self.entered[n] = asyncio.Event()
        return self.gates[n]

    async def stream_message(self, request):
        self.requests.append(request)
        n = len(self.requests)
        entry = self.script.pop(0) if self.script else ("text", f"answer {n}")
        if entry[0] == "stream":
            yield ApiTextDeltaEvent(text=entry[1])
        if n in self.entered:
            self.entered[n].set()
        if n in self.gates:
            await self.gates[n].wait()
        if entry[0] == "fail":
            req = httpx.Request("POST", "http://backend/v1/chat/completions")
            raise httpx.HTTPStatusError(str(entry[1]), request=req,
                                        response=httpx.Response(entry[1], request=req))
        if entry[0] == "tool":
            msg = ConversationMessage(role="assistant", content=[
                ToolUseBlock(id=f"toolu_{n}", name=entry[1], input=entry[2])])
            yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(input_tokens=1, output_tokens=1),
                                          stop_reason="tool_calls")
            return
        msg = ConversationMessage(role="assistant", content=[TextBlock(text=entry[1])])
        if entry[0] == "text":
            yield ApiTextDeltaEvent(text=entry[1])
        yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(input_tokens=1, output_tokens=1),
                                      stop_reason="stop")


def _world(tmp_path: Path, model: _Model, *, store: bool):
    registry = ToolRegistry()
    registry.register(_ReadNote())
    ctx = LoopContext(provider=model, model="stand-in", system_prompt="You are Prometheus.", max_tokens=256,
                      tool_registry=registry, session_id="web")
    mgr = SessionManager()
    engine = None
    if store:
        engine = LCMEngine(MagicMock(), db_path=tmp_path / "lcm.db")
        mgr.lcm_engine = engine
    bridge = WebSocketBridge(session_mgr=mgr, loop_context=ctx, agent_state_ref={"state": "idle"})
    frames: list[dict] = []

    async def _bc(msg):
        frames.append(msg)

    bridge.broadcast = _bc  # type: ignore[method-assign]
    bridge._schedule_session_title = lambda *a, **k: None  # no title side call in the recorded requests
    return bridge, mgr, engine, frames


async def _until(cond, timeout: float = 5.0) -> None:
    loop = asyncio.get_event_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("condition not reached before timeout")
        await asyncio.sleep(0.005)


def _idles(frames, sid) -> int:
    return sum(1 for f in frames if f["type"] == "agent_state"
               and f["payload"] == {"state": "idle", "session_id": sid})


def _texts(messages) -> list[str]:
    return [m.text for m in messages]


def _stored(tmp_path: Path, sid: str) -> list[str]:
    """What the store holds for *sid*, in the order every reader reads it."""
    con = sqlite3.connect(tmp_path / "lcm.db")
    try:
        return [r[0] for r in con.execute(
            "SELECT content FROM lcm_messages WHERE session_id = ? ORDER BY turn_index, rowid", (sid,))]
    finally:
        con.close()


def _restarted(engine: LCMEngine, sid: str) -> list[str]:
    """The chat a restarted daemon works from: a fresh manager rehydrating *sid* from the same store."""
    mgr = SessionManager()
    mgr.lcm_engine = engine
    mgr.rehydrate_enabled = True
    mgr.rehydrate_if_cold(sid)
    return _texts(mgr.get_or_create(sid).messages)


def _reloaded(engine: LCMEngine, sid: str) -> list[str]:
    """The chat a client shows after a reload: GET /api/sessions/{id}/messages on a restarted daemon."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    client = TestClient(create_app({}, session_mgr=SessionManager(), lcm_engine=engine))
    body = client.get(f"/api/sessions/{sid}/messages").json()
    return [m["content"] for m in body["messages"]]


async def _failed_with_waiting(tmp_path: Path, *, local: bool, store: bool, status: int, after_tool: bool,
                               waiting: int):
    """Turn 1 fails while ``waiting`` messages wait; every waiting turn then runs to the end.

    Before a tool call: all of them arrive while call 1 (which fails) is parked. After a tool call: call 1 asks for a
    tool and call 2 fails; with two waiting, one arrives during each call, so the failed turn's rows sit between them.
    """
    sent = list(WAITING[:waiting])
    if after_tool:
        model = _Model([("tool", "read_note", {"path": "notes/a.md"}), ("fail", status)], local=local)
        during = {1: sent[:-1], 2: sent[-1:]}
    else:
        model = _Model([("fail", status)], local=local)
        during = {1: sent}
    for call, messages in during.items():
        if messages:
            model.gate(call)
    bridge, mgr, engine, frames = _world(tmp_path, model, store=store)
    sid = "desktop:failed-turn"
    await bridge._handle_send_message(sid, FIRST)
    for call in sorted(during):
        if not during[call]:
            continue
        await model.entered[call].wait()
        for i, text in enumerate(during[call]):
            await bridge._handle_send_message(sid, text, client_msg_id=f"c-{call}-{i}")
        model.gates[call].set()
    # The failed turn, then one turn per waiting message.
    await _until(lambda: _idles(frames, sid) >= 1 + waiting)
    await asyncio.sleep(0.05)
    calls_of_turn_1 = 2 if after_tool else 1
    return model, bridge, mgr, engine, frames, sid, sent, calls_of_turn_1


MATRIX = pytest.mark.parametrize(
    "local,status,after_tool,waiting",
    [pytest.param(local, status, after_tool, waiting,
                  id=f"{'local' if local else 'cloud'}-{status}-{'after-tool' if after_tool else 'before-tool'}"
                     f"-{waiting}-waiting")
     for local in (True, False) for status in (400, 500)
     for after_tool in (False, True) for waiting in (1, 2)],
)


# ---------------------------------------------------------------------------
# A failed turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False], ids=["store", "no-store"])
@MATRIX
async def test_a_failed_turn_keeps_the_waiting_messages_and_each_runs_once_read_last(
    tmp_path, store, local, status, after_tool, waiting,
):
    model, bridge, mgr, engine, frames, sid, sent, turn_1 = await _failed_with_waiting(
        tmp_path, local=local, store=store, status=status, after_tool=after_tool, waiting=waiting)
    session = mgr.get(sid)
    answers = [f"answer {turn_1 + i + 1}" for i in range(waiting)]

    # The failed turn's own rows are gone; every message someone sent is there once, in the order it was sent;
    # one answer per waiting message follows.
    assert _texts(session.messages) == [FIRST, *sent, *answers]
    assert not any(m.role == "assistant" and m.tool_uses for m in session.messages)

    # Each waiting message ran once: one model call per waiting turn after the failed turn's calls.
    assert len(model.requests) == turn_1 + waiting
    after = model.requests[turn_1:]
    # Nothing asks the first message again: no request after the failure ends on it.
    assert all(r.messages[-1].text != FIRST for r in after)
    # The waiting message's turn reads it last.
    if local or waiting == 1:
        assert [r.messages[-1].text for r in after] == sent
    else:
        # A cloud route is sent the whole list, as before: the first waiting turn reads both messages, the
        # second one last of them.
        assert _texts(after[0].messages) == [FIRST, *sent]
    # The failure still reached the chat.
    assert any(f["type"] == "error" and f["payload"]["session_id"] == sid for f in frames)


@pytest.mark.asyncio
@MATRIX
async def test_the_store_and_a_restart_read_the_chat_as_it_is_in_memory(tmp_path, local, status, after_tool, waiting):
    model, bridge, mgr, engine, frames, sid, sent, turn_1 = await _failed_with_waiting(
        tmp_path, local=local, store=True, status=status, after_tool=after_tool, waiting=waiting)
    in_memory = _texts(mgr.get(sid).messages)
    assert in_memory == [FIRST, *sent, *[f"answer {turn_1 + i + 1}" for i in range(waiting)]]
    # Every message once, in the same order, in what is saved and in what a restarted daemon works from.
    assert _stored(tmp_path, sid) == in_memory
    assert _restarted(engine, sid) == in_memory


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
@pytest.mark.parametrize("waiting", [1, 2])
async def test_the_chat_after_a_reload_shows_every_message_once_in_order(tmp_path, local, waiting):
    model, bridge, mgr, engine, frames, sid, sent, turn_1 = await _failed_with_waiting(
        tmp_path, local=local, store=True, status=400, after_tool=True, waiting=waiting)
    assert _reloaded(engine, sid) == [FIRST, *sent, *[f"answer {turn_1 + i + 1}" for i in range(waiting)]]


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
async def test_control_a_failed_turn_with_nothing_waiting_is_discarded_as_before(tmp_path, local):
    """Passed before: the failed turn's own rows go, so a poisoned tool result cannot brick the session."""
    model = _Model([("tool", "read_note", {"path": "notes/a.md"}), ("fail", 400)], local=local)
    bridge, mgr, engine, frames = _world(tmp_path, model, store=True)
    sid = "desktop:nothing-waiting"
    await bridge._handle_send_message(sid, FIRST)
    await _until(lambda: _idles(frames, sid) >= 1)
    assert _texts(mgr.get(sid).messages) == [FIRST]
    assert _stored(tmp_path, sid) == [FIRST]


# ---------------------------------------------------------------------------
# A stopped turn
# ---------------------------------------------------------------------------


async def _stopped_while_writing(tmp_path: Path, *, local: bool, store: bool, waiting: int):
    """Turn 1 has streamed part of its answer; ``waiting`` messages arrive; Stop is pressed."""
    model = _Model([("stream", PARTIAL)], local=local)
    model.gate(1)
    bridge, mgr, engine, frames = _world(tmp_path, model, store=store)
    sid = "desktop:stopped-turn"
    sent = list(WAITING[:waiting])
    await bridge._handle_send_message(sid, FIRST)
    await model.entered[1].wait()
    for i, text in enumerate(sent):
        await bridge._handle_send_message(sid, text, client_msg_id=f"c-{i}")
    assert bridge.interrupt_turn(sid) is True
    await _until(lambda: _idles(frames, sid) >= 1 + waiting)   # the stopped turn, and each held one leaving
    await asyncio.sleep(0.05)
    return model, bridge, mgr, engine, frames, sid, sent


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False], ids=["store", "no-store"])
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
@pytest.mark.parametrize("waiting", [1, 2])
async def test_a_stop_with_a_message_waiting_keeps_the_part_already_shown(tmp_path, store, local, waiting):
    model, bridge, mgr, engine, frames, sid, sent = await _stopped_while_writing(
        tmp_path, local=local, store=store, waiting=waiting)
    session = mgr.get(sid)
    # The part of the answer already shown is kept, where it was written: after the question it answers and
    # before the messages that were waiting.
    assert _texts(session.messages) == [FIRST, PARTIAL, *sent]
    assert session.messages[1].role == "assistant"
    done = [f["payload"] for f in frames if f["type"] == "chat_done" and f["payload"].get("interrupted")]
    assert len(done) == 1
    if store:
        # It is saved too, once, with its row on chat_done like any stopped answer. The store holds it after the
        # waiting messages, which were saved when they arrived (see the session-level test below).
        assert _stored(tmp_path, sid) == [FIRST, *sent, PARTIAL]
        assert "row_id" in done[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
async def test_a_stopped_answer_kept_before_a_waiting_message_leaves_it_read_last_on_send_on(tmp_path, local):
    model, bridge, mgr, engine, frames, sid, sent = await _stopped_while_writing(
        tmp_path, local=local, store=True, waiting=1)
    assert len(model.requests) == 1
    assert await bridge.send_on(sid) == 1
    await _until(lambda: len(model.requests) == 2 and _idles(frames, sid) >= 3)
    request = model.requests[-1]
    # The held message is the last message the model reads, on either route, and the words already shown are
    # right before it, as the person saw them; the request never ends on the stopped answer. A local model also
    # reads the stop line on top of that message; the chat itself never holds it.
    stop_line = f"{newest_first.STOP_MARK}\n\n" if local else ""
    assert _texts(request.messages)[-2:] == [PARTIAL, stop_line + sent[0]]
    assert _texts(mgr.get(sid).messages) == [FIRST, PARTIAL, sent[0], "answer 2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
async def test_control_a_stop_with_nothing_waiting_keeps_the_part_already_shown_as_before(tmp_path, local):
    """Passed before: with nothing waiting, the streamed part was already kept."""
    model, bridge, mgr, engine, frames, sid, sent = await _stopped_while_writing(
        tmp_path, local=local, store=True, waiting=0)
    assert _texts(mgr.get(sid).messages) == [FIRST, PARTIAL]
    assert _stored(tmp_path, sid) == [FIRST, PARTIAL]


# ---------------------------------------------------------------------------
# The session's own rule: which rows past a turn's start are the turn's
# ---------------------------------------------------------------------------


def _asst(text: str, *, tool: bool = False) -> ConversationMessage:
    if tool:
        return ConversationMessage(role="assistant", content=[ToolUseBlock(id="t1", name="read_note", input={})])
    return ConversationMessage(role="assistant", content=[TextBlock(text=text)])


@pytest.mark.parametrize("store", [True, False], ids=["store", "no-store"])
def test_rollback_keeps_what_came_in_and_drops_the_turns_own_user_role_rows(tmp_path, store):
    """The loop adds user-role rows of its own (tool results, orchestrator and file-check notes): those go with the
    failed turn. What came in through add_user_message stays, with or without a store."""
    from prometheus.engine.messages import ToolResultBlock

    mgr = SessionManager()
    if store:
        mgr.lcm_engine = LCMEngine(MagicMock(), db_path=tmp_path / "lcm.db")
    session = mgr.get_or_create("desktop:rule")
    session.add_user_message(FIRST)
    start = len(session.messages)
    session.messages.append(_asst("", tool=True))                                  # the loop, in place
    session.messages.append(ConversationMessage(role="user", content=[
        ToolResultBlock(tool_use_id="t1", content="poisoned output")]))
    session.add_user_message(WAITING[0])                                           # sent while it ran
    session.messages.append(ConversationMessage.from_injected("check the file", provenance="orchestrator"))
    session.messages.append(ConversationMessage.from_injected("3 files changed", provenance="file_mutation_verifier"))
    session.add_user_message("a task finished", provenance="task_supervisor")      # injected from outside the turn
    session.messages.append(_asst("half a thought"))

    assert session.turn_rows(start) == [1, 2, 4, 5, 7]
    assert session.rollback_to(start) == 5
    assert _texts(session.messages) == [FIRST, WAITING[0], "a task finished"]
    session.add_user_message(WAITING[1])
    assert _texts(session.messages) == [FIRST, WAITING[0], "a task finished", WAITING[1]]
    if store:
        assert _stored(tmp_path, "desktop:rule") == _texts(session.messages)


def test_keeping_a_stopped_reply_before_saved_rows_collides_with_no_saved_index(tmp_path, caplog):
    """The stopped reply goes in front of rows the store already holds; it is numbered above them, so no saved row's
    index is taken twice (the store would move it and say so)."""
    mgr = SessionManager()
    mgr.lcm_engine = LCMEngine(MagicMock(), db_path=tmp_path / "lcm.db")
    session = mgr.get_or_create("desktop:stopped")
    session.add_user_message(FIRST)
    start = len(session.messages)
    session.add_user_message(WAITING[0])
    session.add_user_message(WAITING[1])

    assert session.keep_stopped_reply(start, _asst(PARTIAL)) is True
    with caplog.at_level("WARNING"):
        session.persist_loop_result(start)
    assert "collision" not in caplog.text
    assert _texts(session.messages) == [FIRST, PARTIAL, *WAITING]
    # Each row is saved once, and so is the next one. The store numbers rows in the order they are written, and the
    # waiting messages were written when they arrived, so it holds the stopped reply after them: a reload shows it
    # there. The live chat and the model read it before them.
    session.add_user_message("fourth")
    assert _stored(tmp_path, "desktop:stopped") == [FIRST, *WAITING, PARTIAL, "fourth"]
    # A turn with a round of its own keeps that round instead (as before).
    start = len(session.messages)
    session.messages.append(_asst("a completed round"))
    assert session.keep_stopped_reply(start, _asst("more")) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("then_send", [False, True], ids=["reset", "reset-then-send"])
async def test_a_stop_after_a_reset_mid_turn_keeps_nothing_of_the_old_turn_in_the_cleared_chat(tmp_path, then_send):
    """/reset while a turn writes gives the session a new, empty list; the running turn still holds the old one. The
    stopped turn's words belong to the chat that was cleared, so the new one does not get them."""
    model = _Model([("stream", PARTIAL)], local=False)
    model.gate(1)
    bridge, mgr, engine, frames = _world(tmp_path, model, store=True)
    sid = "desktop:reset-stop"
    await bridge._handle_send_message(sid, FIRST)
    await model.entered[1].wait()
    await bridge._handle_send_message(sid, "/reset")
    if then_send:
        await bridge._handle_send_message(sid, "fresh start")
    assert bridge.interrupt_turn(sid) is True
    await _until(lambda: _idles(frames, sid) >= (2 if then_send else 1))
    await asyncio.sleep(0.05)
    assert _texts(mgr.get(sid).messages) == (["fresh start"] if then_send else [])
    assert PARTIAL not in _stored(tmp_path, sid)


def test_a_kept_waiting_message_whose_write_did_not_land_is_written_by_the_rollback(tmp_path):
    """A failed turn is the last save that starts below a waiting message: after it, every save starts past it (and a
    turn's end seals over it). So the rollback writes a kept row the store does not have yet."""
    mgr = SessionManager()
    engine = LCMEngine(MagicMock(), db_path=tmp_path / "lcm.db")
    mgr.lcm_engine = engine
    sid = "desktop:unsaved"
    session = mgr.get_or_create(sid)
    session.add_user_message(FIRST)
    start = len(session.messages)
    session.messages.append(_asst("", tool=True))                  # the failed turn's own round, in place
    real = engine.ingest_sync

    def _write_fails(**kwargs):
        raise RuntimeError("database is locked")

    engine.ingest_sync = _write_fails                              # the waiting message's write does not land
    session.add_user_message(WAITING[0])
    engine.ingest_sync = real
    session.rollback_to(start)                                     # the turn fails
    assert _texts(session.messages) == [FIRST, WAITING[0]]
    start = len(session.messages)                                  # the waiting message's turn ends normally
    session.messages.append(_asst("answer 2"))
    session.persist_loop_result(start)
    session.add_user_message(WAITING[1])
    assert _stored(tmp_path, sid) == [FIRST, WAITING[0], "answer 2", WAITING[1]] == _texts(session.messages)
