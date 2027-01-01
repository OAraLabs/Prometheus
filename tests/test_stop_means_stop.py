"""Stop means stop, the newest message comes first, and say when it drifts.

Seen on a 0.10.11 install with a local 9B model: a chat held an old task that had not finished; "what model is
this?" resumed it for 8 minutes and 41 tool calls; a second message waited behind that turn, and when Stop was
pressed it started by itself about 130 ms later and carried on the old task too. The divergence check said
"diverged" nine times and only the journal heard.

These drive the REAL web path (``_handle_send_message`` -> ``_run_agent`` -> ``run_loop``) on a real
``SessionManager``; only the model is a stand-in, and it records every request verbatim. What they pin:

* after Stop, a waiting message stays in the chat, is held (not answered) and does not start; one send-on runs it;
  the count of waiting messages reaches clients (frame, echo, REST); another chat is untouched;
* on a LOCAL route, a message that arrived mid-turn waits for its own turn (the running turn does not see it) and
  its turn reads it last; nothing is added to any message, so a new question after unfinished work, and
  "continue", are sent as before;
* on a local route, several "diverged" checks in a row put one plain line in the chat and never stop the turn;
* a CLOUD route is sent exactly what it was sent before and gets no drift line.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from prometheus.engine import newest_first
from prometheus.engine.agent_loop import DRIFT_LINE, LoopContext, _round_cap_notice
from prometheus.engine.messages import (
    ConversationMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    render_messages_for_model,
)
from prometheus.engine.session import SessionManager
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent, ModelProvider
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult
from prometheus.web.ws_server import WebSocketBridge


class _Args(BaseModel):
    path: str = ""


class _ReadNote(BaseTool):
    name = "read_note"
    description = "Read one note file."
    input_model = _Args

    async def execute(self, arguments, context):
        return ToolResult(output=f"contents of {arguments.path}")


class _Model(ModelProvider):
    """A stand-in model: records each request; ``gates`` park numbered calls until released.

    ``local=True`` names it llama_cpp, which counts as the owner's own server (providers/locality.py); without it
    the route is hosted, like a cloud model. ``llama`` makes it answer like llama.cpp does: a request whose last
    message is the assistant's is a reply to CONTINUE, so it carries on the old task (a tool call); a request
    ending on a person's message gets an answer.
    """

    def __init__(self, script=None, *, local: bool, llama: bool = False, slow_stop: bool = False) -> None:
        if local:
            self.provider_name = "llama_cpp"
        self.script = list(script or [])
        self.llama = llama
        # A slow stop: a Stop landing while a call is parked does not end the call until its gate opens, so the
        # stopped turn keeps the session for a while after Stop (a server slow to abort a request).
        self.slow_stop = slow_stop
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
        if n in self.entered:
            self.entered[n].set()
        if n in self.gates:
            try:
                await self.gates[n].wait()
            except asyncio.CancelledError:
                if not self.slow_stop:
                    raise
                await self.gates[n].wait()
                raise
        if self.llama and not self.script:
            last = request.messages[-1] if request.messages else None
            if last is not None and last.role == "assistant":
                entry = ("tool", "read_note", {"path": "notes/next.md"})   # carries on the old task
            else:
                entry = ("text", "answered the newest message")
        else:
            entry = self.script.pop(0) if self.script else ("text", "ok")
        if entry[0] == "tool":
            msg = ConversationMessage(role="assistant", content=[
                ToolUseBlock(id=f"toolu_{n}", name=entry[1], input=entry[2])])
            yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(input_tokens=1, output_tokens=1),
                                          stop_reason="tool_calls")
            return
        msg = ConversationMessage(role="assistant", content=[TextBlock(text=entry[1])])
        yield ApiTextDeltaEvent(text=entry[1])
        yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(input_tokens=1, output_tokens=1),
                                      stop_reason="stop")


def _unfinished_history(session) -> None:
    """An old task that ended at the round cap, exactly as a capped turn leaves it."""
    session.messages.extend([
        ConversationMessage.from_user_text("Summarise every note in notes/ into notes/summary.md."),
        ConversationMessage(role="assistant", content=[
            TextBlock(text="I'll read each note in turn."),
            ToolUseBlock(id="t1", name="read_note", input={"path": "notes/a.md"})]),
        ConversationMessage(role="user", content=[ToolResultBlock(tool_use_id="t1", content="contents of a.md")]),
        ConversationMessage(role="assistant", content=[
            ToolUseBlock(id="t2", name="read_note", input={"path": "notes/b.md"})]),
        ConversationMessage(role="user", content=[ToolResultBlock(tool_use_id="t2", content="contents of b.md")]),
        ConversationMessage(role="assistant", content=[TextBlock(text=_round_cap_notice(40))]),
    ])


def _world(model, *, divergence=None, max_turns=None):
    registry = ToolRegistry()
    registry.register(_ReadNote())
    ctx = LoopContext(provider=model, model="stand-in", system_prompt="You are Prometheus.", max_tokens=256,
                      tool_registry=registry, session_id="web", divergence_detector=divergence,
                      **({"max_turns": max_turns} if max_turns else {}))
    mgr = SessionManager()
    bridge = WebSocketBridge(session_mgr=mgr, loop_context=ctx, agent_state_ref={"state": "idle"})
    frames: list[dict] = []

    async def _bc(msg):
        frames.append(msg)

    bridge.broadcast = _bc  # type: ignore[method-assign]
    bridge._schedule_session_title = lambda *a, **k: None  # no title side call in the recorded requests
    return bridge, mgr, frames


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


#: How the stop line tops the person's next message on a local route after a Stop (section 2b).
MARK = newest_first.STOP_MARK + "\n\n"


def _texts(request) -> list[str]:
    """Each message's text, the person's words only: the stop line on top of one is left off (2b tests it)."""
    return [m.text.removeprefix(MARK) for m in request.messages]


def _waiting_frames(frames, sid) -> list[dict]:
    return [f["payload"] for f in frames if f["type"] == "turn_waiting" and f["payload"]["session_id"] == sid]


async def _stopped_with_one_waiting(local: bool):
    """A turn is running (round 2 parked), a second message arrives, Stop is pressed, the turn ends."""
    model = _Model([("tool", "read_note", {"path": "notes/c.md"}),
                    ("tool", "read_note", {"path": "notes/d.md"})], local=local)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    sid = "desktop:stop"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[2].wait()
    await bridge._handle_send_message(sid, "what model is this?", client_msg_id="c-2")
    assert bridge.interrupt_turn(sid) is True
    model.gates[2].set()
    await _until(lambda: _idles(frames, sid) >= 2)   # the stopped turn, and the held one leaving
    await asyncio.sleep(0.05)
    return model, bridge, mgr, frames, sid


# ---------------------------------------------------------------------------
# 1. Stop means stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_after_stop_a_waiting_message_stays_in_the_chat_held_and_does_not_start():
    model, bridge, mgr, frames, sid = await _stopped_with_one_waiting(local=True)
    # Two model calls: the stopped turn's. The waiting message's turn never reached the model.
    assert len(model.requests) == 2
    session = mgr.get(sid)
    # It is in the chat, once, with no answer after it.
    assert [m.text for m in session.messages].count("what model is this?") == 1
    assert session.messages[-1].text != "answered the newest message"
    state = bridge.waiting_state(sid)
    assert state["waiting"] == 0 and len(state["held"]) == 1 and state["running"] is False
    # The chat was told: it waited (1), then it was held (0 waiting, one held) while the stop landed, and last
    # that no turn runs and one message waits for a tap.
    told = _waiting_frames(frames, sid)
    assert [(p["waiting"], len(p["held"])) for p in told] == [(1, 0), (0, 1), (0, 1)]
    assert told[-1]["running"] is False and told[-1]["held"] == state["held"]
    # The stop itself is as before: an interrupted chat_done for the running turn.
    assert any(f["type"] == "chat_done" and f["payload"].get("interrupted") for f in frames)


@pytest.mark.asyncio
async def test_send_on_runs_the_held_message_once_and_it_reads_it_last():
    model, bridge, mgr, frames, sid = await _stopped_with_one_waiting(local=True)
    before = len(model.requests)
    model.script = [("text", "It is a local model.")]
    assert await bridge.send_on(sid) == 1
    await _until(lambda: len(model.requests) == before + 1 and _idles(frames, sid) >= 3)
    request = model.requests[-1]
    # The held question is the last message the model reads, as it was typed (with the stop line on top, 2b);
    # it was not added again.
    assert request.messages[-1].text == MARK + "what model is this?" and len(request.messages[-1].content) == 1
    assert [m.text for m in mgr.get(sid).messages].count("what model is this?") == 1
    assert bridge.waiting_state(sid)["held"] == []
    # Nothing left to send on.
    assert await bridge.send_on(sid) == 0


@pytest.mark.asyncio
async def test_waiting_count_reaches_clients_on_the_echo_and_the_frame():
    model = _Model([("tool", "read_note", {"path": "notes/c.md"}), ("text", "done")], local=False)
    model.gate(1)
    bridge, mgr, frames = _world(model)
    sid = "desktop:count"
    await bridge._handle_send_message(sid, "first")
    await model.entered[1].wait()
    await bridge._handle_send_message(sid, "second", client_msg_id="c-2")
    await bridge._handle_send_message(sid, "third", client_msg_id="c-3")
    echoes = {f["payload"]["content"]: f["payload"] for f in frames
              if f["type"] == "chat_message" and f["payload"].get("role") == "user"}
    assert "waiting" not in echoes["first"]
    assert echoes["second"]["waiting"] is True and echoes["third"]["waiting"] is True
    assert [p["waiting"] for p in _waiting_frames(frames, sid)] == [1, 2]
    assert bridge.waiting_state(sid)["waiting"] == 2
    model.gates[1].set()
    await _until(lambda: _idles(frames, sid) >= 3)
    # Without a Stop they run as before, one turn each, and the count comes back down to 0.
    assert [p["waiting"] for p in _waiting_frames(frames, sid)] == [1, 2, 1, 0]
    assert bridge.waiting_state(sid) == {"session_id": sid, "running": False, "waiting": 0, "held": []}


@pytest.mark.asyncio
async def test_stopping_one_chat_leaves_another_chats_waiting_message_alone():
    model = _Model(local=True)
    model.gate(1)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    await bridge._handle_send_message("desktop:a", "a1")
    await model.entered[1].wait()
    await bridge._handle_send_message("desktop:b", "b1")
    await model.entered[2].wait()
    await bridge._handle_send_message("desktop:a", "a2")
    await bridge._handle_send_message("desktop:b", "b2")
    assert bridge.interrupt_turn("desktop:a") is True
    assert bridge.waiting_state("desktop:b")["waiting"] == 1 and bridge.waiting_state("desktop:b")["held"] == []
    model.gates[1].set()
    model.gates[2].set()
    await _until(lambda: _idles(frames, "desktop:b") >= 2 and _idles(frames, "desktop:a") >= 2)
    await asyncio.sleep(0.05)
    answered = [r.messages[-1].content[0].text for r in model.requests]
    assert "b2" in answered            # b's waiting message ran
    assert "a2" not in answered        # a's was held
    assert len(bridge.waiting_state("desktop:a")["held"]) == 1


@pytest.mark.asyncio
async def test_a_held_turn_leaving_does_not_take_the_stop_for_a_system_cancel():
    """The stopped turn still ends as a user stop (kept, chat_done interrupted), whatever order the two leave in."""
    model, bridge, mgr, frames, sid = await _stopped_with_one_waiting(local=False)
    done = [f["payload"] for f in frames if f["type"] == "chat_done"]
    assert len(done) == 1 and done[0]["interrupted"] is True
    assert sid not in bridge._interrupted


def test_rest_interrupt_reports_held_and_send_on_and_waiting_routes():
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    class _Bridge:
        def __init__(self):
            self.sent: list[str] = []

        def interrupt_turn(self, session_id):
            return True

        def held_count(self, session_id):
            return 2

        async def send_on(self, session_id):
            self.sent.append(session_id)
            return 2

        def waiting_state(self, session_id):
            return {"session_id": session_id, "running": True, "waiting": 1, "held": [7, 9]}

    app = create_app({})
    app.state.ws_bridge = _Bridge()
    client = TestClient(app)
    assert client.post("/api/chat/interrupt", json={"session_id": "desktop:s"}).json() == {
        "session_id": "desktop:s", "stopped": True, "held": 2}
    assert client.post("/api/chat/send-on", json={"session_id": "desktop:s"}).json() == {
        "session_id": "desktop:s", "sent": 2}
    assert client.get("/api/sessions/desktop:s/waiting").json() == {
        "session_id": "desktop:s", "running": True, "waiting": 1, "held": [7, 9]}
    assert client.post("/api/chat/send-on", json={}).status_code == 400
    bare = create_app({})
    assert TestClient(bare).post("/api/chat/send-on", json={"session_id": "s"}).status_code == 503
    assert TestClient(bare).get("/api/sessions/s/waiting").status_code == 503


async def _running_with_one_waiting(local: bool, *, slow_stop: bool = False):
    """A turn is running (round 2 parked) and a second message waits behind it. Nothing is stopped yet.

    Round 2 is stopped before it takes a scripted step, so a turn that answers the question is one call ("ok")."""
    model = _Model([("tool", "read_note", {"path": "notes/c.md"})], local=local, slow_stop=slow_stop)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    sid = f"desktop:tap-{local}-{slow_stop}"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[2].wait()
    await bridge._handle_send_message(sid, "what model is this?", client_msg_id="c-2")
    return model, bridge, mgr, frames, sid


def _answers_to_the_question(model, start: int) -> int:
    """How many calls, from call *start* on, were a turn answering the held question: its request carries it."""
    return sum(1 for r in model.requests[start:] if "what model is this?" in _texts(r))


async def _settled(model, frames, sid, idles: int) -> None:
    await _until(lambda: _idles(frames, sid) >= idles)
    await asyncio.sleep(0.1)   # a second run, if there were one, has had time to call the model


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
async def test_a_fast_tap_sends_on_once(local):
    """Send-on at once after Stop, before the stopped turn has let go of the session: the message runs once.

    The waiting turn still holds its own PendingTurn; send-on must not wake that one as well as starting a new
    turn (Review #2 reproduced two model calls here, 3 of 3, before the fix)."""
    model, bridge, mgr, frames, sid = await _running_with_one_waiting(local)
    before = len(model.requests)
    assert bridge.interrupt_turn(sid) is True
    assert await bridge.send_on(sid) == 1
    model.gates[2].set()
    await _settled(model, frames, sid, idles=3)   # the stopped turn, the old waiting task leaving, the send-on turn
    assert _answers_to_the_question(model, before) == 1
    assert len(model.requests) == before + 1
    stored = [m.text for m in mgr.get(sid).messages]
    assert stored.count("what model is this?") == 1 and stored.count("ok") == 1
    assert bridge.waiting_state(sid) == {"session_id": sid, "running": False, "waiting": 0, "held": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
async def test_a_slow_stop_sends_on_once(local):
    """The stopped turn keeps the session for a while after Stop; a send-on in that time runs the message once,
    and only after the stopped turn has ended."""
    model, bridge, mgr, frames, sid = await _running_with_one_waiting(local, slow_stop=True)
    before = len(model.requests)
    assert bridge.interrupt_turn(sid) is True
    await asyncio.sleep(0.05)                       # Stop pressed; the stopped turn is still on the session
    assert await bridge.send_on(sid) == 1
    await asyncio.sleep(0.05)
    assert len(model.requests) == before            # nothing runs while the stopped turn holds the session
    assert bridge.waiting_state(sid)["waiting"] == 1
    model.gates[2].set()
    await _settled(model, frames, sid, idles=3)
    assert _answers_to_the_question(model, before) == 1
    assert len(model.requests) == before + 1
    assert [m.text for m in mgr.get(sid).messages].count("ok") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_stop", [False, True], ids=["fast-stop", "slow-stop"])
async def test_two_quick_send_ons_send_it_on_once(slow_stop):
    model, bridge, mgr, frames, sid = await _running_with_one_waiting(True, slow_stop=slow_stop)
    before = len(model.requests)
    assert bridge.interrupt_turn(sid) is True
    assert await bridge.send_on(sid) == 1
    assert await bridge.send_on(sid) == 0           # nothing held any more: the second tap sends nothing
    model.gates[2].set()
    await _settled(model, frames, sid, idles=3)
    assert await bridge.send_on(sid) == 0
    assert _answers_to_the_question(model, before) == 1
    assert len(model.requests) == before + 1


@pytest.mark.asyncio
async def test_stop_again_before_a_sent_on_turn_starts_holds_it_again():
    """Stop, send-on, Stop again while the stopped turn still holds the session: the message is held again and
    does not run; a later send-on runs it once."""
    model, bridge, mgr, frames, sid = await _running_with_one_waiting(True, slow_stop=True)
    before = len(model.requests)
    assert bridge.interrupt_turn(sid) is True
    assert await bridge.send_on(sid) == 1
    bridge.interrupt_turn(sid)
    assert len(bridge.waiting_state(sid)["held"]) == 1
    model.gates[2].set()
    await _until(lambda: _idles(frames, sid) >= 3)
    await asyncio.sleep(0.1)
    assert _answers_to_the_question(model, before) == 0
    assert await bridge.send_on(sid) == 1
    await _settled(model, frames, sid, idles=4)
    assert _answers_to_the_question(model, before) == 1


@pytest.mark.asyncio
async def test_send_on_while_paused_runs_nothing_and_keeps_them_held(monkeypatch):
    from prometheus.engine import pause as _pause

    model, bridge, mgr, frames, sid = await _stopped_with_one_waiting(local=True)
    monkeypatch.setattr(_pause, "current", lambda: object())
    assert await bridge.send_on(sid) == 0
    assert len(bridge.waiting_state(sid)["held"]) == 1


# ---------------------------------------------------------------------------
# 2. The newest message comes first (local routes)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False], ids=["local", "cloud"])
async def test_a_new_question_after_unfinished_work_is_sent_as_before(local):
    """Nothing moves and nothing is added: the question is already last. A note on it was tried on a real local
    9B and did not earn its place (see engine/newest_first.py), so local and cloud are sent the same list."""
    model = _Model([("text", "I'm a model.")], local=local)
    bridge, mgr, frames = _world(model)
    sid = f"desktop:newest-{local}"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "what model is this?")
    await _until(lambda: _idles(frames, sid) >= 1)
    request = model.requests[0]
    assert request.messages[-1].text == "what model is this?"
    assert [m.model_dump() for m in request.messages] == [
        m.model_dump() for m in render_messages_for_model(mgr.get(sid).messages[:7])]
    assert len(model.requests) == 1


@pytest.mark.asyncio
async def test_local_continue_still_resumes_with_the_whole_history():
    model = _Model([("tool", "read_note", {"path": "notes/c.md"}), ("text", "Summary written.")], local=True)
    bridge, mgr, frames = _world(model)
    sid = "desktop:continue"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await _until(lambda: _idles(frames, sid) >= 1)
    first = model.requests[0]
    # Every earlier row is there, in order, and "continue" is last, as typed.
    assert [m.text for m in first.messages[:-1]] == [m.text for m in mgr.get(sid).messages[:6]]
    assert first.messages[-1].text == "continue" and len(first.messages[-1].content) == 1
    # It resumed: a tool call on the old task, then the reply.
    assert any(isinstance(b, ToolUseBlock) for m in mgr.get(sid).messages[7:8] for b in m.content)
    assert len(model.requests) == 2


@pytest.mark.asyncio
async def test_local_a_message_sent_mid_turn_waits_for_its_own_turn_and_is_answered_not_continued():
    """The queued turn used to end on the running turn's reply, with the question buried above it; on main a real
    local 9B then went back to the old task. The stand-in continues a trailing assistant row the same way."""
    model = _Model([("tool", "read_note", {"path": "notes/c.md"}),
                    ("tool", "read_note", {"path": "notes/d.md"}),
                    ("text", "Done: summary.md has 4 lines.")], local=True, llama=True)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    sid = "desktop:midturn"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[2].wait()
    await bridge._handle_send_message(sid, "what model is this?")
    model.gates[2].set()
    await _until(lambda: _idles(frames, sid) >= 2)
    # The running turn's next call (3) did not see it: it waits for its own turn.
    assert "what model is this?" not in _texts(model.requests[2])
    # Its own turn (4) reads it last, after the running turn's reply, and answers it.
    queued = model.requests[3]
    assert queued.messages[-1].content[0].text == "what model is this?"
    assert queued.messages[-2].text == "Done: summary.md has 4 lines."
    assert mgr.get(sid).messages[-1].text == "answered the newest message"
    assert len(model.requests) == 4
    # The stored order is untouched (ordinals are positions): the question is where it arrived.
    stored = [m.text for m in mgr.get(sid).messages]
    assert stored.index("what model is this?") < stored.index("Done: summary.md has 4 lines.")


@pytest.mark.asyncio
async def test_cloud_a_message_sent_mid_turn_is_sent_as_before():
    """A cloud route reads the list as it is: the running turn sees the message, the queued turn gets it in place."""
    model = _Model([("tool", "read_note", {"path": "notes/c.md"}),
                    ("tool", "read_note", {"path": "notes/d.md"}),
                    ("text", "Done."), ("text", "It's a cloud model.")], local=False)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    sid = "desktop:cloud"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[2].wait()
    await bridge._handle_send_message(sid, "what model is this?")
    model.gates[2].set()
    await _until(lambda: _idles(frames, sid) >= 2)
    session = mgr.get(sid)
    # Every request is exactly the stored list as it stood, rendered as it always was.
    assert "what model is this?" in _texts(model.requests[2])
    for request in model.requests:
        n = len(request.messages)
        assert [m.model_dump() for m in request.messages] == [
            m.model_dump() for m in render_messages_for_model(session.messages[:n])]


@pytest.mark.asyncio
async def test_local_an_ordinary_chat_is_sent_as_before():
    """An ordinary chat, with no message arriving mid-turn, reads exactly as it always did on a local route."""
    model = _Model([("text", "Hello."), ("text", "Fine, thanks.")], local=True)
    bridge, mgr, frames = _world(model)
    sid = "desktop:plain"
    await bridge._handle_send_message(sid, "hi")
    await _until(lambda: _idles(frames, sid) >= 1)
    await bridge._handle_send_message(sid, "how are you?")
    await _until(lambda: _idles(frames, sid) >= 2)
    for request in model.requests:
        assert [m.model_dump() for m in request.messages] == [
            m.model_dump() for m in render_messages_for_model(mgr.get(sid).messages[:len(request.messages)])]


def test_request_view_is_the_same_list_when_nothing_moves():
    msgs = [ConversationMessage.from_user_text("a"),
            ConversationMessage(role="assistant", content=[TextBlock(text="b")])]
    view = newest_first.TurnView(own=(msgs[0],))
    assert newest_first.request_view(msgs, view) is msgs
    assert newest_first.placement_for(msgs, (msgs[0],), ()) != []          # buried under a reply: placed
    assert newest_first.placement_for([*msgs, msgs[0]], (msgs[0],), ()) == []  # already last: nothing


def test_placement_chains_two_held_messages_in_order():
    q1, q2 = ConversationMessage.from_user_text("q1"), ConversationMessage.from_user_text("q2")
    tail = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
    old = ConversationMessage.from_user_text("old")
    msgs = [old, q1, q2, tail]
    pairs = newest_first.placement_for(msgs, (q1, q2), ())
    assert pairs == [(q1, tail), (q2, q1)]
    view = newest_first.TurnView(own=(q1, q2), placements=pairs)
    assert [m.text for m in newest_first.request_view(msgs, view)] == ["old", "done", "q1", "q2"]


# ---------------------------------------------------------------------------
# 2b. Say that the person stopped (local routes)
# ---------------------------------------------------------------------------


def _stop_mark_at(request) -> list[int]:
    """Where the line is: the messages that start with it (it is never a message of its own)."""
    assert all(m.text != newest_first.STOP_MARK for m in request.messages)
    return [i for i, m in enumerate(request.messages) if m.text.startswith(newest_first.STOP_MARK)]


def _no_two_person_turns_in_a_row(request) -> None:
    """The line adds no message: two user messages with no tool result between them would be two user turns in
    a row, which some local chat templates refuse."""
    for a, b in zip(request.messages, request.messages[1:]):
        if a.role == b.role == "user":
            assert any(isinstance(x, ToolResultBlock) for x in a.content), (a.text, b.text)


async def _stopped_alone(local: bool):
    """A task turn is running (round 2 parked) and the person presses Stop; nothing waits behind it."""
    model = _Model([("tool", "read_note", {"path": "notes/c.md"})], local=local)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    sid = f"desktop:stopped-{local}"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[2].wait()
    assert bridge.interrupt_turn(sid) is True
    model.gates[2].set()
    await _until(lambda: _idles(frames, sid) >= 1)
    await asyncio.sleep(0.05)
    return model, bridge, mgr, frames, sid


@pytest.mark.asyncio
async def test_local_after_stop_and_send_on_the_line_follows_the_stopped_rows():
    model, bridge, mgr, frames, sid = await _stopped_with_one_waiting(local=True)
    stored = mgr.get(sid).messages
    last_stopped_row = stored[8]                  # the tool result of the stopped turn's one finished round
    assert any(isinstance(b, ToolResultBlock) for b in last_stopped_row.content)
    before = len(model.requests)
    model.script = [("text", "It is a local model.")]
    assert await bridge.send_on(sid) == 1
    await _until(lambda: len(model.requests) == before + 1 and _idles(frames, sid) >= 3)
    request = model.requests[-1]
    # ... the tool result, then the question it answers with the line on top: the model reads that the task
    # was stopped, and the question is still the last message, the person's, with nothing added after it.
    assert request.messages[-2] is last_stopped_row
    asked = request.messages[-1]
    assert asked.role == "user" and asked.provenance == "user"
    assert asked.text == MARK + "what model is this?"
    assert _stop_mark_at(request) == [len(request.messages) - 1]
    _no_two_person_turns_in_a_row(request)
    # Only the request carries it: the stored message is not that copy, and nothing stored says it.
    stored_q = next(m for m in mgr.get(sid).messages if m.text == "what model is this?")
    assert asked is not stored_q
    assert all(newest_first.STOP_MARK not in m.text for m in mgr.get(sid).messages)


@pytest.mark.asyncio
async def test_local_a_message_typed_after_a_stop_reads_the_line_first():
    model, bridge, mgr, frames, sid = await _stopped_alone(local=True)
    last_stopped_row = mgr.get(sid).messages[-1]
    model.script = [("text", "I'm a local model.")]
    await bridge._handle_send_message(sid, "what model is this?")
    await _until(lambda: _idles(frames, sid) >= 2)
    request = model.requests[-1]
    assert request.messages[-2] is last_stopped_row
    assert request.messages[-1].text == MARK + "what model is this?"
    _no_two_person_turns_in_a_row(request)


@pytest.mark.asyncio
async def test_local_continue_after_a_stop_reads_the_line_and_still_resumes():
    model, bridge, mgr, frames, sid = await _stopped_alone(local=True)
    model.script = [("tool", "read_note", {"path": "notes/d.md"}), ("text", "Summary written.")]
    await bridge._handle_send_message(sid, "continue")
    await _until(lambda: _idles(frames, sid) >= 2)
    first = model.requests[2]
    assert first.messages[-1].text == MARK + "continue"
    # It resumed: a tool call on the old task, then the reply.
    assert mgr.get(sid).messages[-1].text == "Summary written."
    assert len(model.requests) == 4


@pytest.mark.asyncio
async def test_local_the_line_stays_where_it_was_for_later_turns():
    model, bridge, mgr, frames, sid = await _stopped_alone(local=True)
    last_stopped_row = mgr.get(sid).messages[-1]
    model.script = [("text", "I'm a local model."), ("text", "Fine, thanks.")]
    await bridge._handle_send_message(sid, "what model is this?")
    await _until(lambda: _idles(frames, sid) >= 2)
    await bridge._handle_send_message(sid, "how are you?")
    await _until(lambda: _idles(frames, sid) >= 3)
    later = model.requests[-1]
    at = _stop_mark_at(later)
    assert len(at) == 1 and later.messages[at[0] - 1] is last_stopped_row
    assert [m.text for m in later.messages[at[0]:]] == [
        MARK + "what model is this?", "I'm a local model.", "how are you?"]
    _no_two_person_turns_in_a_row(later)


@pytest.mark.asyncio
async def test_cloud_after_a_stop_is_sent_as_before():
    model, bridge, mgr, frames, sid = await _stopped_alone(local=False)
    model.script = [("text", "I'm a cloud model.")]
    await bridge._handle_send_message(sid, "what model is this?")
    await _until(lambda: _idles(frames, sid) >= 2)
    request = model.requests[-1]
    assert [m.model_dump() for m in request.messages] == [
        m.model_dump() for m in render_messages_for_model(mgr.get(sid).messages[:len(request.messages)])]
    assert not _stop_mark_at(request)


@pytest.mark.asyncio
async def test_local_a_system_cancel_is_not_a_stop():
    """Only a person's Stop is said to be one: a turn cancelled by the system leaves no line."""
    model = _Model([("tool", "read_note", {"path": "notes/c.md"})], local=True)
    model.gate(2)
    bridge, mgr, frames = _world(model)
    sid = "desktop:system-cancel"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[2].wait()
    bridge._turn_tasks[sid].cancel()
    model.gates[2].set()
    await _until(lambda: _idles(frames, sid) >= 1)
    model.script = [("text", "I'm a local model.")]
    await bridge._handle_send_message(sid, "what model is this?")
    await _until(lambda: _idles(frames, sid) >= 2)
    assert not _stop_mark_at(model.requests[-1])
    assert bridge._stops_for(sid) == []


class _Streaming(_Model):
    """Call 1 streams a first piece of its reply, then parks at its gate, where the Stop lands; later calls are
    the plain stand-in's."""

    async def stream_message(self, request):
        if self.requests:
            async for event in super().stream_message(request):
                yield event
            return
        self.requests.append(request)
        yield ApiTextDeltaEvent(text="Reading the notes, starting with")
        self.entered[1].set()
        await self.gates[1].wait()


@pytest.mark.asyncio
async def test_local_a_stop_mid_reply_puts_the_line_on_the_next_message_not_the_kept_part():
    model = _Streaming([("text", "I'm a local model.")], local=True)
    model.gate(1)
    bridge, mgr, frames = _world(model)
    sid = "desktop:mid-reply"
    _unfinished_history(mgr.get_or_create(sid))
    await bridge._handle_send_message(sid, "continue")
    await model.entered[1].wait()
    assert bridge.interrupt_turn(sid) is True
    model.gates[1].set()
    await _until(lambda: _idles(frames, sid) >= 1)
    kept = mgr.get(sid).messages[-1]
    assert kept.role == "assistant" and kept.text == "Reading the notes, starting with"
    await bridge._handle_send_message(sid, "what model is this?")
    await _until(lambda: _idles(frames, sid) >= 2)
    request = model.requests[-1]
    # The kept part is the model's; the line is not added to it, it tops the person's next message.
    assert request.messages[-2].role == "assistant" and request.messages[-2].text == "Reading the notes, starting with"
    assert request.messages[-1].text == MARK + "what model is this?"
    _no_two_person_turns_in_a_row(request)


def test_with_stop_marks_is_the_same_list_without_a_stop_row():
    msgs = [ConversationMessage.from_user_text("a"), ConversationMessage.from_user_text("b")]
    assert newest_first.with_stop_marks(msgs, ()) is msgs
    assert newest_first.with_stop_marks(msgs, (ConversationMessage.from_user_text("gone"),)) is msgs
    marked = newest_first.with_stop_marks(msgs, (msgs[0],))
    assert [m.text for m in marked] == ["a", MARK + "b"] and marked[0] is msgs[0]
    assert marked[1] is not msgs[1] and msgs[1].text == "b"            # a copy; the original is untouched
    assert marked[1].provenance == msgs[1].provenance and marked[1].is_trusted == msgs[1].is_trusted
    assert newest_first.stop_row(msgs, (msgs[1],)) is msgs[0]


def test_with_stop_marks_adds_nothing_where_the_next_message_is_not_the_owners():
    """A stop row that ends the list, or is followed by a tool result or a member's message, gets no line: a
    message of its own would be two user turns in a row, and a member's would seem to say it."""
    stop = ConversationMessage(role="assistant", content=[ToolUseBlock(id="t1", name="read_note", input={})])
    result = ConversationMessage(role="user", content=[ToolResultBlock(tool_use_id="t1", content="x")],
                                 is_trusted=True)
    member = ConversationMessage.from_member_text("what model is this?", author="telegram:2")
    assert newest_first.with_stop_marks([stop], (stop,)) == [stop]
    assert newest_first.with_stop_marks([stop, result], (stop,)) == [stop, result]
    msgs = [result, member]
    assert newest_first.with_stop_marks(msgs, (result,)) is msgs


def test_with_stop_marks_tops_the_first_text_block_and_the_wire_reads_it_as_its_own_line():
    """On a picture message the line goes on the first text block; the OpenAI wire joins text blocks with a
    space, so the line and the person's words stay apart only because the blank line is inside the block."""
    from prometheus.engine.messages import ImageBlock
    from prometheus.providers.base import ApiMessageRequest
    from prometheus.providers.stub import _build_openai_messages

    stop = ConversationMessage(role="assistant", content=[TextBlock(text="Reading")])
    pic = ConversationMessage(role="user", content=[
        ImageBlock(media_type="image/png", data="iVBORw0KGgo="), TextBlock(text="what is this?")])
    marked = newest_first.with_stop_marks([stop, pic], (stop,))
    assert isinstance(marked[1].content[0], ImageBlock) and marked[1].content[1].text == MARK + "what is this?"
    wire = _build_openai_messages(ApiMessageRequest(model="m", messages=marked), allow_images=True)
    users = [w for w in wire if w["role"] == "user"]
    assert len(users) == 1
    text_parts = [p for p in users[0]["content"] if p["type"] == "text"]
    assert [p["text"] for p in text_parts] == [MARK + "what is this?"]


# ---------------------------------------------------------------------------
# 3. Say when it drifts (local routes)
# ---------------------------------------------------------------------------


class _AlwaysDiverged:
    """A divergence detector that says "diverged" on every check and never asks for a halt."""

    enabled = True
    halt_on_repetition = False

    def __init__(self) -> None:
        self.evaluations = 0
        self._steps = 0

    def start_task(self, task_id, goal):
        self._steps = 0

    def end_task(self, task_id):
        pass

    def maybe_checkpoint(self, msgs, task_id=None):
        self._steps += 1

    def steps(self, task_id):
        return self._steps + 3   # evaluated from the first round

    def evaluate(self, msgs, results, task_id=None):
        from prometheus.coordinator.divergence import DivergenceResult

        self.evaluations += 1
        return DivergenceResult(score=0.9, diverged=True, reason="goal drift",
                                components={"goal_alignment": 0.9})


def _drift_script(n_tools: int):
    return [("tool", "read_note", {"path": f"notes/{i}.md"}) for i in range(n_tools)] + [("text", "All done.")]


@pytest.mark.asyncio
async def test_local_drift_line_once_after_three_in_a_row_and_the_turn_runs_to_its_end():
    detector = _AlwaysDiverged()
    model = _Model(_drift_script(6), local=True)
    bridge, mgr, frames = _world(model, divergence=detector)
    sid = "desktop:drift"
    await bridge._handle_send_message(sid, "tidy the notes")
    await _until(lambda: _idles(frames, sid) >= 1)
    notes = [f["payload"] for f in frames if f["type"] == "chat_message"
             and f["payload"].get("notice") == "drift"]
    assert detector.evaluations == 6
    assert len(notes) == 1
    assert notes[0]["content"] == DRIFT_LINE and notes[0]["role"] == "system"
    assert notes[0]["consecutive"] == 3 and notes[0]["session_id"] == sid
    # Nothing stopped: every scripted round ran and the turn ended on the model's own reply.
    assert len(model.requests) == 7
    done = [f["payload"] for f in frames if f["type"] == "chat_done"]
    assert done and "stop_reason" not in done[-1] and not done[-1].get("interrupted")
    # The model never read the line.
    assert all(DRIFT_LINE not in m.text for r in model.requests for m in r.messages)


@pytest.mark.asyncio
async def test_local_two_in_a_row_say_nothing():
    detector = _AlwaysDiverged()
    model = _Model(_drift_script(2), local=True)
    bridge, mgr, frames = _world(model, divergence=detector)
    await bridge._handle_send_message("desktop:drift2", "tidy")
    await _until(lambda: _idles(frames, "desktop:drift2") >= 1)
    assert detector.evaluations == 2
    assert not [f for f in frames if f["type"] == "chat_message" and f["payload"].get("notice") == "drift"]


@pytest.mark.asyncio
async def test_cloud_gets_no_drift_line():
    detector = _AlwaysDiverged()
    model = _Model(_drift_script(6), local=False)
    bridge, mgr, frames = _world(model, divergence=detector)
    await bridge._handle_send_message("desktop:drift-cloud", "tidy")
    await _until(lambda: _idles(frames, "desktop:drift-cloud") >= 1)
    assert detector.evaluations == 6
    assert not [f for f in frames if f["type"] == "chat_message" and f["payload"].get("notice") == "drift"]
    assert len(model.requests) == 7


def test_drift_notice_is_ignored_by_a_consumer_that_does_not_know_it():
    from prometheus.engine.stream_events import DriftNotice

    event = DriftNotice(text=DRIFT_LINE, consecutive=3)
    assert type(event).__name__ == "DriftNotice"
    assert json.dumps({"text": event.text})  # plain data
