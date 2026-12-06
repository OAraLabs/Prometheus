"""End-to-end tests for ACP gateway A4-2 (turns, streaming, cancel, FIFO, usage,
Pause) and A4-3 (session/request_permission, D13 once-only/critical rules,
silence stays pending, disconnect cancels turns & withdraws ordinary approvals,
defense-in-depth ownership assert, and stdio shim bidirectional relay).

Real WebSocketBridge on an ephemeral port, real DeviceStore, real SignalBus,
real ApprovalQueue + SecurityGate, real LCMConversationStore, real websockets
clients.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from pathlib import Path
from typing import Any

import pytest
import websockets

from prometheus.acp import types
from prometheus.config.device_store import DeviceStore
from prometheus.engine import pause
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.stream_events import (
    AssistantTextDelta,
    AssistantTurnComplete,
    ToolExecutionCompleted,
    ToolExecutionStarted,
)
from prometheus.engine.usage import UsageSnapshot
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.permissions.approval_queue import ApprovalQueue, ApprovalResult
from prometheus.permissions.approver import Approver
from prometheus.permissions.audit import AuditLogger
from prometheus.permissions.checker import PermissionMode, SecurityGate
from prometheus.sentinel.signals import SignalBus
from prometheus.web.ws_server import WebSocketBridge


class _FakeSessionMgr:
    def __init__(self, store: LCMConversationStore) -> None:
        self.lcm_engine = type("_E", (), {"conversation_store": store})()


class _World:
    def __init__(
        self,
        *,
        bridge: WebSocketBridge,
        port: int,
        devices: DeviceStore,
        store: LCMConversationStore,
        queue: ApprovalQueue,
        gate: SecurityGate,
        client_a: dict[str, Any],
        client_b: dict[str, Any],
    ) -> None:
        self.bridge = bridge
        self.port = port
        self.devices = devices
        self.store = store
        self.queue = queue
        self.gate = gate
        self.client_a = client_a
        self.client_b = client_b


def _enroll_acp(devices: DeviceStore, name: str) -> dict[str, Any]:
    return devices.mint(name, "acp")


async def _make_world(
    tmp_path: Path,
    *,
    turn_runner: Any | None = None,
    permission_timeout: float = 10.0,
    security_config: dict[str, Any] | None = None,
) -> _World:
    devices = DeviceStore(tmp_path / "devices.db")
    store = LCMConversationStore(tmp_path / "lcm.db")
    bus = SignalBus()
    gate = SecurityGate(
        mode=PermissionMode.DEFAULT,
        audit_logger=AuditLogger(tmp_path / "audit"),
    )
    queue = ApprovalQueue(
        security_gate=gate,
        timeout_seconds=30,
    )
    queue.signal_bus = bus
    client_a = _enroll_acp(devices, "Editor A")
    client_b = _enroll_acp(devices, "Editor B")

    cfg: dict[str, Any] = {"acp": {"agent": {"enabled": True}}}
    if security_config is not None:
        cfg["security"] = security_config

    bridge = WebSocketBridge(
        signal_bus=bus,
        session_mgr=_FakeSessionMgr(store),
        approval_queue=queue,
        detected_context_size=32000,
        api_token=secrets.token_urlsafe(24),
        device_store=devices,
        config=cfg,
    )
    bridge._acp_turn_runner_override = turn_runner
    bridge._acp_permission_timeout_seconds = permission_timeout
    await bridge.start(host="127.0.0.1", port=0)
    port = bridge._server.sockets[0].getsockname()[1]
    return _World(
        bridge=bridge,
        port=port,
        devices=devices,
        store=store,
        queue=queue,
        gate=gate,
        client_a=client_a,
        client_b=client_b,
    )


async def _connect_and_init(world: _World, token: str) -> Any:
    ws = await websockets.connect(f"ws://127.0.0.1:{world.port}/acp")
    await ws.send(json.dumps({"type": "auth", "token": token}))
    await ws.send(json.dumps({
        "jsonrpc": "2.0",
        "id": "init-1",
        "method": "initialize",
        "params": {
            "protocolVersion": 2,
            "info": {"name": "test-editor", "version": "0.1"},
            "capabilities": {},
        },
    }))
    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
    msg = json.loads(raw)
    assert msg["id"] == "init-1" and "result" in msg, msg
    return ws


async def _rpc(ws: Any, req_id: Any, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send a JSON-RPC request and collect any interleaved notifications until its response."""
    await ws.send(json.dumps({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": method,
        "params": params,
    }))
    notes: list[dict[str, Any]] = []
    while True:
        frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
        if frame.get("id") == req_id and ("result" in frame or "error" in frame):
            return frame, notes
        notes.append(frame)


async def _collect_until_idle(ws: Any, *, timeout: float = 5.0) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        remaining = max(0.05, deadline - asyncio.get_running_loop().time())
        frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=remaining))
        frames.append(frame)
        if frame.get("method") == "session/update":
            upd = frame["params"]["update"]
            if upd.get("sessionUpdate") == "state_update" and upd.get("state") == "idle":
                return frames


# ---------------------------------------------------------------------------
# A4-2: Turns, streaming, tool updates, usage, FIFO, idempotency, cancel, Pause
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_streams_text_tools_usage_and_validates_against_schema(tmp_path: Path):
    async def runner(session_id: str, prompt_text: str):
        yield (AssistantTextDelta(text="Checking "), None)
        yield (
            ToolExecutionStarted(
                tool_name="read_file",
                tool_input={"path": "README.md"},
                tool_use_id="toolu_1",
            ),
            None,
        )
        yield (
            ToolExecutionCompleted(
                tool_name="read_file",
                output="hello world",
                is_error=False,
                tool_use_id="toolu_1",
            ),
            None,
        )
        yield (AssistantTextDelta(text="done."), None)
        usage = UsageSnapshot(input_tokens=120, output_tokens=30)
        yield (
            AssistantTurnComplete(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="Checking done.")]),
                usage=usage,
                stop_reason=None,
            ),
            usage,
        )

    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        new_resp, _ = await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)})
        sid = new_resp["result"]["sessionId"]

        prompt_resp, pre = await _rpc(
            ws,
            2,
            "session/prompt",
            {"sessionId": sid, "prompt": [{"type": "text", "text": "hello"}]},
        )
        assert "messageId" in prompt_resp["result"]

        frames = pre + await _collect_until_idle(ws)
        updates = [f["params"]["update"] for f in frames if f.get("method") == "session/update"]
        # Validate every emitted notification against the pinned ACP v2 schema.
        for f in frames:
            if f.get("method") == "session/update":
                types.UpdateSessionNotification.model_validate(f["params"])

        kinds = [u["sessionUpdate"] for u in updates]
        assert kinds[0] == "state_update" and updates[0]["state"] == "running"
        assert "agent_message_chunk" in kinds
        assert "tool_call_update" in kinds
        assert "usage_update" in kinds
        assert updates[-1]["sessionUpdate"] == "state_update"
        assert updates[-1]["state"] == "idle"
        assert updates[-1]["stopReason"] == "end_turn"
        assert updates[-1]["usage"]["inputTokens"] == 120
        assert updates[-1]["usage"]["outputTokens"] == 30

        chunks = "".join(
            u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_message_chunk"
        )
        assert chunks == "Checking done."

        tool_updates = [u for u in updates if u["sessionUpdate"] == "tool_call_update"]
        assert tool_updates[0]["status"] == "in_progress"
        assert tool_updates[0]["kind"] == "read"
        assert tool_updates[1]["status"] == "completed"
        assert tool_updates[1]["rawOutput"] == "hello world"

        usage_updates = [u for u in updates if u["sessionUpdate"] == "usage_update"]
        assert usage_updates[0]["used"] == 120
        assert usage_updates[0]["size"] == 32000

        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_per_session_fifo_and_idempotent_retry_does_not_rerun(tmp_path: Path):
    order: list[str] = []
    gate_first = asyncio.Event()

    async def runner(session_id: str, prompt_text: str):
        order.append(f"start:{prompt_text}")
        if prompt_text == "first":
            await gate_first.wait()
        yield (AssistantTextDelta(text=f"reply:{prompt_text}"), None)
        yield (
            AssistantTurnComplete(
                message=ConversationMessage(role="assistant", content=[TextBlock(text=f"reply:{prompt_text}")]),
                usage=UsageSnapshot(),
            ),
            None,
        )
        order.append(f"end:{prompt_text}")

    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        p1, _ = await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid,
            "idempotencyKey": "k-1",
            "prompt": [{"type": "text", "text": "first"}],
        })
        # Retry with the SAME idempotencyKey MUST NOT enqueue a second turn.
        p1_dup, _ = await _rpc(ws, 3, "session/prompt", {
            "sessionId": sid,
            "idempotencyKey": "k-1",
            "prompt": [{"type": "text", "text": "first"}],
        })
        assert p1_dup["result"]["messageId"] == p1["result"]["messageId"]

        # Queue a second distinct prompt while the first is still running.
        await _rpc(ws, 4, "session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "second"}],
        })
        await asyncio.sleep(0.05)
        assert order == ["start:first"]

        gate_first.set()
        await _collect_until_idle(ws)
        await _collect_until_idle(ws)
        assert order == ["start:first", "end:first", "start:second", "end:second"]
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_session_cancel_stops_active_turn_and_clears_queued_prompts(tmp_path: Path):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    ran_second = False

    async def runner(session_id: str, prompt_text: str):
        nonlocal ran_second
        if prompt_text == "second":
            ran_second = True
        started.set()
        try:
            await asyncio.sleep(30.0)
            yield (AssistantTextDelta(text="never"), None)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "first"}],
        })
        await _rpc(ws, 3, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "second"}],
        })
        await asyncio.wait_for(started.wait(), timeout=3.0)

        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": sid},
        }))
        frames = await _collect_until_idle(ws)
        assert cancelled.is_set()
        assert frames[-1]["params"]["update"]["stopReason"] == "cancelled"
        await asyncio.sleep(0.05)
        assert ran_second is False
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_pause_everything_refuses_new_acp_turns(tmp_path: Path):
    ran: list[str] = []

    async def runner(session_id: str, prompt_text: str):
        ran.append(prompt_text)
        yield (AssistantTextDelta(text="resumed ok"), None)
        yield (
            AssistantTurnComplete(
                message=ConversationMessage(role="assistant", content=[TextBlock(text="resumed ok")]),
                usage=None,
                stop_reason=None,
            ),
            None,
        )

    state = pause.PauseState(tmp_path / "pause.json")
    prev = pause.installed()
    pause.install(state)
    state.pause(by="owner", reason="maintenance")
    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        # While paused, session/prompt refuses BEFORE durable insert and does
        # not poison the client's idempotencyKey.
        resp, _ = await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "hello"}],
            "idempotencyKey": "k-paused-retry",
        })
        assert "error" in resp
        assert "paused" in resp["error"]["message"].lower()
        assert ran == []
        assert world.store.get_all_messages(sid) == []

        # After resume, retrying with the SAME idempotencyKey runs cleanly.
        state.resume(by="owner")
        resp2, pre2 = await _rpc(ws, 3, "session/prompt", {
            "sessionId": sid,
            "prompt": [{"type": "text", "text": "hello"}],
            "idempotencyKey": "k-paused-retry",
        })
        assert "result" in resp2
        frames = pre2 + await _collect_until_idle(ws)
        assert frames[-1]["params"]["update"]["stopReason"] == "end_turn"
        assert ran == ["hello"]
        await ws.close()
    finally:
        await world.bridge.stop()
        pause.install(prev)


@pytest.mark.asyncio
async def test_pause_everything_cancels_active_acp_turn_and_withdraws_pending_approvals(tmp_path: Path):
    """Pause Everything cancels an in-flight ACP turn (even while blocked on an
    approval), drains queued prompts, and withdraws its pending approval."""
    turn_started = asyncio.Event()
    turn_cancelled = asyncio.Event()
    ran_prompts: list[str] = []
    req_holder: list[str] = []

    async def runner(session_id: str, prompt_text: str):
        ran_prompts.append(prompt_text)
        turn_started.set()
        try:
            await world.queue.request_approval(
                tool_name="write_file",
                description="Write while pausing",
                session_id=session_id,
            )
            yield (AssistantTextDelta(text="should never run"), None)
        except asyncio.CancelledError:
            turn_cancelled.set()
            raise

    state = pause.PauseState(tmp_path / "pause.json")
    prev = pause.installed()
    pause.install(state)
    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "first"}],
        })
        await asyncio.wait_for(turn_started.wait(), timeout=3.0)
        # Queue a second prompt while turn 1 is blocked on approval.
        await _rpc(ws, 3, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "queued-second"}],
        })
        await asyncio.sleep(0.1)
        assert len(world.queue.pending) == 1
        req_holder.append(next(iter(world.queue.pending)))

        # Trigger Pause Everything (same mechanism pause_routes uses).
        state.pause(by="owner", reason="emergency")
        for task in pause.running_turn_tasks():
            task.cancel()
        await pause.run_pause_callbacks()

        await asyncio.wait_for(turn_cancelled.wait(), timeout=3.0)
        await asyncio.sleep(0.1)
        assert ran_prompts == ["first"]
        assert world.queue.pending == {}
        finished = world.queue.finished(req_holder[0])
        assert finished is not None and finished[0] == "withdrawn"
        await ws.close()
    finally:
        await world.bridge.stop()
        pause.install(prev)


@pytest.mark.asyncio
async def test_session_delete_mid_turn_awaits_teardown_and_stays_tombstoned(tmp_path: Path):
    """Deleting a session mid-turn must await turn teardown before writing the
    tombstone so late cleanup writes can never resurrect the deleted session."""
    turn_started = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def runner(session_id: str, prompt_text: str):
        turn_started.set()
        try:
            await asyncio.sleep(30.0)
            yield (AssistantTextDelta(text="never"), None)
        finally:
            # Simulate ws_server's persist_loop_result writing late rows on cancel.
            await asyncio.sleep(0.05)
            import time as _time
            from prometheus.memory.lcm_types import MessagePart

            world.store.insert_message(
                MessagePart(
                    session_id=session_id,
                    role="assistant",
                    content="late-cleanup-row",
                    timestamp=_time.time(),
                    provenance="assistant",
                    is_trusted=True,
                ),
                append=True,
            )
            cleanup_finished.set()

    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]
        await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "long"}],
        })
        await asyncio.wait_for(turn_started.wait(), timeout=3.0)

        del_resp, _ = await _rpc(ws, 3, "session/delete", {"sessionId": sid})
        assert "result" in del_resp
        assert cleanup_finished.is_set(), "session/delete returned before turn teardown finished"
        # Tombstone must hold: resuming the deleted session returns -32002.
        res_resp, _ = await _rpc(ws, 4, "session/resume", {"sessionId": sid, "cwd": str(tmp_path)})
        assert res_resp["error"]["code"] == -32002
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_session_cancel_followed_immediately_by_new_prompt_runs_second_prompt(tmp_path: Path):
    """Sending session/prompt immediately after session/cancel must NOT lose
    the second prompt to the cancelled worker's cleanup."""
    first_started = asyncio.Event()
    ran: list[str] = []

    async def runner(session_id: str, prompt_text: str):
        ran.append(prompt_text)
        if prompt_text == "first":
            first_started.set()
            await asyncio.sleep(30.0)
        yield (AssistantTextDelta(text=f"reply:{prompt_text}"), None)
        yield (
            AssistantTurnComplete(
                message=ConversationMessage(role="assistant", content=[TextBlock(text=f"reply:{prompt_text}")]),
                usage=None,
                stop_reason=None,
            ),
            None,
        )

    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]
        await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "first"}],
        })
        await asyncio.wait_for(first_started.wait(), timeout=3.0)

        # Send cancel notification immediately followed by a brand-new prompt.
        await ws.send(json.dumps({
            "jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid},
        }))
        resp2, pre2 = await _rpc(ws, 3, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "second"}],
        })
        assert "result" in resp2

        # Collect updates until we see the second prompt complete cleanly.
        collected = list(pre2)
        deadline = asyncio.get_running_loop().time() + 5.0
        saw_second_reply = False
        while asyncio.get_running_loop().time() < deadline:
            for f in collected:
                u = (f.get("params") or {}).get("update") or {}
                if u.get("sessionUpdate") == "agent_message_chunk":
                    if "reply:second" in ((u.get("content") or {}).get("text") or ""):
                        saw_second_reply = True
                if saw_second_reply and u.get("sessionUpdate") == "state_update" and u.get("state") == "idle":
                    break
            else:
                collected.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0)))
                continue
            break
        assert saw_second_reply is True
        assert ran == ["first", "second"]
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_requires_action_recovers_to_running_after_editor_and_beacon_approval(tmp_path: Path):
    """After an editor allow_once OR Beacon approval following silence, the
    session transitions requires_action -> running -> idle; on cancel, no
    spurious running update is emitted before idle(cancelled)."""
    async def runner(session_id: str, prompt_text: str):
        res = await world.queue.request_approval(
            tool_name="write_file",
            description=f"Approve {prompt_text}",
            session_id=session_id,
        )
        yield (AssistantTextDelta(text=f"result:{res.value}"), None)
        yield (
            AssistantTurnComplete(
                message=ConversationMessage(role="assistant", content=[TextBlock(text=f"result:{res.value}")]),
                usage=None,
                stop_reason=None,
            ),
            None,
        )

    world = await _make_world(tmp_path, turn_runner=runner, permission_timeout=0.15)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        # Case 1: Editor answers allow_once -> requires_action -> running -> idle.
        _, pre = await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "editor-allow"}],
        })
        frames = list(pre)
        perm_req = None
        for _ in range(10):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            if msg.get("method") == "session/request_permission":
                perm_req = msg
                break
            frames.append(msg)
        assert perm_req is not None
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
        }))
        frames += await _collect_until_idle(ws)
        states = [
            f["params"]["update"]["state"]
            for f in frames
            if f.get("method") == "session/update"
            and f["params"]["update"].get("sessionUpdate") == "state_update"
        ]
        assert states == ["running", "requires_action", "running", "idle"], states

        # Case 2: Editor stays silent past timeout; Beacon approves later -> running -> idle.
        _, pre2 = await _rpc(ws, 3, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "beacon-after-silence"}],
        })
        frames2 = list(pre2)
        for _ in range(10):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            if msg.get("method") == "session/request_permission":
                break
            frames2.append(msg)
        await asyncio.sleep(0.25)  # past 0.15s permission timeout
        req_id = next(iter(world.queue.pending))
        assert await world.queue.approve(
            req_id,
            by=Approver(kind="device-token", id="beacon-1", name="Beacon"),
            scope="once",
        ) is True
        frames2 += await _collect_until_idle(ws)
        states2 = [
            f["params"]["update"]["state"]
            for f in frames2
            if f.get("method") == "session/update"
            and f["params"]["update"].get("sessionUpdate") == "state_update"
        ]
        assert states2 == ["running", "requires_action", "running", "idle"], states2

        # Case 3: session/cancel while pending -> NO spurious "running" before idle(cancelled).
        _, pre3 = await _rpc(ws, 4, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "cancel-while-pending"}],
        })
        frames3 = list(pre3)
        for _ in range(10):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            if msg.get("method") == "session/request_permission":
                break
            frames3.append(msg)
        await ws.send(json.dumps({
            "jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid},
        }))
        frames3 += await _collect_until_idle(ws)
        states3 = [
            (f["params"]["update"]["state"], f["params"]["update"].get("stopReason"))
            for f in frames3
            if f.get("method") == "session/update"
            and f["params"]["update"].get("sessionUpdate") == "state_update"
        ]
        assert states3 == [("running", None), ("requires_action", None), ("idle", "cancelled")], states3
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_forged_allow_always_and_cross_client_spoof_and_queues_withdraw(tmp_path: Path):
    """Forged allow_always, cross-client spoofed JSON-RPC permission replies,
    and ApprovalQueues.withdraw delegation."""
    from prometheus.permissions.approval_queue import ApprovalQueues

    world = await _make_world(tmp_path)
    try:
        ws_a = await _connect_and_init(world, world.client_a["token"])
        ws_b = await _connect_and_init(world, world.client_b["token"])
        sid_a = (await _rpc(ws_a, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        approval_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="write_file",
                description="Ordinary write for spoof test",
                session_id=sid_a,
                grant_file_path=str(tmp_path / "f.txt"),
            )
        )
        perm_req = None
        for _ in range(5):
            msg = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=3.0))
            if msg.get("method") == "session/request_permission":
                perm_req = msg
                break
        assert perm_req is not None

        # Client B attempts to spoof a JSON-RPC response using Client A's rpc id.
        await ws_b.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
        }))
        await asyncio.sleep(0.1)
        assert not approval_task.done()

        # Client A attempts to forge allow_always -> ignored (stays pending, zero grants).
        await ws_a.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "allow_always"}},
        }))
        await asyncio.sleep(0.1)
        assert not approval_task.done()
        assert world.gate._grants == []

        # ApprovalQueues.withdraw delegates to the owning queue and returns False for unknown ids.
        queues = ApprovalQueues(world.queue)
        req_id = next(iter(world.queue.pending))
        assert await queues.withdraw("unknown-id", why="test") is False
        assert await queues.withdraw(req_id, why="test-withdraw") is True
        assert await asyncio.wait_for(approval_task, timeout=3.0) is ApprovalResult.DENIED
        finished = world.queue.finished(req_id)
        assert finished is not None and finished[0] == "withdrawn"

        await ws_a.close()
        await ws_b.close()
    finally:
        await world.bridge.stop()


# ---------------------------------------------------------------------------
# A4-3: Approval routing, D13 critical/once-only, silence, disconnect, ownership
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ordinary_approval_over_acp_is_once_only_and_creates_no_grants(tmp_path: Path):
    world = await _make_world(tmp_path)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        approval_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="write_file",
                description="Write README.md",
                session_id=sid,
                grant_file_path=str(tmp_path / "README.md"),
            )
        )

        perm_req = None
        for _ in range(5):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            if msg.get("method") == "session/request_permission":
                perm_req = msg
                break
        assert perm_req is not None
        parsed = types.RequestPermissionRequest.model_validate(perm_req["params"])
        option_kinds = [o.kind for o in parsed.options]
        assert option_kinds == ["allow_once", "reject_once"]
        assert "allow_always" not in option_kinds

        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
        }))

        approved = await asyncio.wait_for(approval_task, timeout=5.0)
        assert approved is ApprovalResult.APPROVED
        # D13: ACP approvals are once-only and NEVER create remembered grants.
        assert world.gate._grants == []
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_critical_approval_offers_reject_only_and_refuses_forged_allow(tmp_path: Path):
    world = await _make_world(tmp_path)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        approval_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="bash",
                description="Push branch to origin",
                arguments={"command": "git push origin main"},
                grant_command="git push origin main",
                session_id=sid,
            )
        )

        perm_req = None
        for _ in range(5):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            if msg.get("method") == "session/request_permission":
                perm_req = msg
                break
        assert perm_req is not None
        parsed = types.RequestPermissionRequest.model_validate(perm_req["params"])
        # Critical requests MUST offer reject-only options.
        assert [o.kind for o in parsed.options] == ["reject_once"]

        # Even if a hostile ACP client forges optionId="allow_once", ApprovalQueue
        # refuses it and keeps the critical request PENDING for a person in Beacon.
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
        }))
        await asyncio.sleep(0.1)
        assert not approval_task.done()
        assert len(world.queue.pending) == 1

        # A paired Beacon device can still approve the pending critical request.
        req_id = next(iter(world.queue.pending))
        ok = await world.queue.approve(
            req_id,
            by=Approver(kind="device-token", id="beacon-phone", name="Beacon"),
            scope="once",
        )
        assert ok is True
        assert await asyncio.wait_for(approval_task, timeout=5.0) is ApprovalResult.APPROVED
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_critical_approval_may_be_rejected_over_acp(tmp_path: Path):
    world = await _make_world(tmp_path)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        approval_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="bash",
                description="Push branch to origin",
                arguments={"command": "git push origin main"},
                grant_command="git push origin main",
                session_id=sid,
            )
        )

        perm_req = None
        for _ in range(5):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            if msg.get("method") == "session/request_permission":
                perm_req = msg
                break
        assert perm_req is not None
        await ws.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "reject_once"}},
        }))
        approved = await asyncio.wait_for(approval_task, timeout=5.0)
        assert approved is ApprovalResult.DENIED
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_silence_never_denies_and_leaves_request_pending_in_beacon(tmp_path: Path):
    world = await _make_world(tmp_path, permission_timeout=0.15)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        approval_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="write_file",
                description="Write draft.md",
                session_id=sid,
            )
        )

        # Wait past the ACP client permission wait timeout WITHOUT answering.
        await asyncio.sleep(0.35)
        assert not approval_task.done()
        assert len(world.queue.pending) == 1

        # Owner approves it in Beacon after ACP client stayed silent.
        req_id = next(iter(world.queue.pending))
        assert await world.queue.approve(
            req_id,
            by=Approver(kind="device-token", id="beacon-1", name="Beacon"),
            scope="once",
        ) is True
        assert await asyncio.wait_for(approval_task, timeout=5.0) is ApprovalResult.APPROVED
        await ws.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_disconnect_cancels_turn_withdraws_ordinary_and_never_denies_critical(tmp_path: Path):
    turn_started = asyncio.Event()
    turn_cancelled = asyncio.Event()

    async def runner(session_id: str, prompt_text: str):
        turn_started.set()
        try:
            await asyncio.sleep(30.0)
            yield (AssistantTextDelta(text="never"), None)
        except asyncio.CancelledError:
            turn_cancelled.set()
            raise

    world = await _make_world(tmp_path, turn_runner=runner)
    try:
        ws = await _connect_and_init(world, world.client_a["token"])
        sid = (await _rpc(ws, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        await _rpc(ws, 2, "session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "work"}],
        })
        await asyncio.wait_for(turn_started.wait(), timeout=3.0)

        ordinary_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="write_file",
                description="Ordinary write",
                session_id=sid,
            )
        )
        critical_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="bash",
                description="Critical push",
                arguments={"command": "git push origin main"},
                grant_command="git push origin main",
                session_id=sid,
            )
        )
        await asyncio.sleep(0.1)
        assert len(world.queue.pending) == 2
        ordinary_id = next(
            rid for rid, a in world.queue.pending.items() if a.tool_name == "write_file"
        )
        critical_id = next(
            rid for rid, a in world.queue.pending.items() if a.tool_name == "bash"
        )

        # Simulate socket death.
        await ws.close()
        await asyncio.wait_for(turn_cancelled.wait(), timeout=3.0)
        await asyncio.sleep(0.1)

        # §5(c): Ordinary request is WITHDRAWN (not denied); critical request
        # stays pending and is NEVER denied by disconnect.
        assert ordinary_task.done()
        finished = world.queue.finished(ordinary_id)
        assert finished is not None and finished[0] == "withdrawn"
        assert not critical_task.done()
        assert critical_id in world.queue.pending

        # Clean up the still-pending critical request via Beacon approval.
        await world.queue.approve(
            critical_id,
            by=Approver(kind="device-token", id="beacon-1", name="Beacon"),
            scope="once",
        )
        await asyncio.wait_for(critical_task, timeout=3.0)
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_foreign_device_never_receives_another_devices_permission_prompt(tmp_path: Path):
    world = await _make_world(tmp_path)
    try:
        ws_a = await _connect_and_init(world, world.client_a["token"])
        ws_b = await _connect_and_init(world, world.client_b["token"])
        sid_a = (await _rpc(ws_a, 1, "session/new", {"cwd": str(tmp_path)}))[0]["result"]["sessionId"]

        approval_task = asyncio.create_task(
            world.queue.request_approval(
                tool_name="write_file",
                description="Client A write",
                session_id=sid_a,
            )
        )

        # Client A receives the prompt; Client B must receive NOTHING.
        perm_req = None
        for _ in range(5):
            msg = json.loads(await asyncio.wait_for(ws_a.recv(), timeout=3.0))
            if msg.get("method") == "session/request_permission":
                perm_req = msg
                break
        assert perm_req is not None

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ws_b.recv(), timeout=0.2)

        await ws_a.send(json.dumps({
            "jsonrpc": "2.0",
            "id": perm_req["id"],
            "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
        }))
        assert await asyncio.wait_for(approval_task, timeout=3.0) is ApprovalResult.APPROVED
        await ws_a.close()
        await ws_b.close()
    finally:
        await world.bridge.stop()


@pytest.mark.asyncio
async def test_acp_workspace_validation_refuses_root_denied_and_files_and_keeps_remote_unbound(tmp_path: Path):
    """Every ACP cwd (new and resume) goes through validate_workspace_path:
    - '/', '~/.ssh', expanded ~/.ssh, configured denied_paths (and nonexistent
      children under them), and regular files are refused with single-line -32602
      and bind nothing (nor mint orphan ownership).
    - A valid existing directory is bound in session_workspaces.
    - A nonexistent absolute path (remote editor) creates the session unbound
      (get_session_workspace is None) while session/list still displays cwd
      (even across a fresh reconnect).
    """
    denied_dir = tmp_path / "forbidden"
    denied_dir.mkdir()
    regular_file = tmp_path / "not-a-dir.txt"
    regular_file.write_text("hi\n", encoding="utf-8")
    valid_dir = tmp_path / "project"
    valid_dir.mkdir()
    remote_cwd = str(tmp_path / "remote-machine-only" / "repo")

    world = await _make_world(
        tmp_path,
        security_config={"denied_paths": [str(denied_dir), "/*/.ssh"]},
    )
    try:
        ws = await _connect_and_init(world, world.client_a["token"])

        # 1. Refused on session/new: "/", "~/.ssh", expanded ~/.ssh, denied_paths,
        #    nonexistent child under denied_paths, and regular file.
        ssh_expanded = str(Path.home() / ".ssh")
        bad_cwds = [
            "/",
            "~/.ssh",
            ssh_expanded,
            str(Path.home() / ".ssh" / "nonexistent-sub"),
            str(denied_dir),
            str(denied_dir / "nonexistent-sub"),
            str(regular_file),
        ]
        req_id = 1
        for bad in bad_cwds:
            resp, _ = await _rpc(ws, req_id, "session/new", {"cwd": bad})
            req_id += 1
            assert "error" in resp, f"expected -32602 for cwd={bad!r}, got {resp}"
            assert resp["error"]["code"] == -32602, (bad, resp)
            assert "\n" not in resp["error"]["message"], (bad, resp["error"]["message"])
        # No orphan device-owned sessions or workspace bindings created.
        assert world.devices.owned_session_ids(world.client_a["id"]) == set()

        # 2. Valid local directory -> created AND bound in session_workspaces.
        ok_resp, _ = await _rpc(ws, req_id, "session/new", {"cwd": str(valid_dir)})
        req_id += 1
        valid_sid = ok_resp["result"]["sessionId"]
        assert world.store.get_session_workspace(valid_sid) == str(valid_dir.resolve())

        # 3. session/resume with bad cwds -> refused -32602, existing binding unchanged.
        for bad in ("/", "~/.ssh", ssh_expanded, str(denied_dir), str(regular_file)):
            r_resp, _ = await _rpc(ws, req_id, "session/resume", {"sessionId": valid_sid, "cwd": bad})
            req_id += 1
            assert r_resp["error"]["code"] == -32602, (bad, r_resp)
            assert "\n" not in r_resp["error"]["message"]
            assert world.store.get_session_workspace(valid_sid) == str(valid_dir.resolve())

        # 4. Nonexistent absolute path (remote editor) -> created UNBOUND, list shows client cwd.
        rem_resp, _ = await _rpc(ws, req_id, "session/new", {"cwd": remote_cwd})
        req_id += 1
        remote_sid = rem_resp["result"]["sessionId"]
        assert world.store.get_session_workspace(remote_sid) is None
        # Insert a user message so the durable session index lists it.
        p_resp, _ = await _rpc(ws, req_id, "session/prompt", {
            "sessionId": remote_sid, "prompt": [{"type": "text", "text": "hello remote"}],
        })
        req_id += 1
        assert "result" in p_resp

        # Verify session/list on a FRESH reconnect still shows remote_cwd while unbound.
        await ws.close()
        ws2 = await _connect_and_init(world, world.client_a["token"])
        list_resp, _ = await _rpc(ws2, 1, "session/list", {"cwd": remote_cwd})
        sessions = list_resp["result"]["sessions"]
        assert len(sessions) == 1
        assert sessions[0]["sessionId"] == remote_sid
        assert sessions[0]["cwd"] == remote_cwd
        assert world.store.get_session_workspace(remote_sid) is None

        # 5. session/resume of a previously bound session with a nonexistent remote cwd
        #    clears the local workspace binding so turns run unbound.
        res_rem, _ = await _rpc(ws2, 2, "session/resume", {"sessionId": valid_sid, "cwd": remote_cwd})
        assert "result" in res_rem
        assert world.store.get_session_workspace(valid_sid) is None
        await ws2.close()
    finally:
        await world.bridge.stop()
