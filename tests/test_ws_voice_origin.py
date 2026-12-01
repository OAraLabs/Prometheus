"""A device marked as a voice node runs every turn under its origin's capability set, whatever route it uses.

permissions/origins.py: "a marked device's turns are voice turns on every route". The origin is derived from the
credential the request or socket authenticated with, never from a body or a frame. These tests cover the
WebSocket's ``send_message`` and ``chat_upload`` (every upload path below it) and the blocking ``POST /api/chat``, and
that a mark that cannot be read runs nothing.
"""

from __future__ import annotations

import asyncio
import base64
import json

import pytest

pytest.importorskip("fastapi")

from prometheus.config.api_token import GLOBAL_IDENTITY, DeviceIdentity  # noqa: E402
from tests.support.device_world import World  # noqa: E402


class Sock:
    def __init__(self) -> None:
        self.frames: list[dict] = []

    async def send(self, raw: str) -> None:
        self.frames.append(json.loads(raw))

    def errors(self) -> list[dict]:
        return [f["payload"] for f in self.frames if f["type"] == "error"]


@pytest.fixture
def world(tmp_path) -> World:
    return World(tmp_path)


def _attach(world: World, identity) -> Sock:
    ws = Sock()
    world.bridge._clients.add(ws)
    world.bridge._ws_identity[ws] = identity
    return ws


def _capture(world: World, monkeypatch) -> list[dict]:
    seen: list[dict] = []

    async def fake_send(session_id, content, **kw):
        seen.append({"session_id": session_id, **kw})

    monkeypatch.setattr(world.bridge, "_handle_send_message", fake_send)
    return seen


def _send(world: World, ws: Sock, kind: str, **payload) -> None:
    asyncio.run(world.bridge._handle_client_message(ws, json.dumps({"type": kind, "payload": payload})))


def _device_a(world: World) -> DeviceIdentity:
    return DeviceIdentity(id=world.a["id"], name="device-a", platform="ios")


def _mark(world: World, origin: str) -> None:
    assert world.devices.set_origin(world.a["id"], origin, by="test")


# ── send_message ───────────────────────────────────────────────────────────────────────────────────────────────

def test_a_voice_box_device_typing_over_the_socket_is_held_to_its_origin(world, monkeypatch):
    _mark(world, "voice_box")
    seen = _capture(world, monkeypatch)
    ws = _attach(world, _device_a(world))
    _send(world, ws, "send_message", session_id="ws-voice-1", content="list my files")
    assert len(seen) == 1
    assert seen[0]["origin"] == "voice_box" and seen[0]["operator"] is False


def test_a_ptt_mark_rides_too(world, monkeypatch):
    _mark(world, "android_ptt")
    seen = _capture(world, monkeypatch)
    _send(world, _attach(world, _device_a(world)), "send_message", session_id="ws-ptt-1", content="hi")
    assert seen[0]["origin"] == "android_ptt"


def test_an_unmarked_scoped_device_is_unchanged(world, monkeypatch):
    seen = _capture(world, monkeypatch)
    _send(world, _attach(world, _device_a(world)), "send_message", session_id="ws-plain-1", content="hi")
    assert "origin" not in seen[0] and seen[0]["operator"] is False


def test_the_operator_is_unchanged(world, monkeypatch):
    seen = _capture(world, monkeypatch)
    _send(world, _attach(world, GLOBAL_IDENTITY), "send_message", session_id="ws-op-1", content="hi")
    assert "origin" not in seen[0] and "operator" not in seen[0]


def test_a_frame_cannot_claim_an_origin(world, monkeypatch):
    seen = _capture(world, monkeypatch)
    _send(world, _attach(world, _device_a(world)), "send_message", session_id="ws-forge-1", content="hi",
          origin="terminal")
    assert "origin" not in seen[0]


def test_an_unreadable_mark_refuses_the_turn(world, monkeypatch):
    seen = _capture(world, monkeypatch)

    def broken(_device_id):
        raise RuntimeError("devices.db is locked")

    monkeypatch.setattr(world.devices, "device_origin", broken)
    ws = _attach(world, _device_a(world))
    _send(world, ws, "send_message", session_id="ws-broken-1", content="hi")
    assert seen == []
    assert ws.errors() and ws.errors()[-1]["kind"] == "unavailable"


# ── chat_upload ────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_document_upload_from_a_voice_box_carries_its_origin(world, monkeypatch):
    _mark(world, "voice_box")
    seen = _capture(world, monkeypatch)
    ws = _attach(world, _device_a(world))
    _send(world, ws, "chat_upload", session_id="ws-voice-up-1", filename="notes.txt",
          content_base64=base64.b64encode(b"remember the milk\n").decode(), mime_type="text/plain", caption="")
    assert seen, "the upload became a message"
    assert all(s.get("origin") == "voice_box" for s in seen)


def test_the_bridge_holds_a_voice_turn_to_the_voice_set():
    """The origin, once it rides, cuts the run to the held profile (the bridge's own _turn_context)."""
    from prometheus.permissions.origins import capability_profile

    profile = capability_profile("voice_box")
    assert profile is not None and profile.held
    assert "bash" not in profile.tools and "write_file" not in profile.tools


def test_the_origin_reaches_the_run_itself(world, monkeypatch):
    """Past the send helper: the agent run is started with the origin (and so with the held context)."""
    _mark(world, "voice_box")
    runs: list[dict] = []

    async def fake_run(session_id, session, **kw):
        runs.append(kw)

    monkeypatch.setattr(world.bridge, "loop_context", object())
    monkeypatch.setattr(world.bridge, "_run_agent", fake_run)
    _send(world, _attach(world, _device_a(world)), "send_message", session_id="ws-voice-run-1", content="hi")
    asyncio.run(asyncio.sleep(0))
    assert runs and runs[0].get("origin") == "voice_box"


@pytest.mark.parametrize("mime,data", [("image/png", b"\x89PNG\r\n\x1a\n")])
def test_an_image_upload_carries_the_origin(world, monkeypatch, mime, data):
    _mark(world, "voice_box")
    seen = _capture(world, monkeypatch)
    _send(world, _attach(world, _device_a(world)), "chat_upload", session_id=f"ws-up-{mime.split('/')[0]}",
          filename="clip." + mime.split("/")[1], content_base64=base64.b64encode(data).decode(), mime_type=mime,
          caption="")
    assert seen, "the upload became a message"
    assert all(s.get("origin") == "voice_box" for s in seen)


def test_a_socket_whose_credential_is_gone_runs_nothing(world, monkeypatch):
    seen = _capture(world, monkeypatch)
    ws = _attach(world, _device_a(world))
    world.bridge._ws_identity.pop(ws)                     # revoked while the frame was being handled
    assert world.bridge.auth_required                     # the World's bridge requires a token
    asyncio.run(world.bridge._origin_or_refuse(ws, "s-gone"))
    assert ws.errors() and ws.errors()[-1]["kind"] == "unavailable"
    assert seen == []


# ── POST /api/chat (the blocking chat route) ───────────────────────────────────────────────────────────────────

class _RecordingLoop:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def run_async(self, **kwargs):
        self.calls.append(dict(kwargs))
        from types import SimpleNamespace
        return SimpleNamespace(text="ok", turns=1, messages=[],
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))


@pytest.fixture
def chat(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from prometheus.config.device_store import DeviceStore
    from prometheus.engine.session import SessionManager
    from prometheus.web.server import create_app

    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    devices = DeviceStore(tmp_path / "devices.db")
    loop = _RecordingLoop()
    app = create_app({"web": {"api_token": "op-token-0123456789abcdef"}}, session_mgr=SessionManager(),
                     device_store=devices, agent_loop=loop)
    app.state.ws_bridge = SimpleNamespace(loop_context=SimpleNamespace(system_prompt="sys"))
    dev = devices.mint("kitchen", "linux")
    return SimpleNamespace(client=TestClient(app), loop=loop, devices=devices, dev=dev,
                           hdr={"Authorization": f"Bearer {dev['token']}"},
                           op={"Authorization": "Bearer op-token-0123456789abcdef"})


def test_a_marked_device_on_the_blocking_chat_route_is_held(chat):
    assert chat.devices.set_origin(chat.dev["id"], "voice_box", by="test")
    r = chat.client.post("/api/chat", json={"session_id": "kitchen-1", "content": "hi"}, headers=chat.hdr)
    assert r.status_code == 200, r.text
    held = chat.loop.calls[0].get("held_profile")
    assert held is not None and held.held and held.name == "origin:voice_box"
    assert "bash" not in held.tools


def test_an_unmarked_device_and_the_operator_are_unchanged_on_the_blocking_route(chat):
    assert chat.client.post("/api/chat", json={"session_id": "plain-1", "content": "hi"},
                            headers=chat.hdr).status_code == 200
    assert chat.client.post("/api/chat", json={"session_id": "op-1", "content": "hi"},
                            headers=chat.op).status_code == 200
    assert all("held_profile" not in c for c in chat.loop.calls)


def test_an_unreadable_mark_on_the_blocking_route_runs_nothing(chat, monkeypatch):
    def broken(_id):
        raise RuntimeError("locked")

    monkeypatch.setattr(chat.devices, "device_origin", broken)
    r = chat.client.post("/api/chat", json={"session_id": "broken-1", "content": "hi"}, headers=chat.hdr)
    assert r.status_code == 503 and chat.loop.calls == []


def test_run_async_keeps_the_hold_through_its_own_turn_task(monkeypatch):
    """run_async re-enters itself inside a task of its own (so a pause can cancel the turn). That re-call must
    carry held_profile: a hold dropped there means POST /api/chat runs a voice device's turn unheld. Driven through
    the REAL AgentLoop.run_async; only run_loop is replaced."""
    import asyncio

    import prometheus.engine.agent_loop as al
    from prometheus.permissions.origins import capability_profile

    seen: dict = {}

    async def fake_run_loop(context, messages, **_kw):
        seen["resolver"] = context.profile_resolver
        if False:
            yield None

    monkeypatch.setattr(al, "run_loop", fake_run_loop)
    held = capability_profile("voice_box")

    class _Provider:
        pass

    loop = al.AgentLoop(provider=_Provider())

    async def _run():
        try:
            await loop.run_async(system_prompt="s", user_message="hi", held_profile=held)
        except Exception:  # noqa: BLE001 — the fake run_loop yields nothing; only the resolver matters here
            pass

    asyncio.run(_run())
    resolver = seen.get("resolver")
    assert resolver is not None, "run_loop was reached without the held profile"
    assert resolver("any-session") is held
