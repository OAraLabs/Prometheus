"""The Today glance — GET /api/summary/today: counts and titles, zero secrets, zero actions.

A read-only summary for small surfaces (the G2 HUD). The rules pinned here:

* the payload is NARROW: id, status, truncated title, timestamps — never
  arguments, commands, cwd, output, extents or cards;
* a scoped device sees only its OWN sessions' items (the /api/approvals
  ownership rule); the operator sees daemon-wide;
* it is in SCOPED_ALLOWED (pinned in test_route_access.py) and answers nothing
  actionable: no approve/deny/stop lives here.
"""

from __future__ import annotations

import secrets
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.permissions.approval_queue import ApprovalQueue, PendingAction  # noqa: E402
from prometheus.permissions.checker import SecurityGate  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

GLOBAL = "today-glance-global-" + secrets.token_hex(8)


def _task(id, status, session_id, description="a task", ended=None):
    return SimpleNamespace(id=id, type="local_bash", status=status, description=description,
                           cwd="/secret/place", command="cat ~/.config/prometheus/env",
                           session_id=session_id, created_at=time.time() - 100,
                           started_at=time.time() - 90, ended_at=ended,
                           return_code=0 if status == "completed" else 1)


class _Tasks:
    def __init__(self, rows):
        self._rows = rows

    def list_tasks(self):
        return self._rows


@pytest.fixture
def world(tmp_path, monkeypatch):
    devices = DeviceStore(tmp_path / "devices.db")
    app = create_app({"web": {"api_token": GLOBAL}}, session_mgr=SessionManager(), device_store=devices)
    queue = ApprovalQueue(security_gate=SecurityGate())
    app.state.approval_queue = queue
    phone = devices.mint("phone", "ios")
    # A session the phone owns, and one it does not.
    import asyncio

    async def _mk():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                                     headers={"Authorization": f"Bearer {phone['token']}"}) as c:
            return (await c.post("/api/sessions")).json()["session_id"]

    owned_sid = asyncio.run(_mk())
    other_sid = "someone-elses-session"
    mine = PendingAction(request_id="mine1234", tool_name="message", description="send a message",
                         session_id=owned_sid)
    theirs = PendingAction(request_id="their123", tool_name="bash", description="rm something",
                           session_id=other_sid)
    queue.pending[mine.request_id] = mine
    queue.pending[theirs.request_id] = theirs
    rows = [
        _task("t1", "completed", owned_sid, "build the thing " + "x" * 200, ended=time.time() - 5),
        _task("t2", "failed", other_sid, "other device task", ended=time.time() - 1),
        _task("t3", "running", owned_sid, "still going"),
    ]
    monkeypatch.setattr("prometheus.tasks.manager.get_task_manager", lambda: _Tasks(rows))
    return SimpleNamespace(app=app, devices=devices, phone=phone, queue=queue,
                           owned_sid=owned_sid, other_sid=other_sid)


def _client(world, token):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=world.app), base_url="http://test",
                             headers={"Authorization": f"Bearer {token}"}, timeout=10)


async def test_operator_sees_daemon_wide_counts(world):
    async with _client(world, GLOBAL) as c:
        r = await c.get("/api/summary/today")
    assert r.status_code == 200
    body = r.json()
    assert body["approvals"]["pending_count"] == 2
    assert body["tasks"]["counts"] == {"completed": 1, "failed": 1, "running": 1}
    assert {t["id"] for t in body["tasks"]["recent"]} == {"t1", "t2"}   # finished only, newest first
    assert body["tasks"]["recent"][0]["id"] == "t2"


async def test_a_scoped_device_sees_only_its_own(world):
    async with _client(world, world.phone["token"]) as c:
        r = await c.get("/api/summary/today")
    assert r.status_code == 200
    body = r.json()
    assert body["approvals"]["pending_count"] == 1
    assert body["approvals"]["pending"][0]["request_id"] == "mine1234"
    assert body["tasks"]["counts"] == {"completed": 1, "running": 1}    # t2 (other session) invisible
    assert {t["id"] for t in body["tasks"]["recent"]} == {"t1"}


async def test_the_payload_is_narrow(world):
    async with _client(world, GLOBAL) as c:
        body = (await c.get("/api/summary/today")).json()
    for item in body["approvals"]["pending"]:
        assert set(item) == {"request_id", "tool_name", "title", "created_at"}
    for item in body["tasks"]["recent"]:
        assert set(item) == {"id", "status", "title", "ended_at"}
    blob = str(body)
    assert "cat ~/.config" not in blob and "/secret/place" not in blob
    assert all(len(i["title"]) <= 80 for i in body["tasks"]["recent"])


async def test_no_queue_and_no_manager_read_as_empty(world, monkeypatch):
    world.app.state.approval_queue = None
    monkeypatch.setattr("prometheus.tasks.manager.get_task_manager", lambda: None)
    async with _client(world, GLOBAL) as c:
        body = (await c.get("/api/summary/today")).json()
    assert body == {"approvals": {"pending_count": 0, "pending": []},
                    "tasks": {"counts": {}, "recent": []}}