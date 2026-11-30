"""A background task's end alerts a device at most once per session per window.

2026-11-30, on the mini: one Telegram turn's model called ``task_create`` about 247 times in 12 minutes, every
task ended at once, and the owner's phone got a "Task finished" alert for each (231 in all) with Beacon closed.
The window makes a loop like that one alert per session (one per kind: a failure still alerts after a success); approvals, pauses, turn ends and coding runs keep
alerting as before.
"""

from __future__ import annotations

import asyncio
import types

from prometheus.config.device_store import DeviceStore
from prometheus.push.dispatcher import TASK_ALERT_WINDOW_SECONDS, PushDispatcher


class _FakeSender:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.config = types.SimpleNamespace(topic="com.oaralabs.beacon")

    async def send(self, **kw):
        from prometheus.push.apns import SendResult

        self.sent.append(kw)
        return SendResult(outcome="ok", status=200)


class _Bridge:
    _ws_identity: dict = {}


class _Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


def _signal(kind: str, payload: dict):
    return types.SimpleNamespace(kind=kind, payload=payload, source="test")


def _setup(tmp_path, *phones: str):
    store = DeviceStore(tmp_path / "devices.db")
    for token in phones:
        minted = store.mint_owner(token, "ios", by="test")
        assert store.set_push(minted["id"], token, "sandbox", "com.oaralabs.beacon")
    sender, clock = _FakeSender(), _Clock()
    dispatcher = PushDispatcher(store, sender, _Bridge(), now=clock, node_pub=lambda: None)
    return dispatcher, sender, clock


def _categories(sender) -> list[str]:
    return [s["payload"]["aps"].get("category") for s in sender.sent]


def _send(dispatcher, kind: str, **payload) -> None:
    asyncio.run(dispatcher.on_signal(_signal(kind, payload)))


def test_a_loop_of_task_ends_in_one_session_is_one_alert(tmp_path):
    dispatcher, sender, clock = _setup(tmp_path, "tok-phone")
    for i in range(200):
        clock.t += 3  # 200 tasks over 10 minutes, the shape the mini saw
        _send(dispatcher, "task_completed" if i % 3 else "task_failed", session_id="telegram:1", task_id=f"t{i}")
    # One per kind per window: 600 s of ends is at most six windows for each of the two kinds, never 200.
    assert 2 <= len(sender.sent) <= 2 * (int(600 / TASK_ALERT_WINDOW_SECONDS) + 1)
    assert set(_categories(sender)) == {"TASK"}


def test_a_failure_after_a_success_still_alerts(tmp_path):
    dispatcher, sender, _clock = _setup(tmp_path, "tok-phone")
    _send(dispatcher, "task_completed", session_id="s1", task_id="a")
    _send(dispatcher, "task_failed", session_id="s1", task_id="b")
    _send(dispatcher, "task_failed", session_id="s1", task_id="c")
    assert [s["payload"]["aps"]["alert"]["title"] for s in sender.sent] == ["Task finished", "Task failed"]


def test_the_window_reopens(tmp_path):
    dispatcher, sender, clock = _setup(tmp_path, "tok-phone")
    _send(dispatcher, "task_completed", session_id="s1", task_id="a")
    clock.t += TASK_ALERT_WINDOW_SECONDS - 1
    _send(dispatcher, "task_completed", session_id="s1", task_id="b")
    assert len(sender.sent) == 1
    clock.t += 2
    _send(dispatcher, "task_completed", session_id="s1", task_id="c")
    assert len(sender.sent) == 2


def test_each_session_and_each_device_has_its_own_window(tmp_path):
    dispatcher, sender, _clock = _setup(tmp_path, "tok-a", "tok-b")
    _send(dispatcher, "task_completed", session_id="s1", task_id="a")
    _send(dispatcher, "task_completed", session_id="s2", task_id="b")
    _send(dispatcher, "task_completed", session_id="s1", task_id="c")  # inside s1's window on both phones
    tokens = sorted(s["apns_token"] for s in sender.sent)
    assert tokens == ["tok-a", "tok-a", "tok-b", "tok-b"]


def test_turn_ends_coding_runs_approvals_and_pauses_are_not_throttled(tmp_path):
    dispatcher, sender, _clock = _setup(tmp_path, "tok-phone")
    _send(dispatcher, "task_completed", session_id="s1", task_id="a")
    for _ in range(3):
        _send(dispatcher, "turn_completed", session_id="s1")
        _send(dispatcher, "coding_complete", session_id="s1", task_id="c")
    _send(dispatcher, "approval_pending", request_id="r1", tool_name="bash", description="ls", expires_at=0)
    asyncio.run(dispatcher.push_paused(types.SimpleNamespace(by="owner", since=0)))
    cats = _categories(sender)
    assert cats.count("TASK") == 1 + 3          # the first task end, then every coding run
    assert cats.count("TURN") == 3
    assert cats.count("APPROVAL") == 1
    assert len(sender.sent) == 1 + 3 + 3 + 1 + 1


def test_a_skipped_alert_is_logged(tmp_path, caplog):
    dispatcher, sender, _clock = _setup(tmp_path, "tok-phone")
    caplog.set_level("INFO", logger="prometheus.push.dispatcher")
    _send(dispatcher, "task_completed", session_id="s1", task_id="a")
    _send(dispatcher, "task_completed", session_id="s1", task_id="b")
    assert len(sender.sent) == 1
    assert any("skipped" in r.getMessage() for r in caplog.records)


def test_the_window_memory_is_bounded(tmp_path):
    from prometheus.push import dispatcher as mod

    dispatcher, _sender, _clock = _setup(tmp_path, "tok-phone")
    for i in range(mod.TASK_ALERTS_REMEMBERED + 50):
        _send(dispatcher, "task_completed", session_id=f"s{i}", task_id="t")
    assert len(dispatcher._task_alerted_at) == mod.TASK_ALERTS_REMEMBERED
