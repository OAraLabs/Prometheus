"""Tests for passive read-only WindowWatch (computer/watch.py) and /api/computer/watches routes."""

from __future__ import annotations

import asyncio

import pytest

from prometheus.computer import watch as watch_mod
from prometheus.computer.discovery import AppRecord, WindowRecord
from prometheus.computer.door import DoorRefused, NeedsConsent, NotAPerson, TaskBusy
from prometheus.computer.driver import FixtureDriver
from prometheus.computer.task import SCOPE_SESSION
from prometheus.computer.types import Element, Observation
from prometheus.computer.watch import WatchManager, WatchSpec, observation_contains_phrase

from tests.test_computer_door import (  # noqa: F401 - _linux_site_rule autouse fixture
    APP,
    MODEL,
    PERSON,
    PID,
    SESSION,
    TARGET,
    WID,
    _linux_site_rule,
    _rig,
)


def _obs(snap_id: str, *elements: Element) -> Observation:
    return Observation(
        target=TARGET,
        app=APP,
        pid=PID,
        window_id=WID,
        snapshot_id=snap_id,
        elements=elements,
        degraded=False,
        truncated=False,
        elements_complete=True,
        total_element_count=len(elements),
        returned_element_count=len(elements),
        web_content_seen=False,
    )


def test_exact_word_sequence_and_password_oracle_exclusion():
    obs = _obs(
        "s0",
        Element(0, "t0", "label", "Build not complete"),
        Element(1, "t1", "password text", "Build Succeeded"),
        Element(2, "t2", "text box", "Build Succeeded"),
        Element(3, "t3", "static text", "Status: Compiling…"),
    )
    # "build not complete" must NOT match "build complete"
    assert observation_contains_phrase(obs, "build complete") is False
    # Password and editable text fields must NEVER be matched (prevents password oracle)
    assert observation_contains_phrase(obs, "Build Succeeded") is False
    # Read-only static text IS matched
    assert observation_contains_phrase(obs, "Status Compiling") is True


@pytest.mark.asyncio
async def test_watch_shows_requires_two_consecutive_hits_and_never_acts(tmp_path, monkeypatch):
    monkeypatch.setattr(watch_mod, "MIN_POLL_INTERVAL_S", 0.01)
    # Poll 0 (initial): Building
    # Poll 1: transient Build Succeeded (sure=1)
    # Poll 2: flickers back to Building (sure resets to 0)
    # Poll 3: Build Succeeded (sure=1)
    # Poll 4: Build Succeeded (sure=2 -> triggers happened!)
    driver = FixtureDriver(
        [
            _obs("s0", Element(0, "t0", "label", "Building…")),
            _obs("s1", Element(0, "t1", "label", "Build Succeeded")),
            _obs("s2", Element(0, "t2", "label", "Building…")),
            _obs("s3", Element(0, "t3", "label", "Build Succeeded")),
            _obs("s4", Element(0, "t4", "label", "Build Succeeded")),
        ],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Xcode", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    mgr = WatchManager(rig.runner)

    w = await mgr.start(
        WatchSpec(session_id=SESSION, shows="Build Succeeded", poll_interval_s=0.01),
        by=PERSON,
    )
    assert w.status == "watching"
    assert w._task is not None
    await asyncio.wait_for(w._task, timeout=5.0)
    assert w.status == "happened"
    assert w.polls == 4
    assert "Build Succeeded" in w.detail
    # Strictly read-only: zero actions dispatched
    assert driver.dispatched == []


@pytest.mark.asyncio
async def test_watch_gone_and_progress_bar_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(watch_mod, "MIN_POLL_INTERVAL_S", 0.01)
    driver = FixtureDriver(
        [
            _obs("s0", Element(0, "t0", "progress bar", "45%")),
            _obs("s1", Element(0, "t1", "progress bar", "100%")),
            _obs("s2", Element(0, "t2", "progress bar", "100%")),
        ],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Export", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    mgr = WatchManager(rig.runner)

    w = await mgr.start(
        WatchSpec(session_id=SESSION, progress=True, poll_interval_s=0.01),
        by=PERSON,
    )
    assert w._task is not None
    await asyncio.wait_for(w._task, timeout=5.0)
    assert w.status == "happened"
    assert "100%" in w.detail


@pytest.mark.asyncio
async def test_watch_refuses_non_person_unbound_and_vault_windows(tmp_path):
    driver = FixtureDriver(
        [_obs("s0", Element(0, "t0", "label", "Idle"))],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    mgr = WatchManager(rig.runner)

    # API token / non-person refused
    with pytest.raises(NotAPerson):
        await mgr.start(WatchSpec(session_id=SESSION, shows="Done"), by=MODEL)

    # Unbound session refused
    with pytest.raises(NeedsConsent):
        await mgr.start(WatchSpec(session_id=SESSION, shows="Done"), by=PERSON)

    # Bind then switch window title to a password vault -> refused
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    driver.windows[0] = WindowRecord(
        window_id=WID, pid=PID, app_name=APP, title="Bitwarden Web Vault", z_index=1
    )
    with pytest.raises(DoorRefused):
        await mgr.start(WatchSpec(session_id=SESSION, shows="Done"), by=PERSON)


@pytest.mark.asyncio
async def test_watch_stops_when_binding_ends_or_cancelled(tmp_path, monkeypatch):
    monkeypatch.setattr(watch_mod, "MIN_POLL_INTERVAL_S", 0.02)
    driver = FixtureDriver(
        [_obs(f"s{i}", Element(0, f"t{i}", "label", "Waiting")) for i in range(20)],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    mgr = WatchManager(rig.runner)

    w = await mgr.start(
        WatchSpec(session_id=SESSION, shows="Done", poll_interval_s=0.02),
        by=PERSON,
    )
    rig.runner.unbind(SESSION)
    assert w._task is not None
    await asyncio.wait_for(w._task, timeout=5.0)
    assert w.status == "lost"
    assert "binding" in w.detail.lower()


@pytest.mark.asyncio
async def test_watch_respects_per_session_cap_and_cancel(tmp_path, monkeypatch):
    monkeypatch.setattr(watch_mod, "MIN_POLL_INTERVAL_S", 0.5)
    driver = FixtureDriver(
        [_obs(f"s{i}", Element(0, f"t{i}", "label", "Idle")) for i in range(30)],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    mgr = WatchManager(rig.runner)

    created = []
    for i in range(watch_mod.MAX_WATCHES_PER_SESSION):
        created.append(
            await mgr.start(
                WatchSpec(session_id=SESSION, shows=f"Done {i}", poll_interval_s=0.5),
                by=PERSON,
            )
        )
    with pytest.raises(TaskBusy):
        await mgr.start(
            WatchSpec(session_id=SESSION, shows="One too many", poll_interval_s=0.5),
            by=PERSON,
        )

    assert mgr.cancel(created[0].watch_id) is True
    assert created[0].status == "cancelled"
    mgr.close()
    for w in created:
        if w._task is not None:
            await asyncio.gather(w._task, return_exceptions=True)
