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
    # Window containing ANY password element fails closed for all matching
    pw_obs = _obs(
        "s0",
        Element(0, "t0", "password text", "Build Succeeded"),
        Element(1, "t1", "static text", "Status: Compiling…"),
    )
    assert observation_contains_phrase(pw_obs, "Build Succeeded") is False
    assert observation_contains_phrase(pw_obs, "Status Compiling") is False

    # Clean window without password fields: skips editable fields & requires exact word order
    obs = _obs(
        "s1",
        Element(0, "t0", "label", "Build not complete"),
        Element(1, "t1", "text box", "Build Succeeded"),
        Element(2, "t2", "static text", "Status: Compiling…"),
    )
    assert observation_contains_phrase(obs, "build complete") is False
    assert observation_contains_phrase(obs, "Build Succeeded") is False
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


@pytest.mark.asyncio
async def test_watch_review1_rebind_d19_password_degraded_and_nan(tmp_path, monkeypatch):
    monkeypatch.setattr(watch_mod, "MIN_POLL_INTERVAL_S", 0.01)

    # 1. NaN / Infinity rejected in _validate_spec
    driver = FixtureDriver(
        [_obs("s0", Element(0, "t0", "label", "Idle"))],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    mgr = WatchManager(rig.runner)

    with pytest.raises(DoorRefused):
        await mgr.start(WatchSpec(session_id=SESSION, shows="Done", poll_interval_s=float("nan")), by=PERSON)
    with pytest.raises(DoorRefused):
        await mgr.start(WatchSpec(session_id=SESSION, shows="Done", max_duration_s=float("inf")), by=PERSON)

    # 2. Password element in initial observation refused (prevents synchronous password oracle)
    pw_driver = FixtureDriver(
        [_obs("s0", Element(0, "t0", "password text", "secret"), Element(1, "t1", "label", "Login"))],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
    )
    pw_rig = _rig(tmp_path, [], driver=pw_driver)
    await pw_rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    with pytest.raises(DoorRefused):
        await WatchManager(pw_rig.runner).start(WatchSpec(session_id=SESSION, shows="Done"), by=PERSON)

    # 3. gone mode works cleanly and degraded observations do NOT false-trigger gone
    degraded_obs = Observation(
        target=TARGET, app=APP, pid=PID, window_id=WID, snapshot_id="s-deg",
        elements=(), degraded=True, truncated=False, elements_complete=False,
        total_element_count=0, returned_element_count=0, web_content_seen=False,
    )
    gone_driver = FixtureDriver(
        [
            _obs("s0", Element(0, "t0", "label", "Uploading…")),
            degraded_obs,  # must NOT count as gone!
            _obs("s2", Element(0, "t2", "label", "Uploading…")),
            _obs("s3", Element(0, "t3", "label", "Complete")),
            _obs("s4", Element(0, "t4", "label", "Complete")),
        ],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Uploader", z_index=1)],
    )
    gone_rig = _rig(tmp_path, [], driver=gone_driver)
    await gone_rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    gone_mgr = WatchManager(gone_rig.runner)
    gw = await gone_mgr.start(WatchSpec(session_id=SESSION, gone="Uploading", poll_interval_s=0.01), by=PERSON)
    assert gw._task is not None
    await asyncio.wait_for(gw._task, timeout=5.0)
    assert gw.status == "happened"
    assert gw.polls == 3  # degraded snapshot did not increment polls or sure

    # 4. Rebinding to another app invalidates watch pinned to old binding_id
    rebind_driver = FixtureDriver(
        [_obs(f"s{i}", Element(0, f"t{i}", "label", "Idle")) for i in range(10)],
        apps=[AppRecord(pid=PID, name=APP), AppRecord(pid=999, name="calc")],
        windows=[
            WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1),
            WindowRecord(window_id=9, pid=999, app_name="calc", title="Calculator", z_index=2),
        ],
    )
    rb_rig = _rig(tmp_path, [], driver=rebind_driver)
    await rb_rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    rb_mgr = WatchManager(rb_rig.runner)
    rw = await rb_mgr.start(WatchSpec(session_id=SESSION, shows="Done", poll_interval_s=0.02), by=PERSON)
    await rb_rig.runner.bind(SESSION, "calc", scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    assert rw._task is not None
    await asyncio.wait_for(rw._task, timeout=5.0)
    assert rw.status == "lost"
    assert "binding" in rw.detail.lower()

    # 5. D19 window-identity mismatch stops watch fail-closed
    d19_driver = FixtureDriver(
        [_obs(f"s{i}", Element(0, f"t{i}", "label", "Idle")) for i in range(10)],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
    )
    d19_rig = _rig(tmp_path, [], driver=d19_driver)
    await d19_rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    d19_mgr = WatchManager(d19_rig.runner)
    dw = await d19_mgr.start(WatchSpec(session_id=SESSION, shows="Done", poll_interval_s=0.02), by=PERSON)
    d19_driver.windows[0] = WindowRecord(window_id=WID, pid=PID, app_name="other-app", title="Other", z_index=1)
    assert dw._task is not None
    await asyncio.wait_for(dw._task, timeout=5.0)
    assert dw.status == "lost"
    assert "no longer belongs" in dw.detail.lower()

    # 6. Multi-progress-bar: already-100% bar at index 0 does not false-trigger active bar at index 1
    bar_driver = FixtureDriver(
        [
            _obs("s0", Element(0, "t0", "progress bar", "100%"), Element(1, "t1", "progress bar", "30%")),
            _obs("s1", Element(0, "t0", "progress bar", "100%"), Element(1, "t1", "progress bar", "60%")),
            _obs("s2", Element(0, "t0", "progress bar", "100%"), Element(1, "t1", "progress bar", "100%")),
            _obs("s3", Element(0, "t0", "progress bar", "100%"), Element(1, "t1", "progress bar", "100%")),
        ],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Downloads", z_index=1)],
    )
    bar_rig = _rig(tmp_path, [], driver=bar_driver)
    await bar_rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    bar_mgr = WatchManager(bar_rig.runner)
    bw = await bar_mgr.start(WatchSpec(session_id=SESSION, progress=True, poll_interval_s=0.01), by=PERSON)
    assert bw.what == f"progress bar in {APP}"  # static label, never raw AX text
    assert bw._task is not None
    await asyncio.wait_for(bw._task, timeout=5.0)
    assert bw.status == "happened"
    assert bw.polls == 3  # poll 1 was 60%, poll 2 & 3 were 100%


# ── Review #2 tests: value progress parsing, Unicode words, and HTTP REST ──

def test_review2_unicode_words_and_value_progress_parsing():
    # Japanese phrase works (not dropped by ASCII-only regex)
    jp_obs = _obs("s-jp", Element(0, "t0", "label", "ビルド完了"))
    assert observation_contains_phrase(jp_obs, "ビルド完了") is True
    assert observation_contains_phrase(jp_obs, "失敗") is False

    # Russian "Сборка 100" must NOT match English "Error 100"
    ru_obs = _obs("s-ru", Element(0, "t0", "label", "Сборка 100"))
    assert observation_contains_phrase(ru_obs, "Сборка 100") is True
    assert observation_contains_phrase(ru_obs, "Error 100") is False

    # Progress bar value parsing: 0..1 float ("1.0", "0.5"), 0..100 ("100"), and "%"
    assert watch_mod._parse_percent("1.0") == 100
    assert watch_mod._parse_percent("0.5") == 50
    assert watch_mod._parse_percent("0.0") == 0
    assert watch_mod._parse_percent("100") == 100
    assert watch_mod._parse_percent("45") == 45
    assert watch_mod._parse_percent("75%") == 75
    assert watch_mod._parse_percent(1.0) == 100
    assert watch_mod._parse_percent(0.25) == 25
    assert watch_mod._parse_percent(100) == 100


@pytest.mark.asyncio
async def test_review2_progress_bar_reads_element_value_1_0(tmp_path, monkeypatch):
    monkeypatch.setattr(watch_mod, "MIN_POLL_INTERVAL_S", 0.01)
    driver = FixtureDriver(
        [
            _obs("s0", Element(0, "t0", "progress bar", label="Export", value="0.4")),
            _obs("s1", Element(0, "t1", "progress bar", label="Export", value="1.0")),
            _obs("s2", Element(0, "t2", "progress bar", label="Export", value="1.0")),
        ],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Export", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    mgr = WatchManager(rig.runner)
    w = await mgr.start(WatchSpec(session_id=SESSION, progress=True, poll_interval_s=0.01), by=PERSON)
    assert w._task is not None
    await asyncio.wait_for(w._task, timeout=5.0)
    assert w.status == "happened"
    assert "100%" in w.detail


def test_review2_http_watch_routes_auth_pause_isolation_and_cancel(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.config.device_store import DeviceStore
    from prometheus.engine import pause as _pause
    from prometheus.web.server import create_app

    prev_pause = _pause.installed()
    local_pause = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(local_pause)
    try:
        token = "watch-global-test-token"
        monkeypatch.setenv("PROMETHEUS_API_TOKEN", token)
        store = DeviceStore(tmp_path / "devices.db")
        driver = FixtureDriver(
            [_obs(f"s{i}", Element(0, f"t{i}", "label", "Idle")) for i in range(40)],
            apps=[AppRecord(pid=PID, name=APP)],
            windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Work", z_index=1)],
        )
        rig = _rig(tmp_path, [], driver=driver, device_store=store)
        app = create_app({}, device_store=store, computer_runner=rig.runner)

        phone_a = store.mint("Phone A", "ios")
        store.set_computer(phone_a["id"], True, by="telegram:456")
        phone_b = store.mint("Phone B", "ios")
        store.set_computer(phone_b["id"], True, by="telegram:456")
        unmarked = store.mint("Unmarked Tablet", "other")

        h_global = {"Authorization": f"Bearer {token}"}
        h_a = {"Authorization": f"Bearer {phone_a['token']}"}
        h_b = {"Authorization": f"Bearer {phone_b['token']}"}
        h_unmarked = {"Authorization": f"Bearer {unmarked['token']}"}

        with TestClient(app) as client:
            # Create sessions owned by phone_a and phone_b
            sa = client.post("/api/sessions", json={}, headers=h_a).json()["session_id"]
            sb = client.post("/api/sessions", json={}, headers=h_b).json()["session_id"]

            # 1. Global API token -> 401 not_a_person
            r_global = client.post("/api/computer/watches", json={"session_id": sa, "shows": "Done"}, headers=h_global)
            assert r_global.status_code == 401, r_global.text

            # 2. Unmarked scoped device -> 403 operator_only
            r_unmarked = client.post("/api/computer/watches", json={"session_id": sa, "shows": "Done"}, headers=h_unmarked)
            assert r_unmarked.status_code == 403, r_unmarked.text

            # 3. Marked device on unbound session -> 409 needs_app
            r_unbound = client.post("/api/computer/watches", json={"session_id": sa, "shows": "Done"}, headers=h_a)
            assert r_unbound.status_code == 409, r_unbound.text

            # 4. Bind app for session A, then test bad inputs -> 400
            r_bind = client.put(f"/api/sessions/{sa}/computer", json={"app": APP}, headers=h_a)
            assert r_bind.status_code == 200, r_bind.text
            r_bad = client.post(
                "/api/computer/watches",
                json={"session_id": sa, "shows": "A", "gone": "B"},
                headers=h_a,
            )
            assert r_bad.status_code == 400, r_bad.text

            # 5. Paused daemon -> 423 refused
            local_pause.pause(by="test", reason="testing")
            r_paused = client.post("/api/computer/watches", json={"session_id": sa, "shows": "Done"}, headers=h_a)
            assert r_paused.status_code == 423, r_paused.text
            local_pause.resume(by="test")

            # 6. Start watch for session A -> 202
            r_start = client.post(
                "/api/computer/watches",
                json={"session_id": sa, "shows": "Build Succeeded", "poll_interval_s": 10},
                headers=h_a,
            )
            assert r_start.status_code == 202, r_start.text
            watch_id = r_start.json()["watch_id"]
            assert r_start.json()["status"] == "watching"

            # 7. Session A sees its watch; Session B does NOT see Session A's watch
            list_a = client.get("/api/computer/watches", headers=h_a)
            assert list_a.status_code == 200
            assert any(w["watch_id"] == watch_id for w in list_a.json()["watches"])

            list_b = client.get("/api/computer/watches", headers=h_b)
            assert list_b.status_code == 200
            assert list_b.json()["watches"] == []
            del sb

            # 8. Cancel watch via DELETE -> 200 cancelled=True (allowed for any valid token)
            r_del = client.delete(f"/api/computer/watches/{watch_id}", headers=h_global)
            assert r_del.status_code == 200, r_del.text
            assert r_del.json()["cancelled"] is True
            assert client.delete("/api/computer/watches/no-such-id", headers=h_global).status_code == 404
    finally:
        _pause.install(prev_pause)


def test_a_phrase_in_a_script_without_spaces_matches_inside_a_run():
    obs = _obs("s0", Element(0, "t0", "label", "アップロードが完了しました"))
    assert observation_contains_phrase(obs, "完了") is True
    assert observation_contains_phrase(obs, "失敗") is False
    # Spaced scripts still need whole words.
    assert observation_contains_phrase(_obs("s1", Element(0, "t0", "label", "Incomplete")), "complete") is False
    assert observation_contains_phrase(_obs("s2", Element(0, "t0", "label", "Сборка 1000")), "Сборка 100") is False


@pytest.mark.asyncio
async def test_a_private_site_in_the_address_bar_cannot_be_watched(tmp_path):
    """The tab title says "Chase Online"; only the address bar names the site."""
    from prometheus.computer.privacy import PrivacyConfig

    driver = FixtureDriver(
        [_obs("s0", Element(0, "t0", "entry", "Address and search bar", value="secure.chase.com/web"),
              Element(1, "t1", "label", "Loading"))],
        apps=[AppRecord(pid=PID, name=APP)],
        windows=[WindowRecord(window_id=WID, pid=PID, app_name=APP, title="Chase Online", z_index=1)],
    )
    rig = _rig(tmp_path, [], driver=driver)
    await rig.runner.bind(SESSION, APP, scope=SCOPE_SESSION, by=PERSON, surface="beacon")
    rig.runner.privacy = PrivacyConfig(private_sites=("chase.com",))
    with pytest.raises(DoorRefused, match="private window"):
        await WatchManager(rig.runner).start(WatchSpec(session_id=SESSION, shows="Done"), by=PERSON)
