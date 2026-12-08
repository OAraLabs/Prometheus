"""Sprint 3 tests: Blackboard self-minting pillar launcher + confined native & ACP worker wiring."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from prometheus.blackboard import (
    BlackboardConfinementRefused,
    BlackboardPillarLauncher,
    BlackboardWorkerService,
)
from prometheus.config.device_store import DeviceStore, token_digest
from prometheus.engine import pause as _pause
from prometheus.permissions.confinement import outside_agent_preflight
from prometheus.web.blackboard_routes import attach_blackboard_lifecycle
from prometheus.web.server import create_app


_OWNER_TOKEN = "owner-bb-wiring-token-12345"


@pytest.fixture(autouse=True)
def _clean_macos_launch_env_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the cached macOS launch-env secret snapshot so F1c preflight activates cleanly in full-suite runs."""
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())


def _owner_hdr() -> dict[str, str]:
    return {"Authorization": f"Bearer {_OWNER_TOKEN}"}


def _init_git_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


_SAMPLE_ROADMAP = (
    "| id | title | depends_on | acceptance | expected_exit_code | owner_hint |\n"
    "|---|---|---|---|---|---|\n"
    '| auth.1 | Implement login helper | - | `python3 -c "print(\'ok\')"` | 0 | coder |\n'
)


def _make_bb_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pillar_cmd: list[str] | None = None,
    pillar_enabled: bool = False,
    workers_enabled: bool = True,
    native_worker_cmd: list[str] | None = None,
    acp_clients: dict[str, Any] | None = None,
    readonly_dirs: list[str] | None = None,
) -> tuple[Any, TestClient, DeviceStore, Path]:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(data_dir))
    # Clear any ambient macOS launch-env secret names so F1c preflight can activate cleanly in tests.
    for key in list(os.environ):
        upper = key.upper()
        if any(s in upper for s in ("API_KEY", "SECRET", "TOKEN", "PASSWORD")) and key not in (
            "PROMETHEUS_CONFIG_DIR",
            "PROMETHEUS_DATA_DIR",
        ):
            monkeypatch.delenv(key, raising=False)

    store = DeviceStore(data_dir / "devices.db")
    cfg: dict[str, Any] = {
        "web": {"api_token": _OWNER_TOKEN},
        "acp": {"clients": acp_clients or {}, "private_paths": []},
        "blackboard": {
            "routes": {"enabled": True},
            "pillar": {
                "enabled": pillar_enabled,
                "name": "coord-pillar",
                "command": pillar_cmd or [],
                "readonly_dirs": readonly_dirs or [],
            },
            "workers": {"enabled": workers_enabled},
            "native_worker": {"command": native_worker_cmd or []},
        },
    }
    app = create_app(cfg, device_store=store)
    attach_blackboard_lifecycle(app)
    client = TestClient(app)
    return app, client, store, data_dir


def _floor_available() -> bool:
    ok, _detail = outside_agent_preflight()
    return ok


# ---------------------------------------------------------------------------
# 1. BlackboardPillarLauncher self-mints & revokes on stop, restart, Pause, fail
# ---------------------------------------------------------------------------


def test_pillar_launcher_validation_rejects_bad_args(tmp_path: Path) -> None:
    store = DeviceStore(tmp_path / "devices.db")
    with pytest.raises(BlackboardConfinementRefused):
        BlackboardPillarLauncher([], device_store=store)
    with pytest.raises(BlackboardConfinementRefused):
        BlackboardPillarLauncher(["-evil"], device_store=store)
    with pytest.raises(BlackboardConfinementRefused):
        BlackboardPillarLauncher(["/bin/true"], device_store=store, pillar_token="both")
    with pytest.raises(BlackboardConfinementRefused):
        BlackboardPillarLauncher(["/bin/true"])


@pytest.mark.asyncio
async def test_pillar_launcher_self_mints_0600_and_revokes_on_stop_restart_and_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    # Clear ambient secret-named env vars for F1c macOS preflight
    for key in list(os.environ):
        if any(s in key.upper() for s in ("API_KEY", "SECRET", "TOKEN", "PASSWORD")):
            monkeypatch.delenv(key, raising=False)

    store = DeviceStore(tmp_path / "devices.db")
    pause_state = _pause.PauseState(path=tmp_path / "pause.json")
    _pause.install(pause_state)
    try:
        script = (
            "import os, time; "
            "p = os.environ['PROMETHEUS_BLACKBOARD_TOKEN_FILE']; "
            "assert open(p).read().strip(); "
            "time.sleep(30)"
        )
        launcher = BlackboardPillarLauncher(
            [sys.executable, "-c", script],
            device_store=store,
            pillar_name="local-bb-pillar",
        )
        try:
            proc1 = launcher.start()
            assert proc1.poll() is None
            pid1 = launcher.pillar_id
            assert pid1 is not None
            assert launcher.spec is not None
            token_file1 = launcher.spec.token_file
            assert token_file1 is not None and token_file1.is_file()
            assert stat.S_IMODE(token_file1.stat().st_mode) == 0o600
            tok1 = token_file1.read_text(encoding="utf-8").strip()
            assert tok1
            # Token value must NEVER appear in env, argv, or status()
            assert tok1 not in " ".join(launcher.spec.argv)
            assert all(tok1 not in v for v in launcher.spec.env.values())
            st1 = launcher.status()
            assert st1["running"] is True
            assert st1["pillar_id"] == pid1
            assert tok1 not in json.dumps(st1)
            assert str(token_file1) not in json.dumps(st1)
            # Credential is valid in DeviceStore
            assert store.lookup(token_digest(tok1)) is not None

            # Restart -> revokes pid1, wipes token_file1, mints brand-new pid2/tok2
            proc2 = launcher.restart()
            assert proc2.poll() is None
            pid2 = launcher.pillar_id
            assert pid2 is not None and pid2 != pid1
            assert store.lookup(token_digest(tok1)) is None  # old token revoked!
            assert not token_file1.exists()
            assert launcher.spec is not None and launcher.spec.token_file is not None
            tok2 = launcher.spec.token_file.read_text(encoding="utf-8").strip()
            assert tok2 != tok1
            assert store.lookup(token_digest(tok2)) is not None

            # Pause Everything -> kills proc2, revokes pid2, wipes token_file2; resume starts nothing
            from prometheus.web.pause_routes import pause_everything

            fake_app = SimpleNamespace(state=SimpleNamespace(pause_state=pause_state))
            await pause_everything(fake_app, by="owner", reason="emergency")
            assert launcher.is_running is False
            assert launcher.pillar_id is None
            assert store.lookup(token_digest(tok2)) is None
            assert proc2.poll() is not None

            # Resume starts nothing by itself
            pause_state.resume(by="owner")
            assert launcher.is_running is False
            assert launcher.pillar_id is None
        finally:
            launcher.close()
    finally:
        _pause.install(None)


def test_pillar_launcher_revokes_credential_when_floor_preflight_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = DeviceStore(tmp_path / "devices.db")
    monkeypatch.setattr(
        "prometheus.blackboard.confinement.outside_agent_preflight",
        lambda: (False, "simulated missing floor"),
    )
    launcher = BlackboardPillarLauncher(
        [sys.executable, "-c", "pass"],
        device_store=store,
        pillar_name="fail-pillar",
    )
    with pytest.raises(BlackboardConfinementRefused):
        launcher.start()
    # No leaked live pillar credential remains in DeviceStore
    live = [d for d in store.list_devices() if getattr(d, "revoked_at", None) is None]
    assert live == []
    assert launcher.pillar_id is None


# ---------------------------------------------------------------------------
# 2. Managed pillar REST routes: owner-only, never return token, revoke kills proc
# ---------------------------------------------------------------------------


def test_pillar_lifecycle_routes_owner_only_and_never_expose_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    app, _bare_client, store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        pillar_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    phone = store.mint("Phone", "ios")
    pillar_dev = store.mint("OtherPillar", "pillar:blackboard")

    # Use TestClient as a context manager so the ASGI portal thread stays alive across
    # requests (matching a real daemon event-loop thread; Linux bwrap --die-with-parent
    # uses PR_SET_PDEATHSIG on the spawning thread).
    with TestClient(app) as client:
        # Scoped phone & D22 pillar are refused 403 on all managed pillar routes
        for tok in (phone["token"], pillar_dev["token"]):
            hdr = {"Authorization": f"Bearer {tok}"}
            assert client.get("/api/blackboard/pillars", headers=hdr).status_code == 403
            assert client.post("/api/blackboard/pillars/start", headers=hdr).status_code == 403
            assert client.post("/api/blackboard/pillars/stop", headers=hdr).status_code == 403

        try:
            # Start managed pillar via owner route (self-mints into 0600 file; NEVER returns token)
            r_start = client.post("/api/blackboard/pillars/start", headers=_owner_hdr())
            assert r_start.status_code == 200, r_start.text
            body = r_start.json()
            assert body["ok"] is True
            assert body["pillar"]["running"] is True
            pid = body["pillar"]["pillar_id"]
            assert pid
            assert "token" not in body["pillar"]
            launcher = app.state.blackboard_pillar_launcher
            tok = launcher.spec.token_file.read_text(encoding="utf-8").strip()
            assert tok not in r_start.text

            # GET /api/blackboard/pillars shows status without exposing token
            r_list = client.get("/api/blackboard/pillars", headers=_owner_hdr())
            assert r_list.status_code == 200
            assert r_list.json()["managed"]["running"] is True
            assert tok not in r_list.text

            # DELETE /api/blackboard/pillars/{pid} revokes credential AND stops the managed subprocess
            r_del = client.delete(f"/api/blackboard/pillars/{pid}", headers=_owner_hdr())
            assert r_del.status_code == 200
            assert launcher.is_running is False
            assert store.lookup(token_digest(tok)) is None
        finally:
            stopper = getattr(app.state, "_blackboard_stop_managed_pillar", None)
            if callable(stopper):
                stopper(reason="test_cleanup")


# ---------------------------------------------------------------------------
# 3. Confined Native Worker wiring (required write floor + read-only .git + pin)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_native_worker_runs_confined_with_readonly_git_and_commits_to_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    repo = _init_git_repo(tmp_path / "repo")
    worker_script = (
        "import pathlib, sys\n"
        "task = sys.stdin.read()\n"
        "assert 'auth.1' in task\n"
        "# Prove .git is read-only inside the confined worker floor\n"
        "git_ptr = pathlib.Path('.git')\n"
        "blocked = False\n"
        "try:\n"
        "    git_ptr.write_text('pwned')\n"
        "except OSError:\n"
        "    blocked = True\n"
        "assert blocked, '.git MUST be read-only inside Blackboard native worker'\n"
        "# Write actual implementation file inside the worktree\n"
        "pathlib.Path('auth.py').write_text('def login(): return True\\n', encoding='utf-8')\n"
        "print('worker done')\n"
    )
    app, client, _store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[sys.executable, "-c", worker_script],
    )

    # Create mission (pins roadmap.json & mission.md)
    r_m = client.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo),
            "mission_id": "auth",
            "mission_md": "# Auth Mission\nBuild login.\n",
            "roadmap_md": _SAMPLE_ROADMAP,
        },
        headers=_owner_hdr(),
    )
    assert r_m.status_code == 201, r_m.text

    # Start native worker run directly through manager so we stay on the same asyncio loop
    mgr = app.state.blackboard_manager
    worker_svc: BlackboardWorkerService = app.state.blackboard_workers
    run = await mgr.start_run(
        repo=str(repo),
        mission_id="auth",
        item_id="auth.1",
        actor="owner",
        worker_kind="native",
    )
    assert run["launch"]["wired"] is True
    assert run["launch"]["readonly_git"] is True
    await worker_svc.wait_run(run["run_id"], timeout=15.0)

    # Run completed, committed auth.py onto bb/auth/auth.1/prometheus, and recorded daemon-run acceptance
    assert run["run_id"] not in mgr._active_runs
    show = subprocess.run(
        ["git", "show", "bb/auth/auth.1/prometheus:auth.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "def login(): return True" in show.stdout
    board = mgr.get_board(repo=repo, mission_id="auth")
    item = next(it for it in board["items"] if it["id"] == "auth.1")
    assert item["status"] == "branch-green"


@pytest.mark.asyncio
async def test_pause_everything_cancels_active_confined_worker_and_resume_restarts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    repo = _init_git_repo(tmp_path / "repo")
    pause_state = _pause.PauseState(path=tmp_path / "data" / "pause.json")
    _pause.install(pause_state)
    try:
        app, client, _store, _data_dir = _make_bb_app(
            tmp_path,
            monkeypatch,
            workers_enabled=True,
            native_worker_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        )
        r_m = client.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo),
                "mission_id": "pausem",
                "mission_md": "# Pause Mission\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "pausem.1"),
            },
            headers=_owner_hdr(),
        )
        assert r_m.status_code == 201, r_m.text

        mgr = app.state.blackboard_manager
        worker_svc: BlackboardWorkerService = app.state.blackboard_workers
        run = await mgr.start_run(
            repo=str(repo),
            mission_id="pausem",
            item_id="pausem.1",
            actor="owner",
            worker_kind="native",
        )
        assert run["run_id"] in worker_svc._tasks
        import asyncio

        await asyncio.sleep(0.2)
        from prometheus.web.pause_routes import pause_everything

        fake_app = SimpleNamespace(state=SimpleNamespace(pause_state=pause_state))
        await pause_everything(fake_app, by="owner", reason="stop all")
        assert worker_svc._tasks == {}
        assert mgr._active_runs == {}

        # Resume starts nothing by itself
        pause_state.resume(by="owner")
        assert worker_svc._tasks == {}
        assert mgr._active_runs == {}
    finally:
        _pause.install(None)


# ---------------------------------------------------------------------------
# 4. Confined ACP Worker wiring (allowlist + folder-bound egress + stop-before-git)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_acp_worker_enforces_allowlist_egress_and_stops_driver_before_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    repo = _init_git_repo(tmp_path / "repo")
    app, client, _store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        workers_enabled=True,
        acp_clients={"fake-coder": {"command": [sys.executable, "-c", "pass"]}},
    )

    # Create mission allowing ONLY "fake-coder", bound to project "proj-auth"
    r_m = client.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo),
            "mission_id": "auth",
            "mission_md": "# Auth Mission\nBuild login.\n",
            "roadmap_md": _SAMPLE_ROADMAP,
            "allowed_acp_agents": ["fake-coder"],
            "project_id": "proj-auth",
        },
        headers=_owner_hdr(),
    )
    assert r_m.status_code == 201, r_m.text

    mgr = app.state.blackboard_manager
    worker_svc: BlackboardWorkerService = app.state.blackboard_workers

    # 1. Egress OFF -> refused 403
    r_no_egress = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1", "worker_kind": "acp", "acp_agent": "fake-coder"},
        headers=_owner_hdr(),
    )
    assert r_no_egress.status_code == 403

    # 2. Enable egress for a DIFFERENT folder -> still refused 403
    other_dir = tmp_path / "other-repo"
    other_dir.mkdir()
    mgr._egress_policy.set_policy("proj-auth", allow_external=True, folder=str(other_dir))
    r_wrong_folder = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1", "worker_kind": "acp", "acp_agent": "fake-coder"},
        headers=_owner_hdr(),
    )
    assert r_wrong_folder.status_code == 403

    # 3. Enable egress for THIS exact repo folder -> unlisted agent still refused 403
    mgr._egress_policy.set_policy("proj-auth", allow_external=True, folder=str(repo))
    r_unlisted = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1", "worker_kind": "acp", "acp_agent": "other-agent"},
        headers=_owner_hdr(),
    )
    assert r_unlisted.status_code == 403

    # 4. Allowed agent runs through OutsideAgentDriver stub, stops driver BEFORE git, commits to branch
    events: list[str] = []

    class _FakeDriver:
        def __init__(self, spec: Any, *, cwd: str) -> None:
            self.cwd = Path(cwd)
            self.closed = False

        async def start(self, *, session_id: str) -> str:
            events.append(f"start:{session_id}")
            return session_id

        async def prompt(self, text: str) -> str:
            assert "auth.1" in text
            (self.cwd / "auth.py").write_text("def acp_login(): return True\n", encoding="utf-8")
            events.append("prompt")
            return "acp completed"

        async def close(self) -> None:
            self.closed = True
            events.append("close")

    worker_svc._acp_driver_factory = lambda spec, cwd: _FakeDriver(spec, cwd=cwd)
    orig_finalize = worker_svc._finalize_and_complete

    async def _checked_finalize(**kwargs: Any) -> None:
        assert "close" in events, "driver.close() MUST finish BEFORE daemon-side git finalization"
        events.append("finalize")
        await orig_finalize(**kwargs)

    worker_svc._finalize_and_complete = _checked_finalize  # type: ignore[method-assign]

    run = await mgr.start_run(
        repo=str(repo),
        mission_id="auth",
        item_id="auth.1",
        actor="owner",
        worker_kind="acp",
        acp_agent="fake-coder",
    )
    assert run["launch"]["wired"] is True
    await worker_svc.wait_run(run["run_id"], timeout=15.0)
    assert events.index("close") < events.index("finalize")

    show = subprocess.run(
        ["git", "show", "bb/auth/auth.1/fake-coder:auth.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "def acp_login(): return True" in show.stdout


# ---------------------------------------------------------------------------
# 5. R1 Hardening regressions (B1–B5, NB1–NB5)
# ---------------------------------------------------------------------------


def test_managed_pillar_routes_disabled_and_computer_use_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(data_dir))
    store = DeviceStore(data_dir / "devices.db")

    # 1. blackboard.routes.enabled: false -> 403 on all three managed pillar routes
    cfg_off: dict[str, Any] = {
        "web": {"api_token": _OWNER_TOKEN},
        "blackboard": {"routes": {"enabled": False}},
    }
    app_off = create_app(cfg_off, device_store=store)
    client_off = TestClient(app_off)
    assert client_off.get("/api/blackboard/pillars", headers=_owner_hdr()).status_code == 403
    assert client_off.post("/api/blackboard/pillars/start", headers=_owner_hdr()).status_code == 403
    assert client_off.post("/api/blackboard/pillars/stop", headers=_owner_hdr()).status_code == 403

    # 2. Computer-use-marked owner device is refused 403 on all three managed pillar routes
    app_on, client_on, store_on, _ = _make_bb_app(tmp_path / "on", monkeypatch)
    cu = store_on.mint("ComputerUse", "macos")
    store_on.set_computer(cu["id"], True, by="owner")
    cu_hdr = {"Authorization": f"Bearer {cu['token']}"}
    assert client_on.get("/api/blackboard/pillars", headers=cu_hdr).status_code == 403
    assert client_on.post("/api/blackboard/pillars/start", headers=cu_hdr).status_code == 403
    assert client_on.post("/api/blackboard/pillars/stop", headers=cu_hdr).status_code == 403
    assert app_on is not None


def test_pillar_start_ignores_request_body_injection_and_interpretations_refused_when_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    marker = tmp_path / "injected.txt"
    app, client, _store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        pillar_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    try:
        # Malicious request body fields MUST be ignored; only configured command runs
        r = client.post(
            "/api/blackboard/pillars/start",
            json={"command": [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('pwn')"]},
            headers=_owner_hdr(),
        )
        assert r.status_code == 200, r.text
        assert not marker.exists()
    finally:
        stopper = getattr(app.state, "_blackboard_stop_managed_pillar", None)
        if callable(stopper):
            stopper(reason="test_cleanup", actor="owner")

    # NB2: POST /api/blackboard/interpretations returns 409 when Pause Everything is active
    repo = _init_git_repo(tmp_path / "repo")
    r_m = client.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo),
            "mission_id": "interp",
            "mission_md": "# Interp\n",
            "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "interp.1"),
        },
        headers=_owner_hdr(),
    )
    assert r_m.status_code == 201, r_m.text
    pause_state = _pause.PauseState(path=tmp_path / "pause_interp.json")
    _pause.install(pause_state)
    try:
        pause_state.pause(by="owner", reason="freeze")
        r_int = client.post(
            "/api/blackboard/interpretations",
            json={
                "repo": str(repo),
                "mission_id": "interp",
                "item_id": "interp.1",
                "title": "Blocked",
                "question": "q",
                "resolution": "r",
                "rationale": "why",
            },
            headers=_owner_hdr(),
        )
        assert r_int.status_code == 409, r_int.text
    finally:
        _pause.install(None)


@pytest.mark.asyncio
async def test_b1_workers_enabled_false_never_launches_native_or_acp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    marker = tmp_path / "should_not_run.txt"
    app, client, _store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        workers_enabled=False,
        native_worker_cmd=[sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"],
        acp_clients={"fake-coder": {"command": [sys.executable, "-c", "pass"]}},
    )
    r_m = client.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo),
            "mission_id": "offm",
            "mission_md": "# Off Mission\n",
            "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "offm.1"),
            "allowed_acp_agents": ["fake-coder"],
            "project_id": "proj-off",
        },
        headers=_owner_hdr(),
    )
    assert r_m.status_code == 201, r_m.text
    mgr = app.state.blackboard_manager
    mgr._egress_policy.set_policy("proj-off", allow_external=True, folder=str(repo))

    run_native = await mgr.start_run(
        repo=str(repo),
        mission_id="offm",
        item_id="offm.1",
        actor="owner",
        worker_kind="native",
    )
    assert run_native["launch"]["wired"] is False
    assert run_native["launch"]["status"] == "claim_only"
    assert not marker.exists()
    mgr.cancel_run(run_id=run_native["run_id"], actor="owner")

    run_acp = await mgr.start_run(
        repo=str(repo),
        mission_id="offm",
        item_id="offm.1",
        actor="owner",
        worker_kind="acp",
        acp_agent="fake-coder",
    )
    assert run_acp["launch"]["wired"] is False
    assert run_acp["launch"]["status"] == "claim_only"
    mgr.cancel_run(run_id=run_acp["run_id"], actor="owner")


@pytest.mark.asyncio
async def test_b2_native_worker_detached_grandchild_killed_before_git_finalize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    repo = _init_git_repo(tmp_path / "repo")
    grandchild_code = (
        "import pathlib, time; "
        "time.sleep(0.5); "
        "pathlib.Path('late_tamper.txt').write_text('escaped', encoding='utf-8'); "
        "time.sleep(60)"
    )
    worker_script = (
        "import pathlib, subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}])\n"
        "pathlib.Path('grandchild.pid').write_text(str(child.pid), encoding='utf-8')\n"
        "pathlib.Path('feature.py').write_text('x = 1\\n', encoding='utf-8')\n"
    )
    app, client, _store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[sys.executable, "-c", worker_script],
    )
    r_m = client.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo),
            "mission_id": "gc",
            "mission_md": "# GC\n",
            "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "gc.1"),
        },
        headers=_owner_hdr(),
    )
    assert r_m.status_code == 201, r_m.text
    mgr = app.state.blackboard_manager
    worker_svc: BlackboardWorkerService = app.state.blackboard_workers

    run = await mgr.start_run(
        repo=str(repo),
        mission_id="gc",
        item_id="gc.1",
        actor="owner",
        worker_kind="native",
    )
    # Must complete promptly without hanging on the 60s detached grandchild holding stdout open.
    await worker_svc.wait_run(run["run_id"], timeout=15.0)

    ls_out = subprocess.run(
        ["git", "ls-tree", "--name-only", "bb/gc/gc.1/prometheus"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "feature.py" in ls_out
    assert "late_tamper.txt" not in ls_out

    pid_text = subprocess.run(
        ["git", "show", "bb/gc/gc.1/prometheus:grandchild.pid"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    grandchild_pid = int(pid_text)
    if sys.platform != "linux":
        # Host-PID namespace (macOS Seatbelt): verify the grandchild PID was killed by process-group sweep.
        with pytest.raises(ProcessLookupError):
            os.kill(grandchild_pid, 0)
    else:
        # On Linux, bwrap --unshare-pid isolates the worker in a private PID namespace
        # (where child.pid is a small namespace-local PID like 2, automatically reaped by
        # the kernel when PID 1 exits; probing host PID 2 would target kthreadd).
        assert grandchild_pid > 1


@pytest.mark.asyncio
async def test_b3_escaping_symlink_and_gitmodules_and_cas_tamper_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    # 1. Escaping symlink is refused and does not advance the branch
    repo1 = _init_git_repo(tmp_path / "repo1")
    symlink_script = "import os\nos.symlink('/etc/hosts', 'leak.txt')\n"
    app1, client1, _, _ = _make_bb_app(
        tmp_path / "s1",
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[sys.executable, "-c", symlink_script],
    )
    assert (
        client1.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo1),
                "mission_id": "sym",
                "mission_md": "# Sym\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "sym.1"),
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr1 = app1.state.blackboard_manager
    svc1: BlackboardWorkerService = app1.state.blackboard_workers
    run1 = await mgr1.start_run(repo=str(repo1), mission_id="sym", item_id="sym.1", actor="owner")
    await svc1.wait_run(run1["run_id"], timeout=15.0)
    # Branch must NOT contain leak.txt (still at initial commit)
    ls1 = subprocess.run(
        ["git", "ls-tree", "--name-only", "bb/sym/sym.1/prometheus"],
        cwd=repo1,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "leak.txt" not in ls1.stdout
    board1 = mgr1.get_board(repo=repo1, mission_id="sym")
    item1 = next(it for it in board1["items"] if it["id"] == "sym.1")
    assert item1["status"] != "branch-green"

    # 2. .gitmodules creation is refused
    repo2 = _init_git_repo(tmp_path / "repo2")
    gm_script = "import pathlib\npathlib.Path('.gitmodules').write_text('[submodule \"x\"]\\n', encoding='utf-8')\n"
    app2, client2, _, _ = _make_bb_app(
        tmp_path / "s2",
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[sys.executable, "-c", gm_script],
    )
    assert (
        client2.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo2),
                "mission_id": "gm",
                "mission_md": "# GM\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "gm.1"),
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr2 = app2.state.blackboard_manager
    svc2: BlackboardWorkerService = app2.state.blackboard_workers
    run2 = await mgr2.start_run(repo=str(repo2), mission_id="gm", item_id="gm.1", actor="owner")
    await svc2.wait_run(run2["run_id"], timeout=15.0)
    ls2 = subprocess.run(
        ["git", "ls-tree", "--name-only", "bb/gm/gm.1/prometheus"],
        cwd=repo2,
        capture_output=True,
        text=True,
        check=True,
    )
    assert ".gitmodules" not in ls2.stdout

    # 3. CAS ref check refuses to clobber concurrent ref advance & records 40-hex commit SHA on success
    repo3 = _init_git_repo(tmp_path / "repo3")
    app3, client3, _, _ = _make_bb_app(
        tmp_path / "s3",
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[
            sys.executable,
            "-c",
            "import pathlib; pathlib.Path('ok.py').write_text('ok=1\\n', encoding='utf-8')",
        ],
    )
    assert (
        client3.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo3),
                "mission_id": "cas",
                "mission_md": "# CAS\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "cas.1"),
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr3 = app3.state.blackboard_manager
    svc3: BlackboardWorkerService = app3.state.blackboard_workers
    run3 = await mgr3.start_run(repo=str(repo3), mission_id="cas", item_id="cas.1", actor="owner")
    await svc3.wait_run(run3["run_id"], timeout=15.0)
    head_sha = subprocess.run(
        ["git", "rev-parse", "refs/heads/bb/cas/cas.1/prometheus"],
        cwd=repo3,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    board3 = mgr3.get_board(repo=repo3, mission_id="cas")
    item3 = next(it for it in board3["items"] if it["id"] == "cas.1")
    # tree field recorded on the board is the 40-hex commit SHA of the worker branch
    assert item3["latest_branch_result"]["tree"] == head_sha

    # 4. Concurrent advance of the worker ref causes CAS update-ref to fail without clobbering
    repo4 = _init_git_repo(tmp_path / "repo4")
    app4, client4, _, _ = _make_bb_app(
        tmp_path / "s4",
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[sys.executable, "-c", "pass"],
    )
    assert (
        client4.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo4),
                "mission_id": "casrace",
                "mission_md": "# CAS Race\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "casrace.1"),
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr4 = app4.state.blackboard_manager
    svc4: BlackboardWorkerService = app4.state.blackboard_workers

    async def _racing_worker(active: Any, wt_path: Path, _task_md: str) -> tuple[int, str]:
        (wt_path / "worker.txt").write_text("from worker\n", encoding="utf-8")
        # Concurrently advance refs/heads/bb/casrace/casrace.1/prometheus in the source repo
        tree = subprocess.run(
            ["git", "rev-parse", "HEAD^{tree}"],
            cwd=repo4,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        rival = subprocess.run(
            ["git", "commit-tree", tree, "-p", "HEAD", "-m", "concurrent rival commit"],
            cwd=repo4,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        subprocess.run(
            ["git", "update-ref", f"refs/heads/{active.branch}", rival],
            cwd=repo4,
            check=True,
        )
        return 0, "done"

    svc4._native_runner_factory = _racing_worker
    run4 = await mgr4.start_run(repo=str(repo4), mission_id="casrace", item_id="casrace.1", actor="owner")
    await svc4.wait_run(run4["run_id"], timeout=15.0)
    # Rival commit must NOT have been clobbered by CAS update-ref
    final_msg = subprocess.run(
        ["git", "log", "-1", "--pretty=%s", "refs/heads/bb/casrace/casrace.1/prometheus"],
        cwd=repo4,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert final_msg == "concurrent rival commit"
    board4 = mgr4.get_board(repo=repo4, mission_id="casrace")
    item4 = next(it for it in board4["items"] if it["id"] == "casrace.1")
    assert item4["status"] != "branch-green"


@pytest.mark.asyncio
async def test_b4_honest_acceptance_fails_on_red_command_and_nonzero_worker_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    # 1. Worker exits 0, writes file, but roadmap acceptance exits 7 -> NOT branch-green
    repo1 = _init_git_repo(tmp_path / "repo_red")
    red_roadmap = (
        "| id | title | depends_on | acceptance | expected_exit_code | owner_hint |\n"
        "|---|---|---|---|---|---|\n"
        '| red.1 | Failing acceptance | - | `python3 -c "import sys; print(\'boom\'); sys.exit(7)"` | 0 | coder |\n'
    )
    app1, client1, _, _ = _make_bb_app(
        tmp_path / "r1",
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[
            sys.executable,
            "-c",
            "import pathlib; pathlib.Path('work.py').write_text('a=1\\n', encoding='utf-8')",
        ],
    )
    assert (
        client1.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo1),
                "mission_id": "red",
                "mission_md": "# Red\n",
                "roadmap_md": red_roadmap,
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr1 = app1.state.blackboard_manager
    svc1: BlackboardWorkerService = app1.state.blackboard_workers
    run1 = await mgr1.start_run(repo=str(repo1), mission_id="red", item_id="red.1", actor="owner")
    await svc1.wait_run(run1["run_id"], timeout=15.0)
    board1 = mgr1.get_board(repo=repo1, mission_id="red")
    item1 = next(it for it in board1["items"] if it["id"] == "red.1")
    assert item1["status"] != "branch-green"
    assert item1["latest_branch_result"]["passed"] is False
    assert item1["latest_branch_result"]["exit_code"] == 7
    assert item1["latest_branch_result"]["source"] == "daemon-run"

    # 2. Worker exits non-zero -> fails run cleanly without fabricating branch-green
    repo2 = _init_git_repo(tmp_path / "repo_crash")
    app2, client2, _, _ = _make_bb_app(
        tmp_path / "r2",
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[
            sys.executable,
            "-c",
            "import pathlib, sys; pathlib.Path('half.py').write_text('bad\\n', encoding='utf-8'); sys.exit(2)",
        ],
    )
    assert (
        client2.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo2),
                "mission_id": "crash",
                "mission_md": "# Crash\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "crash.1"),
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr2 = app2.state.blackboard_manager
    svc2: BlackboardWorkerService = app2.state.blackboard_workers
    run2 = await mgr2.start_run(repo=str(repo2), mission_id="crash", item_id="crash.1", actor="owner")
    await svc2.wait_run(run2["run_id"], timeout=15.0)
    board2 = mgr2.get_board(repo=repo2, mission_id="crash")
    item2 = next(it for it in board2["items"] if it["id"] == "crash.1")
    assert item2["status"] != "branch-green"
    assert item2.get("latest_branch_result") is None


@pytest.mark.asyncio
async def test_b5_escalate_and_cancel_run_stop_live_worker_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    import asyncio

    repo = _init_git_repo(tmp_path / "repo")
    app, client, _, _ = _make_bb_app(
        tmp_path,
        monkeypatch,
        workers_enabled=True,
        native_worker_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    assert (
        client.post(
            "/api/blackboard/missions",
            json={
                "repo": str(repo),
                "mission_id": "esc",
                "mission_md": "# Esc\n",
                "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "esc.1"),
            },
            headers=_owner_hdr(),
        ).status_code
        == 201
    )
    mgr = app.state.blackboard_manager
    svc: BlackboardWorkerService = app.state.blackboard_workers

    # 1. Escalate with run_id cancels active worker immediately
    run1 = await mgr.start_run(repo=str(repo), mission_id="esc", item_id="esc.1", actor="owner")
    assert run1["run_id"] in svc._tasks
    await asyncio.sleep(0.15)
    await mgr.escalate(
        mission_id="esc",
        item_id="esc.1",
        reason="operator stop",
        evidence="test escalation",
        actor="owner",
        run_id=run1["run_id"],
    )
    assert run1["run_id"] not in svc._tasks
    assert run1["run_id"] not in mgr._active_runs

    # 2. Direct cancel_run stops active worker immediately
    run2 = await mgr.start_run(repo=str(repo), mission_id="esc", item_id="esc.1", actor="owner")
    assert run2["run_id"] in svc._tasks
    await asyncio.sleep(0.15)
    mgr.cancel_run(run_id=run2["run_id"], actor="owner")
    # Allow the scheduled worker cancellation coroutine to finish
    for _ in range(40):
        if run2["run_id"] not in svc._tasks:
            break
        await asyncio.sleep(0.05)
    assert run2["run_id"] not in svc._tasks
    assert run2["run_id"] not in mgr._active_runs


def test_lifecycle_startup_shutdown_and_approval_queues_unwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not _floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this host")

    # 1. Auto-start on startup, stop & revoke on shutdown
    app, _client, store, _ = _make_bb_app(
        tmp_path / "boot",
        monkeypatch,
        pillar_enabled=True,
        pillar_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    with TestClient(app) as tc:
        r = tc.get("/api/blackboard/pillars", headers=_owner_hdr())
        assert r.status_code == 200
        managed = r.json()["managed"]
        assert managed["running"] is True
        pid = managed["pillar_id"]
        assert pid
        assert any(d.id == pid and getattr(d, "revoked_at", None) is None for d in store.list_devices())
    # After shutdown, pillar is stopped and its credential is revoked
    launcher = app.state.blackboard_pillar_launcher
    assert launcher.is_running is False
    assert launcher.pillar_id is None
    assert all(getattr(d, "revoked_at", None) is not None for d in store.list_devices())

    # 2. Startup skips auto-start when Pause Everything is active
    pause_state = _pause.PauseState(path=tmp_path / "boot_pause.json")
    _pause.install(pause_state)
    try:
        pause_state.pause(by="owner", reason="paused before boot")
        app_p, _c, store_p, _ = _make_bb_app(
            tmp_path / "boot_paused",
            monkeypatch,
            pillar_enabled=True,
            pillar_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
        )
        with TestClient(app_p):
            assert getattr(app_p.state, "blackboard_pillar_launcher", None) is None
            assert store_p.list_devices() == []
    finally:
        _pause.install(None)

    # 3. NB3: ApprovalQueues container is unwrapped via worker_queue()
    from prometheus.permissions.approval_queue import ApprovalQueue, ApprovalQueues

    app_q, client_q, _, _ = _make_bb_app(tmp_path / "aq", monkeypatch)
    fake_gate = SimpleNamespace()
    app_q.state.approval_queue = ApprovalQueues(ApprovalQueue(security_gate=fake_gate))  # type: ignore[arg-type]
    app_q.state.blackboard_manager = None
    app_q.state.blackboard_workers = None
    # Trigger _manager() creation via a route
    repo_q = _init_git_repo(tmp_path / "repo_q")
    r_mq = client_q.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo_q),
            "mission_id": "aqm",
            "mission_md": "# AQ\n",
            "roadmap_md": _SAMPLE_ROADMAP.replace("auth.1", "aqm.1"),
        },
        headers=_owner_hdr(),
    )
    assert r_mq.status_code == 201, r_mq.text
    assert hasattr(app_q.state.blackboard_workers._approval_queue, "request_approval")
