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

    app, client, store, _data_dir = _make_bb_app(
        tmp_path,
        monkeypatch,
        pillar_cmd=[sys.executable, "-c", "import time; time.sleep(30)"],
    )
    phone = store.mint("Phone", "ios")
    pillar_dev = store.mint("OtherPillar", "pillar:blackboard")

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
