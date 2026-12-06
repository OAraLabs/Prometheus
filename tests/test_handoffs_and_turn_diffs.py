"""Tests for Phase 1 backend: checkpoint unified turn diffs, per-project egress
policy, server-side brief compiler, and owner-only /api/handoffs routes.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.checkpoints.store import CheckpointRefused, FileCheckpointStore as CheckpointStore
from prometheus.engine import pause
from prometheus.handoffs.manager import (
    EgressForbidden,
    EgressPolicy,
    HandoffError,
    HandoffManager,
    compile_brief,
)
from prometheus.web.handoffs_routes import register_handoffs_routes


# ---------------------------------------------------------------------------
# Checkpoint unified_diff (turn N vs turn N+1, live tree, git diff fallback)
# ---------------------------------------------------------------------------


def test_checkpoint_unified_diff_between_two_turns_and_live_tree(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (ws / "old.txt").write_text("remove me\n", encoding="utf-8")
    (ws / "blob.bin").write_bytes(b"\x00\x01\x02\x03")

    store = CheckpointStore(tmp_path / "cp")
    c1 = store.create("web:s1", ws, label="turn-1")

    (ws / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (ws / "old.txt").unlink()
    (ws / "new.txt").write_text("fresh file\n", encoding="utf-8")
    (ws / "blob.bin").write_bytes(b"\x00\xff\xfe")

    c2 = store.create("web:s1", ws, label="turn-2")

    # Checkpoint N vs Checkpoint N+1
    d_turns = store.unified_diff(c1.id, c2.id)
    assert d_turns["source"] == "checkpoints"
    assert d_turns["fallback_reason"] is None
    by_path = {f["path"]: f for f in d_turns["files"]}
    assert by_path["app.py"]["status"] == "modified"
    assert "-    return a - b" in by_path["app.py"]["hunks"]
    assert "+    return a + b" in by_path["app.py"]["hunks"]
    assert by_path["app.py"]["additions"] == 1
    assert by_path["app.py"]["deletions"] == 1
    assert by_path["old.txt"]["status"] == "deleted"
    assert by_path["new.txt"]["status"] == "added"
    assert by_path["blob.bin"]["binary"] is True

    # Live workspace edit vs c2
    (ws / "new.txt").write_text("fresh file\nline 2\n", encoding="utf-8")
    d_live = store.unified_diff(c2.id)
    assert d_live["to_checkpoint"] is None
    assert d_live["source"] == "checkpoints"
    live_paths = {f["path"]: f for f in d_live["files"]}
    assert list(live_paths) == ["new.txt"]
    assert "+line 2" in live_paths["new.txt"]["hunks"]


def test_checkpoint_unified_diff_refuses_cross_session(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "a.txt").write_text("hi\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "cp")
    c1 = store.create("web:s1", ws, label="s1")
    c2 = store.create("web:s2", ws, label="s2")
    with pytest.raises(CheckpointRefused):
        store.unified_diff(c1.id, c2.id)


def test_checkpoint_unified_diff_uses_git_fallback_when_caps_exceeded(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    subprocess.run(["git", "-C", str(ws), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.name", "T"], check=True)
    (ws / "big.txt").write_text("a" * 500 + "\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(ws), "add", "."], check=True)
    subprocess.run(["git", "-C", str(ws), "commit", "-q", "-m", "init"], check=True)

    # Tiny max_file_bytes forces big.txt to be skipped in the checkpoint.
    store = CheckpointStore(tmp_path / "cp", config={"max_file_bytes": 100})
    c1 = store.create("web:s1", ws, label="turn-1")
    assert c1.skipped == 1

    (ws / "big.txt").write_text("b" * 500 + "\n", encoding="utf-8")
    diff = store.unified_diff(c1.id)
    assert diff["source"] == "git_diff_fallback"
    assert diff["fallback_reason"] == "checkpoint_caps_exceeded"
    assert "big.txt" in diff["uncaptured"]
    assert "big.txt" in diff["git_diff"]


# ---------------------------------------------------------------------------
# EgressPolicy (default OFF, explicit opt-in, restricted permanently blocked)
# ---------------------------------------------------------------------------


def test_egress_policy_default_off_opt_in_and_permanent_restriction(tmp_path: Path):
    proj_dir = tmp_path / "normal_work"
    proj_dir.mkdir()
    sub_dir = proj_dir / "pkg"
    sub_dir.mkdir()
    other_dir = tmp_path / "other_work"
    other_dir.mkdir()
    restricted_dir = tmp_path / "private_work"
    restricted_dir.mkdir()
    policy = EgressPolicy(
        tmp_path / "egress.json",
        restricted_projects=("regulated-proj",),
        restricted_paths=(str(restricted_dir),),
    )

    # Default is OFF.
    st = policy.get("normal-proj")
    assert st.allow_external is False and st.restricted is False
    with pytest.raises(EgressForbidden):
        policy.check_allowed("normal-proj", cwd=proj_dir)

    # Enabling egress WITHOUT a folder is refused.
    with pytest.raises(HandoffError, match="folder is required"):
        policy.set_policy("normal-proj", allow_external=True)

    # Owner opt-in works for normal projects when bound to a valid folder.
    st_on = policy.set_policy("normal-proj", allow_external=True, folder=proj_dir)
    assert st_on.allow_external is True
    assert st_on.folder == str(proj_dir.resolve())
    policy.check_allowed("normal-proj", cwd=proj_dir)
    policy.check_allowed("normal-proj", cwd=sub_dir)

    # Another folder is refused with EgressForbidden naming BOTH paths.
    with pytest.raises(EgressForbidden) as exc_other:
        policy.check_allowed("normal-proj", cwd=other_dir)
    assert str(other_dir.resolve()) in str(exc_other.value)
    assert str(proj_dir.resolve()) in str(exc_other.value)

    # Even an opted-in project is blocked if cwd sits under a restricted path.
    with pytest.raises(EgressForbidden):
        policy.check_allowed("normal-proj", cwd=restricted_dir / "sub")

    # Restricted project permanently refuses opt-in.
    with pytest.raises(EgressForbidden):
        policy.set_policy("regulated-proj", allow_external=True, folder=proj_dir)
    with pytest.raises(EgressForbidden):
        policy.check_allowed("regulated-proj", cwd=proj_dir)

    # A project marked restricted dynamically can never be opted back in.
    policy.set_policy("client-x", allow_external=False, restricted=True, reason="confidential")
    with pytest.raises(EgressForbidden):
        policy.set_policy("client-x", allow_external=True, folder=proj_dir)


# ---------------------------------------------------------------------------
# Server-side Brief Compiler
# ---------------------------------------------------------------------------


def test_compile_brief_structured_sources_and_secret_path_refusals(tmp_path: Path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "PROMETHEUS.md").write_text("Follow repo rules.\n", encoding="utf-8")
    (ws / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=123\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("nope\n", encoding="utf-8")
    (ws / "escape.txt").symlink_to(outside)

    brief = compile_brief(
        ws,
        goal="Fix login timeout",
        acceptance_criteria=["pytest passes", "no lint warnings"],
        include_prometheus_md=True,
        files=["main.py"],
        wiki_excerpts=[{"title": "Auth flow", "excerpt": "Tokens expire in 5m."}],
    )
    assert "Fix login timeout" in brief.text
    assert "Follow repo rules." in brief.text
    assert "print('ok')" in brief.text
    assert "Tokens expire in 5m." in brief.text
    assert len(brief.sha256) == 64

    # Path traversal, symlink escape, and .env files are refused.
    with pytest.raises(HandoffError, match="relative inside cwd"):
        compile_brief(ws, goal="x", files=["../outside.txt"])
    with pytest.raises(HandoffError, match="escapes workspace"):
        compile_brief(ws, goal="x", files=["escape.txt"])
    with pytest.raises(HandoffError, match="sensitive"):
        compile_brief(ws, goal="x", files=[".env"])


# ---------------------------------------------------------------------------
# /api/handoffs REST routes: preview, confirm sha256, item_id refusal, cancel, Pause
# ---------------------------------------------------------------------------


class _FakeOutsideDriver:
    def __init__(
        self,
        spec: Any,
        *,
        cwd: str | None = None,
        gate: asyncio.Event | None = None,
        on_prompt: Any | None = None,
        timeline: list[str] | None = None,
    ) -> None:
        self.spec = spec
        self.cwd = cwd
        self.gate = gate
        self.on_prompt = on_prompt
        self.timeline = timeline if timeline is not None else []
        self.started_cwd: str | None = None
        self.prompted: list[str] = []
        self.closed = False

    async def start(self, *, session_id: str | None = None) -> str:
        self.started_cwd = self.cwd
        self.timeline.append("driver.start")
        return f"ext-sess-{session_id or '1'}"

    async def prompt(self, text: str) -> None:
        self.prompted.append(text)
        self.timeline.append("driver.prompt")
        if self.on_prompt is not None:
            self.on_prompt(self.cwd, text)
        if self.gate is not None:
            await self.gate.wait()

    async def close(self) -> None:
        if not self.closed:
            self.timeline.append("driver.close")
        self.closed = True


def _make_handoff_app(
    tmp_path: Path,
    driver_box: list[_FakeOutsideDriver],
    gate: asyncio.Event | None = None,
    *,
    security_config: dict[str, Any] | None = None,
) -> FastAPI:
    app = FastAPI()
    cfg: dict[str, Any] = {
        "acp": {
            "clients": {
                "claude-code": {
                    "command": ["claude", "--acp"],
                    "env": ["CLAUDE_CODE_OAUTH_TOKEN"],
                    "state_dirs": ["~/.claude"],
                }
            }
        },
        "handoffs": {"restricted_projects": ["restricted-proj"]},
    }
    if security_config is not None:
        cfg["security"] = security_config
    policy = EgressPolicy(
        tmp_path / "egress.json",
        restricted_projects=("restricted-proj",),
    )

    def factory(spec: Any, *, cwd: str | None = None) -> _FakeOutsideDriver:
        drv = _FakeOutsideDriver(spec, cwd=cwd, gate=gate)
        driver_box.append(drv)
        return drv

    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        audit_path=tmp_path / "audit.jsonl",
        driver_factory=factory,
    )
    app.state.handoff_manager = mgr
    register_handoffs_routes(app, config_provider=lambda: cfg, data_dir=tmp_path)
    return app


def test_handoff_routes_enforce_egress_item_id_preview_confirm_and_audit(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
    drivers: list[_FakeOutsideDriver] = []
    app = _make_handoff_app(tmp_path, drivers)
    client = TestClient(app)

    # 1. List configured agents
    r = client.get("/api/handoffs/agents")
    assert r.status_code == 200
    assert [a["name"] for a in r.json()["agents"]] == ["claude-code"]

    # 2. D22 guardrail: item_id is refused with 400
    r = client.post("/api/handoffs", json={
        "agent": "claude-code",
        "project_id": "p1",
        "cwd": str(ws),
        "item_id": "bb-item-1",
        "brief": {"goal": "do thing"},
    })
    assert r.status_code == 400
    assert "item_id" in r.json()["detail"]

    # 3. Default-OFF egress refuses draft with 403
    r = client.post("/api/handoffs", json={
        "agent": "claude-code",
        "project_id": "p1",
        "cwd": str(ws),
        "brief": {"goal": "do thing"},
    })
    assert r.status_code == 403

    # 4. Restricted project cannot opt in (403)
    r = client.put("/api/handoffs/egress/restricted-proj", json={"allow_external": True})
    assert r.status_code == 403

    # 5. Owner opts p1 in (folder required!) and creates a draft preview (nothing launched yet!)
    r_no_folder = client.put("/api/handoffs/egress/p1", json={"allow_external": True})
    assert r_no_folder.status_code == 400
    r = client.put("/api/handoffs/egress/p1", json={"allow_external": True, "folder": str(ws)})
    assert r.status_code == 200 and r.json()["allow_external"] is True
    assert r.json()["folder"] == str(ws.resolve())

    r = client.post("/api/handoffs", json={
        "agent": "claude-code",
        "project_id": "p1",
        "cwd": str(ws),
        "brief": {"goal": "Refactor module", "files": ["a.py"]},
    })
    assert r.status_code == 201
    draft = r.json()
    assert draft["status"] == "preview"
    assert draft["delegation_chain"] == ["owner", "prometheus", "acp:claude-code"]
    assert drivers == []  # NOTHING launched during preview

    # 6. Wrong brief_sha256 is refused (400)
    r = client.post(f"/api/handoffs/{draft['id']}/send", json={"brief_sha256": "wrong"})
    assert r.status_code == 400
    assert drivers == []

    # 7. Exact brief_sha256 launches confined driver and writes audit log
    r = client.post(
        f"/api/handoffs/{draft['id']}/send",
        json={"brief_sha256": draft["brief_sha256"]},
    )
    assert r.status_code == 200
    assert len(drivers) == 1
    assert drivers[0].started_cwd == str(ws.resolve())
    audit_lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any(json.loads(line)["event"] == "handoff_sent" for line in audit_lines)
    assert json.loads(audit_lines[0])["brief_sha256"] == draft["brief_sha256"]


@pytest.mark.asyncio
async def test_handoff_cancel_and_pause_stop_running_driver(tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    drivers: list[_FakeOutsideDriver] = []
    gate = asyncio.Event()
    cfg = {
        "acp": {
            "clients": {
                "claude-code": {"command": ["claude"], "env": [], "state_dirs": []},
            }
        }
    }
    policy = EgressPolicy(tmp_path / "egress.json")
    policy.set_policy("p1", allow_external=True, folder=ws)

    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        driver_factory=lambda spec, cwd=None: (
            drivers.append(_FakeOutsideDriver(spec, cwd=cwd, gate=gate)) or drivers[-1]
        ),
    )
    try:
        draft = mgr.create_draft({
            "agent": "claude-code",
            "project_id": "p1",
            "cwd": str(ws),
            "brief": {"goal": "Long task"},
        })
        await mgr.confirm_and_send(draft.id, brief_sha256=draft.brief_sha256, actor="owner")
        await asyncio.sleep(0.05)
        assert len(drivers) == 1 and drivers[0].closed is False

        cancelled = await mgr.cancel(draft.id)
        assert cancelled.status == "cancelled"
        assert drivers[0].closed is True

        # Pause Everything refuses new drafts.
        state = pause.PauseState(tmp_path / "pause.json")
        prev = pause.installed()
        pause.install(state)
        try:
            state.pause(by="owner", reason="hold")
            with pytest.raises(HandoffError, match="paused"):
                mgr.create_draft({
                    "agent": "claude-code",
                    "project_id": "p1",
                    "cwd": str(ws),
                    "brief": {"goal": "Blocked while paused"},
                })
        finally:
            pause.install(prev)
    finally:
        mgr.close()


def test_checkpoint_unified_diff_git_fallback_neutralizes_planted_git_config_canaries(tmp_path: Path):
    """FileCheckpointStore._git_diff_fallback runs via run_hardened_git so planted
    repo-local git config hooks/filters/fsmonitor/diff-drivers never execute."""
    ws = tmp_path / "repo"
    ws.mkdir()
    canary_dir = tmp_path / "canaries"
    canary_dir.mkdir()
    subprocess.run(["git", "-C", str(ws), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.name", "T"], check=True)
    (ws / ".gitattributes").write_text("*.txt diff=evil filter=evil\n", encoding="utf-8")
    (ws / "big.txt").write_text("a" * 500 + "\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(ws), "add", "."], check=True)
    subprocess.run(["git", "-C", str(ws), "commit", "-q", "-m", "init"], check=True)

    # Plant dangerous repo-local git config keys that would drop canary files if run unhardened.
    for key, name in (
        ("core.fsmonitor", "fsmonitor"),
        ("diff.external", "diff-external"),
        ("diff.evil.textconv", "textconv"),
        ("diff.evil.command", "diff-cmd"),
        ("filter.evil.clean", "filter-clean"),
    ):
        canary = canary_dir / name
        subprocess.run(
            ["git", "-C", str(ws), "config", key, f"sh -c 'touch {canary}'"],
            check=True,
        )

    store = CheckpointStore(tmp_path / "cp", config={"max_file_bytes": 100})
    c1 = store.create("web:s1", ws, label="turn-1")
    (ws / "big.txt").write_text("b" * 500 + "\n", encoding="utf-8")

    diff = store.unified_diff(c1.id)
    assert diff["source"] == "git_diff_fallback"
    assert "big.txt" in diff["git_diff"]
    assert list(canary_dir.iterdir()) == [], (
        f"checkpoint git diff fallback executed planted git config: {list(canary_dir.iterdir())}"
    )


def test_handoff_validates_cwd_via_validate_workspace_path(tmp_path: Path):
    """POST /api/handoffs runs cwd through validate_workspace_path (refusing /, ~/.ssh, denied_paths)."""
    denied_dir = tmp_path / "forbidden"
    denied_dir.mkdir()
    drivers: list[_FakeOutsideDriver] = []
    app = _make_handoff_app(
        tmp_path,
        drivers,
        security_config={"denied_paths": [str(denied_dir), "/*/.ssh"]},
    )
    client = TestClient(app)
    ws = tmp_path / "valid_ws"
    ws.mkdir()
    assert client.put(
        "/api/handoffs/egress/p1", json={"allow_external": True, "folder": str(ws)}
    ).status_code == 200

    for bad_cwd in ("/", "~/.ssh", str(Path.home() / ".ssh"), str(denied_dir)):
        r = client.post("/api/handoffs", json={
            "agent": "claude-code",
            "project_id": "p1",
            "cwd": bad_cwd,
            "brief": {"goal": "should fail"},
        })
        assert r.status_code == 400, (bad_cwd, r.status_code, r.text)
    assert drivers == []


@pytest.mark.asyncio
async def test_handoff_worktree_stops_driver_before_daemon_git_and_preserves_wip_and_ignored_files(
    tmp_path: Path, monkeypatch
):
    """In worktree isolation:
    1. The outside agent's process group (driver.close) is stopped STRICTLY BEFORE
       any post-run checkpoint or daemon-side git disposal runs in its worktree.
    2. Planted git-config canaries in the repo never execute during handoff worktree disposal.
    3. Tracked edits are preserved on the handoff WIP branch; disposable ignored files do
       not block cleanup, while non-disposable ignored files keep the worktree intact.
    """
    from prometheus.coding.worktrees import WorktreeManager

    repo = tmp_path / "repo"
    repo.mkdir()
    canary_dir = tmp_path / "canaries"
    canary_dir.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    (repo / ".gitignore").write_text("notes/\n*.pyc\n", encoding="utf-8")
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    for key, name in (
        ("core.fsmonitor", "fsmonitor"),
        ("trailer.evil.cmd", "trailer"),
        ("core.alternateRefsCommand", "altrefs"),
    ):
        canary = canary_dir / name
        subprocess.run(
            ["git", "-C", str(repo), "config", key, f"sh -c 'touch {canary}'"],
            check=True,
        )

    timeline: list[str] = []
    cp_store = CheckpointStore(tmp_path / "cp")
    orig_cp_create = cp_store.create

    def tracked_cp_create(session_id: str, workspace: str | Path, label: str = ""):
        timeline.append(f"checkpoint:{label}")
        return orig_cp_create(session_id, workspace, label=label)

    monkeypatch.setattr(cp_store, "create", tracked_cp_create)

    orig_dispose = WorktreeManager.dispose

    def tracked_dispose(self, path_or_owner, *, disposition, branch=None):
        timeline.append("worktree.dispose")
        return orig_dispose(self, path_or_owner, disposition=disposition, branch=branch)

    monkeypatch.setattr(WorktreeManager, "dispose", tracked_dispose)

    cfg = {
        "acp": {
            "clients": {
                "claude-code": {"command": ["claude"], "env": [], "state_dirs": []},
            }
        }
    }
    policy = EgressPolicy(tmp_path / "egress.json")
    policy.set_policy("p1", allow_external=True, folder=repo)

    # Run 1: tracked edit + disposable *.pyc -> driver closes BEFORE checkpoint & dispose;
    # worktree removed, WIP branch saved, zero canaries.
    def _edit_run1(wt_cwd: str | None, _text: str) -> None:
        assert wt_cwd is not None
        (Path(wt_cwd) / "app.py").write_text("x = 2\n", encoding="utf-8")
        (Path(wt_cwd) / "cache.pyc").write_text("pyc\n", encoding="utf-8")

    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        checkpoint_store=cp_store,
        worktree_base_dir=tmp_path / "handoff-wts",
        driver_factory=lambda spec, cwd=None: _FakeOutsideDriver(
            spec, cwd=cwd, on_prompt=_edit_run1, timeline=timeline
        ),
    )
    try:
        d1 = mgr.create_draft({
            "agent": "claude-code",
            "project_id": "p1",
            "cwd": str(repo),
            "isolation": "worktree",
            "brief": {"goal": "Update app.py"},
        })
        await mgr.confirm_and_send(d1.id, brief_sha256=d1.brief_sha256, actor="owner")
        task1 = mgr._tasks.get(d1.id)
        if task1 is not None:
            await task1

        rec1 = mgr.get_handoff(d1.id)
        assert rec1.status == "completed"
        assert rec1.worktree_path is not None
        assert rec1.worktree_preserved is False
        assert not Path(rec1.worktree_path).exists()
        assert rec1.wip_branch == f"handoff/{d1.id}"
        saved = subprocess.run(
            ["git", "-C", str(repo), "show", f"{rec1.wip_branch}:app.py"],
            capture_output=True, text=True, check=True,
        ).stdout
        assert saved == "x = 2\n"
        assert list(canary_dir.iterdir()) == []
        # Strict ordering: driver.close BEFORE post-run checkpoint AND BEFORE worktree.dispose.
        assert timeline.index("driver.close") < timeline.index("checkpoint:handoff-complete")
        assert timeline.index("driver.close") < timeline.index("worktree.dispose")

        # Run 2: tracked edit + non-disposable ignored notes/plan.md -> driver closes first,
        # WIP branch saved AND worktree kept intact with notes/plan.md preserved.
        timeline.clear()

        def _edit_run2(wt_cwd: str | None, _text: str) -> None:
            assert wt_cwd is not None
            (Path(wt_cwd) / "app.py").write_text("x = 3\n", encoding="utf-8")
            (Path(wt_cwd) / "notes").mkdir(exist_ok=True)
            (Path(wt_cwd) / "notes" / "plan.md").write_text("design notes\n", encoding="utf-8")

        mgr._driver_factory = lambda spec, cwd=None: _FakeOutsideDriver(
            spec, cwd=cwd, on_prompt=_edit_run2, timeline=timeline
        )
        d2 = mgr.create_draft({
            "agent": "claude-code",
            "project_id": "p1",
            "cwd": str(repo),
            "isolation": "worktree",
            "brief": {"goal": "Update app.py and write notes"},
        })
        await mgr.confirm_and_send(d2.id, brief_sha256=d2.brief_sha256, actor="owner")
        task2 = mgr._tasks.get(d2.id)
        if task2 is not None:
            await task2

        rec2 = mgr.get_handoff(d2.id)
        assert rec2.status == "completed"
        assert rec2.worktree_path is not None
        assert rec2.worktree_preserved is True
        assert (Path(rec2.worktree_path) / "notes" / "plan.md").read_text(encoding="utf-8") == "design notes\n"
        assert rec2.wip_branch == f"handoff/{d2.id}"
        assert timeline.index("driver.close") < timeline.index("worktree.dispose")
        assert list(canary_dir.iterdir()) == []
    finally:
        mgr.close()


def test_checkpoint_unified_diff_nested_subdirectories_symlink_and_blob_sha_guard(tmp_path: Path):
    """B1 regression: live unified_diff reads nested sub/mod.py and a/b/deep.py accurately
    (never misreading root mod.py), handles symlinked dirs without crashing, and refuses
    non-sha256 blob ids."""
    ws = tmp_path / "workspace"
    (ws / "sub").mkdir(parents=True)
    (ws / "a" / "b").mkdir(parents=True)
    (ws / "mod.py").write_text("ROOT_FILE = 1\n", encoding="utf-8")
    (ws / "sub" / "mod.py").write_text("SUB_FILE = 1\n", encoding="utf-8")
    (ws / "a" / "b" / "deep.py").write_text("DEEP_FILE = 1\n", encoding="utf-8")

    store = CheckpointStore(tmp_path / "cp")
    c1 = store.create("web:s1", ws, label="turn-1")

    (ws / "sub" / "mod.py").write_text("SUB_FILE = 2\n", encoding="utf-8")
    (ws / "a" / "b" / "deep.py").write_text("DEEP_FILE = 2\n", encoding="utf-8")
    (ws / "sub" / "added.py").write_text("ADDED_SUB = 1\n", encoding="utf-8")

    live = store.unified_diff(c1.id)
    by_path = {f["path"]: f for f in live["files"]}
    assert "sub/mod.py" in by_path
    assert "+SUB_FILE = 2" in by_path["sub/mod.py"]["hunks"]
    assert "ROOT_FILE" not in by_path["sub/mod.py"]["hunks"]
    assert "+DEEP_FILE = 2" in by_path["a/b/deep.py"]["hunks"]
    assert "+ADDED_SUB = 1" in by_path["sub/added.py"]["hunks"]

    # Tampered blob SHA is refused cleanly.
    assert store._read_blob("../checkpoints.db") is None

    # Symlinked directory encountered by _read_live_bytes fails closed without raising.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("nope\n", encoding="utf-8")
    (ws / "linkdir").symlink_to(outside)
    assert store._read_live_bytes(ws, "linkdir/secret.txt", 1024) == (None, False)


def test_egress_policy_case_whitespace_parent_dir_and_corrupt_store_fail_closed(tmp_path: Path):
    """B3 regression: persisted restrictions normalize case/whitespace, restricted_paths
    blocks encompassing parent directories, and a corrupt egress store fails closed
    on both reads and writes without being overwritten."""
    parent = tmp_path / "work"
    restricted_dir = parent / "private_work"
    restricted_dir.mkdir(parents=True)
    store_file = tmp_path / "egress.json"
    policy = EgressPolicy(store_file, restricted_paths=(str(restricted_dir),))

    # Case & whitespace normalization on dynamically restricted project.
    policy.set_policy("client-x", allow_external=False, restricted=True, reason="confidential")
    for variant in ("Client-X", " CLIENT-X ", "client-x"):
        with pytest.raises(EgressForbidden):
            policy.set_policy(variant, allow_external=True)
        with pytest.raises(EgressForbidden):
            policy.check_allowed(variant)

    # Encompassing parent directory of a restricted_paths root is also blocked.
    policy.set_policy("p-ok", allow_external=True, folder=parent)
    with pytest.raises(EgressForbidden, match="encompasses"):
        policy.check_allowed("p-ok", cwd=parent)

    # Corrupt store fails closed and refuses to overwrite itself.
    store_file.write_text("{corrupt json", encoding="utf-8")
    assert policy.get("p-ok").allow_external is False
    assert policy.get("p-ok").restricted is True
    with pytest.raises(EgressForbidden, match="corrupt"):
        policy.set_policy("p-ok", allow_external=True)
    assert store_file.read_text(encoding="utf-8") == "{corrupt json"


def test_brief_blocks_denied_paths_env_variants_and_home_cwd(tmp_path: Path):
    """B2 + N3 regression: compile_brief enforces security.denied_paths and .env.* names,
    and POST /api/handoffs rejects $HOME as cwd and non-bool restricted."""
    ws = tmp_path / "proj"
    secret_sub = ws / "vault"
    secret_sub.mkdir(parents=True)
    (secret_sub / "key.txt").write_text("top-secret\n", encoding="utf-8")
    (ws / ".env.staging").write_text("FOO=bar\n", encoding="utf-8")

    with pytest.raises(HandoffError, match="protected path"):
        compile_brief(
            ws,
            goal="inspect",
            files=["vault/key.txt"],
            security_config={"denied_paths": [str(secret_sub)]},
        )
    with pytest.raises(HandoffError, match="sensitive"):
        compile_brief(ws, goal="inspect", files=[".env.staging"])
    with pytest.raises(HandoffError, match="list"):
        compile_brief(ws, goal="inspect", files="not-a-list")  # type: ignore[arg-type]

    drivers: list[_FakeOutsideDriver] = []
    app = _make_handoff_app(tmp_path, drivers)
    client = TestClient(app)
    ws = tmp_path / "valid_ws"
    ws.mkdir()
    assert client.put(
        "/api/handoffs/egress/p1", json={"allow_external": True, "folder": str(ws)}
    ).status_code == 200
    # Non-boolean restricted must be rejected 400 (never coerced from "false" -> True).
    r_bad_bool = client.put(
        "/api/handoffs/egress/p2",
        json={"allow_external": False, "restricted": "false"},
    )
    assert r_bad_bool.status_code == 400
    # $HOME itself must be refused at draft time.
    r_home = client.post("/api/handoffs", json={
        "agent": "claude-code",
        "project_id": "p1",
        "cwd": str(Path.home()),
        "brief": {"goal": "bad home cwd"},
    })
    assert r_home.status_code == 400


@pytest.mark.asyncio
async def test_handoff_cancel_during_close_still_waits_before_worktree_git_and_blocks_concurrent_send(
    tmp_path: Path, monkeypatch
):
    """B4 regression:
    1. Cancelling a handoff while driver.close() is in flight does NOT let worktree
       git disposal run until driver.close() finishes.
    2. Two concurrent confirm_and_send calls on the same draft only launch one driver.
    """
    from prometheus.coding.worktrees import WorktreeManager
    from prometheus.handoffs.manager import HandoffConflict

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    timeline: list[str] = []
    close_entered = asyncio.Event()
    allow_close_finish = asyncio.Event()

    class _SlowCloseDriver(_FakeOutsideDriver):
        async def close(self) -> None:
            close_entered.set()
            timeline.append("driver.close.begin")
            await allow_close_finish.wait()
            timeline.append("driver.close.end")
            self.closed = True

    orig_dispose = WorktreeManager.dispose

    def tracked_dispose(self, path_or_owner, *, disposition, branch=None):
        timeline.append("worktree.dispose")
        return orig_dispose(self, path_or_owner, disposition=disposition, branch=branch)

    monkeypatch.setattr(WorktreeManager, "dispose", tracked_dispose)

    cfg = {
        "acp": {"clients": {"claude-code": {"command": ["claude"], "env": [], "state_dirs": []}}}
    }
    policy = EgressPolicy(tmp_path / "egress.json")
    policy.set_policy("p1", allow_external=True, folder=repo)
    drivers_created: list[_SlowCloseDriver] = []

    def factory(spec: Any, *, cwd: str | None = None) -> _SlowCloseDriver:
        d = _SlowCloseDriver(spec, cwd=cwd, timeline=timeline)
        drivers_created.append(d)
        return d

    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        worktree_base_dir=tmp_path / "handoff-wts",
        driver_factory=factory,
    )
    try:
        draft = mgr.create_draft({
            "agent": "claude-code",
            "project_id": "p1",
            "cwd": str(repo),
            "isolation": "worktree",
            "brief": {"goal": "test slow close"},
        })
        # Concurrent confirm_and_send: exactly one succeeds, one raises HandoffConflict.
        res1, res2 = await asyncio.gather(
            mgr.confirm_and_send(draft.id, brief_sha256=draft.brief_sha256),
            mgr.confirm_and_send(draft.id, brief_sha256=draft.brief_sha256),
            return_exceptions=True,
        )
        conflicts = [r for r in (res1, res2) if isinstance(r, HandoffConflict)]
        assert len(conflicts) == 1
        assert len(drivers_created) == 1

        # Wait until _run reaches driver.close(), then cancel mid-close.
        await asyncio.wait_for(close_entered.wait(), timeout=3.0)
        cancel_task = asyncio.create_task(mgr.cancel(draft.id))
        await asyncio.sleep(0.05)
        # worktree.dispose MUST NOT have run while driver.close() is still pending.
        assert "worktree.dispose" not in timeline
        allow_close_finish.set()
        await asyncio.wait_for(cancel_task, timeout=3.0)
        assert timeline.index("driver.close.end") < timeline.index("worktree.dispose")
    finally:
        mgr.close()


def test_handoff_routes_unwraps_approval_queues_for_real_daemon(tmp_path: Path):
    """B5 regression: register_handoffs_routes unwraps ApprovalQueues via worker_queue()
    so OutsideAgentDriver receives a queue with request_approval()."""
    from prometheus.permissions.approval_queue import ApprovalQueue, ApprovalQueues

    app = FastAPI()
    gate = object()
    inner = ApprovalQueue(security_gate=gate)
    app.state.approval_queue = ApprovalQueues(inner)
    register_handoffs_routes(app, config_provider=lambda: {}, data_dir=tmp_path)
    client = TestClient(app)
    assert client.get("/api/handoffs").status_code == 200
    mgr = app.state.handoff_manager
    assert mgr._approval_queue is inner
    assert mgr._gate is gate
    assert hasattr(mgr._approval_queue, "request_approval")


@pytest.mark.asyncio
async def test_handoff_forwards_restricted_paths_to_outside_agent_private_paths_and_rejects_nul(
    tmp_path: Path, monkeypatch
):
    """Review #2 regressions:
    1. handoffs.restricted_paths are forwarded into OutsideAgentDriver(private_paths=...)
       so confined outside agents cannot read restricted directories.
    2. NUL byte in brief.files raises HandoffError (400), never unhandled ValueError (500).
    3. Non-dict entry in handoff_egress.json fails closed.
    """
    ws = tmp_path / "proj"
    ws.mkdir()
    restricted = tmp_path / "restricted-secret-repo"
    restricted.mkdir()

    # NUL byte in brief.files -> HandoffError (400)
    with pytest.raises(HandoffError, match="NUL"):
        compile_brief(ws, goal="test", files=["a\x00b.py"])

    # Non-dict value in egress store fails closed.
    bad_store = tmp_path / "bad-egress.json"
    bad_store.write_text('{"p1": "corrupt"}\n', encoding="utf-8")
    bad_policy = EgressPolicy(bad_store)
    assert bad_policy.get("p1").restricted is True
    with pytest.raises(EgressForbidden, match="corrupt"):
        bad_policy.set_policy("p1", allow_external=True)

    # Forwarding restricted_paths into OutsideAgentDriver(private_paths=...).
    captured_kwargs: dict[str, Any] = {}

    class _RecordingOutsideAgentDriver:
        def __init__(self, spec: Any, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

        async def start(self, *, session_id: str | None = None) -> str:
            return "s-1"

        async def prompt(self, text: str) -> None:
            return None

        async def close(self) -> None:
            return None

    import prometheus.acp.client.driver as driver_mod

    monkeypatch.setattr(driver_mod, "OutsideAgentDriver", _RecordingOutsideAgentDriver)
    cfg = {
        "acp": {"clients": {"claude-code": {"command": ["claude"], "env": [], "state_dirs": []}}}
    }
    policy = EgressPolicy(tmp_path / "egress.json", restricted_paths=(str(restricted),))
    policy.set_policy("p1", allow_external=True, folder=ws)
    audit_file = tmp_path / "audit.jsonl"
    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        audit_path=audit_file,
    )
    try:
        draft = mgr.create_draft({
            "agent": "claude-code",
            "project_id": "p1",
            "cwd": str(ws),
            "brief": {"goal": "Check private_paths forwarding"},
        })
        await mgr.confirm_and_send(draft.id, brief_sha256=draft.brief_sha256)
        task = mgr._tasks.get(draft.id)
        if task is not None:
            await task
        assert captured_kwargs.get("private_paths") is not None
        assert str(restricted.resolve()) in captured_kwargs["private_paths"]
    finally:
        mgr.close()


@pytest.mark.asyncio
async def test_egress_policy_folder_binding_restricted_subdir_and_chat_project_match(tmp_path: Path):
    """Review #2 blocking regression:
    - Enabling egress without a folder, or with an invalid folder (/, ~/.ssh,
      denied_paths, $HOME, nonexistent), is refused.
    - Allowed project + its folder -> ok; allowed project + subfolder -> ok;
      allowed project + unrelated folder -> EgressForbidden naming BOTH paths
      (at check_allowed, draft, and send).
    - Restricted path inside an allowed folder -> refused (hard override), while
      a sibling non-restricted subfolder inside that allowed folder still passes.
    - If project_id is a Chat Project id, set_policy and check_allowed enforce
      that the stored folder equals the Chat Project's folder (refusing mismatches).
    """
    from prometheus.memory.lcm_conversation_store import LCMConversationStore

    allowed_dir = tmp_path / "allowed"
    allowed_sub = allowed_dir / "pkg"
    allowed_sub.mkdir(parents=True)
    other_dir = tmp_path / "unrelated"
    other_dir.mkdir()
    denied_dir = tmp_path / "denied"
    denied_dir.mkdir()

    monorepo = tmp_path / "monorepo"
    mono_public = monorepo / "public"
    mono_secret = monorepo / "secret"
    mono_secret_sub = mono_secret / "deep"
    mono_public.mkdir(parents=True)
    mono_secret_sub.mkdir(parents=True)

    # 1. Invalid folders refused by validate_workspace_path + forbidden roots.
    sec_cfg = {"denied_paths": [str(denied_dir), "/*/.ssh"]}
    policy = EgressPolicy(
        tmp_path / "egress.json",
        restricted_paths=(str(mono_secret),),
        security_config_provider=lambda: sec_cfg,
    )
    with pytest.raises(HandoffError, match="folder is required"):
        policy.set_policy("toy", allow_external=True)
    for bad_folder in (
        "/",
        str(Path.home()),
        str(Path.home() / ".ssh"),
        str(denied_dir),
        str(tmp_path / "does-not-exist"),
    ):
        with pytest.raises(HandoffError, match="invalid project folder"):
            policy.set_policy("toy", allow_external=True, folder=bad_folder)

    # 2. Allowed project + its folder -> ok; + subfolder -> ok; + unrelated folder -> refused naming both.
    policy.set_policy("toy", allow_external=True, folder=allowed_dir)
    policy.check_allowed("toy", cwd=allowed_dir)
    policy.check_allowed("toy", cwd=allowed_sub)
    with pytest.raises(EgressForbidden) as exc_mismatch:
        policy.check_allowed("toy", cwd=other_dir)
    assert str(other_dir.resolve()) in str(exc_mismatch.value)
    assert str(allowed_dir.resolve()) in str(exc_mismatch.value)

    # 3. Restricted path INSIDE an allowed folder -> refused (hard override).
    policy.set_policy("mono", allow_external=True, folder=monorepo)
    policy.check_allowed("mono", cwd=mono_public)
    with pytest.raises(EgressForbidden, match="restricted"):
        policy.check_allowed("mono", cwd=mono_secret)
    with pytest.raises(EgressForbidden, match="restricted"):
        policy.check_allowed("mono", cwd=mono_secret_sub)
    with pytest.raises(EgressForbidden, match="encompasses"):
        policy.check_allowed("mono", cwd=monorepo)

    # 4. Re-checked at BOTH draft and send: re-binding project to another folder
    #    after preview causes confirm_and_send to refuse with EgressForbidden naming both paths.
    cfg = {
        "acp": {"clients": {"claude-code": {"command": ["claude"], "env": [], "state_dirs": []}}},
        "security": sec_cfg,
    }
    drivers: list[_FakeOutsideDriver] = []
    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        driver_factory=lambda spec, cwd=None: (
            drivers.append(_FakeOutsideDriver(spec, cwd=cwd)) or drivers[-1]
        ),
    )
    try:
        # Draft on unrelated folder is refused.
        with pytest.raises(EgressForbidden) as exc_draft:
            mgr.create_draft({
                "agent": "claude-code",
                "project_id": "toy",
                "cwd": str(other_dir),
                "brief": {"goal": "sneak out other folder"},
            })
        assert str(other_dir.resolve()) in str(exc_draft.value)
        assert str(allowed_dir.resolve()) in str(exc_draft.value)

        # Draft on allowed subfolder succeeds, then re-binding 'toy' to other_dir
        # makes confirm_and_send refuse before launching any driver.
        draft = mgr.create_draft({
            "agent": "claude-code",
            "project_id": "toy",
            "cwd": str(allowed_sub),
            "brief": {"goal": "valid draft"},
        })
        policy.set_policy("toy", allow_external=True, folder=other_dir)
        with pytest.raises(EgressForbidden) as exc_send:
            await mgr.confirm_and_send(draft.id, brief_sha256=draft.brief_sha256)
        assert str(allowed_sub.resolve()) in str(exc_send.value)
        assert str(other_dir.resolve()) in str(exc_send.value)
        assert drivers == []
    finally:
        mgr.close()

    # 5. Chat Project integration over REST: stored folder MUST match the Chat Project's folder.
    cp_dir = tmp_path / "cp_repo"
    cp_sub = cp_dir / "src"
    cp_sub.mkdir(parents=True)
    cp_dir_v2 = tmp_path / "cp_repo_v2"
    cp_dir_v2.mkdir()
    conv_store = LCMConversationStore(tmp_path / "lcm.db")
    try:
        cp_store = conv_store.chat_projects()
        cp = cp_store.insert("Beacon", str(cp_dir.resolve()), managed=False)

        class _ChatProjectsStub:
            def store(self):
                return cp_store

        app = FastAPI()
        app.state.chat_projects = _ChatProjectsStub()
        register_handoffs_routes(app, config_provider=lambda: cfg, data_dir=tmp_path / "cp_data")
        client = TestClient(app)

        # Mismatched folder (and case variant of Chat Project id) refused 400.
        r_bad = client.put(
            f"/api/handoffs/egress/{cp.id}",
            json={"allow_external": True, "folder": str(other_dir)},
        )
        assert r_bad.status_code == 400
        r_bad_case = client.put(
            f"/api/handoffs/egress/{cp.id.upper()}",
            json={"allow_external": True, "folder": str(other_dir)},
        )
        assert r_bad_case.status_code == 400

        # Matching folder succeeds; allowed on cp_dir and cp_sub, refused on other_dir.
        r_ok = client.put(
            f"/api/handoffs/egress/{cp.id}",
            json={"allow_external": True, "folder": str(cp_dir)},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["folder"] == str(cp_dir.resolve())
        cp_policy = app.state.handoff_manager.egress_policy
        cp_policy.check_allowed(cp.id, cwd=cp_dir)
        cp_policy.check_allowed(cp.id, cwd=cp_sub)
        with pytest.raises(EgressForbidden):
            cp_policy.check_allowed(cp.id, cwd=other_dir)

        # If the Chat Project's folder changes later, check_allowed refuses the stale stored folder.
        conv_store._conn.execute(
            "UPDATE chat_projects SET folder = ? WHERE id = ?",
            (str(cp_dir_v2.resolve()), cp.id),
        )
        conv_store._conn.commit()
        with pytest.raises(EgressForbidden, match="Chat Project"):
            cp_policy.check_allowed(cp.id, cwd=cp_dir)
    finally:
        conv_store.close()

    # 6. Tampered/edited handoff_egress.json ("/", "~", relative, denied_paths) AND
    #    symlink-swapped stored folder fail closed with EgressForbidden.
    tamper_store = tmp_path / "tamper_egress.json"
    tamper_policy = EgressPolicy(
        tamper_store,
        security_config_provider=lambda: sec_cfg,
    )
    for bad_stored in ("/", "~", "relative/path", str(denied_dir)):
        tamper_store.write_text(
            json.dumps({"toy": {"allow_external": True, "restricted": False, "folder": bad_stored}}),
            encoding="utf-8",
        )
        with pytest.raises(EgressForbidden):
            tamper_policy.check_allowed("toy", cwd=allowed_dir)

    swap_dir = tmp_path / "swappable"
    swap_dir.mkdir()
    tamper_store.unlink()
    tamper_policy.set_policy("swap-proj", allow_external=True, folder=swap_dir)
    tamper_policy.check_allowed("swap-proj", cwd=swap_dir)
    swap_dir.rmdir()
    swap_dir.symlink_to(other_dir)
    with pytest.raises(EgressForbidden, match="canonical|symlink"):
        tamper_policy.check_allowed("swap-proj", cwd=other_dir)
