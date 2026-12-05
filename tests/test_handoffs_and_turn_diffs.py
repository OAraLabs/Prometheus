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
        policy.check_allowed("normal-proj")

    # Owner opt-in works for normal projects.
    policy.set_policy("normal-proj", allow_external=True)
    assert policy.get("normal-proj").allow_external is True
    policy.check_allowed("normal-proj")

    # Even an opted-in project is blocked if cwd sits under a restricted path.
    with pytest.raises(EgressForbidden):
        policy.check_allowed("normal-proj", cwd=restricted_dir / "sub")

    # Restricted project permanently refuses opt-in.
    with pytest.raises(EgressForbidden):
        policy.set_policy("regulated-proj", allow_external=True)
    with pytest.raises(EgressForbidden):
        policy.check_allowed("regulated-proj")

    # A project marked restricted dynamically can never be opted back in.
    policy.set_policy("client-x", allow_external=False, restricted=True, reason="confidential")
    with pytest.raises(EgressForbidden):
        policy.set_policy("client-x", allow_external=True)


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
    def __init__(self, spec: Any, gate: asyncio.Event | None = None) -> None:
        self.spec = spec
        self.gate = gate
        self.started_cwd: str | None = None
        self.prompted: list[str] = []
        self.closed = False

    async def start(self, *, cwd: str) -> None:
        self.started_cwd = cwd

    async def new_session(self, *, cwd: str) -> str:
        return "ext-sess-1"

    async def prompt(self, session_id: str, text: str) -> None:
        self.prompted.append(text)
        if self.gate is not None:
            await self.gate.wait()

    async def close(self) -> None:
        self.closed = True


def _make_handoff_app(tmp_path: Path, driver_box: list[_FakeOutsideDriver], gate: asyncio.Event | None = None) -> FastAPI:
    app = FastAPI()
    cfg = {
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
    policy = EgressPolicy(
        tmp_path / "egress.json",
        restricted_projects=("restricted-proj",),
    )

    def factory(spec: Any) -> _FakeOutsideDriver:
        drv = _FakeOutsideDriver(spec, gate=gate)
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

    # 5. Owner opts p1 in and creates a draft preview (nothing launched yet!)
    r = client.put("/api/handoffs/egress/p1", json={"allow_external": True})
    assert r.status_code == 200 and r.json()["allow_external"] is True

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
    policy.set_policy("p1", allow_external=True)

    mgr = HandoffManager(
        config_provider=lambda: cfg,
        egress_policy=policy,
        driver_factory=lambda spec: (drivers.append(_FakeOutsideDriver(spec, gate=gate)) or drivers[-1]),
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
