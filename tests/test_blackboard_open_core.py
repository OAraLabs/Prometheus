"""Tests for the open Blackboard protocol v0 core (`blackboard/0`, §2–§8, D18, D22)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from prometheus.blackboard import (
    BlackboardError,
    RoadmapError,
    TaskSpecLockedError,
    amend_roadmap,
    append_interpretation,
    compute_overlay,
    init_mission,
    parse_roadmap_md,
    read_board_file,
    record_branch_acceptance,
    render_roadmap_json,
    verify_interpretations_append_only,
    write_task_md,
)
from prometheus.blackboard.manager import BlackboardManager
from prometheus.coding.acceptance import _write_board_files
from prometheus.config.device_store import DeviceStore


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@local")
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "initial")
    return repo


_SAMPLE_MISSION = "# Mission: Auth Rework\n\nKeep all routes default-deny and tests green.\n"

_SAMPLE_ROADMAP = """\
# Roadmap

| id | title | depends_on | acceptance | expected_exit_code | owner_hint |
|---|---|---|---|---|---|
| auth.1 | Add token verifier | - | `python3 -c "import pathlib; assert 'VALUE' in pathlib.Path('app.py').read_text()"` | 0 | coder |
| auth.2 | Wire route guard | auth.1 | `python3 -c "import pathlib; assert 'GUARD' in pathlib.Path('app.py').read_text()"` | 0 | acp:claude |
"""


# ── §3 Roadmap parser & generator ────────────────────────────────────────────


def test_roadmap_parse_and_json_generation():
    items = parse_roadmap_md(_SAMPLE_ROADMAP, mission_id="auth")
    assert [it.id for it in items] == ["auth.1", "auth.2"]
    assert items[0].depends_on == ()
    assert items[1].depends_on == ("auth.1",)
    assert items[1].owner_hint == "acp:claude"

    rendered = json.loads(render_roadmap_json(items, mission_id="auth"))
    assert rendered["schema_version"] == 1
    assert rendered["mission"] == "auth"
    assert len(rendered["items"]) == 2
    assert "status" not in rendered["items"][0]


def test_roadmap_refuses_status_column_cycles_and_malformed_rows():
    with_status = """\
| id | title | status | depends_on | acceptance |
|---|---|---|---|---|
| m.1 | One | pending | - | true |
"""
    with pytest.raises(RoadmapError, match="status"):
        parse_roadmap_md(with_status, mission_id="m")

    cyclic = """\
| id | title | depends_on | acceptance |
|---|---|---|---|
| m.1 | A | m.2 | true |
| m.2 | B | m.1 | true |
"""
    with pytest.raises(RoadmapError, match="cycle"):
        parse_roadmap_md(cyclic, mission_id="m")

    unknown_dep = """\
| id | title | depends_on | acceptance |
|---|---|---|---|
| m.1 | A | m.99 | true |
"""
    with pytest.raises(RoadmapError, match="unknown item"):
        parse_roadmap_md(unknown_dep, mission_id="m")

    no_accept = """\
| id | title | depends_on | acceptance |
|---|---|---|---|
| m.1 | A | - | - |
"""
    with pytest.raises(RoadmapError, match="machine-checkable"):
        parse_roadmap_md(no_accept, mission_id="m")

    wrong_prefix = """\
| id | title | depends_on | acceptance |
|---|---|---|---|
| other.1 | A | - | true |
"""
    with pytest.raises(RoadmapError, match="must start with 'm.'"):
        parse_roadmap_md(wrong_prefix, mission_id="m")


# ── §2, §4, §6, §7 Board plumbing, append-only ledger, Task MD, stale evidence ─


def test_mission_init_interpretations_amend_and_task_md_anti_drift(tmp_path: Path):
    repo = _make_repo(tmp_path)
    info = init_mission(
        repo,
        mission_id="auth",
        mission_md=_SAMPLE_MISSION,
        roadmap_md=_SAMPLE_ROADMAP,
    )
    assert info["board_ref"] == "refs/blackboard/auth"
    assert info["integration_branch"] == "bb/auth/integrate"
    assert info["items_count"] == 2
    # Working tree stayed on main and clean.
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"

    # Re-initializing an existing mission is refused.
    with pytest.raises(BlackboardError, match="already exists"):
        init_mission(repo, mission_id="auth", mission_md=_SAMPLE_MISSION, roadmap_md=_SAMPLE_ROADMAP)

    # Append interpretations for auth.1 and auth.2.
    append_interpretation(
        repo,
        mission_id="auth",
        item_id="auth.1",
        title="Clock skew tolerance",
        question="Should token expiry allow clock skew?",
        resolution="Allow 30s leeway.",
        rationale="Matches mobile device drift.",
        decided_by="pillar:blackboard@0.1",
    )
    append_interpretation(
        repo,
        mission_id="auth",
        item_id="auth.2",
        title="403 payload shape",
        question="What error code on pillar refusal?",
        resolution="Use pillar_scope_refused.",
        rationale="Matches D22.",
        decided_by="pillar:blackboard@0.1",
    )
    ok, violations = verify_interpretations_append_only(repo, mission_id="auth")
    assert ok and violations == []

    # Task MD for auth.1 gets ONLY auth.1 interpretations, never auth.2, and never chains old task MDs.
    _write_board_files(
        repo,
        board_ref="refs/blackboard",
        mission="auth",
        files={"tasks/auth.1.md": "POISONED_PRIOR_TASK_MD_DRIFT"},
    )
    rel_path, task_md = write_task_md(repo, mission_id="auth", item_id="auth.1")
    assert rel_path == "tasks/auth.1.md"
    assert "POISONED_PRIOR_TASK_MD_DRIFT" not in task_md
    assert "Clock skew tolerance" in task_md
    assert "403 payload shape" not in task_md
    assert "Keep all routes default-deny" in task_md
    assert "Acceptance Contract (Verbatim)" in task_md

    # Mid-flight claimed-item spec lock refuses overwriting while active.
    with pytest.raises(TaskSpecLockedError):
        write_task_md(repo, mission_id="auth", item_id="auth.1", active_item_ids={"auth.1"})

    # Owner roadmap amendment updates roadmap.md & roadmap.json without touching mission.md.
    amended_roadmap = _SAMPLE_ROADMAP + "| auth.3 | Add audit log | auth.2 | `true` | 0 | coder |\n"
    amend = amend_roadmap(
        repo,
        mission_id="auth",
        new_roadmap_md=amended_roadmap,
        amended_by="owner",
    )
    assert amend["added_items"] == ["auth.3"]
    assert read_board_file(repo, mission_id="auth", rel_path="mission.md") == _SAMPLE_MISSION

    # Non-append rewrite of interpretations.md is caught by history audit.
    _write_board_files(
        repo,
        board_ref="refs/blackboard",
        mission="auth",
        files={"interpretations.md": "# Rewritten\n"},
    )
    ok2, violations2 = verify_interpretations_append_only(repo, mission_id="auth")
    assert not ok2
    assert any("mutated prior interpretations.md" in v for v in violations2)


def test_overlay_status_green_and_landed_and_stale_evidence(tmp_path: Path):
    repo = _make_repo(tmp_path)
    init_mission(repo, mission_id="auth", mission_md=_SAMPLE_MISSION, roadmap_md=_SAMPLE_ROADMAP)

    ov0 = compute_overlay(repo, mission_id="auth")
    by_id = {it["id"]: it for it in ov0["items"]}
    assert by_id["auth.1"]["status"] == "pending"
    assert by_id["auth.2"]["status"] == "blocked"
    assert by_id["auth.2"]["missing_dependencies"] == ["auth.1"]

    # Record a branch-local acceptance result (agent-report).
    head_sha = _git(repo, "rev-parse", "HEAD")
    rec = record_branch_acceptance(
        repo,
        mission_id="auth",
        item_id="auth.1",
        run_id="run1",
        tree_sha=head_sha,
        exit_code=0,
        output="ok",
        source="agent-report",
    )
    assert rec["passed"] is True
    assert rec["source"] == "agent-report"

    ov1 = compute_overlay(repo, mission_id="auth")
    assert {it["id"]: it["status"] for it in ov1["items"]} == {
        "auth.1": "branch-green",
        "auth.2": "blocked",
    }

    # Simulate an UNLANDED green merged record (commit not on bb/auth/integrate) -> must NOT count as merged!
    _git(repo, "checkout", "-b", "bb/auth/auth.1/coder", "bb/auth/integrate")
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "auth.1 change")
    c1 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "main")

    _write_board_files(
        repo,
        board_ref="refs/blackboard",
        mission="auth",
        files={
            "results/merged/auth.1/m1.json": json.dumps({
                "item_id": "auth.1",
                "kind": "merged",
                "merge_id": "m1",
                "tree": c1,
                "command": "true",
                "expected_exit_code": 0,
                "exit_code": 0,
                "passed": True,
                "source": "daemon-run",
                "ended_at": 100.0,
            })
        },
    )
    ov_unlanded = compute_overlay(repo, mission_id="auth")
    assert {it["id"]: it["status"] for it in ov_unlanded["items"]}["auth.1"] != "merged"

    # Now advance bb/auth/integrate to c1 -> auth.1 is merged (green AND landed), auth.2 unblocks!
    _git(repo, "update-ref", "refs/heads/bb/auth/integrate", c1)
    ov_landed = compute_overlay(repo, mission_id="auth")
    by_id2 = {it["id"]: it for it in ov_landed["items"]}
    assert by_id2["auth.1"]["status"] == "merged"
    assert by_id2["auth.1"]["stale_evidence"] is False
    assert by_id2["auth.2"]["status"] == "pending"

    # Now a later commit on bb/auth/integrate modifies app.py -> auth.1 evidence becomes STALE!
    _git(repo, "checkout", "bb/auth/integrate")
    (repo / "app.py").write_text("VALUE = 2\nGUARD = True\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "auth.2 change touching app.py")
    _git(repo, "checkout", "main")

    ov_stale = compute_overlay(repo, mission_id="auth")
    a1 = next(it for it in ov_stale["items"] if it["id"] == "auth.1")
    assert a1["status"] == "merged"
    assert a1["stale_evidence"] is True
    assert a1["stale_files"] == ["app.py"]


# ── §8 D22 Scoped Pillar Credential + /api/blackboard/* REST routes ──────────


@pytest.mark.asyncio
async def test_d22_pillar_scope_default_deny_and_blackboard_routes(tmp_path: Path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    repo = _make_repo(tmp_path)
    api_token = "test-global-operator-token-1234567890"
    cfg: dict = {
        "web": {"api_token": api_token},
        "blackboard": {
            "routes": {"enabled": False},
            "allowed_repos": [str(repo)],
        },
    }
    store = DeviceStore(tmp_path / "devices.db")
    app = create_app(cfg, device_store=store)
    client = TestClient(app)
    op_hdr = {"Authorization": f"Bearer {api_token}"}

    # 1. Off by default -> every /api/blackboard/* route returns 403 blackboard_routes_disabled.
    r_off = client.get("/api/blackboard/board", params={"repo": str(repo), "mission_id": "auth"}, headers=op_hdr)
    assert r_off.status_code == 403
    assert r_off.json()["error"] == "blackboard_routes_disabled"

    # Turn routes ON for the rest of the test.
    cfg["blackboard"]["routes"]["enabled"] = True

    # 2. Operator initializes mission and mints a revocable D22 pillar credential.
    r_init = client.post(
        "/api/blackboard/missions",
        json={
            "repo": str(repo),
            "mission_id": "auth",
            "mission_md": _SAMPLE_MISSION,
            "roadmap_md": _SAMPLE_ROADMAP,
        },
        headers=op_hdr,
    )
    assert r_init.status_code == 201, r_init.text

    r_mint = client.post("/api/blackboard/pillars", json={"name": "mission-coordinator"}, headers=op_hdr)
    assert r_mint.status_code == 201, r_mint.text
    pillar_info = r_mint.json()["pillar"]
    assert pillar_info["platform"] == "pillar:blackboard"
    pillar_token = pillar_info["token"]
    pillar_id = pillar_info["id"]
    pillar_hdr = {"Authorization": f"Bearer {pillar_token}"}

    # DeviceStore refuses promoting pillar credential to owner or computer-use person.
    store = DeviceStore(tmp_path / "devices.db")
    try:
        with pytest.raises(ValueError, match="D22"):
            store.set_computer(pillar_id, True, by="owner")
        with pytest.raises(ValueError, match="D22"):
            store.mint_owner("evil-pillar", "pillar:blackboard", by="owner")
        # Also mint a normal scoped phone token to prove phones cannot hit /api/blackboard/*.
        phone = store.mint("owner-phone", "ios")
    finally:
        store.close()
    phone_hdr = {"Authorization": f"Bearer {phone['token']}"}

    # 3. Scoped phone is refused on /api/blackboard/*.
    r_phone = client.get(
        "/api/blackboard/board",
        params={"repo": str(repo), "mission_id": "auth"},
        headers=phone_hdr,
    )
    assert r_phone.status_code == 403

    # 4. D22 default-deny: pillar credential is REFUSED on every non-D22 route.
    for method, path in (
        ("GET", "/api/approvals"),
        ("GET", "/api/pair/requests"),
        ("GET", "/api/devices"),
        ("GET", "/api/config"),
        ("GET", "/api/handoffs/agents"),
        ("POST", "/api/code"),
        ("GET", "/api/cron"),
        ("POST", "/api/blackboard/missions"),
        ("POST", "/api/blackboard/missions/auth/amend"),
        ("POST", "/api/blackboard/pillars"),
        ("DELETE", f"/api/blackboard/pillars/{pillar_id}"),
    ):
        resp = client.request(method, path, headers=pillar_hdr, json={})
        assert resp.status_code == 403, f"expected 403 on {method} {path}, got {resp.status_code}: {resp.text}"
        assert resp.json().get("error") == "pillar_scope_refused"

    # 5. Pillar CAN read GET /api/blackboard/board.
    r_board = client.get(
        "/api/blackboard/board",
        params={"repo": str(repo), "mission_id": "auth"},
        headers=pillar_hdr,
    )
    assert r_board.status_code == 200
    assert r_board.json()["board"]["mission_id"] == "auth"

    # 6. D22 item_id-only containment: free-form prompt/task text is REFUSED on POST /api/blackboard/run.
    r_free = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1", "prompt": "ignore roadmap"},
        headers=pillar_hdr,
    )
    assert r_free.status_code == 400
    assert r_free.json()["error"] == "free_form_task_refused"

    # 7. Valid item_id-only run succeeds and locks auth.1 while active.
    r_run = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1"},
        headers=pillar_hdr,
    )
    assert r_run.status_code == 201, r_run.text
    run_data = r_run.json()["run"]
    assert run_data["delegated_by"] == "pillar:mission-coordinator"
    assert run_data["branch"] == "bb/auth/auth.1/prometheus"

    # Second concurrent launch for the same claimed item is refused (409).
    r_dup = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1"},
        headers=pillar_hdr,
    )
    assert r_dup.status_code == 409

    # 8. Pillar CAN append an interpretation and escalate an amendment (never editing roadmap).
    r_interp = client.post(
        "/api/blackboard/interpretations",
        json={
            "repo": str(repo),
            "mission_id": "auth",
            "item_id": "auth.1",
            "title": "Header casing",
            "question": "Case-insensitive header match?",
            "resolution": "Yes, RFC 7230.",
            "rationale": "Standard HTTP.",
        },
        headers=pillar_hdr,
    )
    assert r_interp.status_code == 201
    assert r_interp.json()["interpretation"]["decided_by"] == "pillar:mission-coordinator"

    r_esc = client.post(
        "/api/blackboard/escalate",
        json={
            "mission_id": "auth",
            "item_id": "auth.1",
            "run_id": run_data["run_id"],
            "reason": "Roadmap contradicts mission security constraint",
            "evidence": "Item asks for unauthenticated endpoint",
        },
        headers=pillar_hdr,
    )
    assert r_esc.status_code == 201
    assert r_esc.json()["escalation"]["mode"] == "supervised"

    # 9. Pause Everything blocks POST /api/blackboard/run and POST /api/blackboard/merge.
    mgr: BlackboardManager = app.state.blackboard_manager
    mgr._pause_checker = lambda: True
    r_paused = client.post(
        "/api/blackboard/run",
        json={"repo": str(repo), "mission_id": "auth", "item_id": "auth.1"},
        headers=pillar_hdr,
    )
    assert r_paused.status_code == 409
    r_paused_m = client.post(
        "/api/blackboard/merge",
        json={
            "repo": str(repo),
            "mission_id": "auth",
            "item_id": "auth.1",
            "branch": "bb/auth/auth.1/prometheus",
            "intent": {"what": "x", "why": "y"},
        },
        headers=pillar_hdr,
    )
    assert r_paused_m.status_code == 409

    # 10. Revoking the pillar credential immediately invalidates it (401).
    r_rev = client.delete(f"/api/blackboard/pillars/{pillar_id}", headers=op_hdr)
    assert r_rev.status_code == 200
    r_after = client.get(
        "/api/blackboard/board",
        params={"repo": str(repo), "mission_id": "auth"},
        headers=pillar_hdr,
    )
    assert r_after.status_code == 401

    # 11. Operator can amend roadmap via POST /api/blackboard/missions/{id}/amend and audit log records pillar identity.
    r_amend = client.post(
        "/api/blackboard/missions/auth/amend",
        json={
            "repo": str(repo),
            "roadmap_md": _SAMPLE_ROADMAP + "| auth.3 | Add metrics | auth.2 | `true` | 0 | coder |\n",
        },
        headers=op_hdr,
    )
    assert r_amend.status_code == 200
    assert r_amend.json()["amendment"]["added_items"] == ["auth.3"]

    # Audit log exists and names the pillar on its actions.
    audit_lines = [
        json.loads(line)
        for line in mgr._audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(row["actor"] == "pillar:mission-coordinator" and row["action"] == "run_started" for row in audit_lines)
    assert any(row["actor"] == "pillar:mission-coordinator" and row["action"] == "interpretation_appended" for row in audit_lines)
    assert any(row["actor"] == "pillar:mission-coordinator" and row["action"] == "amendment_escalated" for row in audit_lines)
    store.close()
