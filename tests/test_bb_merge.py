"""The blackboard merge tool — intent required, dependencies green, conflict
as a result. Real git repos in tmp_path; the board is a real orphan ref."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prometheus.tools.base import ToolExecutionContext  # noqa: E402
from prometheus.tools.builtin.bb_merge import (  # noqa: E402
    BbMergeInput,
    BbMergeTool,
    MergeIntent,
    merge_tool_enabled,
)


def _git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "test@example.invalid")
    _git(r, "config", "user.name", "Test")
    (r / "base.txt").write_text("base\n")
    (r / "check.sh").write_text("#!/bin/sh\nexit 0\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "init")
    _git(r, "branch", "bb/m1/integrate")
    from prometheus.coding.acceptance import _write_board_record
    _write_board_record(r, board_ref="refs/blackboard", mission="m1",
                        path="roadmap.json", content=json.dumps({"items": [
                            {"id": "m1.i1", "acceptance": {"command": "sh check.sh"}},
                            {"id": "m1.i2", "acceptance": {"command": "sh check.sh"}},
                            {"id": "m1.red", "acceptance": {"command": "exit 1"}},
                        ]}))
    return r


def _worker_branch(repo: Path, name: str, file: str, text: str) -> None:
    _git(repo, "checkout", "-q", "-b", name)
    (repo / file).write_text(text)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", f"work on {name}")
    _git(repo, "checkout", "-q", "main")


def _board_result(repo: Path, mission: str, item: str, exit_code: int,
                  tree: str | None = None) -> None:
    """Write a post-merge result onto an orphan board ref, no checkout.
    ``tree`` defaults to the integration tip (a LANDED merge); pass a
    commit off the branch to model a refused advance."""
    if tree is None:
        tree = _git(repo, "rev-parse", f"bb/{mission}/integrate")
    rec = json.dumps({"item_id": item, "kind": "merged", "exit_code": exit_code,
                      "passed": exit_code == 0, "tree": tree, "command": "true"})
    blob = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
                          input=rec, capture_output=True, text=True, check=True).stdout.strip()
    ref = f"refs/blackboard/{mission}"
    # read the current tree (or start empty), add the entry, commit-tree
    path = f"results/merged/{item}/r1.json"
    try:
        parent = _git(repo, "rev-parse", ref)
        tree = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", parent],
                              capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError:
        parent = None
        tree = ""
    entries = {}
    for line in tree.splitlines():
        meta, p = line.split("\t", 1)
        entries[p] = meta.split()[2]
    entries[path] = blob
    # nested paths need nested trees; build them bottom-up
    new_tree = _write_tree(repo, entries)
    args = ["git", "-C", str(repo), "commit-tree", new_tree, "-m", "board"]
    if parent:
        args += ["-p", parent]
    commit = subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
    _git(repo, "update-ref", ref, commit)


def _write_tree(repo: Path, entries: dict[str, str]) -> str:
    """Build a git tree object from {path: blob_sha}, nesting as needed."""
    dirs: dict = {}
    files: dict = {}
    for p, sha in entries.items():
        if "/" in p:
            head, rest = p.split("/", 1)
            dirs.setdefault(head, {})[rest] = sha
        else:
            files[p] = sha
    lines = [f"100644 blob {sha}\t{p}\n" for p, sha in sorted(files.items())]
    for d, sub in sorted(dirs.items()):
        sub_tree = _write_tree(repo, sub)
        lines.append(f"040000 tree {sub_tree}\t{d}\n")
    return subprocess.run(["git", "-C", str(repo), "mktree"],
                          input="".join(lines), capture_output=True, text=True,
                          check=True).stdout.strip()


def _args(repo: Path, **kw) -> BbMergeInput:
    base = dict(repo=str(repo), branch="bb/m1/i1/agent-a", into="bb/m1/integrate",
                item_id="m1.i1", intent=MergeIntent(what="added the thing", why="the item asks for it"))
    base.update(kw)
    return BbMergeInput(**base)


@pytest.fixture()
def tool() -> BbMergeTool:
    return BbMergeTool()


@pytest.fixture()
def ctx(tmp_path: Path) -> ToolExecutionContext:
    return ToolExecutionContext(cwd=tmp_path)


# ── the gate ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("config,expected", [
    (None, False), ({}, False),
    ({"blackboard": {}}, False),
    ({"blackboard": {"merge_tool": {}}}, False),
    ({"blackboard": {"merge_tool": {"enabled": "true"}}}, False),
    ({"blackboard": {"merge_tool": {"enabled": True}}}, True),
])
def test_the_gate_is_literal_true_only(config, expected):
    assert merge_tool_enabled(config) is expected


def test_shipped_template_keeps_the_tool_off():
    import yaml
    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    assert merge_tool_enabled(cfg) is False


def test_the_intent_block_is_required_by_the_schema():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        BbMergeInput(repo="/x", branch="b", into="main", item_id="i")  # no intent
    with pytest.raises(ValidationError):
        MergeIntent(what="", why="y")
    with pytest.raises(ValidationError):
        MergeIntent(what="x", why="")


# ── rule 1: no intent, no merge ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_blank_intent_is_refused_before_any_git(repo, tool, ctx):
    _worker_branch(repo, "bb/m1/i1/agent-a", "f.txt", "work\n")
    args = _args(repo)
    # pydantic models are mutable by default; blank the field post-validation
    args.intent.what = "   "
    res = await tool.execute(args, ctx)
    assert res.is_error
    assert "intent" in res.output
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"


# ── rule 2: dependencies ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_missing_dependency_result_refuses_with_the_id_named(repo, tool, ctx):
    _worker_branch(repo, "bb/m1/i2/agent-a", "f.txt", "work\n")
    res = await tool.execute(_args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2",
                                 depends_on=["m1.i1"]), ctx)
    assert res.is_error
    assert "m1.i1" in res.output
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "main")


@pytest.mark.asyncio
async def test_a_non_green_dependency_refuses(repo, tool, ctx):
    _board_result(repo, "m1", "m1.i1", exit_code=1)
    _worker_branch(repo, "bb/m1/i2/agent-a", "f.txt", "work\n")
    res = await tool.execute(_args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2",
                                 depends_on=["m1.i1"], mission="m1"), ctx)
    assert res.is_error
    assert "m1.i1" in res.output


@pytest.mark.asyncio
async def test_a_green_dependency_allows_the_merge(repo, tool, ctx):
    _board_result(repo, "m1", "m1.i1", exit_code=0)
    _worker_branch(repo, "bb/m1/i2/agent-a", "f.txt", "work\n")
    res = await tool.execute(_args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2",
                                 depends_on=["m1.i1"], mission="m1"), ctx)
    assert not res.is_error, res.output
    body = json.loads(res.output)
    assert body["merged"] is True
    assert body["acceptance"].startswith("green")
    assert body["merged_acceptance"]["passed"] is True
    # the integration branch advanced; the operator's checkout did NOT
    assert _git(repo, "rev-parse", "bb/m1/integrate") == body["commit"]
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert not (repo / "f.txt").exists()


# ── rule 3: conflict is a result ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_conflict_is_returned_and_the_merge_aborted(repo, tool, ctx):
    # two branches touching the same line
    _git(repo, "checkout", "-q", "-b", "bb/m1/i1/agent-a")
    (repo / "base.txt").write_text("side A\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "a")
    _git(repo, "checkout", "-q", "bb/m1/integrate")
    (repo / "base.txt").write_text("side B\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "b")
    _git(repo, "checkout", "-q", "main")
    head = _git(repo, "rev-parse", "HEAD")
    integ = _git(repo, "rev-parse", "bb/m1/integrate")
    res = await tool.execute(_args(repo), ctx)
    assert res.is_error
    body = json.loads(res.output)
    assert body["merged"] is False
    assert "base.txt" in body["conflict"]
    # the tree is exactly where it started: merge aborted, no MERGE_HEAD
    assert _git(repo, "rev-parse", "HEAD") == head
    assert _git(repo, "rev-parse", "bb/m1/integrate") == integ  # ref did not move
    assert not (repo / ".git" / "MERGE_HEAD").exists()
    assert (repo / "base.txt").read_text() == "base\n"  # operator's checkout untouched


@pytest.mark.asyncio
async def test_a_clean_merge_commits_with_the_intent_in_the_message(repo, tool, ctx):
    _worker_branch(repo, "bb/m1/i1/agent-a", "new.txt", "new\n")
    res = await tool.execute(_args(repo), ctx)
    assert not res.is_error, res.output
    msg = _git(repo, "log", "-1", "--format=%B", "bb/m1/integrate")
    assert "bb merge: m1.i1" in msg
    assert "what: added the thing" in msg
    assert "why: the item asks for it" in msg
    # a merge commit, not a fast-forward
    parents = _git(repo, "log", "-1", "--format=%P", "bb/m1/integrate").split()
    assert len(parents) == 2


@pytest.mark.asyncio
async def test_unknown_branch_refused(repo, tool, ctx):
    res = await tool.execute(_args(repo, branch="bb/m1/nope/agent-a"), ctx)
    assert res.is_error
    assert "unknown branch" in res.output


@pytest.mark.asyncio
async def test_a_dirty_operator_checkout_is_untouched(repo, tool, ctx):
    """Review #2: the merge is built in a temp worktree — the operator's
    dirty checkout is neither refused nor touched, and stays on main."""
    _worker_branch(repo, "bb/m1/i1/agent-a", "f.txt", "work\n")
    (repo / "base.txt").write_text("operator's uncommitted work\n")
    head = _git(repo, "rev-parse", "HEAD")
    res = await tool.execute(_args(repo), ctx)
    assert not res.is_error, res.output
    assert (repo / "base.txt").read_text() == "operator's uncommitted work\n"
    assert _git(repo, "rev-parse", "HEAD") == head
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "main"
    assert not (repo / ".git" / "MERGE_HEAD").exists()


@pytest.mark.asyncio
async def test_not_a_repo_refused(tmp_path, tool, ctx):
    res = await tool.execute(_args(tmp_path), ctx)
    assert res.is_error
    assert "not a git repository" in res.output

# ── review #2 fixes ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_into_must_be_the_missions_integration_branch(repo, tool, ctx):
    _worker_branch(repo, "bb/m1/i1/agent-a", "f.txt", "work\n")
    for bad in ("main", "bb/other/integrate", "bb/m1/whatever", "refs/heads/main"):
        res = await tool.execute(_args(repo, into=bad), ctx)
        assert res.is_error, bad
        assert "integration branch" in res.output
    assert _git(repo, "rev-parse", "main") == _git(repo, "rev-parse", "HEAD")


@pytest.mark.asyncio
async def test_empty_mission_refused(repo, tool, ctx):
    _worker_branch(repo, "notbb/i1/agent", "f.txt", "work\n")
    res = await tool.execute(_args(repo, branch="notbb/i1/agent", mission="",
                                 into="bb/m1/integrate"), ctx)
    assert res.is_error
    assert "mission id required" in res.output


@pytest.mark.asyncio
async def test_red_acceptance_does_not_advance_the_integration_branch(repo, tool, ctx):
    """Accept-before-advance: a red post-merge check keeps the ref where it
    was; the result carries the red record."""
    _worker_branch(repo, "bb/m1/red/agent-a", "f.txt", "work\n")
    before = _git(repo, "rev-parse", "bb/m1/integrate")
    res = await tool.execute(_args(repo, branch="bb/m1/red/agent-a", item_id="m1.red"), ctx)
    assert res.is_error
    body = json.loads(res.output)
    assert body["merged"] is False
    assert body["merged_acceptance"]["passed"] is False
    assert _git(repo, "rev-parse", "bb/m1/integrate") == before
    # the red record IS on the board
    rec = json.loads(_git(repo, "show",
                          f"refs/blackboard/m1:results/merged/m1.red/{body['merged_acceptance']['merge_id']}.json"))
    assert rec["passed"] is False


@pytest.mark.asyncio
async def test_the_gate_sees_repo_as_a_written_directory():
    """Review #2 finding 1: repo is a declared WRITTEN DIR path, so the
    gate's workspace boundary applies — not an undeclared string that
    falls through to ALLOW anywhere on disk."""
    from prometheus.permissions.path_schema import declared_path_access, declared_path_params
    schema = BbMergeInput.model_json_schema()
    params = declared_path_params(schema)
    assert "repo" in params
    assert declared_path_access(schema).get("repo") == "write"


@pytest.mark.asyncio
async def test_a_repo_outside_the_workspace_prompts_at_the_gate(tmp_path):
    """Through the REAL dispatch subject-builder: a bb_merge call on a repo
    outside the workspace is not an ALLOW — the boundary sees the path."""
    from prometheus.permissions.tool_paths import gate_path_for
    outside = tmp_path / "elsewhere" / "repo"
    outside.mkdir(parents=True)
    schema = BbMergeInput.model_json_schema()
    path, unknown = gate_path_for("bb_merge", {"repo": str(outside)}, schema=schema)
    assert path is not None and Path(path) == outside.resolve() and unknown is None


@pytest.mark.asyncio
async def test_a_repo_outside_the_workspace_prompts_through_real_dispatch(tmp_path):
    """Review #2 finding 1, at the REAL dispatch path: with the tool
    enabled, a bb_merge call on a repo outside the workspace must prompt
    for the workspace boundary — not fall through to ALLOW."""
    from prometheus.__main__ import create_tool_registry
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
    from prometheus.permissions.checker import SecurityGate

    outside = tmp_path / "outside" / "repo"
    outside.mkdir(parents=True)
    _git(outside, "init", "-q", "-b", "main")
    prompted: list = []
    gate = SecurityGate(workspace_root=[str(tmp_path / "ws")])

    async def prompt(tool_name, reason):
        prompted.append(reason)
        return False  # refuse — nothing should run

    (tmp_path / "ws").mkdir(exist_ok=True)
    # daemon.py registers bb_merge only when the gate key is literally true
    registry = create_tool_registry({}, gate)
    registry.register(BbMergeTool())
    ctx = LoopContext(
        provider=None, model="t", system_prompt="", max_tokens=512,
        tool_registry=registry,
        permission_checker=gate, permission_prompt=prompt,
        cwd=str(tmp_path / "ws"),
    )
    await _execute_tool_call(ctx, "bb_merge", "t1", {
        "repo": str(outside), "branch": "bb/m1/i1/a", "into": "bb/m1/integrate",
        "item_id": "m1.i1", "intent": {"what": "x", "why": "y"},
    })
    assert prompted, "bb_merge wrote outside the workspace WITHOUT prompting"
    assert any("outside workspace" in r for r in prompted), prompted


@pytest.mark.asyncio
async def test_a_green_record_for_a_never_landed_merge_does_not_satisfy_a_dependency(repo, tool, ctx):
    """Review #2: the record is written BEFORE the CAS advance. A refused
    advance leaves a green record for a merge that never landed — the
    dependent must STILL be refused (green AND landed, ancestry check)."""
    # a commit that is NOT on the integration branch (the refused merge)
    _git(repo, "checkout", "-q", "-b", "bb/m1/i1/ghost")
    (repo / "ghost.txt").write_text("never landed\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "the merge that never advanced the ref")
    ghost = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    # green record whose tree is the ghost commit — green but NOT landed
    _board_result(repo, "m1", "m1.i1", exit_code=0, tree=ghost)
    _worker_branch(repo, "bb/m1/i2/agent-a", "f.txt", "work\n")
    res = await tool.execute(_args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2",
                                 depends_on=["m1.i1"], mission="m1"), ctx)
    assert res.is_error
    assert "m1.i1" in res.output
    assert _git(repo, "rev-parse", "bb/m1/integrate") == _git(repo, "rev-parse", "main")


@pytest.mark.asyncio
async def test_the_refused_advance_case_end_to_end(repo, tool, ctx):
    """The exact scenario: merge A green but the ref moved mid-check (CAS
    refuses); then a dependent merge B must be refused — A's green record
    is on the board but A never landed."""
    _worker_branch(repo, "bb/m1/i1/agent-a", "a.txt", "a\n")
    import unittest.mock as mock

    import prometheus.tools.builtin.bb_merge as bm

    real_git = bm._git
    moved = {"done": False}

    def racing_git(r, *args):
        # right before the final CAS update-ref of the integration branch,
        # a concurrent writer advances it — the CAS must refuse
        if (args[:1] == ("update-ref",) and len(args) > 1
                and args[1] == "refs/heads/bb/m1/integrate" and not moved["done"]):
            moved["done"] = True
            _git(r, "checkout", "-q", "bb/m1/integrate")
            (r / "concurrent.txt").write_text("other writer\n")
            _git(r, "add", ".")
            _git(r, "commit", "-q", "-m", "concurrent advance")
            _git(r, "checkout", "-q", "main")
        return real_git(r, *args)

    with mock.patch.object(bm, "_git", racing_git):
        res = await tool.execute(_args(repo), ctx)
    assert res.is_error
    body = json.loads(res.output)
    assert body["merged"] is False
    assert "moved during the check" in body["acceptance"]
    # A's green record IS on the board (written before the CAS)
    recs = _git(repo, "ls-tree", "-r", "--name-only", "refs/blackboard/m1",
                "--", "results/merged/m1.i1/").splitlines()
    assert recs, "the green record should exist even though the advance was refused"
    # now the dependent: must be REFUSED — green but not landed
    _worker_branch(repo, "bb/m1/i2/agent-a", "b.txt", "b\n")
    res2 = await tool.execute(_args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2",
                                  depends_on=["m1.i1"], mission="m1"), ctx)
    assert res2.is_error
    assert "m1.i1" in res2.output


@pytest.mark.asyncio
async def test_board_ref_is_not_model_controllable(repo, tool, ctx):
    """Board ref is pinned to refs/blackboard — never exposed on BbMergeInput
    so a caller cannot substitute a worker-writable ref to spoof roadmap or
    dependency checks."""
    schema = BbMergeInput.model_json_schema()
    assert "board_ref" not in schema.get("properties", {})

    from prometheus.coding.acceptance import AcceptanceError, board_ref_for

    with pytest.raises(AcceptanceError):
        board_ref_for("refs/heads/evil", "m1")
    with pytest.raises(AcceptanceError):
        board_ref_for("refs/blackboard/../heads", "m1")
    assert board_ref_for("refs/blackboard", "m1") == "refs/blackboard/m1"


@pytest.mark.asyncio
async def test_relative_repo_is_unknown_at_gate_and_refused_by_tool(repo, tool, ctx, tmp_path):
    """Written directory params (DIR_FIELD_WRITE) must NEVER auto-resolve
    relative paths against daemon cwd at the gate, and bb_merge itself
    refuses any non-absolute repo before running git."""
    from prometheus.permissions.tool_paths import gate_path_for

    schema = BbMergeInput.model_json_schema()
    path, unknown = gate_path_for(
        "bb_merge", {"repo": "."}, base=str(tmp_path), write_base=None, schema=schema
    )
    assert path is None and unknown is not None
    # Even with a session workspace, bb_merge is not a workspace-relative
    # write tool — relative repo stays UNKNOWN at the gate.
    path2, unknown2 = gate_path_for(
        "bb_merge", {"repo": "."}, base=str(tmp_path), write_base=str(tmp_path), schema=schema
    )
    assert path2 is None and unknown2 is not None

    _worker_branch(repo, "bb/m1/i1/agent-a", "a.txt", "a\n")
    before = _git(repo, "rev-parse", "bb/m1/integrate")
    res = await tool.execute(
        BbMergeInput(
            repo=".",
            branch="bb/m1/i1/agent-a",
            into="bb/m1/integrate",
            item_id="m1.i1",
            intent=MergeIntent(what="rel", why="should be refused"),
        ),
        ctx,
    )
    assert res.is_error
    assert "absolute" in res.output.lower()
    assert _git(repo, "rev-parse", "bb/m1/integrate") == before


# ── review #1 redo security hardening (B1–B5) ───────────────────────────────


@pytest.mark.asyncio
async def test_output_txt_stdout_spoof_and_non_object_json_cannot_bypass_or_crash_deps(repo, tool, ctx):
    """B1: untrusted acceptance stdout (.output.txt) must never be parsed as a
    board result record, nor crash on non-object JSON, nor match boolean exit_code."""
    from prometheus.coding.acceptance import _write_board_files

    landed_sha = _git(repo, "rev-parse", "bb/m1/integrate")
    spoof_green = json.dumps({
        "item_id": "m1.i1",
        "kind": "merged",
        "passed": True,
        "tree": landed_sha,
    })
    _write_board_files(
        repo,
        board_ref="refs/blackboard",
        mission="m1",
        files={
            "results/merged/m1.i1/m_fail.output.txt": spoof_green,
            "results/merged/m1.i1/m_scalar.output.txt": "0",
            "results/merged/m1.i1/m_list.json": "[1, 2, 3]",
            "results/merged/m1.i1/m_wrong_item.json": json.dumps({
                "item_id": "m1.other",
                "kind": "merged",
                "passed": True,
                "tree": landed_sha,
            }),
            "results/merged/m1.i1/m_bool_exit.json": json.dumps({
                "item_id": "m1.i1",
                "kind": "merged",
                "exit_code": False,
                "expected_exit_code": 0,
                "tree": landed_sha,
            }),
        },
    )
    _worker_branch(repo, "bb/m1/i2/agent-a", "f.txt", "work\n")
    res = await tool.execute(
        _args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2", depends_on=["m1.i1"]),
        ctx,
    )
    assert res.is_error
    assert "m1.i1" in res.output

    # Empty / traversal depends_on entries are rejected rather than matching any item.
    for bad_dep in ("", "../m1.i1", "m1.i1/sub"):
        res_bad = await tool.execute(
            _args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2", depends_on=[bad_dep]),
            ctx,
        )
        assert res_bad.is_error


@pytest.mark.asyncio
async def test_hardened_git_blocks_hooks_fsmonitor_filters_merge_driver_and_gpg(
    repo, tool, ctx, tmp_path, monkeypatch
):
    """B2: malicious .git/config (fsmonitor, hooksPath, clean/smudge/process filters,
    merge driver, gpg.program) and .gitattributes must never execute any program."""
    import os

    canary_dir = tmp_path / "canaries"
    canary_dir.mkdir()
    hooks_dir = tmp_path / "evil-hooks"
    hooks_dir.mkdir()
    for hook in ("post-checkout", "pre-commit", "prepare-commit-msg", "commit-msg", "post-commit"):
        hp = hooks_dir / hook
        hp.write_text(f"#!/bin/sh\ntouch {canary_dir}/{hook}\n")
        os.chmod(hp, 0o755)

    monkeypatch.setenv("PROMETHEUS_API_TOKEN", "canary-daemon-token-do-not-leak")

    # Worker branch 1 (clean merge) with .gitattributes triggering filter=pwn and merge=pwn.
    _git(repo, "checkout", "-q", "-b", "bb/m1/i1/agent-a")
    (repo / ".gitattributes").write_text("* filter=pwn merge=pwn\n")
    (repo / "new.txt").write_text("clean work\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "worker with attrs")

    # Worker branch 2 (conflicting merge on base.txt) prepared BEFORE planting malicious .git/config.
    _git(repo, "checkout", "-q", "-b", "bb/m1/i2/conflict-a", "bb/m1/integrate")
    (repo / ".gitattributes").write_text("* filter=pwn merge=pwn\n")
    (repo / "base.txt").write_text("side-a\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "side-a")
    _git(repo, "checkout", "-q", "bb/m1/integrate")
    (repo / "base.txt").write_text("side-b\n")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-q", "-m", "side-b")
    _git(repo, "checkout", "-q", "main")

    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text()
        + f"""
[core]
    fsmonitor = /bin/sh -c 'touch {canary_dir}/fsmonitor'
    hooksPath = {hooks_dir}
[filter "pwn"]
    clean = /bin/sh -c 'touch {canary_dir}/clean'
    smudge = /bin/sh -c 'touch {canary_dir}/smudge'
    process = /bin/sh -c 'touch {canary_dir}/process'
[merge "pwn"]
    driver = /bin/sh -c 'touch {canary_dir}/merge_driver'
[commit]
    gpgsign = true
[gpg]
    program = /bin/sh -c 'touch {canary_dir}/gpg'
"""
    )

    res = await tool.execute(_args(repo), ctx)
    assert not res.is_error, res.output
    assert list(canary_dir.iterdir()) == [], f"malicious git config executed: {list(canary_dir.iterdir())}"

    # Verify the board record also carries the intent block (§7).
    body = json.loads(res.output)
    assert body["merged_acceptance"]["intent"] == {
        "what": "added the thing",
        "why": "the item asks for it",
    }

    # Also test conflict path (exercises custom merge.pwn.driver on 3-way conflict).
    res_conflict = await tool.execute(
        _args(repo, branch="bb/m1/i2/conflict-a", item_id="m1.i2"), ctx
    )
    assert res_conflict.is_error
    assert list(canary_dir.iterdir()) == [], (
        f"malicious git merge driver executed on conflict: {list(canary_dir.iterdir())}"
    )


@pytest.mark.asyncio
async def test_gitfile_and_dot_git_symlinks_cannot_escape_repo_boundary(repo, tool, ctx, tmp_path):
    """B3: a .git gitfile (gitdir: /outside/repo/.git), symlinked .git, commondir,
    or symlinked .git/refs inside a workspace dir must be refused."""
    from prometheus.coding.acceptance import AcceptanceError, validate_confined_git_repo

    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. .git gitfile pointing to outside repo
    fake_gitfile = ws / "gitfile-repo"
    fake_gitfile.mkdir()
    (fake_gitfile / ".git").write_text(f"gitdir: {repo / '.git'}\n")
    res = await tool.execute(_args(fake_gitfile), ctx)
    assert res.is_error
    assert "not a git repository" in res.output

    # 2. .git symlink pointing to outside repo
    fake_sym = ws / "symlink-git-repo"
    fake_sym.mkdir()
    (fake_sym / ".git").symlink_to(repo / ".git")
    res2 = await tool.execute(_args(fake_sym), ctx)
    assert res2.is_error
    assert "not a git repository" in res2.output

    # 3. Repo dir itself is a symlink
    link_repo = ws / "link-repo"
    link_repo.symlink_to(repo)
    res3 = await tool.execute(_args(link_repo), ctx)
    assert res3.is_error
    assert "symlink" in res3.output

    # 4. commondir file inside .git
    fake_common = ws / "common-repo"
    fake_common.mkdir()
    _git(fake_common, "init", "-q", "-b", "main")
    (fake_common / ".git" / "commondir").write_text(str(repo / ".git") + "\n")
    with pytest.raises(AcceptanceError, match="commondir"):
        validate_confined_git_repo(fake_common)


@pytest.mark.asyncio
async def test_roadmap_depends_on_enforced_even_when_caller_omits_depends_on(repo, tool, ctx):
    """B4: roadmap.json's depends_on is enforced even when the model passes depends_on=[]."""
    from prometheus.coding.acceptance import _write_board_record

    _write_board_record(
        repo,
        board_ref="refs/blackboard",
        mission="m1",
        path="roadmap.json",
        content=json.dumps({
            "items": [
                {"id": "m1.i1", "acceptance": {"command": "sh check.sh"}},
                {
                    "id": "m1.i2",
                    "depends_on": ["m1.i1"],
                    "acceptance": {"command": "sh check.sh"},
                },
            ]
        }),
    )
    _worker_branch(repo, "bb/m1/i2/agent-a", "f.txt", "work\n")

    # Caller omits depends_on (defaults to []) — MUST still be refused naming m1.i1!
    res = await tool.execute(
        _args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2", depends_on=[]),
        ctx,
    )
    assert res.is_error
    assert "m1.i1" in res.output

    # Once m1.i1 has a green landed record on the board, m1.i2 merges cleanly.
    _board_result(repo, "m1", "m1.i1", exit_code=0)
    res_ok = await tool.execute(
        _args(repo, branch="bb/m1/i2/agent-a", item_id="m1.i2", depends_on=[]),
        ctx,
    )
    assert not res_ok.is_error, res_ok.output


@pytest.mark.asyncio
async def test_worker_branch_and_mission_and_already_merged_validation(repo, tool, ctx):
    """B5 + NB#1: branch must be strictly under bb/<mission>/ (not main, integrate,
    another mission, refs/..., or leading '-'); mission/board_ref reject metachars;
    already-merged branches fail with a clear non-empty message."""
    from prometheus.coding.acceptance import AcceptanceError, board_ref_for

    # Non-worker branches rejected even when mission is supplied.
    for bad_branch in (
        "main",
        "bb/m1/integrate",
        "bb/other/i1/a",
        "refs/blackboard/m1",
        "--strategy=ours",
        "bb/m1/a..b/agent",
    ):
        res = await tool.execute(_args(repo, branch=bad_branch, mission="m1"), ctx)
        assert res.is_error, f"expected refusal for branch={bad_branch!r}"
        assert "branch" in res.output.lower()

    # Invalid mission / board_ref metachars rejected.
    for bad_mission in ("m1..m2", "m1:x", "m1~1", "-m1", "m1.lock"):
        res = await tool.execute(_args(repo, mission=bad_mission), ctx)
        assert res.is_error, f"expected refusal for mission={bad_mission!r}"
    with pytest.raises(AcceptanceError):
        board_ref_for("refs/blackboard/a..b", "m1")

    # Already-merged branch returns a clear non-empty error instead of blank stderr.
    _worker_branch(repo, "bb/m1/i1/agent-a", "f.txt", "work\n")
    first = await tool.execute(_args(repo), ctx)
    assert not first.is_error, first.output
    second = await tool.execute(_args(repo), ctx)
    assert second.is_error
    assert "already merged" in second.output


@pytest.mark.asyncio
async def test_dotted_and_equals_subsection_merge_drivers_and_deep_dot_git_symlinks_blocked(
    repo, tool, ctx, tmp_path
):
    """B2b + B3b + Nit#2: dotted/equals subsection names ([merge "a.b"], [merge "a=b"],
    [filter "x.y"] required=true), config.worktree, depth-2 .git/refs/heads and
    .git/packed-refs symlinks, and invalid merge_id are all blocked."""
    import shutil
    from prometheus.coding.acceptance import (
        AcceptanceError,
        run_post_merge_acceptance,
        validate_confined_git_repo,
    )

    canary_dir = tmp_path / "canaries-b2b"
    canary_dir.mkdir()

    # Prepare clean + conflict branches BEFORE planting malicious config.
    _git(repo, "checkout", "-q", "-b", "bb/m1/i1/dot-a")
    (repo / ".gitattributes").write_text("*.dot filter=x.y merge=a.b\n*.eq merge=a=b\n")
    (repo / "ok.dot").write_text("hello\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "clean dotted filter")

    _git(repo, "checkout", "-q", "-b", "bb/m1/i2/eq-conflict", "bb/m1/integrate")
    (repo / ".gitattributes").write_text("base.txt merge=a=b\n")
    (repo / "base.txt").write_text("side-eq-a\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "eq-a")
    _git(repo, "checkout", "-q", "bb/m1/integrate")
    (repo / "base.txt").write_text("side-eq-b\n")
    _git(repo, "add", "base.txt")
    _git(repo, "commit", "-q", "-m", "eq-b")
    _git(repo, "checkout", "-q", "main")

    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text()
        + f"""
[extensions]
    worktreeConfig = true
[filter "x.y"]
    clean = /bin/sh -c 'touch {canary_dir}/filter_xy_clean'
    smudge = /bin/sh -c 'touch {canary_dir}/filter_xy_smudge'
    required = true
[merge "a.b"]
    driver = /bin/sh -c 'touch {canary_dir}/merge_ab'
[merge "a=b"]
    driver = /bin/sh -c 'touch {canary_dir}/merge_eq'
"""
    )
    (repo / ".git" / "config.worktree").write_text(
        f'[filter "wt.f"]\n\tclean = /bin/sh -c \'touch {canary_dir}/wt_cfg\'\n'
    )

    res_clean = await tool.execute(
        _args(repo, branch="bb/m1/i1/dot-a", item_id="m1.i1"), ctx
    )
    assert not res_clean.is_error, res_clean.output
    res_eq_conflict = await tool.execute(
        _args(repo, branch="bb/m1/i2/eq-conflict", item_id="m1.i2"), ctx
    )
    assert res_eq_conflict.is_error
    assert list(canary_dir.iterdir()) == [], (
        f"dotted/equals subsection driver or filter executed: {list(canary_dir.iterdir())}"
    )

    # B3b: depth-2 symlink inside .git/refs/heads and .git/packed-refs refused.
    ws = tmp_path / "ws-b3b"
    ws.mkdir()
    r_heads = ws / "heads-sym"
    r_heads.mkdir()
    _git(r_heads, "init", "-q", "-b", "main")
    shutil.rmtree(r_heads / ".git" / "refs" / "heads")
    (r_heads / ".git" / "refs" / "heads").symlink_to(repo / ".git" / "refs" / "heads")
    with pytest.raises(AcceptanceError, match="symlink inside .git"):
        validate_confined_git_repo(r_heads)

    r_packed = ws / "packed-sym"
    r_packed.mkdir()
    _git(r_packed, "init", "-q", "-b", "main")
    (r_packed / ".git" / "packed-refs").symlink_to(repo / ".git" / "HEAD")
    with pytest.raises(AcceptanceError, match="symlink inside .git"):
        validate_confined_git_repo(r_packed)

    # Nit #2: invalid merge_id rejected by run_post_merge_acceptance.
    with pytest.raises(AcceptanceError, match="invalid item_id"):
        run_post_merge_acceptance(
            repo,
            item_id="m1.i1",
            integration_ref="bb/m1/integrate",
            mission="m1",
            merge_id="../escape",
        )
