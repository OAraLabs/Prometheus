"""Worktree per run (blackboard protocol §5, experimental, off by default).

The clone path is unchanged; these tests pin the NEW worktree path and the
off-by-default gate. Real git repos in tmp_path — no mocks of git itself.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prometheus.coding.sandbox import (  # noqa: E402
    clone_repo_for_sandbox,
    remove_run_worktree,
)


def _git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


@pytest.fixture()
def source_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "source"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "file.txt").write_text("hello\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_the_shipped_default_is_off():
    import yaml
    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    assert (cfg.get("coding") or {}).get("worktree_per_run", False) is False


def test_default_path_is_still_a_full_clone(source_repo, tmp_path):
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run1")
    assert (box.root / ".git").is_dir()          # a clone has its OWN .git dir
    assert (box.root / "file.txt").read_text() == "hello\n"
    # the source's worktree list is untouched
    assert str(box.root) not in _git(source_repo, "worktree", "list")


def test_worktree_path_creates_a_worktree_and_remove_cleans_it(source_repo, tmp_path):
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run2",
                                 worktree=True)
    assert (box.root / ".git").is_file()         # a worktree has a .git FILE
    assert (box.root / "file.txt").read_text() == "hello\n"
    assert str(box.root) in _git(source_repo, "worktree", "list")
    removed, wip = remove_run_worktree(source_repo, box.root)
    assert removed is True and wip is None
    assert not box.root.exists()
    assert str(box.root) not in _git(source_repo, "worktree", "list")


def test_a_branch_created_in_the_worktree_survives_removal(source_repo, tmp_path):
    """The run's work is in the SOURCE's refs — removing the checkout loses
    nothing the report names. This is the property that makes cleanup safe."""
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run3",
                                 worktree=True)
    _git(box.root, "checkout", "-q", "-b", "coding/run3-abc123")
    (box.root / "file.txt").write_text("changed\n")
    _git(box.root, "add", ".")
    _git(box.root, "commit", "-q", "-m", "run work")
    sha = _git(box.root, "rev-parse", "HEAD")
    removed, wip = remove_run_worktree(source_repo, box.root)
    assert removed is True and wip is None
    # the branch and its commit are readable from the source
    assert _git(source_repo, "rev-parse", "coding/run3-abc123") == sha
    assert _git(source_repo, "show", "coding/run3-abc123:file.txt") == "changed"


def test_two_worktrees_of_one_source_coexist(source_repo, tmp_path):
    a = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="a", worktree=True)
    b = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="b", worktree=True)
    _git(a.root, "checkout", "-q", "-b", "coding/t-a")
    _git(b.root, "checkout", "-q", "-b", "coding/t-b")
    (a.root / "file.txt").write_text("a\n")
    (b.root / "file.txt").write_text("b\n")
    assert (a.root / "file.txt").read_text() == "a\n"
    assert (b.root / "file.txt").read_text() == "b\n"
    assert (source_repo / "file.txt").read_text() == "hello\n"  # source untouched
    assert remove_run_worktree(source_repo, a.root)[0]
    assert remove_run_worktree(source_repo, b.root)[0]


def test_remove_is_idempotent_and_never_raises(source_repo, tmp_path):
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run4",
                                 worktree=True)
    assert remove_run_worktree(source_repo, box.root)[0] is True
    assert remove_run_worktree(source_repo, box.root)[0] is True   # already gone
    # A directory that is NOT a linked worktree of source_repo MUST be refused
    # (never blindly rmtree'd, closing #1010's unsafe backstop defect).
    stray = tmp_path / "sandboxes" / "stray"
    stray.mkdir(parents=True)
    (stray / "precious.txt").write_text("do not delete\n")
    removed, wip = remove_run_worktree(source_repo, stray)
    assert removed is False and wip is None
    assert (stray / "precious.txt").read_text() == "do not delete\n"


def test_existing_target_still_refused(source_repo, tmp_path):
    dest = tmp_path / "sandboxes" / "run5"
    dest.mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run5",
                               worktree=True)


def test_the_session_branch_suffix_is_unique_per_run():
    """CodingSession's branch carries the suffix the runner passes; the clone
    path passes nothing and keeps coding/<task_id> exactly."""
    from prometheus.coding.session import CodingSession
    import inspect
    sig = inspect.signature(CodingSession.__init__)
    assert "branch_suffix" in sig.parameters
    assert sig.parameters["branch_suffix"].default == ""
    # the branch construction uses it (read the source line, not a mock run)
    src = inspect.getsource(CodingSession.__init__)
    assert 'coding/{task.task_id}{branch_suffix}' in src

def test_uncommitted_work_is_wip_committed_before_removal(source_repo, tmp_path):
    """Review #2: a failed/stopped/timed-out run leaves uncommitted work.
    Removal must commit it to the run's branch as a WIP commit — never
    --force it away — and name the branch."""
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run6",
                                 worktree=True)
    _git(box.root, "checkout", "-q", "-b", "coding/run6-suffix")
    (box.root / "file.txt").write_text("half-done edit\n")     # tracked, unstaged
    (box.root / "new.txt").write_text("untracked work\n")      # untracked
    removed, wip = remove_run_worktree(source_repo, box.root,
                                       branch="coding/run6-suffix")
    assert removed is True
    assert wip == "coding/run6-suffix"
    # both the edit and the untracked file survive on the branch
    assert _git(source_repo, "show", "coding/run6-suffix:file.txt") == "half-done edit"
    assert _git(source_repo, "show", "coding/run6-suffix:new.txt") == "untracked work"
    assert "WIP" in _git(source_repo, "log", "-1", "--format=%s", "coding/run6-suffix")


def test_detached_dirty_worktree_gets_a_wip_branch(source_repo, tmp_path):
    """A run that died before its branch was created: the worktree is still
    detached. The dirty state gets its own WIP branch, named in the result."""
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run7",
                                 worktree=True)
    (box.root / "file.txt").write_text("orphaned work\n")
    removed, wip = remove_run_worktree(source_repo, box.root)
    assert removed is True
    assert wip is not None and wip.startswith("coding/wip-")
    assert _git(source_repo, "show", f"{wip}:file.txt") == "orphaned work"


def test_unsaveable_work_leaves_the_worktree_in_place(source_repo, tmp_path, monkeypatch):
    """If the WIP commit cannot be made, removal REFUSES — the checkout
    stays so nothing uncommitted is destroyed."""
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run8",
                                 worktree=True)
    _git(box.root, "checkout", "-q", "-b", "coding/run8")
    (box.root / "file.txt").write_text("precious\n")
    # break commit-making: an index.lock blocks `git add`
    gitdir = _git(box.root, "rev-parse", "--absolute-git-dir")
    (Path(gitdir) / "index.lock").write_text("")
    removed, wip = remove_run_worktree(source_repo, box.root, branch="coding/run8")
    assert removed is False
    assert wip is None
    assert box.root.exists()
    assert (box.root / "file.txt").read_text() == "precious\n"


def test_clean_run_reports_no_wip_branch(source_repo, tmp_path):
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run9",
                                 worktree=True)
    _git(box.root, "checkout", "-q", "-b", "coding/run9")
    (box.root / "file.txt").write_text("done\n")
    _git(box.root, "add", ".")
    _git(box.root, "commit", "-q", "-m", "finished")
    removed, wip = remove_run_worktree(source_repo, box.root, branch="coding/run9")
    assert removed is True and wip is None


def test_wip_reports_the_branch_actually_committed_to(source_repo, tmp_path):
    """Review #2 nit: the worktree sits on a branch OTHER than the caller's
    `branch` argument — the WIP commit lands on the branch it is on, and
    that is the branch reported, not the argument."""
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="run10",
                                 worktree=True)
    _git(box.root, "checkout", "-q", "-b", "coding/actual-branch")
    (box.root / "file.txt").write_text("work in progress\n")
    removed, wip = remove_run_worktree(source_repo, box.root,
                                       branch="coding/expected-branch")
    assert removed is True
    assert wip == "coding/actual-branch"
    assert _git(source_repo, "show", "coding/actual-branch:file.txt") == "work in progress"
    # the argument branch was never created
    assert subprocess.run(["git", "-C", str(source_repo), "rev-parse", "--verify", "-q",
                           "coding/expected-branch"], capture_output=True).returncode != 0


def test_the_runner_honors_true_now_and_keeps_default_false(capsys):
    # #1010 defects fixed: _WORKTREE_PER_RUN_AVAILABLE is True; default remains
    # false, while an explicit `true` is honored cleanly without warning.
    from prometheus.__main__ import _WORKTREE_PER_RUN_AVAILABLE, _worktree_per_run_enabled

    assert _WORKTREE_PER_RUN_AVAILABLE is True
    assert _worktree_per_run_enabled({}) is False
    assert _worktree_per_run_enabled({"worktree_per_run": False}) is False
    assert _worktree_per_run_enabled({"worktree_per_run": "true"}) is False
    assert _worktree_per_run_enabled({"worktree_per_run": True}) is True
    assert capsys.readouterr().err == ""


def test_refuses_source_repo_and_foreign_worktrees(source_repo, tmp_path):
    # Never delete source_repo itself or an ancestor directory.
    assert remove_run_worktree(source_repo, source_repo) == (False, None)
    assert source_repo.exists()
    assert remove_run_worktree(source_repo, source_repo.parent) == (False, None)
    assert source_repo.exists()

    # Never delete a worktree belonging to a DIFFERENT source repository.
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q", "-b", "main")
    _git(other, "config", "user.email", "test@example.invalid")
    _git(other, "config", "user.name", "Test")
    (other / "x.txt").write_text("other\n")
    _git(other, "add", ".")
    _git(other, "commit", "-q", "-m", "init")
    other_wt = clone_repo_for_sandbox(other, tmp_path / "other_sandboxes", name="owt", worktree=True)
    assert remove_run_worktree(source_repo, other_wt.root) == (False, None)
    assert other_wt.root.exists()
    assert remove_run_worktree(other, other_wt.root)[0] is True


def test_fail_closed_when_git_status_errors(source_repo, tmp_path, monkeypatch):
    """Defect #1: a non-zero exit from git status must leave the checkout intact."""
    import prometheus.coding.worktrees as wt_mod

    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="status_err", worktree=True)
    (box.root / "file.txt").write_text("unsaved work\n")

    real_run = wt_mod.subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "status" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: index file corrupt")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(wt_mod.subprocess, "run", fake_run)
    removed, wip = remove_run_worktree(source_repo, box.root, branch="coding/status-err")
    assert removed is False
    assert wip is None
    assert box.root.exists()
    assert (box.root / "file.txt").read_text() == "unsaved work\n"


def test_clean_detached_head_commits_are_preserved_before_removal(source_repo, tmp_path):
    """Defect #3: commits made on a detached HEAD with a clean tree are anchored to a branch."""
    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="detached_commit", worktree=True)
    (box.root / "file.txt").write_text("detached commit content\n")
    _git(box.root, "add", ".")
    _git(box.root, "commit", "-q", "-m", "work on detached head")
    sha = _git(box.root, "rev-parse", "HEAD")

    removed, wip = remove_run_worktree(source_repo, box.root, branch="coding/detached-save")
    assert removed is True
    assert wip == "coding/detached-save"
    assert not box.root.exists()
    assert _git(source_repo, "rev-parse", "coding/detached-save") == sha
    assert _git(source_repo, "show", "coding/detached-save:file.txt") == "detached commit content"


def test_wip_commit_succeeds_despite_failing_hook_and_gpgsign(source_repo, tmp_path):
    """Defect #4: pre-commit hooks and commit.gpgsign=true cannot break WIP preservation."""
    hook = source_repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'hook blocked' >&2\nexit 1\n")
    hook.chmod(0o755)
    _git(source_repo, "config", "commit.gpgsign", "true")
    _git(source_repo, "config", "gpg.program", "/nonexistent/gpg-binary")

    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="hooked", worktree=True)
    _git(box.root, "checkout", "-q", "-b", "coding/hooked")
    (box.root / "file.txt").write_text("saved despite hook\n")

    removed, wip = remove_run_worktree(source_repo, box.root, branch="coding/hooked")
    assert removed is True
    assert wip == "coding/hooked"
    assert not box.root.exists()
    assert _git(source_repo, "show", "coding/hooked:file.txt") == "saved despite hook"


def test_dirty_submodule_refuses_worktree_removal(source_repo, tmp_path):
    """Defect #2: uncommitted changes inside a submodule refuse worktree removal."""
    sub = tmp_path / "subrepo"
    sub.mkdir()
    _git(sub, "init", "-q", "-b", "main")
    _git(sub, "config", "user.email", "test@example.invalid")
    _git(sub, "config", "user.name", "Test")
    (sub / "sub.txt").write_text("sub v1\n")
    _git(sub, "add", ".")
    _git(sub, "commit", "-q", "-m", "sub init")

    subprocess.run(
        ["git", "-C", str(source_repo), "-c", "protocol.file.allow=always",
         "submodule", "add", "-q", str(sub), "vendor/sub"],
        check=True, capture_output=True, text=True,
    )
    _git(source_repo, "commit", "-q", "-m", "add submodule")

    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="subdirty", worktree=True)
    subprocess.run(
        ["git", "-C", str(box.root), "-c", "protocol.file.allow=always",
         "submodule", "update", "--init", "-q"],
        check=True, capture_output=True, text=True,
    )
    (box.root / "vendor" / "sub" / "sub.txt").write_text("unsaved submodule edit\n")

    removed, _wip = remove_run_worktree(source_repo, box.root, branch="coding/subdirty")
    assert removed is False
    assert box.root.exists()
    assert (box.root / "vendor" / "sub" / "sub.txt").read_text() == "unsaved submodule edit\n"


def test_coding_session_git_plumbing_on_linked_worktree_bypasses_sandbox_shell(source_repo, tmp_path):
    """Defect #6: linked-worktree git plumbing runs host-side, never via sandbox.run()."""
    import asyncio
    from prometheus.coding.session import CodingSession, CodingTask

    box = clone_repo_for_sandbox(source_repo, tmp_path / "sandboxes", name="sess_wt", worktree=True)

    class _NoShellSandbox:
        root = box.root
        backend = "process"
        task_id = "t-wt"

        async def run(self, *_args, **_kwargs):
            raise AssertionError("linked-worktree git plumbing must not call sandbox.run()")

    session = CodingSession(
        provider=object(),  # type: ignore[arg-type]
        model="fake",
        sandbox=_NoShellSandbox(),  # type: ignore[arg-type]
        task=CodingTask(task_id="t-wt", description="test", acceptance_command="true"),
        branch_suffix="-abc12345",
    )

    asyncio.run(session._prepare_branch())
    (box.root / "file.txt").write_text("edited in linked worktree\n")
    diff_stat = asyncio.run(session._commit_artifact("success"))
    assert "file.txt" in diff_stat
    assert _git(source_repo, "show", "coding/t-wt-abc12345:file.txt") == "edited in linked worktree"
    assert remove_run_worktree(source_repo, box.root)[0] is True


def test_worktree_manager_two_kinds_and_dispositions(source_repo, tmp_path):
    """Thread worktrees persist across turns and refuse run_end; dispose on archive/merge/forget."""
    from prometheus.coding.worktrees import WorktreeManager

    mgr = WorktreeManager(source_repo, tmp_path / "managed")
    run_rec = mgr.create("run", "run-1", branch="coding/run-1")
    thread_rec = mgr.create("thread", "thr-1", branch="coding/thread-1")

    assert len(mgr.list_worktrees()) == 2
    assert len(mgr.list_worktrees(kind="run")) == 1
    assert len(mgr.list_worktrees(kind="thread")) == 1
    assert mgr.get("thr-1", kind="thread") == thread_rec

    # run_end MUST refuse a thread worktree and leave it intact.
    with pytest.raises(ValueError, match="thread worktree"):
        mgr.dispose("thr-1", disposition="run_end")
    assert Path(thread_rec.path).exists()

    # run worktree disposes cleanly on run_end.
    removed, wip = mgr.dispose("run-1", disposition="run_end")
    assert removed is True and wip is None
    assert not Path(run_rec.path).exists()
    assert mgr.active_count() == 1

    # Dirty thread worktree saves WIP before disposing on archive/merge/forget.
    (Path(thread_rec.path) / "file.txt").write_text("thread draft\n")
    removed, wip = mgr.dispose("thr-1", disposition="archive")
    assert removed is True and wip == "coding/thread-1"
    assert not Path(thread_rec.path).exists()
    assert _git(source_repo, "show", "coding/thread-1:file.txt") == "thread draft"
    assert mgr.list_worktrees() == []

    # Verify merge and forget dispositions are accepted for thread worktrees.
    t2 = mgr.create("thread", "thr-2", branch="coding/thread-2")
    assert mgr.dispose(t2.path, disposition="merge")[0] is True
    mgr.create("thread", "thr-3", branch="coding/thread-3")
    assert mgr.dispose("thr-3", disposition="forget")[0] is True


def test_worktree_manager_enforces_count_and_disk_caps(source_repo, tmp_path):
    from prometheus.coding.worktrees import WorktreeCapExceeded, WorktreeManager

    # Count cap
    mgr = WorktreeManager(source_repo, tmp_path / "cap_count", max_count=2)
    r1 = mgr.create("thread", "t1", branch="coding/cap-1")
    r2 = mgr.create("thread", "t2", branch="coding/cap-2")
    with pytest.raises(WorktreeCapExceeded, match="count cap"):
        mgr.create("thread", "t3", branch="coding/cap-3")
    assert mgr.dispose(r1.path, disposition="forget")[0] is True
    r3 = mgr.create("thread", "t3", branch="coding/cap-3")
    assert mgr.dispose(r2.path, disposition="forget")[0] is True
    assert mgr.dispose(r3.path, disposition="forget")[0] is True

    # Disk cap (1 MB limit)
    disk_mgr = WorktreeManager(source_repo, tmp_path / "cap_disk", max_count=10, max_disk_mb=1)
    d1 = disk_mgr.create("thread", "d1", branch="coding/disk-1")
    (Path(d1.path) / "big.bin").write_bytes(b"x" * (1_200_000))
    with pytest.raises(WorktreeCapExceeded, match="disk cap"):
        disk_mgr.create("thread", "d2", branch="coding/disk-2")
    assert disk_mgr.dispose(d1.path, disposition="forget")[0] is True


def test_worktree_manager_reconcile_orphans_never_deletes_live_dirs(source_repo, tmp_path):
    import shutil
    from prometheus.coding.worktrees import WorktreeManager

    mgr = WorktreeManager(source_repo, tmp_path / "reconcile")
    live = mgr.create("thread", "live-1", branch="coding/live-1")
    gone = mgr.create("run", "gone-1", branch="coding/gone-1")
    shutil.rmtree(gone.path)

    dropped = mgr.reconcile_orphans()
    assert gone.path in dropped
    assert Path(live.path).exists()
    assert [r.owner_id for r in mgr.list_worktrees()] == ["live-1"]
    assert mgr.dispose("live-1", disposition="forget")[0] is True


def test_post_merge_acceptance_stays_unwired():
    # The post-merge acceptance check (blackboard §7) is called ONLY by bb_merge
    # (gated off by default behind blackboard.merge_tool.enabled: false).
    src = Path(__file__).parent.parent / "src" / "prometheus"
    callers = [p.relative_to(src).as_posix() for p in src.rglob("*.py")
               if "run_post_merge_acceptance" in p.read_text(encoding="utf-8")]
    callers.remove("coding/acceptance.py")
    assert callers == ["tools/builtin/bb_merge.py"]
