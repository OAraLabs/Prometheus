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

    from prometheus.coding.sandbox import ProcessSandbox

    class _NoShellSandbox(ProcessSandbox):
        async def run(self, *_args, **_kwargs):
            raise AssertionError("linked-worktree git plumbing must not call sandbox.run()")

    session = CodingSession(
        provider=object(),  # type: ignore[arg-type]
        model="fake",
        sandbox=_NoShellSandbox(root=box.root),
        task=CodingTask(task_id="t-wt", description="test", acceptance_command="true"),
        branch_suffix="-abc12345",
        worktree_source_repo=source_repo,
    )

    asyncio.run(session._prepare_branch())
    (box.root / "file.txt").write_text("edited in linked worktree\n")
    diff_stat = asyncio.run(session._commit_artifact("success"))
    assert "file.txt" in diff_stat
    assert _git(source_repo, "show", "coding/t-wt-abc12345:file.txt") == "edited in linked worktree"
    author = _git(source_repo, "log", "-1", "--format=%an <%ae>", "coding/t-wt-abc12345")
    assert author == "prometheus-coding <coding@prometheus.invalid>"
    assert remove_run_worktree(source_repo, box.root)[0] is True


def test_forged_gitfile_never_escapes_sandbox_or_redirects_worktree_git(source_repo, tmp_path):
    """B1: full-clone sessions never run host git; linked-worktree sessions reject tampered .git."""
    import asyncio
    import shutil
    from prometheus.coding.sandbox import ProcessSandbox, SandboxResult
    from prometheus.coding.session import CodingGitError, CodingSession, CodingTask

    # 1. Full-clone session (worktree_source_repo=None): agent replaces .git dir with forged gitfile.
    clone_box = clone_repo_for_sandbox(source_repo, tmp_path / "clones", name="full_clone", worktree=False)
    victim = tmp_path / "victim_dir"
    victim.mkdir()
    (victim / "secret.txt").write_text("host-secret\n")
    evil_git = clone_box.root / "evil_git"
    shutil.move(str(clone_box.root / ".git"), str(evil_git))
    (evil_git / "config").write_text(
        (evil_git / "config").read_text() + f"\n[core]\n\tworktree = {victim}\n"
    )
    (clone_box.root / ".git").write_text(f"gitdir: {evil_git}\n")

    recorded: list[str] = []

    class _RecordingSandbox(ProcessSandbox):
        async def run(self, command: str, *, timeout_seconds: float | None = None) -> SandboxResult:
            recorded.append(command)
            return SandboxResult(exit_code=0, output="", timed_out=False, duration_seconds=0.0)

    full_session = CodingSession(
        provider=object(),  # type: ignore[arg-type]
        model="fake",
        sandbox=_RecordingSandbox(root=clone_box.root),
        task=CodingTask(task_id="t-clone", description="test", acceptance_command="true"),
    )
    asyncio.run(full_session._prepare_branch())
    assert recorded == ["git checkout -q -b coding/t-clone"]

    # 2. Linked-worktree session: agent overwrites .git to point to ANOTHER worktree's admin dir.
    wt_a = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="wt_a", worktree=True)
    wt_b = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="wt_b", worktree=True)
    (wt_a.root / ".git").write_text((wt_b.root / ".git").read_text())

    wt_session = CodingSession(
        provider=object(),  # type: ignore[arg-type]
        model="fake",
        sandbox=ProcessSandbox(root=wt_a.root),
        task=CodingTask(task_id="t-wt-tamper", description="test", acceptance_command="true"),
        worktree_source_repo=source_repo,
    )
    with pytest.raises(CodingGitError, match="not a verified linked worktree"):
        asyncio.run(wt_session._prepare_branch())
    assert remove_run_worktree(source_repo, wt_b.root)[0] is True


def test_nested_git_repo_and_updated_submodule_commits_refuse_removal(source_repo, tmp_path):
    """B3: commits in nested git repos or updated submodules must never be destroyed on cleanup."""
    # Case A: untracked nested git repository with a commit.
    wt_nested = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="nested", worktree=True)
    nested = wt_nested.root / "nested_repo"
    nested.mkdir()
    _git(nested, "init", "-q", "-b", "main")
    _git(nested, "config", "user.email", "test@example.invalid")
    _git(nested, "config", "user.name", "Test")
    (nested / "important.txt").write_text("nested commit payload\n")
    _git(nested, "add", ".")
    _git(nested, "commit", "-q", "-m", "nested commit")

    removed, _wip = remove_run_worktree(source_repo, wt_nested.root, branch="coding/nested")
    assert removed is False
    assert (nested / "important.txt").read_text() == "nested commit payload\n"
    assert _git(nested, "log", "-1", "--format=%s") == "nested commit"

    # Case B: registered submodule with a new unpushed local commit (clean submodule working tree).
    sub = tmp_path / "subrepo_b3"
    sub.mkdir()
    _git(sub, "init", "-q", "-b", "main")
    _git(sub, "config", "user.email", "test@example.invalid")
    _git(sub, "config", "user.name", "Test")
    (sub / "sub.txt").write_text("v1\n")
    _git(sub, "add", ".")
    _git(sub, "commit", "-q", "-m", "sub v1")

    subprocess.run(
        ["git", "-C", str(source_repo), "-c", "protocol.file.allow=always",
         "submodule", "add", "-q", str(sub), "vendor/sub"],
        check=True, capture_output=True, text=True,
    )
    _git(source_repo, "commit", "-q", "-m", "add sub")

    wt_sub = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="subcommit", worktree=True)
    subprocess.run(
        ["git", "-C", str(wt_sub.root), "-c", "protocol.file.allow=always",
         "submodule", "update", "--init", "-q"],
        check=True, capture_output=True, text=True,
    )
    sub_wt = wt_sub.root / "vendor" / "sub"
    _git(sub_wt, "config", "user.email", "test@example.invalid")
    _git(sub_wt, "config", "user.name", "Test")
    (sub_wt / "sub.txt").write_text("v2 local commit\n")
    _git(sub_wt, "add", ".")
    _git(sub_wt, "commit", "-q", "-m", "local submodule commit")

    removed2, _wip2 = remove_run_worktree(source_repo, wt_sub.root, branch="coding/subcommit")
    assert removed2 is False
    assert sub_wt.exists()
    assert _git(sub_wt, "log", "-1", "--format=%s") == "local submodule commit"


def test_forged_gitdir_pointer_and_symlink_worktree_refused(source_repo, tmp_path):
    """B4: forged .git back-pointer mismatches and symlinked worktree paths are refused."""
    from prometheus.coding.worktrees import is_linked_worktree_of

    real_wt = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="real_wt", worktree=True)
    forged_dir = tmp_path / "forged_dir"
    forged_dir.mkdir()
    (forged_dir / "precious.txt").write_text("must survive\n")
    (forged_dir / ".git").write_text((real_wt.root / ".git").read_text())

    assert is_linked_worktree_of(source_repo, forged_dir) is False
    assert remove_run_worktree(source_repo, forged_dir) == (False, None)
    assert (forged_dir / "precious.txt").read_text() == "must survive\n"

    # Symlink pointing to a real linked worktree must also be refused.
    link_path = tmp_path / "wt_symlink"
    link_path.symlink_to(real_wt.root)
    assert is_linked_worktree_of(source_repo, link_path) is False
    assert remove_run_worktree(source_repo, link_path) == (False, None)
    assert real_wt.root.exists()
    assert remove_run_worktree(source_repo, real_wt.root)[0] is True


def test_worktree_manager_guards_untracked_and_detached_source_and_option_refs(source_repo, tmp_path):
    """B5 + NB2 + NB3: untracked run_end refused, detached source preserves commits, flag refs rejected."""
    from prometheus.coding.worktrees import WorktreeManager

    mgr = WorktreeManager(source_repo, tmp_path / "managed_b5")
    # NB3: reject flag-like branch / start_point.
    with pytest.raises(ValueError, match="invalid branch"):
        mgr.create("run", "bad-b", branch="--force")
    with pytest.raises(ValueError, match="invalid start_point"):
        mgr.create("run", "bad-s", start_point="--force")

    # B5: thread worktree missing from manifest cannot be deleted by disposition='run_end'.
    thr = mgr.create("thread", "thr-missing", branch="coding/thr-missing")
    (tmp_path / "managed_b5" / ".worktree-manifest.json").write_text("[]\n")
    with pytest.raises(ValueError, match="untracked worktree"):
        mgr.dispose(thr.path, disposition="run_end")
    assert Path(thr.path).exists()
    # Explicit forget inside base_dir still works, while outside base_dir is refused.
    outside = clone_repo_for_sandbox(source_repo, tmp_path / "outside", name="ext", worktree=True)
    with pytest.raises(ValueError, match="outside managed base_dir"):
        mgr.dispose(outside.root, disposition="forget")
    assert outside.root.exists()
    assert mgr.dispose(thr.path, disposition="forget")[0] is True
    assert remove_run_worktree(source_repo, outside.root)[0] is True

    # NB2: detached source_repo HEAD must not cause false positive in reachability check.
    wt_det = clone_repo_for_sandbox(source_repo, tmp_path / "det_wts", name="det1", worktree=True)
    (wt_det.root / "file.txt").write_text("detached-with-detached-source\n")
    _git(wt_det.root, "add", ".")
    _git(wt_det.root, "commit", "-q", "-m", "orphan commit")
    orphan_sha = _git(wt_det.root, "rev-parse", "HEAD")
    # Detach source_repo onto the same commit (no branch points to orphan_sha!).
    _git(source_repo, "checkout", "--detach", orphan_sha)
    removed, wip = remove_run_worktree(source_repo, wt_det.root, branch="coding/saved-orphan")
    assert removed is True
    assert wip == "coding/saved-orphan"
    assert _git(source_repo, "rev-parse", "coding/saved-orphan") == orphan_sha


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


def test_remove_run_worktree_preserves_non_disposable_ignored_files_and_removes_disposable(
    source_repo, tmp_path, caplog
):
    """Non-disposable git-ignored files (e.g. notes/plan.md) must not be silently
    deleted on worktree removal: tracked edits are still saved onto the WIP branch,
    while the worktree is kept in place and reported. Known disposable build/cache
    artifacts (node_modules, __pycache__, .venv, .pytest_cache, dist, build, target,
    *.pyc) do not block removal."""
    import logging

    (source_repo / ".gitignore").write_text(
        "notes/\n*.local\nnode_modules/\n__pycache__/\n.venv/\n.pytest_cache/\n"
        "dist/\nbuild/\ntarget/\n*.pyc\n",
        encoding="utf-8",
    )
    _git(source_repo, "add", ".gitignore")
    _git(source_repo, "commit", "-q", "-m", "add gitignore")

    # 1. Planted non-disposable ignored file (directory-ignored notes/plan.md)
    #    alongside a tracked edit: tracked edit saved on WIP branch AND worktree kept.
    wt1 = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="ignored-keep", worktree=True)
    (wt1.root / "file.txt").write_text("tracked edit\n", encoding="utf-8")
    (wt1.root / "notes").mkdir()
    (wt1.root / "notes" / "plan.md").write_text("important plan\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="prometheus.coding.worktrees"):
        removed, wip = remove_run_worktree(source_repo, wt1.root, branch="coding/wip-ignored-1")
    assert removed is False
    assert wip == "coding/wip-ignored-1"
    assert _git(source_repo, "show", "coding/wip-ignored-1:file.txt") == "tracked edit"
    assert (wt1.root / "notes" / "plan.md").read_text(encoding="utf-8") == "important plan\n"
    assert any("notes" in rec.message for rec in caplog.records)

    # 2. Pattern-ignored non-disposable file (*.local) also keeps worktree in place.
    wt2 = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="ignored-pat", worktree=True)
    (wt2.root / "scratch.local").write_text("keep me\n", encoding="utf-8")
    removed2, _wip2 = remove_run_worktree(source_repo, wt2.root, branch="coding/wip-ignored-2")
    assert removed2 is False
    assert (wt2.root / "scratch.local").read_text(encoding="utf-8") == "keep me\n"

    # 3. Only known-disposable ignored caches/build dirs and *.pyc files:
    #    removal succeeds cleanly without leaving the worktree behind.
    wt3 = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="ignored-disp", worktree=True)
    for rel in (
        "node_modules/pkg/index.js",
        "pkg/__pycache__/mod.cpython-312.pyc",
        ".venv/bin/python",
        ".pytest_cache/v/cache/lastfailed",
        "dist/app.js",
        "build/out.o",
        "target/debug/bin",
        "loose.pyc",
    ):
        p = wt3.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("cache\n", encoding="utf-8")
    removed3, wip3 = remove_run_worktree(source_repo, wt3.root, branch="coding/wip-disp")
    assert removed3 is True
    assert wip3 is None
    assert not wt3.root.exists()

    # Clean up the preserved test worktrees once their non-disposable files are gone.
    (wt1.root / "notes" / "plan.md").unlink()
    (wt1.root / "notes").rmdir()
    assert remove_run_worktree(source_repo, wt1.root)[0] is True
    (wt2.root / "scratch.local").unlink()
    assert remove_run_worktree(source_repo, wt2.root)[0] is True

    # 4. A tracked directory named src/build/ containing a pattern-ignored file
    #    (src/build/secrets.local) is NOT disposable and keeps the worktree intact.
    (source_repo / "src" / "build").mkdir(parents=True)
    (source_repo / "src" / "build" / "init.py").write_text("ok = True\n", encoding="utf-8")
    _git(source_repo, "add", "-f", "src/build/init.py")
    _git(source_repo, "commit", "-q", "-m", "add tracked src/build")
    wt4 = clone_repo_for_sandbox(source_repo, tmp_path / "wts", name="ignored-tracked-build", worktree=True)
    (wt4.root / "src" / "build" / "secrets.local").write_text("do not delete\n", encoding="utf-8")
    removed4, _wip4 = remove_run_worktree(source_repo, wt4.root)
    assert removed4 is False
    assert (wt4.root / "src" / "build" / "secrets.local").read_text(encoding="utf-8") == "do not delete\n"
    (wt4.root / "src" / "build" / "secrets.local").unlink()
    assert remove_run_worktree(source_repo, wt4.root)[0] is True
