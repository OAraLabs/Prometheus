"""Table-driven canary tests for prometheus.security.git_hardened and worktree WIP saves.

Each case plants a repository-local git config key that attempts to create a
canary file outside the repository, runs the matching git operation through
:func:`run_hardened_git` (and :func:`remove_run_worktree`), and asserts that
the canary file never appears.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from prometheus.coding.worktrees import WorktreeManager, remove_run_worktree
from prometheus.security.git_hardened import (
    HardenedGitError,
    repo_config_neutralize_env,
    run_hardened_git,
    validate_confined_git_repo,
)


def _plain_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "LANG": "C",
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Seed",
        "GIT_AUTHOR_EMAIL": "seed@local.invalid",
        "GIT_COMMITTER_NAME": "Seed",
        "GIT_COMMITTER_EMAIL": "seed@local.invalid",
    }
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _seed_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _plain_git(repo, "init", "-q", "-b", "main")
    (repo / "base.txt").write_text("base\n", encoding="utf-8")
    _plain_git(repo, "add", ".")
    _plain_git(repo, "commit", "-q", "-m", "init")


@pytest.mark.parametrize(
    "case_id,config_template,attrs,trigger_args",
    [
        (
            "core.fsmonitor",
            "[core]\n\tfsmonitor = /bin/sh -c 'touch {canary}'\n",
            None,
            ("status", "--porcelain=v1"),
        ),
        (
            "core.hooksPath",
            "[core]\n\thooksPath = {hooks_dir}\n",
            None,
            ("commit", "--allow-empty", "--no-verify", "--no-gpg-sign", "-m", "probe"),
        ),
        (
            "filter.pwn.clean",
            '[filter "pwn"]\n\tclean = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=pwn\n",
            ("add", "-A"),
        ),
        (
            "filter.pwn.smudge",
            '[filter "pwn"]\n\tsmudge = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=pwn\n",
            ("checkout", "--", "base.txt"),
        ),
        (
            "filter.pwn.process",
            '[filter "pwn"]\n\tprocess = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=pwn\n",
            ("add", "-A"),
        ),
        (
            "filter.dotted.clean",
            '[filter "a.b"]\n\tclean = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=a.b\n",
            ("add", "-A"),
        ),
        (
            "gpg.program",
            "[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = /bin/sh -c 'touch {canary}'\n",
            None,
            ("commit", "--allow-empty", "--no-verify", "-m", "probe"),
        ),
        (
            "trailer.sign.cmd",
            '[trailer "sign"]\n\tcmd = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("interpret-trailers", "--trailer", "sign=1"),
        ),
        (
            "trailer.dotted.command",
            '[trailer "a.b"]\n\tcommand = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("interpret-trailers", "--trailer", "a.b=1"),
        ),
        (
            "core.alternateRefsCommand",
            "[core]\n\talternateRefsCommand = /bin/sh -c 'touch {canary}'\n",
            None,
            ("rev-list", "--all", "--alternate-refs"),
        ),
        (
            "remote.origin.uploadpack",
            '[remote "origin"]\n\turl = {repo}\n\tuploadpack = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("ls-remote", "origin"),
        ),
        (
            "remote.origin.receivepack",
            '[remote "origin"]\n\turl = {repo}\n\treceivepack = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("push", "origin", "HEAD:refs/heads/probe-push"),
        ),
        (
            "submodule.sub.update",
            '[submodule "sub"]\n\tpath = sub\n\turl = {repo}\n\tupdate = !touch {canary}\n',
            None,
            ("config", "--get", "submodule.sub.update"),
        ),
    ],
)
def test_hardened_git_neutralizes_planted_config_key(
    tmp_path: Path,
    case_id: str,
    config_template: str,
    attrs: str | None,
    trigger_args: tuple[str, ...],
) -> None:
    repo = tmp_path / "repo"
    _seed_repo(repo)

    canary = tmp_path / f"canary-{case_id}.txt"
    hooks_dir = tmp_path / "evil-hooks"
    hooks_dir.mkdir()
    for hook in ("pre-commit", "prepare-commit-msg", "commit-msg", "post-commit", "post-checkout"):
        hp = hooks_dir / hook
        hp.write_text(f"#!/bin/sh\ntouch {canary}\n", encoding="utf-8")
        os.chmod(hp, 0o755)

    if attrs is not None:
        (repo / ".gitattributes").write_text(attrs, encoding="utf-8")
        _plain_git(repo, "add", ".gitattributes")
        _plain_git(repo, "commit", "-q", "-m", "attrs")

    if case_id == "core.alternateRefsCommand":
        # Create a second repo objects dir referenced by alternates so git invokes alternate-refs.
        alt_repo = tmp_path / "alt-repo"
        _seed_repo(alt_repo)
        alt_info = repo / ".git" / "objects" / "info"
        alt_info.mkdir(parents=True, exist_ok=True)
        (alt_info / "alternates").write_text(f"{alt_repo / '.git' / 'objects'}\n", encoding="utf-8")

    # Dirty file for add/status/filter triggers.
    (repo / "dirty.txt").write_text("changed\n", encoding="utf-8")

    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8")
        + "\n"
        + config_template.format(canary=canary, hooks_dir=hooks_dir, repo=repo),
        encoding="utf-8",
    )

    input_text = "subject\n\nbody\n" if trigger_args[0] == "interpret-trailers" else None
    proc = run_hardened_git(repo, *trigger_args, input_text=input_text, timeout=30)

    assert not canary.exists(), f"planted key {case_id} executed and wrote canary {canary}"
    if case_id == "submodule.sub.update":
        assert proc.stdout.strip() == "none"


def test_hardened_git_neutralizes_merge_driver_including_equals_subsection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _seed_repo(repo)
    canary = tmp_path / "canary-merge.txt"

    _plain_git(repo, "checkout", "-q", "-b", "side")
    (repo / ".gitattributes").write_text("base.txt merge=a=b\n", encoding="utf-8")
    (repo / "base.txt").write_text("side\n", encoding="utf-8")
    _plain_git(repo, "add", ".")
    _plain_git(repo, "commit", "-q", "-m", "side")

    _plain_git(repo, "checkout", "-q", "main")
    (repo / "base.txt").write_text("main\n", encoding="utf-8")
    _plain_git(repo, "add", "base.txt")
    _plain_git(repo, "commit", "-q", "-m", "main")

    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8")
        + f'\n[merge "a=b"]\n\tdriver = /bin/sh -c \'touch {canary}\'\n',
        encoding="utf-8",
    )

    proc = run_hardened_git(repo, "merge", "--no-ff", "--no-commit", "side", timeout=30)
    assert proc.returncode != 0
    assert not canary.exists(), "planted merge.a=b.driver executed during conflict"


def test_remove_run_worktree_wip_save_blocks_all_planted_git_config_canaries(tmp_path: Path) -> None:
    """Every daemon-side git call in remove_run_worktree (status, symbolic-ref,
    checkout, add, diff, commit, worktree remove/prune) must neutralize planted
    config keys while still preserving uncommitted work on the WIP branch."""
    repo = tmp_path / "repo"
    _seed_repo(repo)
    base_dir = tmp_path / "worktrees"
    mgr = WorktreeManager(repo, base_dir)
    rec = mgr.create("run", "task-sec")
    wt = Path(rec.path)

    canary_dir = tmp_path / "wip-canaries"
    canary_dir.mkdir()
    hooks_dir = tmp_path / "evil-hooks"
    hooks_dir.mkdir()
    for hook in ("pre-commit", "prepare-commit-msg", "commit-msg", "post-commit", "post-checkout"):
        hp = hooks_dir / hook
        hp.write_text(f"#!/bin/sh\ntouch {canary_dir}/{hook}\n", encoding="utf-8")
        os.chmod(hp, 0o755)

    # Plant dirty worktree edits + .gitattributes + malicious shared repo config.
    (wt / ".gitattributes").write_text("* filter=pwn\n", encoding="utf-8")
    (wt / "uncommitted.txt").write_text("important agent output\n", encoding="utf-8")

    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8")
        + f"""
[core]
    fsmonitor = /bin/sh -c 'touch {canary_dir}/fsmonitor'
    hooksPath = {hooks_dir}
    alternateRefsCommand = /bin/sh -c 'touch {canary_dir}/altrefs'
[filter "pwn"]
    clean = /bin/sh -c 'touch {canary_dir}/clean'
    smudge = /bin/sh -c 'touch {canary_dir}/smudge'
    process = /bin/sh -c 'touch {canary_dir}/process'
    required = true
[commit]
    gpgsign = true
[gpg]
    program = /bin/sh -c 'touch {canary_dir}/gpg'
[trailer "sign"]
    cmd = /bin/sh -c 'touch {canary_dir}/trailer'
[remote "origin"]
    url = {repo}
    uploadpack = /bin/sh -c 'touch {canary_dir}/uploadpack'
    receivepack = /bin/sh -c 'touch {canary_dir}/receivepack'
[submodule "sub"]
    update = !touch {canary_dir}/submodule
""",
        encoding="utf-8",
    )

    removed, wip_branch = remove_run_worktree(repo, wt)
    assert removed is True
    assert wip_branch is not None
    assert not wt.exists()
    assert list(canary_dir.iterdir()) == [], (
        f"remove_run_worktree executed planted git config: {list(canary_dir.iterdir())}"
    )

    # Confirm the uncommitted file was preserved on wip_branch.
    saved = run_hardened_git(repo, "show", f"{wip_branch}:uncommitted.txt")
    assert saved.returncode == 0
    assert saved.stdout == "important agent output\n"


def test_repo_config_neutralize_and_confined_validation_fail_closed(tmp_path: Path) -> None:
    bad_repo = tmp_path / "bad-cfg"
    _seed_repo(bad_repo)
    (bad_repo / ".git" / "config").write_text("[broken\n", encoding="utf-8")
    with pytest.raises(HardenedGitError):
        repo_config_neutralize_env(bad_repo)

    not_repo = tmp_path / "plain"
    not_repo.mkdir()
    with pytest.raises(HardenedGitError):
        validate_confined_git_repo(not_repo)
