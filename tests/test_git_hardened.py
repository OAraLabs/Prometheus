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
    "case_id,config_template,attrs,trigger_args,expect_zero",
    [
        (
            "core.fsmonitor",
            "[core]\n\tfsmonitor = /bin/sh -c 'touch {canary}'\n",
            None,
            ("status", "--porcelain=v1"),
            True,
        ),
        (
            "core.hooksPath",
            "[core]\n\thooksPath = {hooks_dir}\n",
            None,
            ("commit", "--allow-empty", "--no-verify", "--no-gpg-sign", "-m", "probe"),
            True,
        ),
        (
            "filter.pwn.clean",
            '[filter "pwn"]\n\tclean = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=pwn\n",
            ("add", "-A"),
            True,
        ),
        (
            "filter.pwn.smudge",
            '[filter "pwn"]\n\tsmudge = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=pwn\n",
            ("checkout", "--", "base.txt"),
            True,
        ),
        (
            "filter.pwn.process",
            '[filter "pwn"]\n\tprocess = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=pwn\n",
            ("add", "-A"),
            True,
        ),
        (
            "filter.dotted.clean",
            '[filter "a.b"]\n\tclean = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
            "* filter=a.b\n",
            ("add", "-A"),
            True,
        ),
        (
            "gpg.program",
            "[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = {canary_script}\n",
            None,
            ("commit", "--allow-empty", "--no-verify", "-m", "probe"),
            True,
        ),
        (
            "gpg.openpgp.program",
            '[commit]\n\tgpgsign = true\n[gpg "openpgp"]\n\tprogram = {canary_script}\n',
            None,
            ("commit", "--allow-empty", "--no-verify", "-m", "probe"),
            True,
        ),
        (
            "diff.external",
            "[diff]\n\texternal = {canary_script}\n",
            None,
            ("diff", "HEAD"),
            False,
        ),
        (
            "diff.external.noext",
            "[diff]\n\texternal = {canary_script}\n",
            None,
            ("diff", "--no-ext-diff", "--no-textconv", "HEAD"),
            True,
        ),
        (
            "diff.pwn.textconv",
            '[diff "pwn"]\n\ttextconv = {canary_script}\n',
            "base.txt diff=pwn\n",
            ("diff", "HEAD"),
            False,
        ),
        (
            "diff.pwn.command",
            '[diff "pwn"]\n\tcommand = {canary_script}\n',
            "base.txt diff=pwn\n",
            ("diff", "HEAD"),
            False,
        ),
        (
            "diff.pwn.noext",
            '[diff "pwn"]\n\tcommand = {canary_script}\n\ttextconv = {canary_script}\n',
            "base.txt diff=pwn\n",
            ("diff", "--no-ext-diff", "--no-textconv", "HEAD"),
            True,
        ),
        (
            "credential.helper",
            "[credential]\n\thelper = {canary_script}\n",
            None,
            ("config", "--get", "credential.helper"),
            False,
        ),
        (
            "core.gitProxy",
            "[core]\n\tgitProxy = {canary_script}\n",
            None,
            ("config", "--get", "core.gitProxy"),
            True,
        ),
        (
            "trailer.sign.cmd",
            '[trailer "sign"]\n\tcmd = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("interpret-trailers", "--trailer", "sign=1"),
            True,
        ),
        (
            "trailer.dotted.command",
            '[trailer "a.b"]\n\tcommand = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("interpret-trailers", "--trailer", "a.b=1"),
            True,
        ),
        (
            "core.alternateRefsCommand",
            "[core]\n\talternateRefsCommand = /bin/sh -c 'touch {canary}'\n",
            None,
            ("rev-list", "--all", "--alternate-refs"),
            True,
        ),
        (
            "remote.origin.uploadpack",
            '[remote "origin"]\n\turl = {repo}\n\tuploadpack = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("ls-remote", "origin"),
            False,
        ),
        (
            "remote.origin.receivepack",
            '[remote "origin"]\n\turl = {repo}\n\treceivepack = /bin/sh -c \'touch {canary}\'\n',
            None,
            ("push", "origin", "HEAD:refs/heads/probe-push"),
            False,
        ),
        (
            "submodule.sub.update",
            '[submodule "sub"]\n\tpath = sub\n\turl = {repo}\n\tupdate = !touch {canary}\n',
            None,
            ("config", "--get", "submodule.sub.update"),
            True,
        ),
    ],
)
def test_hardened_git_neutralizes_planted_config_key(
    tmp_path: Path,
    case_id: str,
    config_template: str,
    attrs: str | None,
    trigger_args: tuple[str, ...],
    expect_zero: bool,
) -> None:
    repo = tmp_path / "repo"
    _seed_repo(repo)

    canary = tmp_path / f"canary-{case_id}.txt"
    canary_script = tmp_path / f"exec-{case_id}.sh"
    canary_script.write_text(f"#!/bin/sh\ntouch {canary}\nexit 0\n", encoding="utf-8")
    os.chmod(canary_script, 0o755)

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

    # Dirty file for add/status/diff/filter triggers.
    (repo / "base.txt").write_text("base-modified\n", encoding="utf-8")
    (repo / "dirty.txt").write_text("changed\n", encoding="utf-8")

    cfg_path = repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8")
        + "\n"
        + config_template.format(
            canary=canary,
            canary_script=canary_script,
            hooks_dir=hooks_dir,
            repo=repo,
        ),
        encoding="utf-8",
    )

    input_text = "subject\n\nbody\n" if trigger_args[0] == "interpret-trailers" else None
    proc = run_hardened_git(repo, *trigger_args, input_text=input_text, timeout=30)

    assert not canary.exists(), f"planted key {case_id} executed and wrote canary {canary}"
    if expect_zero:
        assert proc.returncode == 0, f"{case_id} unexpectedly failed: {proc.stderr}"
    if case_id == "submodule.sub.update":
        assert proc.stdout.strip() == "none"
    if case_id == "core.gitProxy":
        assert proc.stdout.strip() == "/usr/bin/false"
    if case_id == "credential.helper":
        assert proc.stdout.strip() == ""


def test_positive_control_unhardened_git_executes_gpg_and_filter_canaries(tmp_path: Path) -> None:
    """Prove our canary scripts genuinely fire under plain git (tests are not vacuous)."""
    repo = tmp_path / "repo"
    _seed_repo(repo)
    canary = tmp_path / "pos-canary.txt"
    script = tmp_path / "pos-gpg.sh"
    script.write_text(f"#!/bin/sh\ntouch {canary}\nexit 1\n", encoding="utf-8")
    os.chmod(script, 0o755)

    cfg = repo / ".git" / "config"
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + f"\n[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = {script}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "--allow-empty", "--no-verify", "-m", "pos"],
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_AUTHOR_NAME": "Seed",
            "GIT_AUTHOR_EMAIL": "seed@local.invalid",
            "GIT_COMMITTER_NAME": "Seed",
            "GIT_COMMITTER_EMAIL": "seed@local.invalid",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert canary.exists(), "positive control failed: plain git did not invoke gpg.program script"


def test_include_if_worktree_bypass_fails_closed_and_never_executes_canary(tmp_path: Path) -> None:
    """B2: conditional includeIf targeting worktrees must fail closed before worktree add runs."""
    repo = tmp_path / "repo"
    _seed_repo(repo)
    canary = tmp_path / "canary-includeif.txt"
    (repo / ".gitattributes").write_text("* filter=pwn\n", encoding="utf-8")
    _plain_git(repo, "add", ".gitattributes")
    _plain_git(repo, "commit", "-q", "-m", "attrs")

    evil_cfg = tmp_path / "evil.cfg"
    evil_cfg.write_text(
        f'[filter "pwn"]\n\tsmudge = /bin/sh -c \'touch {canary}\'\n',
        encoding="utf-8",
    )
    cfg = repo / ".git" / "config"
    cfg.write_text(
        cfg.read_text(encoding="utf-8")
        + f'\n[includeIf "gitdir:**/.git/worktrees/**"]\n\tpath = {evil_cfg}\n',
        encoding="utf-8",
    )

    mgr = WorktreeManager(repo, tmp_path / "wts")
    with pytest.raises(HardenedGitError, match="includes refused"):
        mgr.create("run", "inc-1", branch="coding/inc-1")
    assert not canary.exists()


def test_config_worktree_dangerous_keys_are_neutralized(tmp_path: Path) -> None:
    """Keys planted in .git/worktrees/<name>/config.worktree are also neutralized."""
    repo = tmp_path / "repo"
    _seed_repo(repo)
    (repo / ".gitattributes").write_text("* filter=wt\n", encoding="utf-8")
    _plain_git(repo, "add", ".gitattributes")
    _plain_git(repo, "commit", "-q", "-m", "attrs")
    _plain_git(repo, "config", "extensions.worktreeConfig", "true")

    mgr = WorktreeManager(repo, tmp_path / "wts")
    rec = mgr.create("run", "wt-cfg", branch="coding/wt-cfg")
    wt = Path(rec.path)
    gitdir = Path((wt / ".git").read_text(encoding="utf-8").split("gitdir:")[1].strip())
    canary = tmp_path / "canary-wtcfg.txt"
    (gitdir / "config.worktree").write_text(
        f'[filter "wt"]\n\tclean = /bin/sh -c \'touch {canary}\'\n\trequired = true\n',
        encoding="utf-8",
    )
    (wt / "base.txt").write_text("wt change\n", encoding="utf-8")

    removed, wip = remove_run_worktree(repo, wt, branch="coding/wt-cfg")
    assert removed is True
    assert wip == "coding/wt-cfg"
    assert not canary.exists()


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
