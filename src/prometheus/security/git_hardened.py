"""Hardened daemon-side git runner for folders an agent could write.

Whenever the daemon itself runs ``git`` against a checkout, worktree, or
repository that an agent or untrusted branch may have written, plain ``git``
honors repo-local config keys (``core.fsmonitor``, ``core.hooksPath``,
``filter.<name>.clean/smudge/process``, ``merge.<name>.driver``,
``diff.<name>.textconv/command/external``, ``gpg.program``, ``trailer.*.cmd``,
``core.alternateRefsCommand``, ``remote.*.uploadpack/receivepack``,
``submodule.*.update``, ``credential.*.helper``, etc.) and inherits the
daemon's full environment.

This module is the single shared hardened runner (beside :mod:`git_read`)
used by daemon-side mutating/inspection paths (worktree WIP saves, blackboard
merges, post-merge acceptance, and future handoff diffs/commits):

* Resolves ``git`` by absolute path in fixed system directories via
  :func:`prometheus.security.git_read._find_git` (never ambient ``PATH``).
* Runs with a minimal scrubbed environment (``GIT_CONFIG_NOSYSTEM=1``,
  ``GIT_CONFIG_GLOBAL=/dev/null``, ``GIT_ATTR_NOSYSTEM=1``, safe fallback
  author/committer identity, zero daemon secrets or ambient ``GIT_*``).
* Passes hardened static ``-c`` switches AND scans repo/worktree config via
  NUL-delimited ``git config -z --name-only --get-regexp`` (failing closed on
  config-scan errors), neutralizing every matched key via ``GIT_CONFIG_COUNT``
  / ``GIT_CONFIG_KEY_<i>`` / ``GIT_CONFIG_VALUE_<i>`` (so dotted and ``=``
  subsection names are overridden cleanly).
* Provides :func:`validate_confined_git_repo` to verify a self-contained local
  repository (rejecting ``.git`` gitfiles, ``commondir``, ``alternates``,
  symlinked repo roots, and any symlink anywhere inside ``.git``).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from prometheus.security.git_read import GIT_PATH, _find_git

DEFAULT_GIT_TIMEOUT = 120
_GIT_DIR_WALK_LIMIT = 50_000

_DYNAMIC_DANGEROUS_CONFIG_RE = (
    r"^(filter\..+"
    r"|merge\..+\.driver"
    r"|diff\..+\.(textconv|command|external)"
    r"|gpg\..+\.(program|defaultkeycommand)"
    r"|credential(\..+)?\.helper"
    r"|trailer\..+\.(cmd|command)"
    r"|core\.alternaterefscommand"
    r"|remote\..+\.(uploadpack|receivepack)"
    r"|submodule\..+\.update)$"
)

_INCLUDE_CONFIG_RE = r"^include(if\..+)?\.path$"

_HARDENED_GIT_SWITCHES: tuple[str, ...] = (
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.alternateRefsCommand=",
    "-c", "commit.gpgsign=false",
    "-c", "tag.gpgsign=false",
    "-c", "gpg.program=/usr/bin/false",
    "-c", "core.sshCommand=/usr/bin/false",
    "-c", "core.gitProxy=/usr/bin/false",
    "-c", "core.editor=/usr/bin/false",
    "-c", "sequence.editor=/usr/bin/false",
    "-c", "core.pager=cat",
    "-c", "core.askPass=/usr/bin/false",
    "-c", "diff.external=",
    "-c", "core.attributesFile=/dev/null",
    "-c", "core.excludesFile=/dev/null",
    "-c", "uploadpack.packObjectsHook=",
    "-c", "gc.auto=0",
    "-c", "maintenance.auto=false",
    "-c", "safe.bareRepository=explicit",
    "-c", "protocol.file.allow=never",
    "-c", "submodule.recurse=false",
    "--no-optional-locks",
    "--no-pager",
)

_cached_git_bin: str | None = None


class HardenedGitError(Exception):
    """Raised when hardened git execution or repository confinement fails closed."""


def hardened_git_bin() -> str:
    """Resolve ``git`` by absolute path in fixed system folders (never ambient daemon PATH)."""
    global _cached_git_bin
    if _cached_git_bin and os.path.isfile(_cached_git_bin) and os.access(_cached_git_bin, os.X_OK):
        return _cached_git_bin
    found = _find_git()
    if not found:
        raise HardenedGitError("git executable not found in standard system directories")
    _cached_git_bin = found
    return found


def hardened_git_env(
    *,
    author_name: str = "Prometheus",
    author_email: str = "prometheus@local.invalid",
) -> dict[str, str]:
    """Minimal scrubbed git environment — no daemon secrets, tokens, or ambient ``GIT_*``."""
    return {
        "PATH": GIT_PATH,
        "LANG": "C",
        "LC_ALL": "C",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_PAGER": "cat",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": author_name,
        "GIT_COMMITTER_EMAIL": author_email,
    }


def _neutralized_value(key: str) -> str:
    """Return the safe override value for a matched config key."""
    lower = key.lower()
    if lower.startswith("filter.") and lower.endswith(".required"):
        return "false"
    if lower.startswith("submodule.") and lower.endswith(".update"):
        return "none"
    if lower.startswith("remote.") and (
        lower.endswith(".uploadpack") or lower.endswith(".receivepack")
    ):
        return "/usr/bin/false"
    if lower.startswith("gpg.") and lower.endswith(".program"):
        return "/usr/bin/false"
    return ""


def repo_config_neutralize_env(
    repo: Path,
    *,
    git_dir: Path | None = None,
) -> dict[str, str]:
    """Inspect repo/worktree git config (pure config parse) and build ``GIT_CONFIG_*``
    env overrides neutralizing every matched executable config key, including
    dotted and ``=`` subsection names and ``.git/config.worktree``.

    Fails closed (:class:`HardenedGitError`) if:
    * config inspection errors instead of running git unneutralized, or
    * any repo/worktree config defines ``include.path`` or ``includeIf.*.path``
      (conditional includes such as ``includeIf "gitdir:..."`` or ``onbranch:``
      can evaluate false during inspection and true inside child processes such
      as ``git worktree add``).
    """
    git_bin = hardened_git_bin()
    env = hardened_git_env()
    repo_selector = (
        ["--git-dir", str(git_dir)]
        if git_dir is not None
        else ["-C", str(repo)]
    )
    try:
        inc_proc = subprocess.run(
            [
                git_bin,
                *repo_selector,
                "--no-optional-locks",
                "config",
                "--no-includes",
                "-z",
                "--name-only",
                "--get-regexp",
                _INCLUDE_CONFIG_RE,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HardenedGitError(f"cannot inspect git config includes for {repo}: {exc}") from exc
    if inc_proc.returncode == 0 and inc_proc.stdout.strip("\0\r\n "):
        found_keys = [k for k in inc_proc.stdout.split("\0") if k.strip()]
        raise HardenedGitError(
            f"git config includes refused in untrusted repository {repo}: "
            f"{', '.join(found_keys[:4])}"
        )
    if inc_proc.returncode not in (0, 1):
        detail = inc_proc.stderr.strip() or inc_proc.stdout.strip() or f"exit {inc_proc.returncode}"
        raise HardenedGitError(f"git config include inspection failed for {repo}: {detail}")

    try:
        proc = subprocess.run(
            [
                git_bin,
                *repo_selector,
                "--no-optional-locks",
                "config",
                "-z",
                "--name-only",
                "--get-regexp",
                _DYNAMIC_DANGEROUS_CONFIG_RE,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HardenedGitError(f"cannot inspect git config for {repo}: {exc}") from exc
    if proc.returncode == 1:
        return {}
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise HardenedGitError(f"git config inspection failed for {repo}: {detail}")

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    filter_prefixes: set[str] = set()
    for raw_key in proc.stdout.split("\0"):
        key = raw_key.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        pairs.append((key, _neutralized_value(key)))
        if key.lower().startswith("filter.") and key.count(".") >= 2:
            filter_prefixes.add(key.rsplit(".", 1)[0])
    for prefix in sorted(filter_prefixes):
        req_key = f"{prefix}.required"
        if req_key not in seen:
            seen.add(req_key)
            pairs.append((req_key, "false"))
    if not pairs:
        return {}
    overrides: dict[str, str] = {"GIT_CONFIG_COUNT": str(len(pairs))}
    for idx, (k, v) in enumerate(pairs):
        overrides[f"GIT_CONFIG_KEY_{idx}"] = k
        overrides[f"GIT_CONFIG_VALUE_{idx}"] = v
    return overrides


def run_hardened_git(
    cwd: Path,
    *args: str,
    input_text: str | None = None,
    timeout: float = DEFAULT_GIT_TIMEOUT,
    neutralize_repo: Path | None = None,
    git_dir: Path | None = None,
    work_tree: Path | None = None,
    author_name: str = "Prometheus",
    author_email: str = "prometheus@local.invalid",
) -> subprocess.CompletedProcess[str]:
    """Execute ``git`` with absolute path, scrubbed env, and neutralized repo config."""
    git_bin = hardened_git_bin()
    env = hardened_git_env(author_name=author_name, author_email=author_email)
    env.update(repo_config_neutralize_env(neutralize_repo or cwd, git_dir=git_dir))
    argv: list[str] = [git_bin, "-C", str(cwd)]
    if git_dir is not None:
        argv.extend(["--git-dir", str(git_dir)])
    if work_tree is not None:
        argv.extend(["--work-tree", str(work_tree)])
    argv.extend(_HARDENED_GIT_SWITCHES)
    argv.extend(args)
    return subprocess.run(
        argv,
        input=input_text,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def validate_confined_git_repo(repo_input: str | Path) -> Path:
    """Verify *repo_input* is a self-contained local git repository directory.

    Rejects symlinked repo roots, ``.git`` gitfiles (``gitdir: /outside/...``),
    ``commondir`` / ``alternates`` pointers, any symlink anywhere inside ``.git``
    (bounded by ``_GIT_DIR_WALK_LIMIT``), and any ``rev-parse`` mismatch where
    ``git-dir`` or ``git-common-dir`` escapes ``repo/.git``.
    """
    raw = Path(repo_input).expanduser()
    if raw.is_symlink():
        raise HardenedGitError(f"not a git repository (symlink refused): {raw}")
    repo = raw.resolve()
    if not repo.is_dir():
        raise HardenedGitError(f"not a git repository: {repo}")
    dot_git = repo / ".git"
    if dot_git.is_symlink() or not dot_git.is_dir():
        raise HardenedGitError(
            f"not a git repository (self-contained .git directory required): {repo}"
        )
    if (dot_git / "commondir").exists() or (dot_git / "commondir").is_symlink():
        raise HardenedGitError(f"not a git repository (commondir refused): {repo}")
    alternates = dot_git / "objects" / "info" / "alternates"
    if alternates.exists() or alternates.is_symlink():
        raise HardenedGitError(f"not a git repository (alternates refused): {repo}")
    visited = 0
    for root, dirs, files in os.walk(dot_git, followlinks=False):
        root_path = Path(root)
        for name in (*dirs, *files):
            visited += 1
            if visited > _GIT_DIR_WALK_LIMIT:
                raise HardenedGitError(
                    f"not a git repository (.git entry count exceeds {_GIT_DIR_WALK_LIMIT}): {repo}"
                )
            entry = root_path / name
            if entry.is_symlink():
                raise HardenedGitError(
                    f"not a git repository (symlink inside .git refused): {entry}"
                )
    try:
        probe = run_hardened_git(
            repo,
            "rev-parse",
            "--path-format=absolute",
            "--show-toplevel",
            "--git-dir",
            "--git-common-dir",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HardenedGitError(f"cannot inspect git repository {repo}: {exc}") from exc
    if probe.returncode != 0:
        raise HardenedGitError(f"not a git repository: {repo}")
    lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    if len(lines) != 3:
        raise HardenedGitError(f"not a git repository: {repo}")
    toplevel, git_dir, common_dir = (Path(ln).resolve() for ln in lines)
    if toplevel != repo or git_dir != dot_git or common_dir != dot_git:
        raise HardenedGitError(
            f"not a git repository (git metadata must reside strictly inside {dot_git}): {repo}"
        )
    return repo
