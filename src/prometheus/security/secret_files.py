"""Shared secret-filename matching, bounded workspace scanning, SBPL regex
generation, and ``.git/config`` credential protection for confined launches.

Used as the single source of truth across:

* Handoff brief compilation and ``workspace``-mode preview
  (:mod:`prometheus.handoffs.manager`);
* Linux ``bwrap`` and macOS Seatbelt outside-agent confinement floors
  (:mod:`prometheus.permissions.confinement`);
* Outside ACP agents (:mod:`prometheus.acp.client.driver`), bot bash shells
  (:mod:`prometheus.tools.builtin.bash`), and Blackboard workers
  (:mod:`prometheus.blackboard.confinement`).
"""

from __future__ import annotations

import os
import re
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

SECRET_FILENAMES: frozenset[str] = frozenset({
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "secrets.yaml",
    "secrets.yml",
    "mcp_servers.json",
    "mcp_oauth.json",
})
SECRET_PREFIXES: tuple[str, ...] = (".env.",)
SECRET_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx", ".jks")
NON_SECRET_ENV_FILENAMES: frozenset[str] = frozenset({
    ".env.example",
    ".env.sample",
    ".env.template",
})
DEFAULT_WALK_SKIP_DIRS: frozenset[str] = frozenset({".git", "node_modules"})

_POSIX_ERE_META = frozenset(r"\.^$*+?()[]{}|")
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s]+)@")
_GIT_SECRET_LINE_RE = re.compile(r"^\s*(extraheader|password|token)\s*=", re.IGNORECASE)
_GIT_MIRROR_ALLOW_DIRS: frozenset[str] = frozenset({
    "objects",
    "refs",
    "info",
    "logs",
    "rebase-merge",
    "rebase-apply",
})
_GIT_MIRROR_ALLOW_FILES: frozenset[str] = frozenset({
    "packed-refs",
    "index",
    "shallow",
    "gitdir",
    "orig_head",
    "fetch_head",
    "merge_head",
    "cherry_pick_head",
    "revert_head",
    "description",
    "commit_editmsg",
})


def is_secret_filename(name: str) -> bool:
    """Return ``True`` when basename *name* matches the default hidden-secret set.

    Excludes conventional non-secret template files (``.env.example``,
    ``.env.sample``, ``.env.template``).
    """
    low = name.lower()
    if low in NON_SECRET_ENV_FILENAMES:
        return False
    return (
        low in SECRET_FILENAMES
        or any(low.startswith(pref) for pref in SECRET_PREFIXES)
        or any(low.endswith(suf) for suf in SECRET_SUFFIXES)
    )


@dataclass(frozen=True)
class SecretFileScan:
    """Result of a bounded, no-symlink scan for secret-named files."""

    files: tuple[Path, ...]
    truncated: bool
    entries_visited: int


def find_secret_files_under_roots(
    roots: Sequence[str | Path],
    *,
    max_files: int = 2000,
    max_entries: int = 50_000,
    max_depth: int = 20,
    skip_dir_names: frozenset[str] = DEFAULT_WALK_SKIP_DIRS,
) -> SecretFileScan:
    """Walk *roots* iteratively without following symlinks and collect secret-named files.

    Skips directory names in *skip_dir_names* (by default ``.git`` and
    ``node_modules``) to keep confined launch latency low. Never follows
    symlinked directories or returns symlinked files.
    """
    resolved_roots: list[Path] = []
    for raw in roots:
        try:
            p = Path(os.path.realpath(os.path.expanduser(os.fspath(raw))))
        except OSError:
            continue
        if not p.is_dir():
            continue
        resolved_roots.append(p)

    # Shallowest roots first; skip any root already contained within an earlier root.
    resolved_roots.sort(key=lambda p: (len(p.parts), str(p)))
    dedup_roots: list[Path] = []
    for r in resolved_roots:
        if any(r == parent or r.is_relative_to(parent) for parent in dedup_roots):
            continue
        dedup_roots.append(r)

    found: list[Path] = []
    seen_files: set[Path] = set()
    truncated = False
    visited = 0

    for root in dedup_roots:
        if truncated:
            break
        stack: list[tuple[str, int]] = [(str(root), 0)]
        while stack:
            if len(found) >= max_files or visited >= max_entries:
                truncated = True
                break
            cur_dir, depth = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                continue
            subdirs: list[tuple[str, int]] = []
            for entry in entries:
                visited += 1
                if visited > max_entries:
                    truncated = True
                    break
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name in skip_dir_names:
                            continue
                        if depth < max_depth:
                            subdirs.append((entry.path, depth + 1))
                        else:
                            truncated = True
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                if is_secret_filename(entry.name):
                    fp = Path(entry.path)
                    if fp not in seen_files:
                        seen_files.add(fp)
                        found.append(fp)
                        if len(found) >= max_files:
                            truncated = True
                            break
            if truncated:
                break
            # Push in reverse sorted order so DFS visits deterministically in lexicographical order.
            for sub in reversed(subdirs):
                stack.append(sub)

    found.sort(key=str)
    return SecretFileScan(files=tuple(found), truncated=truncated, entries_visited=visited)


def _ere_escape_literal(text: str) -> str:
    """Escape POSIX Extended Regular Expression (ERE) metacharacters in *text*."""
    out: list[str] = []
    for ch in text:
        if ch in _POSIX_ERE_META:
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _ere_ci_literal(text: str) -> str:
    """Escape *text* as a case-insensitive POSIX ERE literal (ASCII letters)."""
    out: list[str] = []
    for ch in text:
        if ch in _POSIX_ERE_META:
            out.append("\\" + ch)
        elif "a" <= ch.lower() <= "z":
            out.append(f"[{ch.lower()}{ch.upper()}]")
        else:
            out.append(ch)
    return "".join(out)


def _secret_filename_ere() -> str:
    """Build a POSIX ERE matching any basename in the shared secret-filename set."""
    alts: list[str] = []
    for name in sorted(SECRET_FILENAMES):
        if any(name.startswith(pref) for pref in SECRET_PREFIXES):
            continue
        alts.append(_ere_ci_literal(name))
    for pref in SECRET_PREFIXES:
        alts.append(_ere_ci_literal(pref) + "[^/]*")
    for suf in SECRET_SUFFIXES:
        alts.append("[^/]*" + _ere_ci_literal(suf))
    return "(" + "|".join(alts) + ")"


_SECRET_BASENAME_ERE = _secret_filename_ere()
_NON_SECRET_ENV_ERE = (
    "(" + "|".join(_ere_ci_literal(n) for n in sorted(NON_SECRET_ENV_FILENAMES)) + ")"
)


@dataclass(frozen=True)
class SecretFilePartition:
    """Secret-named files split into untracked/ignored (to mask) vs git-tracked (left visible)."""

    hidden_files: tuple[Path, ...]
    tracked_secret_files: tuple[Path, ...]
    truncated: bool
    entries_visited: int


def _path_cmp_key(path: Path) -> str:
    s = str(path)
    return s.casefold() if sys.platform == "darwin" else s


def _has_symlink_between(root: Path, target: Path) -> bool:
    """Return ``True`` if *target* or any component below *root* is a symlink."""
    cur = target
    while True:
        try:
            if cur.is_symlink():
                return True
        except OSError:
            return True
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    return False


def git_tracked_files_under_roots(roots: Sequence[str | Path]) -> frozenset[Path]:
    """Return canonical paths of git-tracked regular files under *roots* via hardened ``git ls-files -z``.

    Fails safe: if git is unavailable or ``ls-files`` fails for a repository, that
    repository contributes no tracked files (so secret-named files remain masked).
    Symlinks are never returned as tracked regular files.
    """
    from prometheus.security.git_hardened import HardenedGitError, run_hardened_git

    repo_roots: list[Path] = []
    seen_repos: set[str] = set()

    def _add_repo(repo: Path) -> None:
        try:
            real = Path(os.path.realpath(os.fspath(repo)))
        except OSError:
            return
        key = _path_cmp_key(real)
        if key not in seen_repos and real.is_dir():
            seen_repos.add(key)
            repo_roots.append(real)

    for raw in roots:
        try:
            r = Path(os.path.realpath(os.path.expanduser(os.fspath(raw))))
        except OSError:
            continue
        if not r.is_dir():
            continue
        # Check enclosing git repo (if *r* is itself a repo or a subdir of one).
        cur = r
        while True:
            dot_git = cur / ".git"
            if dot_git.exists() and not dot_git.is_symlink():
                _add_repo(cur)
                break
            if cur == cur.parent:
                break
            cur = cur.parent
        # Also discover nested git repositories inside *r*.
        for nested in find_git_repo_roots_under(r):
            _add_repo(nested)

    tracked: set[Path] = set()
    for repo in repo_roots:
        try:
            proc = run_hardened_git(repo, "ls-files", "-z", timeout=15)
        except (HardenedGitError, OSError):
            continue
        if proc.returncode != 0 or not proc.stdout:
            continue
        for rel in proc.stdout.split("\0"):
            if not rel:
                continue
            cand = repo / rel
            if _has_symlink_between(repo, cand):
                continue
            try:
                if not stat.S_ISREG(os.lstat(cand).st_mode):
                    continue
                real_cand = Path(os.path.realpath(os.fspath(cand)))
            except OSError:
                continue
            if not real_cand.is_relative_to(repo):
                continue
            tracked.add(real_cand)
    return frozenset(tracked)


def partition_secret_files_under_roots(
    roots: Sequence[str | Path],
    *,
    max_files: int = 2000,
    max_entries: int = 50_000,
    max_depth: int = 20,
    skip_dir_names: frozenset[str] = DEFAULT_WALK_SKIP_DIRS,
) -> SecretFilePartition:
    """Walk *roots* for secret-named files and split them into untracked/ignored vs git-tracked.

    Tracked secret-named files are already readable via git history (``git show HEAD:...``)
    and masking them in the worktree would cause in-sandbox ``git`` to see them as modified
    or emptied. Only untracked and git-ignored secret-named files are placed in ``hidden_files``.
    """
    scan = find_secret_files_under_roots(
        roots,
        max_files=max_files,
        max_entries=max_entries,
        max_depth=max_depth,
        skip_dir_names=skip_dir_names,
    )
    if not scan.files:
        return SecretFilePartition(
            hidden_files=(),
            tracked_secret_files=(),
            truncated=scan.truncated,
            entries_visited=scan.entries_visited,
        )

    tracked_set = git_tracked_files_under_roots(roots)
    tracked_keys = {_path_cmp_key(p) for p in tracked_set}
    hidden: list[Path] = []
    tracked_secrets: list[Path] = []
    for fp in scan.files:
        if _path_cmp_key(fp) in tracked_keys:
            tracked_secrets.append(fp)
        else:
            hidden.append(fp)
    return SecretFilePartition(
        hidden_files=tuple(hidden),
        tracked_secret_files=tuple(tracked_secrets),
        truncated=scan.truncated,
        entries_visited=scan.entries_visited,
    )


def sbpl_secret_file_regex_for_root(root_path: str | Path) -> str:
    """Return a POSIX ERE matching any secret-named file under *root_path* for macOS Seatbelt.

    Regex-escapes *root_path* so roots containing characters like ``. + ( ) [ ]``
    match literally. Refuses ``/``, empty paths, or paths containing control characters.
    """
    raw = os.fspath(root_path).rstrip("/")
    if not raw or not raw.startswith("/") or any(c in raw for c in ("\x00", "\n", "\r")):
        raise ValueError(f"sbpl_secret_file_regex_for_root requires a non-root absolute path: {root_path!r}")
    escaped_root = _ere_escape_literal(raw)
    return f"^{escaped_root}/(.*/)?{_SECRET_BASENAME_ERE}$"


def _ends_with_odd_backslashes(line: str) -> bool:
    """Return ``True`` if *line* ends with an odd number of trailing backslashes."""
    stripped = line.rstrip("\r")
    count = 0
    for ch in reversed(stripped):
        if ch == "\\":
            count += 1
        else:
            break
    return (count % 2) == 1


def sanitize_git_config_text(raw: str) -> str:
    """Strip URL userinfo credentials and auth header lines from a git config file.

    Handles backslash line continuations on dropped secret lines (e.g.
    ``extraheader = \\\\n  Authorization: Bearer ...``) and URL passwords
    containing literal ``@`` characters.
    """
    cleaned_lines: list[str] = []
    skipping_continuation = False
    for line in raw.splitlines():
        if skipping_continuation:
            skipping_continuation = _ends_with_odd_backslashes(line)
            continue
        if _GIT_SECRET_LINE_RE.match(line):
            skipping_continuation = _ends_with_odd_backslashes(line)
            continue
        cleaned_lines.append(_URL_USERINFO_RE.sub(r"\1", line))
    return "\n".join(cleaned_lines) + ("\n" if cleaned_lines else "")


def find_git_repo_roots_under(
    root: str | Path,
    *,
    max_depth: int = 8,
    max_entries: int = 10_000,
    skip_dir_names: frozenset[str] = frozenset({"node_modules"}),
) -> tuple[Path, ...]:
    """Bounded, no-symlink walk finding directories under *root* that contain a ``.git`` entry."""
    try:
        resolved_root = Path(os.path.realpath(os.path.expanduser(os.fspath(root))))
    except OSError:
        return ()
    if not resolved_root.is_dir():
        return ()

    found: list[Path] = []
    visited = 0
    stack: list[tuple[Path, int]] = [(resolved_root, 0)]
    while stack and visited < max_entries:
        cur_dir, depth = stack.pop()
        if (cur_dir / ".git").exists() or (cur_dir / ".git").is_symlink():
            found.append(cur_dir)
        if depth >= max_depth:
            continue
        try:
            with os.scandir(cur_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        subdirs: list[tuple[Path, int]] = []
        for entry in entries:
            visited += 1
            if visited > max_entries:
                break
            try:
                if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if entry.name == ".git" or entry.name in skip_dir_names:
                continue
            subdirs.append((Path(entry.path), depth + 1))
        for sub in reversed(subdirs):
            stack.append(sub)
    return tuple(found)


def _write_readonly_file(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)


def _build_ro_git_dir_mirror(
    src_git_dir: Path,
    dst_mirror_dir: Path,
    *,
    commondir_override: Path | None = None,
) -> tuple[list[Path], list[Path]]:
    """Create a read-only git metadata mirror in *dst_mirror_dir*.

    Uses a strict case-insensitive allowlist of safe git metadata entries
    (``objects``, ``refs``, ``packed-refs``, ``info``, ``index``, ``logs``,
    etc.), never follows symlinks, never exposes ``hooks``, ``worktrees``, or
    ``modules``, copies ``HEAD`` as a regular file, and writes
    credential-stripped ``0400`` copies of ``config`` / ``config.worktree``.
    Returns ``(linked_dirs, linked_files)`` verified to reside strictly inside
    *src_git_dir* (needed when ``strict_read_allowlist=True`` on macOS Seatbelt).
    """
    src_real = Path(os.path.realpath(os.fspath(src_git_dir)))
    dst_mirror_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    linked_dirs: list[Path] = []
    linked_files: list[Path] = []

    with os.scandir(src_real) as it:
        entries = sorted(it, key=lambda e: e.name)

    wrote_commondir = False
    for entry in entries:
        try:
            if entry.is_symlink():
                continue
        except OSError:
            continue
        name = entry.name
        low = name.lower()
        if low in ("config", "config.worktree"):
            if not entry.is_file(follow_symlinks=False):
                continue
            try:
                raw = Path(entry.path).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            dst_cfg = dst_mirror_dir / low
            if not dst_cfg.exists():
                _write_readonly_file(dst_cfg, sanitize_git_config_text(raw))
            continue
        if low == "commondir" and commondir_override is not None:
            dst_cd = dst_mirror_dir / "commondir"
            if not dst_cd.exists():
                _write_readonly_file(dst_cd, f"{commondir_override}\n")
            wrote_commondir = True
            continue
        if low == "head":
            # git's validate_headref() interprets a symlinked HEAD as an old-style
            # symbolic ref target (e.g. refs/heads/...), so copy HEAD as a regular file.
            if not entry.is_file(follow_symlinks=False):
                continue
            try:
                head_raw = Path(entry.path).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            dst_head = dst_mirror_dir / "HEAD"
            if not dst_head.exists():
                _write_readonly_file(dst_head, head_raw)
            continue

        is_allowed_dir = low in _GIT_MIRROR_ALLOW_DIRS and entry.is_dir(follow_symlinks=False)
        is_allowed_file = low in _GIT_MIRROR_ALLOW_FILES and entry.is_file(follow_symlinks=False)
        if not (is_allowed_dir or is_allowed_file):
            continue

        target = Path(entry.path)
        try:
            real_target = target.resolve()
        except OSError:
            continue
        if not real_target.is_relative_to(src_real):
            continue
        try:
            os.symlink(str(real_target), str(dst_mirror_dir / name))
        except OSError:
            continue
        if is_allowed_dir:
            if real_target not in linked_dirs:
                linked_dirs.append(real_target)
        elif is_allowed_file:
            if real_target not in linked_files:
                linked_files.append(real_target)

    if commondir_override is not None and not wrote_commondir:
        dst_cd = dst_mirror_dir / "commondir"
        if not dst_cd.exists():
            _write_readonly_file(dst_cd, f"{commondir_override}\n")

    return linked_dirs, linked_files


def _resolve_git_metadata_dirs(repo_root: Path) -> tuple[Path | None, Path | None]:
    """Return ``(gitdir, common_dir)`` for a validated repository/worktree root.

    ``common_dir`` is ``None`` for a standalone repository without a ``commondir``
    file. Refuses symlinks on ``.git`` or ``commondir``.
    """
    dot_git = repo_root / ".git"
    if not dot_git.exists() or dot_git.is_symlink():
        return None, None

    if dot_git.is_dir():
        gitdir = dot_git.resolve()
    elif dot_git.is_file():
        try:
            first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError, UnicodeDecodeError):
            return None, None
        if not first_line.startswith("gitdir:"):
            return None, None
        raw_gd = first_line[len("gitdir:") :].strip()
        if not raw_gd:
            return None, None
        gd_path = Path(raw_gd)
        if not gd_path.is_absolute():
            gd_path = repo_root / gd_path
        try:
            gitdir = gd_path.resolve()
        except OSError:
            return None, None
        if not gitdir.is_dir():
            return None, None
    else:
        return None, None

    commondir_file = gitdir / "commondir"
    common_dir: Path | None = None
    if commondir_file.is_file() and not commondir_file.is_symlink():
        try:
            raw_cd = commondir_file.read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError, UnicodeDecodeError):
            raw_cd = ""
        if raw_cd:
            cd_path = Path(raw_cd)
            if not cd_path.is_absolute():
                cd_path = gitdir / cd_path
            try:
                resolved_cd = cd_path.resolve()
                if resolved_cd.is_dir() and resolved_cd != gitdir:
                    common_dir = resolved_cd
            except OSError:
                pass

    return gitdir, common_dir


@dataclass(frozen=True)
class GitConfigProtection:
    """Platform-appropriate ``.git/config`` credential protection for confined launches."""

    linux_file_replacements: tuple[tuple[Path, Path], ...] = ()
    macos_hidden_files: tuple[Path, ...] = ()
    macos_readonly_dirs: tuple[Path, ...] = ()
    macos_extra_read_dirs: tuple[Path, ...] = ()
    macos_extra_read_files: tuple[Path, ...] = ()
    macos_env_overrides: dict[str, str] = field(default_factory=dict)


def prepare_git_config_protection(
    git_ro_files: Sequence[Path],
    scratch_dir: Path,
    *,
    git_repo_root: Path | None = None,
    platform_override: str | None = None,
) -> GitConfigProtection:
    """Prepare credential-stripped ``.git/config`` handling for Linux and macOS.

    * **Linux**: writes ``0400`` userinfo/auth-header-stripped copies under
      *scratch_dir* and returns ``linux_file_replacements`` so ``bwrap`` binds
      them read-only over the real ``.git/config`` (and ``config.worktree``).
    * **macOS**: adds every real ``config`` / ``config.worktree`` to
      ``macos_hidden_files`` (so direct reads return ``EPERM`` in Seatbelt),
      and when *git_repo_root* is provided builds a read-only git metadata
      mirror under *scratch_dir* with sanitized config files and returns
      ``GIT_DIR`` / ``GIT_COMMON_DIR`` / ``GIT_WORK_TREE`` env overrides so
      ``git`` inside the worktree or repo keeps working.
    """
    plat = platform_override if platform_override is not None else sys.platform
    config_files: list[Path] = []
    for fpath in git_ro_files:
        if fpath.name.lower() not in ("config", "config.worktree"):
            continue
        if fpath.is_symlink() or not fpath.is_file():
            continue
        if fpath not in config_files:
            config_files.append(fpath)

    if not config_files:
        return GitConfigProtection()

    scratch_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    if plat != "darwin":
        replacements: list[tuple[Path, Path]] = []
        for idx, fpath in enumerate(config_files):
            try:
                raw = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            out_path = scratch_dir / f"git_config_sanitized_{idx}"
            _write_readonly_file(out_path, sanitize_git_config_text(raw))
            replacements.append((out_path, fpath))
        return GitConfigProtection(linux_file_replacements=tuple(replacements))

    # macOS Seatbelt: hide every real config/config.worktree and build a read-only
    # sanitized mirror for git_repo_root so git commands in the worktree still work.
    ro_dirs: list[Path] = []
    extra_read_dirs: list[Path] = []
    extra_read_files: list[Path] = []
    env_overrides: dict[str, str] = {}

    if git_repo_root is not None:
        resolved_root = Path(os.path.realpath(os.fspath(git_repo_root)))
        gitdir, common_dir = _resolve_git_metadata_dirs(resolved_root)
        if gitdir is not None:
            mirror_base = scratch_dir / "git-mirror"
            mirror_base.mkdir(mode=0o700, parents=True, exist_ok=True)
            mirror_common: Path | None = None
            if common_dir is not None:
                mirror_common = mirror_base / "common"
                c_dirs, c_files = _build_ro_git_dir_mirror(common_dir, mirror_common)
                ro_dirs.append(mirror_common)
                extra_read_dirs.extend(d for d in c_dirs if d not in extra_read_dirs)
                extra_read_files.extend(f for f in c_files if f not in extra_read_files)

            mirror_gitdir = mirror_base / "gitdir"
            g_dirs, g_files = _build_ro_git_dir_mirror(
                gitdir,
                mirror_gitdir,
                commondir_override=mirror_common,
            )
            ro_dirs.append(mirror_gitdir)
            extra_read_dirs.extend(d for d in g_dirs if d not in extra_read_dirs)
            extra_read_files.extend(f for f in g_files if f not in extra_read_files)

            env_overrides["GIT_DIR"] = str(mirror_gitdir)
            env_overrides["GIT_WORK_TREE"] = str(resolved_root)
            if mirror_common is not None:
                env_overrides["GIT_COMMON_DIR"] = str(mirror_common)

    return GitConfigProtection(
        macos_hidden_files=tuple(config_files),
        macos_readonly_dirs=tuple(ro_dirs),
        macos_extra_read_dirs=tuple(extra_read_dirs),
        macos_extra_read_files=tuple(extra_read_files),
        macos_env_overrides=env_overrides,
    )
