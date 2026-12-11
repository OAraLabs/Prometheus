"""Managed git worktree lifecycle for coding runs and persistent threads.

Two worktree kinds share one hardened cleanup and preservation engine:

- ``run``: ephemeral checkout for a single coding run (``coding.worktree_per_run``).
  Removed at run end on every exit path (disposition ``"run_end"``).
- ``thread``: persistent checkout bound to an interactive coding thread. Kept
  across turns until explicitly disposed via ``"archive"``, ``"merge"``, or
  ``"forget"`` — never removed by ``"run_end"``.

Safety invariants (closing the #1010 defects):
1. **Fail closed on status errors:** if ``git status`` exits non-zero, removal
   refuses and leaves the checkout intact rather than skipping WIP preservation.
2. **Uncommitted work is never discarded:** dirty tracked files, staged changes,
   and untracked files are committed as a WIP commit with ``--no-verify`` and
   ``commit.gpgsign=false`` so repository hooks or GPG prompts cannot abort
   preservation.
3. **Post-commit cleanliness verification:** after the WIP commit, ``git status``
   is re-checked with ``--ignore-submodules=none``. If anything remains dirty
   (for example, uncommitted edits inside a submodule or nested repository),
   removal refuses and leaves the checkout in place.
4. **Detached-HEAD commits are never orphaned:** even on a clean working tree,
   if ``HEAD`` is detached and not reachable from any local branch, a branch is
   created at ``HEAD`` before removing the checkout.
5. **Verified target ownership before removal:** ``remove_run_worktree`` never
   runs ``shutil.rmtree`` on ``source_repo``, an ancestor of ``source_repo``, or
   any directory that is not a linked worktree of ``source_repo``.
6. **Enforced caps:** :class:`WorktreeManager` enforces active count and disk
   usage caps before creating any new worktree.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Literal
from uuid import uuid4

from prometheus.security.git_hardened import run_hardened_git

log = logging.getLogger(__name__)

WorktreeKind = Literal["run", "thread"]
WorktreeDisposition = Literal["run_end", "archive", "merge", "forget"]

DEFAULT_MAX_WORKTREES = 16
DEFAULT_MAX_WORKTREE_DISK_MB = 4096

_MANIFEST_FILENAME = ".worktree-manifest.json"
_MANIFEST_LOCK_FILENAME = ".worktree-manifest.lock"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_THREAD_DISPOSITIONS: frozenset[str] = frozenset({"archive", "merge", "forget"})
_RUN_DISPOSITIONS: frozenset[str] = frozenset({"run_end", "forget"})
_DISPOSABLE_IGNORED_DIRS: frozenset[str] = frozenset({
    "node_modules",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    "dist",
    "build",
    "target",
})
_UNAMBIGUOUS_DISPOSABLE_ANCESTORS: frozenset[str] = frozenset({
    "node_modules",
    "__pycache__",
    ".venv",
    ".pytest_cache",
})
_TOPLEVEL_BUILD_DIRS: frozenset[str] = frozenset({"dist", "build", "target"})


def _git(
    cwd: Path,
    *args: str,
    timeout: float = 60,
    check: bool = False,
    git_dir: Path | None = None,
    work_tree: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run git against a worktree or source repo through the shared hardened runner."""
    proc = run_hardened_git(
        cwd,
        *args,
        timeout=timeout,
        git_dir=git_dir,
        work_tree=work_tree,
        author_name="prometheus-coding",
        author_email="coding@prometheus.invalid",
    )
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, ["git", "-C", str(cwd), *args], proc.stdout, proc.stderr
        )
    return proc


class WorktreeCapExceeded(RuntimeError):
    """Raised when creating a worktree would exceed count or disk caps."""


@dataclass(frozen=True)
class WorktreeRecord:
    """Metadata for one worktree managed by :class:`WorktreeManager`."""

    path: str
    source_repo: str
    kind: WorktreeKind
    owner_id: str
    branch: str | None
    created_at: float


def is_linked_worktree(path: str | Path) -> bool:
    """Return True when *path* has a linked-worktree ``.git`` pointer file."""
    dot_git = Path(path) / ".git"
    return dot_git.is_file() and not dot_git.is_symlink()


def _source_common_git_dir(source: Path) -> Path | None:
    """Resolve *source*'s common ``.git`` directory, or None if not a git repo."""
    try:
        res = _git(source, "rev-parse", "--git-common-dir", timeout=30)
    except Exception:
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    raw = Path(res.stdout.strip())
    if not raw.is_absolute():
        raw = source / raw
    try:
        return raw.resolve()
    except OSError:
        return None


def validated_worktree_gitdir(
    source_repo: str | Path,
    worktree_path: str | Path,
) -> Path | None:
    """Return the verified admin gitdir under ``<source_common>/worktrees/<name>``
    iff *worktree_path* is a genuine, non-symlinked linked worktree of
    *source_repo* with a matching bidirectional ``gitdir`` back-pointer.

    Refuses:
    * symlinks at *source_repo*, *worktree_path*, ``<worktree>/.git``, the
      ``worktrees`` directory, the admin gitdir, or its ``gitdir`` back-pointer
    * ``source_repo`` itself or any ancestor of ``source_repo``
    * plain directories or full clones (``.git`` directory)
    * forged ``.git`` pointer files pointing at another worktree (the admin
      ``<gitdir>/gitdir`` file must resolve right back to ``<worktree>/.git``)
    """
    raw_source = Path(source_repo)
    raw_path = Path(worktree_path)
    if raw_source.is_symlink() or raw_path.is_symlink():
        return None
    try:
        source = raw_source.resolve()
        path = raw_path.resolve()
    except OSError:
        return None

    if path == source:
        return None
    # Never treat an ancestor of source as removable.
    if path in source.parents:
        return None
    if not is_linked_worktree(path):
        return None

    common_dir = _source_common_git_dir(source)
    if common_dir is None:
        return None

    raw_worktrees_dir = common_dir / "worktrees"
    if raw_worktrees_dir.is_symlink() or not raw_worktrees_dir.is_dir():
        return None
    try:
        worktrees_dir = raw_worktrees_dir.resolve()
    except OSError:
        return None

    dot_git = path / ".git"
    try:
        first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    if not first_line.startswith("gitdir:"):
        return None
    raw_gitdir = first_line[len("gitdir:"):].strip()
    if not raw_gitdir:
        return None
    gitdir_path = Path(raw_gitdir)
    if not gitdir_path.is_absolute():
        gitdir_path = path / gitdir_path
    if gitdir_path.is_symlink():
        return None
    try:
        resolved_gitdir = gitdir_path.resolve()
    except OSError:
        return None

    # Must be a direct non-symlink directory child of <common_dir>/worktrees.
    if (
        resolved_gitdir.parent != worktrees_dir
        or resolved_gitdir.is_symlink()
        or not resolved_gitdir.is_dir()
    ):
        return None

    # Bidirectional check: <gitdir>/gitdir must be a regular non-symlink file
    # pointing back to <worktree>/.git.
    back_file = resolved_gitdir / "gitdir"
    if back_file.is_symlink() or not back_file.is_file():
        return None
    try:
        back_lines = back_file.read_text(encoding="utf-8").splitlines()
        if not back_lines:
            return None
        raw_back = back_lines[0].strip()
        if not raw_back:
            return None
        back_path = Path(raw_back)
        if not back_path.is_absolute():
            back_path = resolved_gitdir / back_path
        resolved_back = back_path.resolve()
        expected_dot_git = dot_git.resolve()
    except (OSError, UnicodeDecodeError):
        return None

    if resolved_back != expected_dot_git:
        return None
    return resolved_gitdir


def is_linked_worktree_of(source_repo: str | Path, worktree_path: str | Path) -> bool:
    """Return True iff *worktree_path* is a verified linked worktree of *source_repo*."""
    return validated_worktree_gitdir(source_repo, worktree_path) is not None


def _branch_exists(repo: Path, branch_name: str) -> bool:
    res = _git(repo, "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}", timeout=30)
    return res.returncode == 0


def _pick_unique_wip_branch(source: Path, preferred: str | None, dirname: str) -> str:
    """Choose a branch name that does not already exist in *source*."""
    safe_dir = re.sub(r"[^A-Za-z0-9._-]+", "-", dirname).strip(".-") or "worktree"
    clean_pref = (preferred or "").strip()
    if clean_pref and not clean_pref.startswith("-") and ".." not in clean_pref:
        candidate = clean_pref
    else:
        candidate = f"coding/wip-{safe_dir}"
    if not _branch_exists(source, candidate):
        return candidate
    for _ in range(16):
        alt = f"coding/wip-{safe_dir}-{uuid4().hex[:6]}"
        if not _branch_exists(source, alt):
            return alt
    return f"coding/wip-{safe_dir}-{uuid4().hex}"


def _head_reachable_from_any_branch(source: Path, head_sha: str) -> bool:
    """Return True when at least one local branch (``refs/heads/*``) contains *head_sha*."""
    res = _git(
        source,
        "for-each-ref",
        "--contains",
        head_sha,
        "refs/heads/",
        timeout=30,
        check=True,
    )
    return bool(res.stdout.strip())


def _has_staged_gitlink(raw_z_output: str) -> bool:
    """Return True if ``git diff --cached --raw -z`` stages any gitlink (mode 160000).

    Fails closed (returns True) on any unexpected record format.
    """
    tokens = raw_z_output.split("\0")
    i = 0
    n = len(tokens)
    while i < n:
        header = tokens[i]
        if not header:
            i += 1
            continue
        if not header.startswith(":"):
            return True
        parts = header[1:].split()
        if len(parts) < 5:
            return True
        new_mode = parts[1]
        status = parts[4]
        if new_mode == "160000":
            return True
        i += 3 if status[:1] in ("R", "C") else 2
    return False


def _has_nested_git_dir(root: Path) -> bool:
    """Return True if *root* contains any nested ``.git`` directory (standalone nested repo).

    Root ``<root>/.git`` in a linked worktree is a pointer file, and a normal
    checked-out submodule's ``.git`` is also a pointer file. A nested ``.git``
    directory stores objects solely inside *root*, so deleting *root* would
    permanently destroy its commits.
    """
    def _raise_os_error(err: OSError) -> None:
        raise err

    try:
        for dirpath, dirnames, _filenames in os.walk(
            root, followlinks=False, onerror=_raise_os_error
        ):
            current = Path(dirpath)
            if current != root and ".git" in dirnames:
                return True
            # Never descend into a .git directory.
            if ".git" in dirnames:
                dirnames.remove(".git")
    except OSError:
        # Fail closed on unreadable directories.
        return True
    return False


def _is_disposable_ignored_path(rel_path: str) -> bool:
    """Return True only when an ignored worktree path is a known disposable build/cache artifact."""
    cleaned = rel_path.rstrip("/")
    if not cleaned:
        return False
    parts = Path(cleaned).parts
    if rel_path.endswith("/"):
        # Directory-level ignore from --ignored=matching: require the ignored
        # directory itself (not merely a tracked ancestor like src/build/) to
        # be disposable, or sit inside an unambiguous cache dir.
        return (
            parts[-1] in _DISPOSABLE_IGNORED_DIRS
            or any(part in _UNAMBIGUOUS_DISPOSABLE_ANCESTORS for part in parts[:-1])
        )
    if cleaned.endswith(".pyc"):
        return True
    if any(part in _UNAMBIGUOUS_DISPOSABLE_ANCESTORS for part in parts[:-1]):
        return True
    if len(parts) >= 2 and parts[0] in _TOPLEVEL_BUILD_DIRS:
        return True
    return False


def _non_disposable_ignored_paths(raw_z_output: str) -> list[str]:
    """Parse ``git status --porcelain=v1 -z --ignored=matching`` and return every
    ignored path outside the known-disposable set.

    Fails closed (returns a sentinel entry) on malformed porcelain records.
    """
    tokens = raw_z_output.split("\0")
    kept: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        entry = tokens[i]
        if not entry:
            i += 1
            continue
        if len(entry) < 4 or entry[2] != " ":
            return ["<malformed-status-record>"]
        xy = entry[:2]
        rel = entry[3:]
        if xy == "!!" and not _is_disposable_ignored_path(rel):
            kept.append(rel)
        i += 2 if ("R" in xy or "C" in xy) else 1
    return kept


def remove_run_worktree(
    source_repo: str | Path,
    worktree_path: str | Path,
    *,
    branch: str | None = None,
) -> tuple[bool, str | None]:
    """Remove a linked worktree after guaranteeing no work can be lost.

    Returns ``(removed, wip_branch)`` and never raises.

    - If *worktree_path* is a symlink, refuses removal and returns ``(False, None)``.
    - If *worktree_path* is already absent, prunes stale worktree entries in
      *source_repo* and returns ``(True, None)``.
    - If *worktree_path* is not a bidirectionally verified linked worktree of
      *source_repo* (including *source_repo* itself, a forged ``.git`` pointer,
      or a stray directory), refuses removal and returns ``(False, None)``.
    - If ``git status`` fails (non-zero exit), fails closed and returns
      ``(False, None)``.
    - If the tree is dirty, stages all changes and refuses removal if any
      gitlink (mode ``160000`` — e.g. an untracked nested git repository or an
      updated submodule whose commits live outside *source_repo*'s object store)
      was staged. Otherwise commits as a WIP commit (``--no-verify``,
      ``--no-gpg-sign``) on the current branch or a new preservation branch,
      then re-checks ``git status --ignore-submodules=none``.
    - If the tree is clean on a detached HEAD whose commit is not reachable from
      any local branch, creates a preservation branch at HEAD first so detached
      commits are never orphaned.
    """
    raw_source = Path(source_repo)
    raw_path = Path(worktree_path)
    if raw_path.is_symlink() or raw_source.is_symlink():
        log.warning(
            "refusing to remove symlinked worktree/source path: %s",
            worktree_path,
        )
        return False, None

    try:
        source = raw_source.resolve()
        path = raw_path.resolve()
    except OSError:
        log.warning("worktree path resolution failed for %s", worktree_path, exc_info=True)
        return False, None

    if not path.exists():
        try:
            _git(source, "worktree", "prune", timeout=30)
        except Exception:
            log.debug("best-effort worktree prune failed for %s", source, exc_info=True)
        return True, None

    gitdir = validated_worktree_gitdir(source, path)
    if gitdir is None:
        log.warning(
            "refusing to remove %s: not a verified linked worktree of %s",
            path,
            source,
        )
        return False, None

    wip_branch: str | None = None
    try:
        top = _git(
            path,
            "rev-parse",
            "--path-format=absolute",
            "--show-toplevel",
            timeout=30,
            git_dir=gitdir,
            work_tree=path,
        )
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != path:
            log.warning(
                "worktree toplevel mismatch for %s — leaving worktree in place",
                path,
            )
            return False, None

        status = _git(
            path,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--ignore-submodules=none",
            timeout=60,
            git_dir=gitdir,
            work_tree=path,
        )
        if status.returncode != 0:
            log.warning(
                "git status failed (exit %s) in %s — leaving worktree in place: %s",
                status.returncode,
                path,
                (status.stderr or "").strip()[:300],
            )
            return False, None

        head = _git(
            path,
            "symbolic-ref",
            "--quiet",
            "--short",
            "HEAD",
            timeout=30,
            git_dir=gitdir,
            work_tree=path,
        )
        on_branch = head.stdout.strip() if head.returncode == 0 else ""

        if status.stdout.strip():
            # Dirty working tree: preserve on the current branch or a new branch.
            if on_branch:
                wip_branch = on_branch
            else:
                wip_branch = _pick_unique_wip_branch(source, branch, path.name)
                _git(
                    path,
                    "checkout",
                    "-q",
                    "-b",
                    wip_branch,
                    timeout=30,
                    check=True,
                    git_dir=gitdir,
                    work_tree=path,
                )
            _git(
                path,
                "add",
                "-A",
                timeout=60,
                check=True,
                git_dir=gitdir,
                work_tree=path,
            )
            # Refuse removal if staging produced any gitlink (160000): a nested
            # git repository or updated submodule stores its commit objects
            # outside source_repo, so committing only the 40-char pointer and
            # deleting the worktree would destroy those commits.
            staged_raw = _git(
                path,
                "diff",
                "--cached",
                "--raw",
                "-z",
                timeout=30,
                git_dir=gitdir,
                work_tree=path,
            )
            if staged_raw.returncode != 0:
                log.warning(
                    "git diff --cached --raw failed (exit %s) in %s — leaving worktree in place",
                    staged_raw.returncode,
                    path,
                )
                return False, None
            if _has_staged_gitlink(staged_raw.stdout):
                log.warning(
                    "worktree %s contains staged gitlink (nested git repo or updated submodule) "
                    "— leaving checkout in place so nested commits are not lost",
                    path,
                )
                return False, None

            # Only commit if staging actually produced index changes; otherwise
            # the post-commit status check below catches unstageable dirty state
            # (for example, uncommitted edits inside a submodule).
            staged = _git(
                path,
                "diff",
                "--cached",
                "--quiet",
                timeout=30,
                git_dir=gitdir,
                work_tree=path,
            )
            if staged.returncode == 1:
                _git(
                    path,
                    "commit",
                    "--no-verify",
                    "--no-gpg-sign",
                    "-q",
                    "-m",
                    "WIP: uncommitted work preserved at run end (worktree cleanup)",
                    timeout=60,
                    check=True,
                    git_dir=gitdir,
                    work_tree=path,
                )
            elif staged.returncode != 0:
                log.warning(
                    "git diff --cached failed (exit %s) in %s — leaving worktree in place",
                    staged.returncode,
                    path,
                )
                return False, None

            # Verify nothing dirty (such as a modified submodule) remains unsaved.
            verify = _git(
                path,
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--ignore-submodules=none",
                timeout=60,
                git_dir=gitdir,
                work_tree=path,
            )
            if verify.returncode != 0 or verify.stdout.strip():
                log.warning(
                    "worktree %s still has unsaved changes after WIP commit "
                    "(e.g. dirty submodule) — leaving checkout in place",
                    path,
                )
                return False, wip_branch if staged.returncode == 1 else None
        elif not on_branch:
            # Clean tree on detached HEAD: anchor orphaned commits onto a branch
            # before removing the checkout so they cannot be garbage-collected.
            head_rev = _git(
                path,
                "rev-parse",
                "--verify",
                "HEAD",
                timeout=30,
                check=True,
                git_dir=gitdir,
                work_tree=path,
            )
            head_sha = head_rev.stdout.strip()
            if head_sha and not _head_reachable_from_any_branch(source, head_sha):
                wip_branch = _pick_unique_wip_branch(source, branch, path.name)
                _git(source, "branch", wip_branch, head_sha, timeout=30, check=True)
    except Exception:
        log.warning(
            "WIP preservation failed for %s — worktree left in place",
            path,
            exc_info=True,
        )
        return False, None

    if _has_nested_git_dir(path):
        log.warning(
            "worktree %s contains a nested .git directory whose object store lives "
            "inside the worktree — leaving checkout in place so nested commits are not lost",
            path,
        )
        return False, wip_branch

    # Check for git-ignored files outside the known-disposable cache/build set
    # (git add -A / WIP commit skips ignored files, so deleting the worktree
    # would otherwise silently destroy them).
    try:
        ignored_proc = _git(
            path,
            "status",
            "--porcelain=v1",
            "-z",
            "--ignored=matching",
            "--untracked-files=all",
            timeout=60,
            git_dir=gitdir,
            work_tree=path,
        )
    except Exception:
        log.warning(
            "git status --ignored failed for %s — leaving worktree in place",
            path,
            exc_info=True,
        )
        return False, wip_branch
    if ignored_proc.returncode != 0:
        log.warning(
            "git status --ignored failed (exit %s) in %s — leaving worktree in place: %s",
            ignored_proc.returncode,
            path,
            (ignored_proc.stderr or "").strip()[:300],
        )
        return False, wip_branch
    preserved_ignored = _non_disposable_ignored_paths(ignored_proc.stdout)
    if preserved_ignored:
        sample = ", ".join(preserved_ignored[:10])
        more = (
            f" (+{len(preserved_ignored) - 10} more)"
            if len(preserved_ignored) > 10
            else ""
        )
        log.warning(
            "worktree %s contains non-disposable git-ignored files (%s%s) — "
            "leaving checkout in place so ignored files are not lost",
            path,
            sample,
            more,
        )
        return False, wip_branch

    try:
        _git(source, "worktree", "remove", "--force", str(path), timeout=60)
    except Exception:
        log.warning("worktree removal failed for %s", path, exc_info=True)
    finally:
        try:
            _git(source, "worktree", "prune", timeout=30)
        except Exception:
            log.debug("best-effort worktree prune failed for %s", source, exc_info=True)

    if path.exists():
        # Safe backstop: we already verified `path` is a linked worktree of
        # `source` and that all dirty work / detached commits are saved.
        try:
            shutil.rmtree(path)
            _git(source, "worktree", "prune", timeout=30)
        except Exception:
            log.warning("worktree directory removal failed for %s", path, exc_info=True)

    return not path.exists(), wip_branch


def _dir_size_bytes(root: Path) -> int:
    """Compute total regular-file bytes under *root* without following symlinks."""
    total = 0
    if not root.exists():
        return 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


def _validate_worktree_name(name: str) -> str:
    if not name or name in {".", ".."} or not _SAFE_NAME_RE.match(name):
        raise ValueError(
            f"invalid worktree name {name!r}: must be a single safe path segment"
        )
    return name


class WorktreeManager:
    """Manages ephemeral ``run`` worktrees and persistent ``thread`` worktrees.

    Enforces count and disk caps before creating any worktree and routes all
    disposal through :func:`remove_run_worktree` so uncommitted work is never
    discarded.
    """

    def __init__(
        self,
        source_repo: str | Path,
        base_dir: str | Path,
        *,
        max_count: int = DEFAULT_MAX_WORKTREES,
        max_disk_mb: int = DEFAULT_MAX_WORKTREE_DISK_MB,
    ) -> None:
        self._source = Path(source_repo).resolve()
        self._base_dir = Path(base_dir).resolve()
        self._max_count = max(1, int(max_count))
        self._max_disk_mb = max(1, int(max_disk_mb))
        self._manifest_path = self._base_dir / _MANIFEST_FILENAME
        self._lock_path = self._base_dir / _MANIFEST_LOCK_FILENAME

    @contextmanager
    def _manifest_lock(self) -> Iterator[None]:
        """Serialize cap checks and manifest read-modify-write across concurrent runs."""
        self._base_dir.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    @property
    def source_repo(self) -> Path:
        return self._source

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def max_count(self) -> int:
        return self._max_count

    @property
    def max_disk_mb(self) -> int:
        return self._max_disk_mb

    def _load_manifest(self) -> list[WorktreeRecord]:
        if not self._manifest_path.exists():
            return []
        try:
            raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except Exception:
            log.warning("corrupt worktree manifest at %s; ignoring", self._manifest_path)
            return []
        records: list[WorktreeRecord] = []
        if not isinstance(raw, list):
            return []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            kind = entry.get("kind")
            if kind not in ("run", "thread"):
                continue
            try:
                records.append(
                    WorktreeRecord(
                        path=str(entry["path"]),
                        source_repo=str(entry["source_repo"]),
                        kind=kind,
                        owner_id=str(entry["owner_id"]),
                        branch=entry.get("branch"),
                        created_at=float(entry.get("created_at", 0.0)),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return records

    def _save_manifest(self, records: list[WorktreeRecord]) -> None:
        self._base_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(r) for r in records], indent=2) + "\n"
        tmp_path = self._base_dir / f"{_MANIFEST_FILENAME}.{uuid4().hex[:8]}.tmp"
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self._manifest_path)

    def _active_managed_paths(self) -> list[Path]:
        """Return existing linked worktree directories under ``base_dir``."""
        if not self._base_dir.exists():
            return []
        paths: list[Path] = []
        for child in sorted(self._base_dir.iterdir()):
            if child.name.startswith(".") or child.is_symlink():
                continue
            if child.is_dir() and is_linked_worktree(child):
                paths.append(child.resolve())
        return paths

    def active_count(self) -> int:
        """Count active linked worktrees currently living under ``base_dir``."""
        return len(self._active_managed_paths())

    def disk_usage_bytes(self) -> int:
        """Total bytes occupied by active worktrees under ``base_dir``."""
        return sum(_dir_size_bytes(p) for p in self._active_managed_paths())

    def _check_caps(self) -> None:
        count = self.active_count()
        if count >= self._max_count:
            raise WorktreeCapExceeded(
                f"worktree count cap reached ({count}/{self._max_count}) in {self._base_dir}; "
                "archive, merge, or forget an existing worktree first"
            )
        used_bytes = self.disk_usage_bytes()
        limit_bytes = self._max_disk_mb * 1024 * 1024
        if used_bytes >= limit_bytes:
            used_mb = used_bytes / (1024 * 1024)
            raise WorktreeCapExceeded(
                f"worktree disk cap reached ({used_mb:.1f} MB / {self._max_disk_mb} MB) in "
                f"{self._base_dir}; archive, merge, or forget an existing worktree first"
            )

    def _validate_ref_arg(self, label: str, value: str, *, is_branch: bool = False) -> str:
        """Reject option-like or invalid git ref names before passing them to git."""
        if not value or value.startswith("-") or any(ch.isspace() for ch in value):
            raise ValueError(f"invalid {label}: {value!r}")
        if is_branch:
            chk = _git(
                self._source,
                "check-ref-format",
                "--branch",
                value,
                timeout=15,
            )
            if chk.returncode != 0:
                raise ValueError(f"invalid {label}: {value!r}")
        return value

    def create(
        self,
        kind: WorktreeKind,
        owner_id: str,
        *,
        name: str | None = None,
        branch: str | None = None,
        start_point: str | None = None,
    ) -> WorktreeRecord:
        """Create a managed ``run`` or ``thread`` worktree after enforcing caps."""
        if kind not in ("run", "thread"):
            raise ValueError(f"unsupported worktree kind: {kind!r}")
        dir_name = _validate_worktree_name(name or f"{kind}-{owner_id}")
        dest = (self._base_dir / dir_name).resolve()
        if dest.parent != self._base_dir:
            raise ValueError(f"worktree target escapes base_dir: {dest}")
        if branch is not None:
            branch = self._validate_ref_arg("branch", branch, is_branch=True)
        if start_point is not None:
            start_point = self._validate_ref_arg("start_point", start_point)

        with self._manifest_lock():
            if dest.exists() or (self._base_dir / dir_name).is_symlink():
                raise ValueError(f"sandbox clone target already exists: {dest}")
            self._check_caps()

            git_args = ["worktree", "add"]
            if branch:
                git_args.extend(["-b", branch, "--", str(dest)])
            else:
                git_args.extend(["--detach", "--", str(dest)])
            if start_point:
                git_args.append(start_point)

            _git(self._source, *git_args, timeout=120, check=True)

            record = WorktreeRecord(
                path=str(dest),
                source_repo=str(self._source),
                kind=kind,
                owner_id=owner_id,
                branch=branch,
                created_at=time.time(),
            )
            records = [r for r in self._load_manifest() if Path(r.path).resolve() != dest]
            records.append(record)
            self._save_manifest(records)
            return record

    def list_worktrees(self, *, kind: WorktreeKind | None = None) -> list[WorktreeRecord]:
        """List managed worktrees whose directories still exist on disk."""
        records = self._load_manifest()
        out: list[WorktreeRecord] = []
        for rec in records:
            if kind is not None and rec.kind != kind:
                continue
            if Path(rec.path).exists():
                out.append(rec)
        return out

    def get(
        self,
        owner_id: str,
        *,
        kind: WorktreeKind | None = None,
    ) -> WorktreeRecord | None:
        """Look up an active managed worktree by *owner_id*."""
        for rec in self.list_worktrees(kind=kind):
            if rec.owner_id == owner_id:
                return rec
        return None

    def dispose(
        self,
        path_or_owner: str | Path,
        *,
        disposition: WorktreeDisposition,
        branch: str | None = None,
    ) -> tuple[bool, str | None]:
        """Dispose a managed worktree according to its kind and *disposition*.

        - ``thread`` worktrees accept only ``"archive"``, ``"merge"``, or
          ``"forget"``; calling ``dispose(..., disposition="run_end")`` on a
          thread worktree raises :class:`ValueError` so run-end cleanup can
          never accidentally remove a persistent thread checkout.
        - ``run`` worktrees accept ``"run_end"`` or ``"forget"``.
        - Untracked paths (absent from the manifest) refuse ``"run_end"`` and
          paths outside ``base_dir`` so a lost/corrupt manifest can never allow
          run-end cleanup to remove a persistent ``thread`` or external worktree.
        - Always routes through :func:`remove_run_worktree` so uncommitted work
          and detached commits are preserved before removal.
        """
        raw_target = Path(path_or_owner)
        target_str = str(path_or_owner)
        target_is_symlink = raw_target.is_symlink()
        if target_is_symlink:
            raise ValueError(f"refusing to dispose symlinked worktree path: {path_or_owner!r}")
        try:
            target_resolved = raw_target.resolve()
        except OSError:
            target_resolved = None

        with self._manifest_lock():
            records = self._load_manifest()
            matched: WorktreeRecord | None = None
            for rec in records:
                if rec.owner_id == target_str or (
                    target_resolved is not None and Path(rec.path).resolve() == target_resolved
                ):
                    matched = rec
                    break

            if matched is not None:
                if matched.kind == "thread" and disposition not in _THREAD_DISPOSITIONS:
                    raise ValueError(
                        f"thread worktree {matched.owner_id!r} cannot be disposed with "
                        f"disposition={disposition!r}; use archive, merge, or forget"
                    )
                if matched.kind == "run" and disposition not in _RUN_DISPOSITIONS:
                    raise ValueError(
                        f"run worktree {matched.owner_id!r} cannot be disposed with "
                        f"disposition={disposition!r}; use run_end or forget"
                    )
                target_path = Path(matched.path)
                effective_branch = branch or matched.branch
            else:
                if disposition not in (_RUN_DISPOSITIONS | _THREAD_DISPOSITIONS):
                    raise ValueError(f"unsupported worktree disposition: {disposition!r}")
                if disposition == "run_end":
                    raise ValueError(
                        f"untracked worktree {path_or_owner!r} cannot be disposed with "
                        "disposition='run_end'; use explicit 'forget' when manifest metadata is absent"
                    )
                if (
                    target_resolved is None
                    or target_resolved == self._base_dir
                    or self._base_dir not in target_resolved.parents
                ):
                    raise ValueError(
                        f"untracked worktree path {path_or_owner!r} is outside managed "
                        f"base_dir {self._base_dir}"
                    )
                target_path = target_resolved
                effective_branch = branch

        removed, wip_branch = remove_run_worktree(
            self._source,
            target_path,
            branch=effective_branch,
        )
        if removed and matched is not None:
            # Re-read under lock so concurrent creates/disposes are never clobbered.
            with self._manifest_lock():
                fresh_records = self._load_manifest()
                remaining = [r for r in fresh_records if r.path != matched.path]
                self._save_manifest(remaining)
        return removed, wip_branch

    def reconcile_orphans(self) -> list[str]:
        """Prune stale git worktree metadata and drop manifest entries whose dirs are gone.

        Never deletes existing directories on disk; returns the list of dropped
        missing paths.
        """
        try:
            _git(self._source, "worktree", "prune", timeout=30)
        except Exception:
            log.debug("worktree prune failed during reconcile", exc_info=True)

        with self._manifest_lock():
            records = self._load_manifest()
            kept: list[WorktreeRecord] = []
            dropped: list[str] = []
            for rec in records:
                if Path(rec.path).exists():
                    kept.append(rec)
                else:
                    dropped.append(rec.path)
            if dropped:
                self._save_manifest(kept)
            return dropped
