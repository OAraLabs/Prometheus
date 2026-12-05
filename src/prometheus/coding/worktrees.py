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

import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

log = logging.getLogger(__name__)

WorktreeKind = Literal["run", "thread"]
WorktreeDisposition = Literal["run_end", "archive", "merge", "forget"]

DEFAULT_MAX_WORKTREES = 16
DEFAULT_MAX_WORKTREE_DISK_MB = 4096

_MANIFEST_FILENAME = ".worktree-manifest.json"
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_THREAD_DISPOSITIONS: frozenset[str] = frozenset({"archive", "merge", "forget"})
_RUN_DISPOSITIONS: frozenset[str] = frozenset({"run_end", "forget"})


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
        res = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=30,
        )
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


def is_linked_worktree_of(source_repo: str | Path, worktree_path: str | Path) -> bool:
    """Return True iff *worktree_path* is a linked worktree belonging to *source_repo*.

    Refuses ``source_repo`` itself, any ancestor of ``source_repo``, any plain
    directory, any full clone (``.git`` directory), and any worktree belonging
    to a different repository.
    """
    try:
        source = Path(source_repo).resolve()
        path = Path(worktree_path).resolve()
    except OSError:
        return False

    if path == source:
        return False
    # Never treat an ancestor of source as removable.
    if path in source.parents:
        return False
    if not is_linked_worktree(path):
        return False

    common_dir = _source_common_git_dir(source)
    if common_dir is None:
        return False

    try:
        first_line = (path / ".git").read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError, UnicodeDecodeError):
        return False
    if not first_line.startswith("gitdir:"):
        return False
    raw_gitdir = first_line[len("gitdir:"):].strip()
    if not raw_gitdir:
        return False
    gitdir_path = Path(raw_gitdir)
    if not gitdir_path.is_absolute():
        gitdir_path = path / gitdir_path
    try:
        resolved_gitdir = gitdir_path.resolve()
    except OSError:
        return False

    worktrees_dir = (common_dir / "worktrees").resolve()
    return worktrees_dir in resolved_gitdir.parents


def _branch_exists(repo: Path, branch_name: str) -> bool:
    res = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.returncode == 0


def _pick_unique_wip_branch(source: Path, preferred: str | None, dirname: str) -> str:
    """Choose a branch name that does not already exist in *source*."""
    candidate = preferred or f"coding/wip-{dirname}"
    if not _branch_exists(source, candidate):
        return candidate
    for _ in range(16):
        alt = f"coding/wip-{dirname}-{uuid4().hex[:6]}"
        if not _branch_exists(source, alt):
            return alt
    return f"coding/wip-{dirname}-{uuid4().hex}"


def _head_reachable_from_any_branch(source: Path, head_sha: str) -> bool:
    """Return True when at least one local branch contains *head_sha*."""
    res = subprocess.run(
        ["git", "-C", str(source), "branch", "--contains", head_sha],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return bool(res.stdout.strip())


def remove_run_worktree(
    source_repo: str | Path,
    worktree_path: str | Path,
    *,
    branch: str | None = None,
) -> tuple[bool, str | None]:
    """Remove a linked worktree after guaranteeing no work can be lost.

    Returns ``(removed, wip_branch)`` and never raises.

    - If *worktree_path* is already absent, prunes stale worktree entries in
      *source_repo* and returns ``(True, None)``.
    - If *worktree_path* is not a verified linked worktree of *source_repo*
      (including *source_repo* itself or a stray directory), refuses removal and
      returns ``(False, None)``.
    - If ``git status`` fails (non-zero exit), fails closed and returns
      ``(False, None)``.
    - If the tree is dirty, commits all tracked and untracked changes as a WIP
      commit (``--no-verify``, ``commit.gpgsign=false``) on the current branch
      or a new preservation branch, then re-checks ``git status
      --ignore-submodules=none``. If anything remains dirty (e.g. a dirty
      submodule), leaves the worktree in place and returns ``(False, wip_branch)``.
    - If the tree is clean on a detached HEAD whose commit is not reachable from
      any local branch, creates a preservation branch at HEAD first so detached
      commits are never orphaned.
    """
    try:
        source = Path(source_repo).resolve()
        path = Path(worktree_path).resolve()
    except OSError:
        log.warning("worktree path resolution failed for %s", worktree_path, exc_info=True)
        return False, None

    if not path.exists():
        try:
            subprocess.run(
                ["git", "-C", str(source), "worktree", "prune"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except Exception:
            log.debug("best-effort worktree prune failed for %s", source, exc_info=True)
        return True, None

    if not is_linked_worktree_of(source, path):
        log.warning(
            "refusing to remove %s: not a verified linked worktree of %s",
            path,
            source,
        )
        return False, None

    wip_branch: str | None = None
    try:
        status = subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--ignore-submodules=none",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if status.returncode != 0:
            log.warning(
                "git status failed (exit %s) in %s — leaving worktree in place: %s",
                status.returncode,
                path,
                (status.stderr or "").strip()[:300],
            )
            return False, None

        head = subprocess.run(
            ["git", "-C", str(path), "symbolic-ref", "--quiet", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        on_branch = head.stdout.strip() if head.returncode == 0 else ""

        if status.stdout.strip():
            # Dirty working tree: preserve on the current branch or a new branch.
            if on_branch:
                wip_branch = on_branch
            else:
                wip_branch = _pick_unique_wip_branch(source, branch, path.name)
                subprocess.run(
                    ["git", "-C", str(path), "checkout", "-q", "-b", wip_branch],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
            subprocess.run(
                ["git", "-C", str(path), "add", "-A"],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            # Only commit if staging actually produced index changes; otherwise
            # the post-commit status check below catches unstageable dirty state
            # (for example, uncommitted edits inside a submodule).
            staged = subprocess.run(
                ["git", "-C", str(path), "diff", "--cached", "--quiet"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if staged.returncode == 1:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(path),
                        "-c",
                        "user.name=prometheus-coding",
                        "-c",
                        "user.email=coding@prometheus.invalid",
                        "-c",
                        "commit.gpgsign=false",
                        "commit",
                        "--no-verify",
                        "-q",
                        "-m",
                        "WIP: uncommitted work preserved at run end (worktree cleanup)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
            elif staged.returncode != 0:
                log.warning(
                    "git diff --cached failed (exit %s) in %s — leaving worktree in place",
                    staged.returncode,
                    path,
                )
                return False, None

            # Verify nothing dirty (such as a modified submodule) remains unsaved.
            verify = subprocess.run(
                [
                    "git",
                    "-C",
                    str(path),
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                    "--ignore-submodules=none",
                ],
                capture_output=True,
                text=True,
                timeout=60,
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
            head_rev = subprocess.run(
                ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            head_sha = head_rev.stdout.strip()
            if head_sha and not _head_reachable_from_any_branch(source, head_sha):
                wip_branch = _pick_unique_wip_branch(source, branch, path.name)
                subprocess.run(
                    ["git", "-C", str(source), "branch", wip_branch, head_sha],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
    except Exception:
        log.warning(
            "WIP preservation failed for %s — worktree left in place",
            path,
            exc_info=True,
        )
        return False, None

    try:
        subprocess.run(
            ["git", "-C", str(source), "worktree", "remove", "--force", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        subprocess.run(
            ["git", "-C", str(source), "worktree", "prune"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        log.warning("worktree removal failed for %s", path, exc_info=True)

    if path.exists():
        # Safe backstop: we already verified `path` is a linked worktree of
        # `source` and that all dirty work / detached commits are saved.
        try:
            shutil.rmtree(path)
            subprocess.run(
                ["git", "-C", str(source), "worktree", "prune"],
                capture_output=True,
                text=True,
                timeout=30,
            )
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
            if child.name.startswith("."):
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
        if dest.exists():
            raise ValueError(f"sandbox clone target already exists: {dest}")

        self._check_caps()
        self._base_dir.mkdir(parents=True, exist_ok=True)

        cmd = ["git", "-C", str(self._source), "worktree", "add"]
        if branch:
            cmd.extend(["-b", branch, str(dest)])
        else:
            cmd.extend(["--detach", str(dest)])
        if start_point:
            cmd.append(start_point)

        subprocess.run(cmd, check=True, capture_output=True, text=True)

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
        - Always routes through :func:`remove_run_worktree` so uncommitted work
          and detached commits are preserved before removal.
        """
        records = self._load_manifest()
        target_str = str(path_or_owner)
        try:
            target_resolved = Path(path_or_owner).resolve()
        except OSError:
            target_resolved = None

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
            target_path = Path(path_or_owner)
            effective_branch = branch

        removed, wip_branch = remove_run_worktree(
            self._source,
            target_path,
            branch=effective_branch,
        )
        if removed and matched is not None:
            remaining = [r for r in records if r.path != matched.path]
            self._save_manifest(remaining)
        return removed, wip_branch

    def reconcile_orphans(self) -> list[str]:
        """Prune stale git worktree metadata and drop manifest entries whose dirs are gone.

        Never deletes existing directories on disk; returns the list of dropped
        missing paths.
        """
        try:
            subprocess.run(
                ["git", "-C", str(self._source), "worktree", "prune"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except Exception:
            log.debug("worktree prune failed during reconcile", exc_info=True)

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
