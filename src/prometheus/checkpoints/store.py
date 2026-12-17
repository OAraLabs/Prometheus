"""Per-turn file checkpoints — the undo an agent that edits your files needs.

Item 4 of the 2026-09-01 roadmap. Everything that looked like this before
said, in its own docstring, that it was not: the file-mutation verifier
holds size/mtime/mode and no content ("detection, never containment"),
the divergence CheckpointStore snapshots messages and is forensic by
design, and BackupVault snapshots Prometheus's own tree. Nothing held the
bytes a turn overwrote.

This store does, for sessions that have a workspace (item W):

* **When**: once per turn, at turn start, before any tool runs — "restore
  the files to before this message". Bash writes are covered because the
  whole workspace is captured, not the paths a tool declared; the bwrap
  write floor is what makes the workspace the complete write domain.
* **What**: every regular file under the workspace, skipping the usual
  generated trees (``.git``, ``node_modules``, ``.venv``, …) and files over
  ``max_file_bytes``. Skipped files are RECORDED per checkpoint, so a
  restore can say "not restored: too large" instead of pretending.
* **How**: content-addressed blobs (sha256) under the store root, so an
  unchanged file costs one hash per turn and no bytes; a SQLite manifest
  keyed by checkpoint id. Caps (``max_files``, ``max_total_bytes``) refuse
  to checkpoint a workspace that is too big — logged at ERROR, the turn
  proceeds, and the list shows the gap rather than a checkpoint that lies.
* **Restore**: writes changed/missing files back from their blobs, deletes
  files created since the checkpoint (under the workspace, outside skip
  dirs), reports every path per category. ``dry_run`` reports without
  touching anything. Naming the checkpoint twice is the confirmation.
* **What a restore trusts**: nothing in the manifest. The daemon runs it
  unconfined, so a manifest that named a path would otherwise be a write
  anywhere the daemon can write. The caller names the workspace (the
  session's own binding) and a checkpoint recorded for another is refused;
  a manifest that names ``..`` or an absolute path is refused whole; every
  path is walked from that workspace one component at a time without
  following a symlink, so a link planted since cannot leave it; and nothing that is Prometheus's own state is written or
  deleted, wherever the workspace is (``checker.own_state_entries``).
* **Retention**: the newest ``keep_per_session`` per session; blobs no
  checkpoint references are garbage-collected on prune.

Deliberately NOT here: sessions without a workspace. The daemon's own cwd
is the deploy clone, and checkpointing it on every turn of every session
would be the wrong domain and the wrong cost. Point a conversation at a
directory (``/workspace``), and its turns become undoable.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import stat
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

log = logging.getLogger(__name__)

DEFAULT_SKIP_DIRS: tuple[str, ...] = (
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".tox",
    ".prometheus",
)
DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "max_file_bytes": 2_000_000,
    "max_total_bytes": 200_000_000,
    "max_files": 5000,
    "keep_per_session": 20,
    "skip_dirs": list(DEFAULT_SKIP_DIRS),
}


def resolve_checkpoints_config(config: dict | None) -> dict[str, Any]:
    """The ``checkpoints:`` section with every key present. Absent keys take
    the shipped default; ``enabled`` absent means ON — undo is not a feature
    a fresh install should have to discover.

    Each read carries its fallback as a LITERAL equal to the template value
    (tests/test_config_defaults_equality pins the two), so a default change
    is a diff on both sides or a red test, never a silent drift.
    """
    raw = (config or {}).get("checkpoints") or {}
    skip = raw.get("skip_dirs", [".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
                                 ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".tox",
                                 ".prometheus"])
    return {
        "enabled": bool(raw.get("enabled", True)),
        "max_file_bytes": int(raw.get("max_file_bytes", 2000000)),
        "max_total_bytes": int(raw.get("max_total_bytes", 200000000)),
        "max_files": int(raw.get("max_files", 5000)),
        "keep_per_session": int(raw.get("keep_per_session", 20)),
        "skip_dirs": [str(d) for d in skip] if isinstance(skip, list) else list(DEFAULT_SKIP_DIRS),
    }


@dataclass
class CheckpointRecord:
    id: str
    session_id: str
    workspace: str
    label: str
    created_at: float
    files: int
    bytes: int
    skipped: int
    files_detail: list[dict[str, Any]] = field(default_factory=list)
    skipped_detail: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id, "session_id": self.session_id, "workspace": self.workspace,
            "label": self.label, "created_at": self.created_at,
            "files": self.files, "bytes": self.bytes, "skipped": self.skipped,
        }


class CheckpointRefused(RuntimeError):
    """The workspace could not be checkpointed, or a checkpoint not restored; the message says why."""


class _Escapes(ValueError):
    """A recorded path that does not stay inside the workspace."""


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW


def _parts(rel: str) -> list[str]:
    """*rel* as path components, or _Escapes: it must be relative, name a file, and never climb."""
    if not rel or "\x00" in rel or os.path.isabs(rel):
        raise _Escapes("not a relative path")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise _Escapes("a component is empty, '.' or '..'")
    return parts


def _open_parent(ws_fd: int, parts: list[str], *, create: bool) -> int:
    """A descriptor for the directory that holds ``parts[-1]``, walked from the workspace one component at a time
    with O_NOFOLLOW: a symlinked directory anywhere on the way is refused (_Escapes), never followed. With *create*,
    missing directories are made as it goes."""
    fd = os.dup(ws_fd)
    try:
        for name in parts[:-1]:
            try:
                try:
                    nxt = os.open(name, _DIR_FLAGS, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    os.mkdir(name, 0o755, dir_fd=fd)
                    nxt = os.open(name, _DIR_FLAGS, dir_fd=fd)
            except FileNotFoundError:
                raise
            except OSError as exc:
                raise _Escapes(f"{name!r} is a symlink or not a directory ({exc.strerror})") from exc
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


class FileCheckpointStore:
    def __init__(self, root: str | Path, *, config: dict | None = None) -> None:
        self.root = Path(root).expanduser()
        self.blobs = self.root / "blobs"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.cfg = resolve_checkpoints_config({"checkpoints": config} if config else None)
        self._db_path = self.root / "checkpoints.db"
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                id          TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL,
                workspace   TEXT NOT NULL,
                label       TEXT NOT NULL,
                created_at  REAL NOT NULL,
                files       INTEGER NOT NULL,
                bytes       INTEGER NOT NULL,
                skipped     INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_checkpoints_session ON checkpoints(session_id, created_at);
            CREATE TABLE IF NOT EXISTS checkpoint_files (
                checkpoint_id TEXT NOT NULL,
                rel_path      TEXT NOT NULL,
                sha256        TEXT NOT NULL,
                size          INTEGER NOT NULL,
                mtime         REAL NOT NULL,
                mode          INTEGER NOT NULL,
                PRIMARY KEY (checkpoint_id, rel_path)
            );
            CREATE TABLE IF NOT EXISTS checkpoint_skipped (
                checkpoint_id TEXT NOT NULL,
                rel_path      TEXT NOT NULL,
                reason        TEXT NOT NULL,
                PRIMARY KEY (checkpoint_id, rel_path)
            );
        """)
        self._conn.commit()

    # ------------------------------------------------------------------ walk

    def _walk(self, workspace: Path) -> Iterator[tuple[int, str, str, os.stat_result]]:
        """``(dir_fd, name, rel, stat)`` for each regular file under *workspace*, skip dirs left out.

        The walk and every open below go through directory descriptors and never follow a symlink (``os.fwalk``,
        ``O_NOFOLLOW``): this runs unconfined, so a name the turn's shell swapped for a link between listing and
        reading must not make it read, and store, a file outside the workspace."""
        skip = set(self.cfg["skip_dirs"])
        for dirpath, dirnames, filenames, dir_fd in os.fwalk(workspace, follow_symlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in skip)
            for name in sorted(filenames):
                try:
                    st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                yield dir_fd, name, os.path.relpath(os.path.join(dirpath, name), workspace), st

    @staticmethod
    def _open_regular(dir_fd: int, name: str) -> int | None:
        """A read descriptor for *name* if it is still a regular file and not a link, else None."""
        try:
            fd = os.open(name, os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
        except OSError:
            return None
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
        return fd

    @staticmethod
    def _read_fd(fd: int) -> bytes:
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks)

    def _sha256_at(self, dir_fd: int, name: str) -> str | None:
        fd = self._open_regular(dir_fd, name)
        if fd is None:
            return None
        try:
            h = hashlib.sha256()
            while chunk := os.read(fd, 1 << 20):
                h.update(chunk)
            return h.hexdigest()
        finally:
            os.close(fd)

    def _blob_path(self, sha: str) -> Path:
        return self.blobs / sha[:2] / sha

    def _store_blob(self, data: bytes, sha: str) -> None:
        dest = self._blob_path(sha)
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)

    # ---------------------------------------------------------------- create

    def create(self, session_id: str, workspace: str | Path, label: str = "") -> CheckpointRecord:
        """Snapshot *workspace* for *session_id*. Raises CheckpointRefused
        (nothing written) when a cap is exceeded or the directory is gone."""
        ws = Path(workspace).expanduser().resolve()
        if not ws.is_dir():
            raise CheckpointRefused(f"workspace {ws} is not a directory")
        from prometheus.permissions.checker import own_state_entries
        from prometheus.security.path_guard import denying_entry

        own = [*own_state_entries(), str(self.root.resolve())]
        cid = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        max_file = int(self.cfg["max_file_bytes"])
        captured: set[str] = set()
        skipped: list[tuple[str, str]] = []
        total = 0
        # Pass 1: the caps, so a refused checkpoint writes nothing.
        for _dir_fd, _name, rel, st in self._walk(ws):
            if denying_entry(str(ws / rel), own) is not None:
                # Prometheus's own state (a workspace that holds it, with the skip dirs changed): never copied into
                # the store, whose blobs a shell can read.
                skipped.append((rel, "Prometheus's own state, never captured"))
                continue
            if st.st_size > max_file:
                skipped.append((rel, f"larger than max_file_bytes ({st.st_size} > {self.cfg['max_file_bytes']})"))
                continue
            total += st.st_size
            if total > int(self.cfg["max_total_bytes"]):
                raise CheckpointRefused(
                    f"workspace exceeds max_total_bytes ({self.cfg['max_total_bytes']}) — not checkpointed"
                )
            captured.add(rel)
            if len(captured) > int(self.cfg["max_files"]):
                raise CheckpointRefused(
                    f"workspace has more than max_files ({self.cfg['max_files']}) files — not checkpointed"
                )
        # Pass 2: read each file once, from a descriptor that is the regular file the walk found.
        rows = []
        total = 0
        for dir_fd, name, rel, _st in self._walk(ws):
            if rel not in captured:
                continue
            fd = self._open_regular(dir_fd, name)
            if fd is None:
                continue  # gone, or no longer a regular file: a later turn's checkpoint sees it
            try:
                st = os.fstat(fd)
                if st.st_size > max_file:
                    skipped.append((rel, f"larger than max_file_bytes ({st.st_size} > {max_file})"))
                    continue
                data = self._read_fd(fd)
            finally:
                os.close(fd)
            sha = hashlib.sha256(data).hexdigest()
            self._store_blob(data, sha)
            total += len(data)
            rows.append((cid, rel, sha, len(data), st.st_mtime, st.st_mode))
        with self._conn:
            self._conn.execute(
                "INSERT INTO checkpoints (id, session_id, workspace, label, created_at, files, bytes, skipped)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (cid, session_id, str(ws), (label or "")[:200], time.time(), len(rows), total, len(skipped)),
            )
            self._conn.executemany(
                "INSERT INTO checkpoint_files (checkpoint_id, rel_path, sha256, size, mtime, mode) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            self._conn.executemany(
                "INSERT INTO checkpoint_skipped (checkpoint_id, rel_path, reason) VALUES (?, ?, ?)",
                [(cid, rel, why) for rel, why in skipped],
            )
        self.prune(session_id)
        return self.get(cid)  # type: ignore[return-value]

    # ------------------------------------------------------------------ read

    def list(self, session_id: str) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT id, session_id, workspace, label, created_at, files, bytes, skipped FROM checkpoints"
            " WHERE session_id = ? ORDER BY created_at DESC", (session_id,),
        )
        return [
            {"id": r[0], "session_id": r[1], "workspace": r[2], "label": r[3],
             "created_at": r[4], "files": r[5], "bytes": r[6], "skipped": r[7]}
            for r in cur.fetchall()
        ]

    def get(self, cid: str) -> CheckpointRecord | None:
        r = self._conn.execute(
            "SELECT id, session_id, workspace, label, created_at, files, bytes, skipped FROM checkpoints WHERE id = ?",
            (cid,),
        ).fetchone()
        if r is None:
            return None
        files = [
            {"rel_path": f[0], "sha256": f[1], "size": f[2], "mtime": f[3], "mode": f[4]}
            for f in self._conn.execute(
                "SELECT rel_path, sha256, size, mtime, mode FROM checkpoint_files WHERE checkpoint_id = ? ORDER BY rel_path",
                (cid,),
            ).fetchall()
        ]
        skipped = [
            {"rel_path": s[0], "reason": s[1]}
            for s in self._conn.execute(
                "SELECT rel_path, reason FROM checkpoint_skipped WHERE checkpoint_id = ? ORDER BY rel_path", (cid,),
            ).fetchall()
        ]
        return CheckpointRecord(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], files, skipped)

    def diff(self, cid: str) -> dict[str, Any]:
        """The workspace now vs the checkpoint: what a restore would touch."""
        rec = self.get(cid)
        if rec is None:
            raise KeyError(cid)
        ws = Path(rec.workspace)
        if not ws.is_dir():
            return {"workspace_missing": True, "changed": [], "deleted": [], "added": [], "unchanged": 0}
        recorded = {f["rel_path"]: f for f in rec.files_detail}
        skipped = {s["rel_path"] for s in rec.skipped_detail}
        changed, deleted, added = [], [], []
        unchanged = 0
        seen: set[str] = set()
        for dir_fd, name, rel, st in self._walk(ws):
            seen.add(rel)
            meta = recorded.get(rel)
            if meta is None:
                if rel not in skipped:
                    added.append(rel)
            elif st.st_size != meta["size"] or self._sha256_at(dir_fd, name) != meta["sha256"]:
                changed.append(rel)
            else:
                unchanged += 1
        deleted = [rel for rel in recorded if rel not in seen]
        return {"workspace_missing": False, "changed": sorted(changed), "deleted": sorted(deleted),
                "added": sorted(added), "unchanged": unchanged, "uncaptured": sorted(skipped)}

    def _read_blob(self, sha: str) -> bytes | None:
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            return None
        bp = self._blob_path(sha)
        if not bp.is_file() or bp.is_symlink():
            return None
        try:
            return bp.read_bytes()
        except OSError:
            return None

    def _read_live_bytes(self, workspace: Path, rel: str, max_bytes: int) -> tuple[bytes | None, bool]:
        """Read *rel* under *workspace* safely (no symlink escape). Returns (bytes, truncated)."""
        try:
            parts = _parts(rel)
        except _Escapes:
            return None, False
        parent_fd: int | None = None
        ws_fd: int | None = None
        try:
            ws_fd = os.open(workspace, _DIR_FLAGS)
            parent_fd = _open_parent(ws_fd, parts, create=False)
            fd = self._open_regular(parent_fd, parts[-1])
            if fd is None:
                return None, False
            try:
                limit = max(0, int(max_bytes)) + 1
                chunks: list[bytes] = []
                total = 0
                while total < limit:
                    chunk = os.read(fd, min(1 << 20, limit - total))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                data = b"".join(chunks)
                if len(data) > max_bytes:
                    return data[:max_bytes], True
                return data, False
            finally:
                os.close(fd)
        except (OSError, _Escapes):
            return None, False
        finally:
            if parent_fd is not None and parent_fd != ws_fd:
                os.close(parent_fd)
            if ws_fd is not None:
                os.close(ws_fd)

    @staticmethod
    def _is_binary(data: bytes) -> bool:
        return b"\x00" in data[:8192]

    @staticmethod
    def _git_diff_fallback(workspace: Path, *, max_chars: int = 2_000_000) -> str | None:
        """Read-only git diff fallback via the hardened git runner when checkpoint caps skipped files."""
        from prometheus.security.git_hardened import run_hardened_git

        try:
            res = run_hardened_git(
                workspace,
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "HEAD",
                timeout=30,
            )
            if res.returncode == 0:
                out = res.stdout
                if len(out) > max_chars:
                    return out[:max_chars] + "\n... (git diff truncated)\n"
                return out
        except Exception:
            pass
        return None

    def unified_diff(
        self,
        from_cid: str,
        to_cid: str | None = None,
        *,
        max_bytes_per_file: int = 200_000,
        max_total_chars: int = 4_000_000,
        context_lines: int = 3,
    ) -> dict[str, Any]:
        """Compute per-file unified diffs between checkpoint *from_cid* and
        either checkpoint *to_cid* (turn N vs turn N+1) or the live workspace
        tree when *to_cid* is ``None``.

        When the checkpoint hit file/size caps (``skipped > 0``) and *to_cid*
        is ``None``, includes a read-only ``git diff`` fallback and marks
        ``source = "git_diff_fallback"`` so the UI never hides uncaptured edits.
        """
        import difflib

        rec_from = self.get(from_cid)
        if rec_from is None:
            raise KeyError(from_cid)

        rec_to: CheckpointRecord | None = None
        if to_cid is not None:
            rec_to = self.get(to_cid)
            if rec_to is None:
                raise KeyError(to_cid)
            if rec_to.session_id != rec_from.session_id:
                raise CheckpointRefused(
                    f"checkpoint {to_cid!r} does not belong to session {rec_from.session_id!r}"
                )

        from_map = {f["rel_path"]: f for f in rec_from.files_detail}
        uncaptured = sorted({s["rel_path"] for s in rec_from.skipped_detail})

        files_out: list[dict[str, Any]] = []
        ws = Path(rec_from.workspace)

        if rec_to is not None:
            to_map = {f["rel_path"]: f for f in rec_to.files_detail}
            uncaptured = sorted(
                set(uncaptured) | {s["rel_path"] for s in rec_to.skipped_detail}
            )
            all_paths = sorted(set(from_map) | set(to_map))
            total_hunk_chars = 0
            response_truncated = False
            for rel in all_paths:
                a_meta = from_map.get(rel)
                b_meta = to_map.get(rel)
                if a_meta and b_meta and a_meta["sha256"] == b_meta["sha256"]:
                    continue
                if total_hunk_chars >= max_total_chars:
                    response_truncated = True
                    break
                a_bytes = self._read_blob(a_meta["sha256"]) if a_meta else b""
                b_bytes = self._read_blob(b_meta["sha256"]) if b_meta else b""
                if a_bytes is None:
                    a_bytes = b""
                if b_bytes is None:
                    b_bytes = b""
                status = (
                    "added"
                    if a_meta is None
                    else ("deleted" if b_meta is None else "modified")
                )
                entry = self._format_file_diff(
                    rel, status, a_bytes, b_bytes,
                    max_bytes=max_bytes_per_file,
                    context_lines=context_lines,
                    difflib_mod=difflib,
                )
                total_hunk_chars += len(entry["hunks"])
                files_out.append(entry)
            return {
                "from_checkpoint": from_cid,
                "to_checkpoint": to_cid,
                "source": "checkpoints",
                "fallback_reason": "checkpoint_caps_exceeded" if uncaptured else None,
                "truncated": response_truncated,
                "uncaptured": uncaptured,
                "files": files_out,
            }

        # Live workspace diff against rec_from
        if not ws.is_dir():
            return {
                "from_checkpoint": from_cid,
                "to_checkpoint": None,
                "source": "checkpoints",
                "workspace_missing": True,
                "fallback_reason": None,
                "truncated": False,
                "uncaptured": uncaptured,
                "files": [],
            }

        live_diff = self.diff(from_cid)
        changed_set = set(live_diff["changed"])
        added_set = set(live_diff["added"])
        deleted_set = set(live_diff["deleted"])
        total_hunk_chars = 0
        response_truncated = False
        for rel in sorted(changed_set | added_set | deleted_set):
            if total_hunk_chars >= max_total_chars:
                response_truncated = True
                break
            if rel in added_set:
                a_bytes = b""
                b_raw, trunc = self._read_live_bytes(ws, rel, max_bytes_per_file)
                b_bytes = b_raw or b""
                status = "added"
            elif rel in deleted_set:
                a_meta = from_map[rel]
                a_bytes = self._read_blob(a_meta["sha256"]) or b""
                b_bytes = b""
                trunc = False
                status = "deleted"
            else:
                a_meta = from_map[rel]
                a_bytes = self._read_blob(a_meta["sha256"]) or b""
                b_raw, trunc = self._read_live_bytes(ws, rel, max_bytes_per_file)
                b_bytes = b_raw or b""
                status = "modified"
            entry = self._format_file_diff(
                rel, status, a_bytes, b_bytes,
                max_bytes=max_bytes_per_file,
                context_lines=context_lines,
                difflib_mod=difflib,
                already_truncated=trunc,
            )
            total_hunk_chars += len(entry["hunks"])
            files_out.append(entry)

        git_fallback: str | None = None
        source = "checkpoints"
        fallback_reason: str | None = None
        if uncaptured:
            fallback_reason = "checkpoint_caps_exceeded"
            git_fallback = self._git_diff_fallback(ws)
            if git_fallback is not None:
                source = "git_diff_fallback"

        result: dict[str, Any] = {
            "from_checkpoint": from_cid,
            "to_checkpoint": None,
            "source": source,
            "workspace_missing": False,
            "fallback_reason": fallback_reason,
            "truncated": response_truncated,
            "uncaptured": uncaptured,
            "files": files_out,
        }
        if git_fallback is not None:
            result["git_diff"] = git_fallback
        return result

    def _format_file_diff(
        self,
        rel: str,
        status: str,
        a_bytes: bytes,
        b_bytes: bytes,
        *,
        max_bytes: int,
        context_lines: int,
        difflib_mod: Any,
        already_truncated: bool = False,
    ) -> dict[str, Any]:
        truncated = already_truncated
        if len(a_bytes) > max_bytes:
            a_bytes = a_bytes[:max_bytes]
            truncated = True
        if len(b_bytes) > max_bytes:
            b_bytes = b_bytes[:max_bytes]
            truncated = True
        if self._is_binary(a_bytes) or self._is_binary(b_bytes):
            return {
                "path": rel,
                "status": status,
                "binary": True,
                "truncated": truncated,
                "additions": 0,
                "deletions": 0,
                "hunks": "",
            }
        a_lines = a_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        b_lines = b_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
        diff_lines = list(
            difflib_mod.unified_diff(
                a_lines,
                b_lines,
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=context_lines,
            )
        )
        additions = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        deletions = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        return {
            "path": rel,
            "status": status,
            "binary": False,
            "truncated": truncated,
            "additions": additions,
            "deletions": deletions,
            "hunks": "".join(diff_lines),
        }

    # --------------------------------------------------------------- restore

    def _check_workspace(self, rec: CheckpointRecord, workspace: str | Path) -> Path:
        """The workspace a restore may write: the caller's, which must be the one the checkpoint was taken in, and
        must not be (or be inside) Prometheus's own state or this store. CheckpointRefused otherwise."""
        from prometheus.permissions.checker import own_state_entries
        from prometheus.security.path_guard import denying_entry

        ws = Path(workspace).expanduser().resolve()
        if Path(rec.workspace) != ws:
            raise CheckpointRefused(
                f"checkpoint {rec.id} was taken in {rec.workspace}, and this conversation works in {ws}: point the "
                f"conversation back at {rec.workspace} to restore it"
            )
        if not ws.is_dir():
            raise CheckpointRefused(f"workspace {rec.workspace} no longer exists")
        own = denying_entry(str(ws), [*own_state_entries(), str(self.root.resolve())])
        if own is not None:
            raise CheckpointRefused(f"workspace {ws} is Prometheus's own state ({own!r}): a restore never writes there")
        return ws

    def _target_refusal(self, ws: Path, rel: str, own: Sequence[str]) -> str | None:
        """Why *rel* must not be written or deleted, or None. The path is checked as the kernel would resolve it
        (after the walk below has refused symlinks on the way), against Prometheus's own state."""
        from prometheus.security.path_guard import denying_entry

        try:
            _parts(rel)
        except _Escapes as exc:
            return f"refused: the recorded path leaves the workspace ({exc})"
        hit = denying_entry(os.path.realpath(ws / rel), own)
        if hit is not None:
            return f"refused: Prometheus's own state ({hit!r}) is never restored"
        return None

    def _write_back(self, ws_fd: int, rel: str, data: bytes, mode: int) -> None:
        parts = _parts(rel)
        fd = _open_parent(ws_fd, parts, create=True)
        try:
            name = parts[-1]
            tmp = f".{name}.{uuid.uuid4().hex[:8]}.prometheus-restore.tmp"
            # O_EXCL | O_NOFOLLOW: a fresh file, never one a link already names. os.replace swaps the NAME, so a
            # symlink sitting at the target is replaced, not written through.
            out = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600, dir_fd=fd)
            try:
                with os.fdopen(out, "wb", closefd=False) as fh:
                    fh.write(data)
                try:
                    os.fchmod(out, mode & 0o777)  # never setuid, setgid or sticky, whatever was recorded
                except OSError:
                    pass
            finally:
                os.close(out)
            try:
                os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
            except BaseException:
                os.unlink(tmp, dir_fd=fd)
                raise
        finally:
            os.close(fd)

    def _delete(self, ws_fd: int, rel: str) -> None:
        parts = _parts(rel)
        try:
            fd = _open_parent(ws_fd, parts, create=False)
        except FileNotFoundError:
            return
        try:
            os.unlink(parts[-1], dir_fd=fd)
        except FileNotFoundError:
            pass
        finally:
            os.close(fd)

    def restore(self, cid: str, *, workspace: str | Path, dry_run: bool = False) -> dict[str, Any]:
        """Put *workspace* back to the checkpoint. Returns what was (or would
        be) restored, deleted and left alone — every path named.

        *workspace* is the caller's, never the manifest's: the conversation's
        own binding. See "What a restore trusts" above."""
        from prometheus.permissions.checker import restore_refused_entries

        rec = self.get(cid)
        if rec is None:
            raise KeyError(cid)
        ws = self._check_workspace(rec, workspace)
        for f in rec.files_detail:
            try:
                _parts(f["rel_path"])
                if not _SHA256_RE.fullmatch(str(f["sha256"])):
                    raise _Escapes(f"its blob id {str(f['sha256'])[:80]!r} is not a sha256")
            except _Escapes as exc:
                raise CheckpointRefused(
                    f"checkpoint {cid} names {f['rel_path']!r}, which it cannot restore ({exc}): "
                    f"its manifest was not written by this store, and nothing was restored"
                ) from exc
        d = self.diff(cid)
        if d.get("workspace_missing"):
            raise CheckpointRefused(f"workspace {rec.workspace} no longer exists")
        own = [*restore_refused_entries(), str(self.root.resolve())]
        meta = {f["rel_path"]: f for f in rec.files_detail}
        result: dict[str, Any] = {"checkpoint": cid, "dry_run": dry_run,
                                  "restored": [], "deleted": [], "unchanged": d["unchanged"],
                                  "uncaptured": d["uncaptured"], "errors": []}
        ws_fd = os.open(ws, _DIR_FLAGS)
        try:
            for rel in d["changed"] + d["deleted"]:
                m = meta[rel]
                why = self._target_refusal(ws, rel, own)
                if why is not None:
                    result["errors"].append({"path": rel, "error": why})
                    continue
                blob = self._blob_path(m["sha256"])
                if not blob.exists():
                    result["errors"].append({"path": rel, "error": "blob missing from the store"})
                    continue
                if dry_run:
                    result["restored"].append(rel)
                    continue
                try:
                    self._write_back(ws_fd, rel, blob.read_bytes(), m["mode"])
                except _Escapes as exc:
                    result["errors"].append({"path": rel, "error": f"refused: the path leaves the workspace ({exc})"})
                    continue
                except OSError as exc:
                    result["errors"].append({"path": rel, "error": f"not restored: {exc.strerror or exc}"})
                    continue
                result["restored"].append(rel)
            for rel in d["added"]:
                why = self._target_refusal(ws, rel, own)
                if why is not None:
                    result["errors"].append({"path": rel, "error": why})
                    continue
                if not dry_run:
                    try:
                        self._delete(ws_fd, rel)
                    except _Escapes as exc:
                        result["errors"].append({"path": rel,
                                                 "error": f"refused: the path leaves the workspace ({exc})"})
                        continue
                    except OSError as exc:
                        result["errors"].append({"path": rel, "error": f"not deleted: {exc.strerror or exc}"})
                        continue
                result["deleted"].append(rel)
        finally:
            os.close(ws_fd)
        return result

    # ------------------------------------------------------------- retention

    def prune(self, session_id: str) -> int:
        keep = int(self.cfg["keep_per_session"])
        ids = [r[0] for r in self._conn.execute(
            "SELECT id FROM checkpoints WHERE session_id = ? ORDER BY created_at DESC", (session_id,),
        ).fetchall()]
        stale = ids[keep:]
        if not stale:
            return 0
        with self._conn:
            for cid in stale:
                self._conn.execute("DELETE FROM checkpoint_files WHERE checkpoint_id = ?", (cid,))
                self._conn.execute("DELETE FROM checkpoint_skipped WHERE checkpoint_id = ?", (cid,))
                self._conn.execute("DELETE FROM checkpoints WHERE id = ?", (cid,))
        self.gc_blobs()
        return len(stale)

    def gc_blobs(self) -> int:
        live = {r[0] for r in self._conn.execute("SELECT DISTINCT sha256 FROM checkpoint_files").fetchall()}
        removed = 0
        for sub in self.blobs.iterdir() if self.blobs.exists() else []:
            if not sub.is_dir():
                continue
            for blob in sub.iterdir():
                if blob.name not in live and not blob.name.endswith(".tmp"):
                    blob.unlink()
                    removed += 1
        return removed
