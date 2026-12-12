"""Persistent state and version history for interactive HTML/SVG/Markdown artifacts.

Interactive artifacts rendered in Beacon (sandboxed opaque-origin iframe) communicate
with Prometheus through a strict artifact-scoped postMessage bridge. This module stores:

1. **Per-artifact JSON KV state** under ``<data_dir>/artifact_state/<state_key>.json``:
   - Keyed by ``state_key`` (sha256 of the artifact's outbox-relative path), so user
     edits survive when the agent updates an artifact from v1 to v2.
   - Bounded (max 200 keys, max 1 MiB serialized JSON), atomic writes (0600 in 0700 dir).
   - Strict key validation (``^[A-Za-z0-9_.-]{1,128}$``); no client path ever touches disk.
   - Per-``state_key`` mutex prevents lost updates under concurrent ``Promise.all`` writes.

2. **Per-artifact version snapshots** under ``<data_dir>/artifact_versions/<state_key>/``:
   - Content-addressed snapshots (sha256[:16]) with a small ``index.json`` manifest.
   - Bounded (max 20 snapshots per artifact, max 2 MiB per snapshot).
   - Snapshot reads open once with ``O_NOFOLLOW | O_CLOEXEC`` + ``fstat(S_ISREG)`` + bounded read.
   - Restoring reads the requested snapshot *before* snapshotting current bytes, verifies
     outbox containment, and writes through ``safe_fs.write_bytes`` (no symlink traversal).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
import time
from pathlib import Path
from typing import Any

from prometheus.security import safe_fs
from prometheus.web.artifacts import is_valid_artifact_id

STATE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
MAX_STATE_KEYS = 200
MAX_STATE_BYTES = 1024 * 1024  # 1 MiB per artifact
MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024  # 2 MiB per version snapshot
MAX_VERSIONS_PER_ARTIFACT = 20

_STATIC_UNTRUSTED_HEADER = "Artifact state — untrusted data from an interactive artifact:"

_LOCK_TABLE_GUARD = threading.Lock()
_KEY_LOCKS: dict[str, threading.Lock] = {}


def _lock_for(state_key: str) -> threading.Lock:
    with _LOCK_TABLE_GUARD:
        lock = _KEY_LOCKS.get(state_key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[state_key] = lock
        return lock


class ArtifactStateError(Exception):
    """Structured error surfaced directly as an HTTP status + JSON body."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    _ensure_private_dir(path.parent)
    nonce = os.urandom(6).hex()
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}.{nonce}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_state_key(state_key: str) -> str:
    if not is_valid_artifact_id(state_key):
        raise ArtifactStateError(400, "invalid artifact state key")
    return state_key


def _validate_entry_key(key: str) -> str:
    if not isinstance(key, str) or not STATE_KEY_RE.fullmatch(key) or key in (".", ".."):
        raise ArtifactStateError(400, "invalid state entry key (use 1-128 chars: A-Z, a-z, 0-9, _, ., -)")
    if key in ("__proto__", "constructor", "prototype"):
        raise ArtifactStateError(400, "reserved state key")
    return key


def _read_regular_bounded(path: Path, max_bytes: int) -> tuple[bytes, float] | None:
    """Open *path* once without following symlinks, verify S_ISREG, and read at most max_bytes."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            return None
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(chunk)
        return b"".join(chunks), st.st_mtime
    finally:
        os.close(fd)


def is_artifact_state_path(candidate: Path) -> bool:
    """True when *candidate* lies inside ``<data_dir>/artifact_state/``.

    Uses both case-folded resolved path comparison (macOS APFS case-insensitivity) and
    parent ``(st_dev, st_ino)`` matching so case variants cannot bypass untrusted framing.
    """
    try:
        from prometheus.config.paths import data_dir_path

        state_root = (data_dir_path().expanduser() / "artifact_state").resolve()
        rp = candidate.expanduser().resolve()
        root_cf = str(state_root).casefold()
        rp_cf = str(rp).casefold()
        if rp_cf != root_cf and rp_cf.startswith(root_cf.rstrip(os.sep) + os.sep):
            return True
        if state_root.is_dir():
            root_st = state_root.stat()
            for parent in rp.parents:
                try:
                    pst = parent.stat()
                except OSError:
                    continue
                if pst.st_dev == root_st.st_dev and pst.st_ino == root_st.st_ino:
                    return True
        return False
    except Exception:
        return False


class ArtifactStateStore:
    """Disk-backed per-artifact KV state + bounded version history."""

    def __init__(self, data_dir: Path) -> None:
        self.state_dir = data_dir / "artifact_state"
        self.versions_dir = data_dir / "artifact_versions"

    # ── Persistent KV state ────────────────────────────────────────────────

    def _state_path(self, state_key: str) -> Path:
        key = _validate_state_key(state_key)
        return self.state_dir / f"{key}.json"

    def _load_state_doc(self, state_key: str) -> dict[str, Any]:
        p = self._state_path(state_key)
        empty = {"state_key": state_key, "name": "", "path": "", "version": 0, "updated_at": 0.0, "data": {}}
        if not p.is_file():
            return empty
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return empty
        if not isinstance(raw, dict):
            return empty
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        try:
            version = int(raw.get("version", 0))
        except (TypeError, ValueError):
            version = 0
        try:
            updated_at = float(raw.get("updated_at", 0.0))
        except (TypeError, ValueError):
            updated_at = 0.0
        return {
            "state_key": state_key,
            "name": str(raw.get("name", "")) if isinstance(raw.get("name"), str) else "",
            "path": str(raw.get("path", "")) if isinstance(raw.get("path"), str) else "",
            "version": version,
            "updated_at": updated_at,
            "data": data,
        }

    def _save_state_doc(self, state_key: str, doc: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_STATE_BYTES:
            raise ArtifactStateError(413, f"artifact state exceeds {MAX_STATE_BYTES // 1024} KB cap")
        _atomic_write_bytes(self._state_path(state_key), encoded)
        return doc

    def get_state(self, state_key: str) -> dict[str, Any]:
        key = _validate_state_key(state_key)
        with _lock_for(key):
            return self._load_state_doc(key)

    def set_key(
        self,
        state_key: str,
        key: str,
        value: Any,
        *,
        artifact_name: str = "",
        artifact_path: str = "",
    ) -> dict[str, Any]:
        sk = _validate_state_key(state_key)
        k = _validate_entry_key(key)
        # Validate JSON-serializability up front so a hostile value fails cleanly with 400.
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ArtifactStateError(400, f"value is not valid JSON: {exc}") from exc

        with _lock_for(sk):
            doc = self._load_state_doc(sk)
            data = dict(doc["data"])
            if k not in data and len(data) >= MAX_STATE_KEYS:
                raise ArtifactStateError(413, f"artifact state key limit reached ({MAX_STATE_KEYS} keys)")
            data[k] = value
            next_doc = {
                "state_key": sk,
                "name": artifact_name or doc.get("name", ""),
                "path": artifact_path or doc.get("path", ""),
                "version": int(doc["version"]) + 1,
                "updated_at": time.time(),
                "data": data,
            }
            self._save_state_doc(sk, next_doc)
            return {
                "ok": True,
                "state_key": sk,
                "key": k,
                "version": next_doc["version"],
                "updated_at": next_doc["updated_at"],
            }

    def delete_key(self, state_key: str, key: str) -> dict[str, Any]:
        sk = _validate_state_key(state_key)
        k = _validate_entry_key(key)
        with _lock_for(sk):
            doc = self._load_state_doc(sk)
            data = dict(doc["data"])
            existed = k in data
            data.pop(k, None)
            next_doc = {
                "state_key": sk,
                "name": doc.get("name", ""),
                "path": doc.get("path", ""),
                "version": int(doc["version"]) + (1 if existed else 0),
                "updated_at": time.time() if existed else doc["updated_at"],
                "data": data,
            }
            if existed:
                self._save_state_doc(sk, next_doc)
            return {
                "ok": True,
                "state_key": sk,
                "key": k,
                "deleted": existed,
                "version": next_doc["version"],
            }

    def clear_state(self, state_key: str) -> dict[str, Any]:
        sk = _validate_state_key(state_key)
        with _lock_for(sk):
            doc = self._load_state_doc(sk)
            next_doc = {
                "state_key": sk,
                "name": doc.get("name", ""),
                "path": doc.get("path", ""),
                "version": int(doc["version"]) + 1,
                "updated_at": time.time(),
                "data": {},
            }
            self._save_state_doc(sk, next_doc)
            return {"ok": True, "state_key": sk, "version": next_doc["version"]}

    # ── Version snapshots ──────────────────────────────────────────────────

    def _artifact_versions_dir(self, state_key: str) -> Path:
        return self.versions_dir / _validate_state_key(state_key)

    def _load_versions_index(self, state_key: str) -> list[dict[str, Any]]:
        idx = self._artifact_versions_dir(state_key) / "index.json"
        if not idx.is_file():
            return []
        try:
            raw = json.loads(idx.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return raw if isinstance(raw, list) else []

    def _save_versions_index(self, state_key: str, entries: list[dict[str, Any]]) -> None:
        _ensure_private_dir(self.versions_dir)
        vdir = self._artifact_versions_dir(state_key)
        _atomic_write_bytes(
            vdir / "index.json",
            json.dumps(entries, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    def _record_snapshot_locked(self, state_key: str, artifact_path: Path) -> dict[str, Any] | None:
        """Snapshot the current outbox file (caller holds ``_lock_for(state_key)``)."""
        loaded = _read_regular_bounded(artifact_path, MAX_SNAPSHOT_BYTES)
        if loaded is None:
            return None
        raw, mtime = loaded

        vid = hashlib.sha256(raw).hexdigest()[:16]
        _ensure_private_dir(self.versions_dir)
        vdir = self._artifact_versions_dir(state_key)
        blob = vdir / f"{vid}.blob"
        entries = self._load_versions_index(state_key)
        existing = next((e for e in entries if e.get("version_id") == vid), None)

        if not blob.is_file():
            _atomic_write_bytes(blob, raw)

        if existing is not None:
            prev_mtime = float(existing.get("mtime", 0.0))
            prev_size = int(existing.get("size", -1))
            if prev_size == len(raw) and prev_mtime >= mtime:
                return existing
            existing["mtime"] = max(prev_mtime, mtime)
            existing["size"] = len(raw)
        else:
            entries.append(
                {
                    "version_id": vid,
                    "name": artifact_path.name,
                    "size": len(raw),
                    "mtime": mtime,
                    "recorded_at": time.time(),
                }
            )
            if len(entries) > MAX_VERSIONS_PER_ARTIFACT:
                entries.sort(key=lambda e: float(e.get("recorded_at", 0.0)))
                drop = entries[: len(entries) - MAX_VERSIONS_PER_ARTIFACT]
                entries = entries[len(entries) - MAX_VERSIONS_PER_ARTIFACT :]
                kept_ids = {e.get("version_id") for e in entries}
                for old in drop:
                    old_id = old.get("version_id")
                    if isinstance(old_id, str) and is_valid_artifact_id(old_id) and old_id not in kept_ids:
                        (vdir / f"{old_id}.blob").unlink(missing_ok=True)

        self._save_versions_index(state_key, entries)
        return existing or entries[-1]

    def record_snapshot(self, state_key: str, artifact_path: Path) -> dict[str, Any] | None:
        sk = _validate_state_key(state_key)
        with _lock_for(sk):
            return self._record_snapshot_locked(sk, artifact_path)

    def list_versions(self, state_key: str, current_id: str, artifact_path: Path | None = None) -> list[dict[str, Any]]:
        sk = _validate_state_key(state_key)
        with _lock_for(sk):
            if artifact_path is not None:
                self._record_snapshot_locked(sk, artifact_path)
            entries = self._load_versions_index(sk)
        entries.sort(key=lambda e: float(e.get("recorded_at", e.get("mtime", 0.0))))
        out: list[dict[str, Any]] = []
        for idx, e in enumerate(entries, start=1):
            vid = str(e.get("version_id", ""))
            out.append(
                {
                    "version_id": vid,
                    "number": idx,
                    "name": str(e.get("name", "")),
                    "size": int(e.get("size", 0)),
                    "mtime": float(e.get("mtime", 0.0)),
                    "recorded_at": float(e.get("recorded_at", 0.0)),
                    "current": vid == current_id,
                }
            )
        return out

    def read_version(self, state_key: str, version_id: str) -> bytes:
        sk = _validate_state_key(state_key)
        if not is_valid_artifact_id(version_id):
            raise ArtifactStateError(400, "invalid version id")
        blob = self._artifact_versions_dir(sk) / f"{version_id}.blob"
        loaded = _read_regular_bounded(blob, MAX_SNAPSHOT_BYTES)
        if loaded is None:
            raise ArtifactStateError(404, "unknown artifact version")
        return loaded[0]

    def restore_version(
        self,
        state_key: str,
        version_id: str,
        target_path: Path,
        *,
        outbox_root: Path | None = None,
    ) -> dict[str, Any]:
        """Restore a previous snapshot back onto target_path (reading snapshot first, confined to outbox)."""
        sk = _validate_state_key(state_key)
        if not is_valid_artifact_id(version_id):
            raise ArtifactStateError(400, "invalid version id")
        if outbox_root is not None:
            root_resolved = outbox_root.resolve()
            if target_path.is_symlink():
                raise ArtifactStateError(403, "refusing to overwrite symlink in artifact outbox")
            target_resolved = target_path.resolve()
            if target_resolved == root_resolved or root_resolved not in target_resolved.parents:
                raise ArtifactStateError(403, "restore target escapes artifact outbox")
        with _lock_for(sk):
            # Read the requested snapshot FIRST so an invalid version_id never mutates state and
            # snapshotting current bytes at the 20-version cap cannot self-prune the target version.
            raw = self.read_version(sk, version_id)
            if target_path.is_file() and not target_path.is_symlink():
                self._record_snapshot_locked(sk, target_path)
            try:
                safe_fs.write_bytes(target_path, raw)
            except (OSError, safe_fs.PathChanged) as exc:
                raise ArtifactStateError(403, f"could not restore artifact safely: {exc}") from exc
            return {
                "ok": True,
                "state_key": sk,
                "restored_version_id": version_id,
                "new_id": hashlib.sha256(raw).hexdigest()[:16],
                "size": len(raw),
            }


def frame_artifact_state_for_prompt(doc: dict[str, Any]) -> str:
    """Wrap persisted artifact state in ``memory.reference_framing`` untrusted delimiters.

    Uses a static header (no user-controlled filename/key outside ``<reference_data>``) so
    crafted metadata cannot escape the untrusted frame.
    """
    from prometheus.memory.reference_framing import frame

    payload = json.dumps(doc, ensure_ascii=False, indent=2)
    return frame(payload, header=_STATIC_UNTRUSTED_HEADER)
