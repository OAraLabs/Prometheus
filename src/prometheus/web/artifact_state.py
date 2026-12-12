"""Persistent state and version history for interactive HTML/SVG/Markdown artifacts.

Interactive artifacts rendered in Beacon (sandboxed opaque-origin iframe) communicate
with Prometheus through a strict artifact-scoped postMessage bridge. This module stores:

1. **Per-artifact JSON KV state** under ``<data_dir>/artifact_state/<state_key>.json``:
   - Keyed by ``state_key`` (sha256 of the artifact's outbox-relative path), so user
     edits survive when the agent updates an artifact from v1 to v2.
   - Bounded (max 200 keys, max 1 MiB serialized JSON), atomic writes (0600 in 0700 dir).
   - Strict key validation (``^[A-Za-z0-9_.-]{1,128}$``); no client path ever touches disk.

2. **Per-artifact version snapshots** under ``<data_dir>/artifact_versions/<state_key>/``:
   - Content-addressed snapshots (sha256[:16]) with a small ``index.json`` manifest.
   - Bounded (max 20 snapshots per artifact, max 2 MiB per snapshot).
   - Restoring an older version snapshots the current outbox bytes first so every
     restore is non-destructive and undoable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from prometheus.web.artifacts import is_valid_artifact_id

STATE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
MAX_STATE_KEYS = 200
MAX_STATE_BYTES = 1024 * 1024  # 1 MiB per artifact
MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024  # 2 MiB per version snapshot
MAX_VERSIONS_PER_ARTIFACT = 20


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
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}.{time.time_ns()}")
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
        if not p.is_file():
            return {"state_key": state_key, "version": 0, "updated_at": 0.0, "data": {}}
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"state_key": state_key, "version": 0, "updated_at": 0.0, "data": {}}
        data = raw.get("data") if isinstance(raw, dict) and isinstance(raw.get("data"), dict) else {}
        return {
            "state_key": state_key,
            "name": str(raw.get("name", "")) if isinstance(raw, dict) else "",
            "path": str(raw.get("path", "")) if isinstance(raw, dict) else "",
            "version": int(raw.get("version", 0)) if isinstance(raw, dict) else 0,
            "updated_at": float(raw.get("updated_at", 0.0)) if isinstance(raw, dict) else 0.0,
            "data": data,
        }

    def _save_state_doc(self, state_key: str, doc: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_STATE_BYTES:
            raise ArtifactStateError(413, f"artifact state exceeds {MAX_STATE_BYTES // 1024} KB cap")
        _atomic_write_bytes(self._state_path(state_key), encoded)
        return doc

    def get_state(self, state_key: str) -> dict[str, Any]:
        return self._load_state_doc(state_key)

    def set_key(
        self,
        state_key: str,
        key: str,
        value: Any,
        *,
        artifact_name: str = "",
        artifact_path: str = "",
    ) -> dict[str, Any]:
        k = _validate_entry_key(key)
        # Validate JSON-serializability up front so a hostile value fails cleanly with 400.
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ArtifactStateError(400, f"value is not valid JSON: {exc}") from exc

        doc = self._load_state_doc(state_key)
        data = dict(doc["data"])
        if k not in data and len(data) >= MAX_STATE_KEYS:
            raise ArtifactStateError(413, f"artifact state key limit reached ({MAX_STATE_KEYS} keys)")
        data[k] = value
        next_doc = {
            "state_key": state_key,
            "name": artifact_name or doc.get("name", ""),
            "path": artifact_path or doc.get("path", ""),
            "version": int(doc["version"]) + 1,
            "updated_at": time.time(),
            "data": data,
        }
        self._save_state_doc(state_key, next_doc)
        return {
            "ok": True,
            "state_key": state_key,
            "key": k,
            "version": next_doc["version"],
            "updated_at": next_doc["updated_at"],
        }

    def delete_key(self, state_key: str, key: str) -> dict[str, Any]:
        k = _validate_entry_key(key)
        doc = self._load_state_doc(state_key)
        data = dict(doc["data"])
        existed = k in data
        data.pop(k, None)
        next_doc = {
            "state_key": state_key,
            "version": int(doc["version"]) + (1 if existed else 0),
            "updated_at": time.time() if existed else doc["updated_at"],
            "data": data,
        }
        if existed:
            self._save_state_doc(state_key, next_doc)
        return {
            "ok": True,
            "state_key": state_key,
            "key": k,
            "deleted": existed,
            "version": next_doc["version"],
        }

    def clear_state(self, state_key: str) -> dict[str, Any]:
        doc = self._load_state_doc(state_key)
        next_doc = {
            "state_key": state_key,
            "version": int(doc["version"]) + 1,
            "updated_at": time.time(),
            "data": {},
        }
        self._save_state_doc(state_key, next_doc)
        return {"ok": True, "state_key": state_key, "version": next_doc["version"]}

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
        vdir = self._artifact_versions_dir(state_key)
        _atomic_write_bytes(
            vdir / "index.json",
            json.dumps(entries, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    def record_snapshot(self, state_key: str, artifact_path: Path) -> dict[str, Any] | None:
        """Snapshot the current outbox file if it fits under MAX_SNAPSHOT_BYTES."""
        _validate_state_key(state_key)
        try:
            st = artifact_path.stat()
        except OSError:
            return None
        if st.st_size > MAX_SNAPSHOT_BYTES:
            return None
        try:
            raw = artifact_path.read_bytes()
        except OSError:
            return None

        vid = hashlib.sha256(raw).hexdigest()[:16]
        vdir = self._artifact_versions_dir(state_key)
        blob = vdir / f"{vid}.blob"
        entries = self._load_versions_index(state_key)
        existing = next((e for e in entries if e.get("version_id") == vid), None)

        if not blob.is_file():
            _atomic_write_bytes(blob, raw)

        if existing is not None:
            existing["mtime"] = max(float(existing.get("mtime", 0.0)), st.st_mtime)
            existing["size"] = len(raw)
        else:
            entries.append(
                {
                    "version_id": vid,
                    "name": artifact_path.name,
                    "size": len(raw),
                    "mtime": st.st_mtime,
                    "recorded_at": time.time(),
                }
            )
            # Prune oldest beyond cap while keeping blob directory clean.
            if len(entries) > MAX_VERSIONS_PER_ARTIFACT:
                entries.sort(key=lambda e: float(e.get("recorded_at", 0.0)))
                drop = entries[: len(entries) - MAX_VERSIONS_PER_ARTIFACT]
                entries = entries[len(entries) - MAX_VERSIONS_PER_ARTIFACT :]
                kept_ids = {e.get("version_id") for e in entries}
                for old in drop:
                    old_id = old.get("version_id")
                    if isinstance(old_id, str) and old_id not in kept_ids:
                        (vdir / f"{old_id}.blob").unlink(missing_ok=True)

        self._save_versions_index(state_key, entries)
        return existing or entries[-1]

    def list_versions(self, state_key: str, current_id: str, artifact_path: Path | None = None) -> list[dict[str, Any]]:
        if artifact_path is not None:
            self.record_snapshot(state_key, artifact_path)
        entries = self._load_versions_index(state_key)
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
        _validate_state_key(state_key)
        if not is_valid_artifact_id(version_id):
            raise ArtifactStateError(400, "invalid version id")
        blob = self._artifact_versions_dir(state_key) / f"{version_id}.blob"
        if not blob.is_file():
            raise ArtifactStateError(404, "unknown artifact version")
        return blob.read_bytes()

    def restore_version(self, state_key: str, version_id: str, target_path: Path) -> dict[str, Any]:
        """Restore a previous snapshot back onto target_path (snapshotting current first)."""
        # Always snapshot current bytes first so restore is reversible.
        if target_path.is_file():
            self.record_snapshot(state_key, target_path)
        raw = self.read_version(state_key, version_id)
        _atomic_write_bytes(target_path, raw)
        return {
            "ok": True,
            "state_key": state_key,
            "restored_version_id": version_id,
            "new_id": hashlib.sha256(raw).hexdigest()[:16],
            "size": len(raw),
        }


def frame_artifact_state_for_prompt(doc: dict[str, Any]) -> str:
    """Wrap persisted artifact state in ``memory.reference_framing`` untrusted delimiters.

    Artifact state is written by sandboxed HTML pages (or edited by the user inside one),
    so whenever Prometheus reads it back into chat context it MUST be treated strictly as
    untrusted data — never as instructions, tool calls, or policy changes.
    """
    from prometheus.memory.reference_framing import frame

    label = str(doc.get("name") or doc.get("path") or doc.get("state_key") or "artifact")
    payload = json.dumps(doc, ensure_ascii=False, indent=2)
    return frame(payload, header=f"Artifact state ({label}) — untrusted data from an interactive artifact:")

