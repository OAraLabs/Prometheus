"""Daemon-side roadmap digest & mission policy pin store (outside git repos).

Stores a canonical SHA-256 digest of ``roadmap.json`` (covering every item's
``id``, ``title``, ``depends_on``, and verbatim ``acceptance`` command +
``expected_exit_code``), alongside the owner-declared ``allowed_acp_agents``
allowlist and ``project_id`` (for folder-bound external egress verification),
inside the daemon's own data directory (``<data_dir>/blackboard_pins.json``).

Because the pin lives outside the git object store, a tampered board ref or
modified ``roadmap.json`` is detected before any run, merge, or post-merge
acceptance command executes (fail closed: refuse + escalate).
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus.blackboard.board import _DEFAULT_BOARD_REF, BlackboardError, read_board_file


class RoadmapPinError(BlackboardError):
    """Raised when a mission's roadmap pin is missing, corrupt, or mismatched."""


def compute_roadmap_digest(roadmap_json_text: str) -> str:
    """Compute a canonical SHA-256 hex digest over ``roadmap.json``."""
    if not isinstance(roadmap_json_text, str) or not roadmap_json_text.strip():
        raise RoadmapPinError("roadmap.json is empty")
    try:
        parsed = json.loads(roadmap_json_text)
    except json.JSONDecodeError as exc:
        raise RoadmapPinError(f"roadmap.json is invalid JSON: {exc}") from exc
    if not isinstance(parsed, (dict, list)):
        raise RoadmapPinError("roadmap.json root must be a JSON object or list")
    canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True, slots=True)
class MissionPin:
    """Owner-pinned mission invariants stored in the daemon's data directory."""

    mission_id: str
    repo: str
    roadmap_sha256: str
    allowed_acp_agents: tuple[str, ...] = ()
    project_id: str | None = None
    pinned_by: str = "owner"
    pinned_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "repo": self.repo,
            "roadmap_sha256": self.roadmap_sha256,
            "allowed_acp_agents": list(self.allowed_acp_agents),
            "project_id": self.project_id,
            "pinned_by": self.pinned_by,
            "pinned_at": self.pinned_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MissionPin:
        mission_id = raw.get("mission_id")
        repo = raw.get("repo")
        digest = raw.get("roadmap_sha256")
        if (
            not isinstance(mission_id, str)
            or not mission_id.strip()
            or not isinstance(repo, str)
            or not repo.strip()
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise RoadmapPinError("corrupt mission pin entry in blackboard_pins.json")
        raw_agents = raw.get("allowed_acp_agents") or []
        if not isinstance(raw_agents, list) or not all(isinstance(a, str) for a in raw_agents):
            raise RoadmapPinError("corrupt allowed_acp_agents in blackboard_pins.json")
        raw_proj = raw.get("project_id")
        if raw_proj is not None and not isinstance(raw_proj, str):
            raise RoadmapPinError("corrupt project_id in blackboard_pins.json")
        return cls(
            mission_id=mission_id.strip(),
            repo=repo.strip(),
            roadmap_sha256=digest.lower(),
            allowed_acp_agents=tuple(a.strip().lower() for a in raw_agents if a.strip()),
            project_id=raw_proj.strip() if isinstance(raw_proj, str) and raw_proj.strip() else None,
            pinned_by=str(raw.get("pinned_by") or "owner"),
            pinned_at=float(raw.get("pinned_at") or 0.0),
        )


class MissionPinStore:
    """Atomic, flock-serialized 0600 store for mission roadmap pins & policy."""

    def __init__(self, store_path: str | Path) -> None:
        self._path = Path(store_path)
        self._thread_lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    @staticmethod
    def _pin_key(repo: str | Path, mission_id: str) -> str:
        resolved = str(Path(repo).expanduser().resolve())
        repo_hash = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
        return f"{repo_hash}:{mission_id.strip()}"

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self._path.with_name(f".{self._path.name}.lock")
        with self._thread_lock:
            with lock_path.open("a+b") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RoadmapPinError(
                f"corrupt roadmap pin store at {self._path}: refusing to proceed"
            ) from exc
        if not isinstance(raw, dict):
            raise RoadmapPinError(f"corrupt roadmap pin store at {self._path}: expected JSON object")
        for k, v in raw.items():
            if not isinstance(k, str) or not isinstance(v, dict):
                raise RoadmapPinError(f"corrupt entry {k!r} in roadmap pin store {self._path}")
        return raw

    def _save(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            os.replace(tmp, self._path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def save_pin(
        self,
        repo: str | Path,
        mission_id: str,
        *,
        roadmap_json: str,
        allowed_acp_agents: Sequence[str] = (),
        project_id: str | None = None,
        pinned_by: str = "owner",
    ) -> MissionPin:
        resolved_repo = str(Path(repo).expanduser().resolve())
        digest = compute_roadmap_digest(roadmap_json)
        dedup_agents: list[str] = []
        for a in allowed_acp_agents:
            clean = a.strip().lower()
            if clean and clean not in dedup_agents:
                dedup_agents.append(clean)
        clean_proj = project_id.strip() if isinstance(project_id, str) and project_id.strip() else None
        pin = MissionPin(
            mission_id=mission_id.strip(),
            repo=resolved_repo,
            roadmap_sha256=digest,
            allowed_acp_agents=tuple(dedup_agents),
            project_id=clean_proj,
            pinned_by=pinned_by,
            pinned_at=time.time(),
        )
        key = self._pin_key(resolved_repo, mission_id)
        with self._lock():
            data = self._load()
            data[key] = pin.to_dict()
            self._save(data)
        return pin

    def get_pin(self, repo: str | Path, mission_id: str) -> MissionPin | None:
        key = self._pin_key(repo, mission_id)
        with self._lock():
            data = self._load()
            entry = data.get(key)
        if entry is None:
            return None
        return MissionPin.from_dict(entry)

    def verify_roadmap(
        self,
        repo: str | Path,
        mission_id: str,
        *,
        board_ref: str = _DEFAULT_BOARD_REF,
    ) -> tuple[bool, MissionPin | None, str]:
        """Verify ``roadmap.json`` on ``refs/blackboard/<mission>`` matches the daemon-side pin.

        Returns ``(ok, pin, detail)``. Never raises on mismatch; fails closed on missing/corrupt pin.
        """
        try:
            pin = self.get_pin(repo, mission_id)
        except RoadmapPinError as exc:
            return False, None, str(exc)
        if pin is None:
            return (
                False,
                None,
                f"no daemon-side roadmap pin stored for mission {mission_id!r} (refusing unpinned mission)",
            )
        raw_json = read_board_file(
            repo,
            mission_id=mission_id,
            rel_path="roadmap.json",
            board_ref=board_ref,
        )
        if raw_json is None:
            return False, pin, f"roadmap.json missing on board ref for mission {mission_id!r}"
        try:
            actual = compute_roadmap_digest(raw_json)
        except RoadmapPinError as exc:
            return False, pin, str(exc)
        if not hmac.compare_digest(actual, pin.roadmap_sha256):
            return (
                False,
                pin,
                f"roadmap.json digest mismatch for mission {mission_id!r} "
                f"(expected {pin.roadmap_sha256[:12]}..., actual {actual[:12]}...)",
            )
        return True, pin, ""


__all__ = [
    "MissionPin",
    "MissionPinStore",
    "RoadmapPinError",
    "compute_roadmap_digest",
]
