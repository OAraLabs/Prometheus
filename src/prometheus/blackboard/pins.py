"""Daemon-side roadmap & mission constitution digest pin store (outside git repos).

Stores canonical SHA-256 digests of BOTH:
- ``roadmap.json`` (covering every item's ``id``, ``title``, ``depends_on``, and
  verbatim ``acceptance`` command + ``expected_exit_code``), AND
- ``mission.md`` (the immutable mission constitution injected verbatim into every
  worker's Task MD),

alongside the owner-declared ``allowed_acp_agents`` allowlist and ``project_id``
(for folder-bound external egress verification), inside the daemon's own data
directory (``<data_dir>/blackboard_pins.json``).

Because the pin lives outside the git object store, a tampered board ref or
modified ``roadmap.json`` / ``mission.md`` is detected before any run, merge,
task composition, or post-merge acceptance command executes (fail closed:
refuse + escalate).
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus.blackboard.board import _DEFAULT_BOARD_REF, BlackboardError
from prometheus.coding.acceptance import (
    AcceptanceError,
    board_ref_for,
    run_hardened_git,
    validate_confined_git_repo,
    validate_mission_id,
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


class RoadmapPinError(BlackboardError):
    """Raised when a mission's roadmap or mission constitution pin is missing, corrupt, or mismatched."""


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


def compute_mission_digest(mission_md_text: str) -> str:
    """Compute a SHA-256 hex digest over ``mission.md`` (normalized trailing newline)."""
    if not isinstance(mission_md_text, str) or not mission_md_text.strip():
        raise RoadmapPinError("mission.md is empty")
    normalized = mission_md_text.rstrip() + "\n"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _validate_hex64(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise RoadmapPinError(f"corrupt {label} in blackboard_pins.json")
    clean = value.strip().lower()
    if not _HEX64_RE.fullmatch(clean):
        raise RoadmapPinError(f"corrupt {label} in blackboard_pins.json")
    return clean


def _read_blob_at_commit(repo: Path, commit_sha: str, rel_path: str) -> str | None:
    proc = run_hardened_git(repo, "show", f"{commit_sha}:{rel_path}")
    if proc.returncode != 0:
        return None
    return proc.stdout


@dataclass(frozen=True, slots=True)
class MissionPin:
    """Owner-pinned mission invariants stored in the daemon's data directory."""

    mission_id: str
    repo: str
    roadmap_sha256: str
    mission_md_sha256: str
    allowed_acp_agents: tuple[str, ...] = ()
    project_id: str | None = None
    allow_network: bool = False
    pinned_by: str = "owner"
    pinned_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "repo": self.repo,
            "roadmap_sha256": self.roadmap_sha256,
            "mission_md_sha256": self.mission_md_sha256,
            "allowed_acp_agents": list(self.allowed_acp_agents),
            "project_id": self.project_id,
            "allow_network": self.allow_network,
            "pinned_by": self.pinned_by,
            "pinned_at": self.pinned_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MissionPin:
        mission_id = raw.get("mission_id")
        repo = raw.get("repo")
        if (
            not isinstance(mission_id, str)
            or not mission_id.strip()
            or not isinstance(repo, str)
            or not repo.strip()
        ):
            raise RoadmapPinError("corrupt mission pin entry in blackboard_pins.json")
        roadmap_sha = _validate_hex64(raw.get("roadmap_sha256"), "roadmap_sha256")
        mission_sha = _validate_hex64(raw.get("mission_md_sha256"), "mission_md_sha256")
        raw_agents = raw.get("allowed_acp_agents") or []
        if not isinstance(raw_agents, list) or not all(isinstance(a, str) for a in raw_agents):
            raise RoadmapPinError("corrupt allowed_acp_agents in blackboard_pins.json")
        raw_proj = raw.get("project_id")
        if raw_proj is not None and not isinstance(raw_proj, str):
            raise RoadmapPinError("corrupt project_id in blackboard_pins.json")
        raw_net = raw.get("allow_network", False)
        if not isinstance(raw_net, bool):
            raise RoadmapPinError("corrupt allow_network in blackboard_pins.json")
        return cls(
            mission_id=mission_id.strip(),
            repo=repo.strip(),
            roadmap_sha256=roadmap_sha,
            mission_md_sha256=mission_sha,
            allowed_acp_agents=tuple(a.strip().lower() for a in raw_agents if a.strip()),
            project_id=raw_proj.strip() if isinstance(raw_proj, str) and raw_proj.strip() else None,
            allow_network=raw_net,
            pinned_by=str(raw.get("pinned_by") or "owner"),
            pinned_at=float(raw.get("pinned_at") or 0.0),
        )


class MissionPinStore:
    """Atomic, flock-serialized 0600 store for mission roadmap & constitution pins."""

    def __init__(self, store_path: str | Path) -> None:
        self._path = Path(store_path)
        self._thread_lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    @staticmethod
    def _pin_key(repo: str | Path, mission_id: str) -> str:
        resolved = str(Path(repo).expanduser().resolve())
        if sys.platform == "darwin":
            resolved = resolved.casefold()
        repo_hash = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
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
        roadmap_json: str | None = None,
        roadmap_sha256: str | None = None,
        mission_md: str | None = None,
        mission_md_sha256: str | None = None,
        allowed_acp_agents: Sequence[str] = (),
        project_id: str | None = None,
        allow_network: bool = False,
        pinned_by: str = "owner",
    ) -> MissionPin:
        resolved_repo = str(Path(repo).expanduser().resolve())
        if roadmap_sha256 is not None:
            r_digest = _validate_hex64(roadmap_sha256, "roadmap_sha256")
        elif roadmap_json is not None:
            r_digest = compute_roadmap_digest(roadmap_json)
        else:
            raise RoadmapPinError("roadmap_json or roadmap_sha256 is required to save mission pin")

        if mission_md_sha256 is not None:
            m_digest = _validate_hex64(mission_md_sha256, "mission_md_sha256")
        elif mission_md is not None:
            m_digest = compute_mission_digest(mission_md)
        else:
            raise RoadmapPinError("mission_md or mission_md_sha256 is required to save mission pin")

        dedup_agents: list[str] = []
        for a in allowed_acp_agents:
            clean = a.strip().lower()
            if clean and clean not in dedup_agents:
                dedup_agents.append(clean)
        clean_proj = project_id.strip() if isinstance(project_id, str) and project_id.strip() else None
        clean_mid = mission_id.strip()
        pin = MissionPin(
            mission_id=clean_mid,
            repo=resolved_repo,
            roadmap_sha256=r_digest,
            mission_md_sha256=m_digest,
            allowed_acp_agents=tuple(dedup_agents),
            project_id=clean_proj,
            allow_network=bool(allow_network),
            pinned_by=pinned_by,
            pinned_at=time.time(),
        )
        key = self._pin_key(resolved_repo, clean_mid)
        with self._lock():
            data = self._load()
            data[key] = pin.to_dict()
            self._save(data)
        return pin

    def get_pin(self, repo: str | Path, mission_id: str) -> MissionPin | None:
        clean_mid = mission_id.strip()
        key = self._pin_key(repo, clean_mid)
        with self._lock():
            data = self._load()
            entry = data.get(key)
        if entry is None:
            return None
        pin = MissionPin.from_dict(entry)
        if pin.mission_id != clean_mid:
            raise RoadmapPinError(
                f"corrupt mission pin key mismatch for {clean_mid!r} (stored {pin.mission_id!r})"
            )
        return pin

    def verify_roadmap(
        self,
        repo: str | Path,
        mission_id: str,
        *,
        board_ref: str = _DEFAULT_BOARD_REF,
    ) -> tuple[bool, MissionPin | None, str]:
        """Verify BOTH ``roadmap.json`` and ``mission.md`` at one board commit match the daemon-side pin.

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
        try:
            clean_repo = validate_confined_git_repo(repo)
            clean_mission = validate_mission_id(mission_id)
            ref = board_ref_for(board_ref, clean_mission)
            tip_proc = run_hardened_git(
                clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref
            )
        except AcceptanceError as exc:
            return False, pin, str(exc)

        commit_sha = tip_proc.stdout.strip()
        if tip_proc.returncode != 0 or not _HEX40_RE.fullmatch(commit_sha):
            return False, pin, f"mission board ref not found: {ref}"

        # Read BOTH files from the exact same immutable commit SHA (eliminates cross-file TOCTOU).
        raw_json = _read_blob_at_commit(clean_repo, commit_sha, "roadmap.json")
        if raw_json is None:
            return False, pin, f"roadmap.json missing on board ref for mission {clean_mission!r}"
        try:
            actual_roadmap = compute_roadmap_digest(raw_json)
        except RoadmapPinError as exc:
            return False, pin, str(exc)
        if not hmac.compare_digest(actual_roadmap, pin.roadmap_sha256):
            return (
                False,
                pin,
                f"roadmap.json digest mismatch for mission {clean_mission!r} "
                f"(expected {pin.roadmap_sha256[:12]}..., actual {actual_roadmap[:12]}...)",
            )

        raw_mission_md = _read_blob_at_commit(clean_repo, commit_sha, "mission.md")
        if raw_mission_md is None:
            return False, pin, f"mission.md missing on board ref for mission {clean_mission!r}"
        try:
            actual_mission = compute_mission_digest(raw_mission_md)
        except RoadmapPinError as exc:
            return False, pin, str(exc)
        if not hmac.compare_digest(actual_mission, pin.mission_md_sha256):
            return (
                False,
                pin,
                f"mission.md constitution digest mismatch for mission {clean_mission!r} "
                f"(expected {pin.mission_md_sha256[:12]}..., actual {actual_mission[:12]}...)",
            )

        return True, pin, ""


__all__ = [
    "MissionPin",
    "MissionPinStore",
    "RoadmapPinError",
    "compute_mission_digest",
    "compute_roadmap_digest",
]
