"""ResourceLeaseRegistry — isolated ephemeral port blocks and advisory branch/PR locks.

Eliminates cross-session port and branch/PR contention across parallel workers:
- Assigns each worker an isolated ephemeral port block:
  ``PROM_PORT_BASE = port_base_start + worker_slot * port_stride``
  (default ``20000 + slot * 10``, reserving ``[20000..20009]``, ``[20010..20019]``, ...).
- Acquires atomic file-backed advisory locks (``O_CREAT | O_EXCL``) for owned
  branches, PR numbers, or release identifiers so concurrent workers fail fast
  instead of colliding.
- Releases port slots and advisory lock files cleanly on worker or session exit.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prometheus.orchestration.config import ResourceLeaseConfig
from prometheus.orchestration.types import ResourceLease

_LOCK_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _lock_filename(resource: str) -> str:
    slug = _LOCK_SLUG_RE.sub("_", resource.strip().lower()).strip("._")
    return f"{slug[:96] or 'resource'}.lock"


class ResourceLeaseRegistry:
    """Manages ephemeral port ranges and atomic advisory branch/PR locks."""

    def __init__(
        self,
        config: ResourceLeaseConfig | None = None,
        *,
        workspace_root: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config or ResourceLeaseConfig()
        self._workspace_root = workspace_root
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, ResourceLease] = {}
        self._used_slots: set[int] = set()
        self._lock_files: dict[str, list[Path]] = {}

    @property
    def config(self) -> ResourceLeaseConfig:
        return self._config

    def _lock_dir(self) -> Path:
        root = self._workspace_root or Path.cwd()
        d = (root / self._config.lock_dir_rel).resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def acquire(
        self,
        *,
        worker_id: str,
        parent_session_id: str,
        locks: tuple[str, ...] = (),
        worktree_path: str | None = None,
    ) -> ResourceLease | None:
        """Acquire a port block and all requested advisory locks atomically.

        Returns ``None`` if no port slot is free or any requested advisory lock
        is already held by another worker (rolling back partial locks).
        """
        if not self._config.enabled:
            return ResourceLease(
                worker_id=worker_id,
                parent_session_id=parent_session_id,
                worker_slot=0,
                port_base=self._config.port_base_start,
                port_stride=self._config.port_stride,
                locks=(),
                worktree_path=worktree_path,
            )

        clean_locks = tuple(dict.fromkeys(r.strip() for r in locks if r and r.strip()))

        with self._lock:
            if worker_id in self._leases:
                return self._leases[worker_id]

            slot = self._allocate_slot_locked()
            if slot is None:
                return None

            created_paths: list[Path] = []
            try:
                if clean_locks:
                    ldir = self._lock_dir()
                    for resource in clean_locks:
                        fpath = ldir / _lock_filename(resource)
                        payload = json.dumps(
                            {
                                "resource": resource,
                                "worker_id": worker_id,
                                "parent_session_id": parent_session_id,
                                "acquired_at": self._clock(),
                            },
                            sort_keys=True,
                        )
                        fd = os.open(
                            str(fpath),
                            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                            0o600,
                        )
                        try:
                            os.write(fd, payload.encode("utf-8"))
                        finally:
                            os.close(fd)
                        created_paths.append(fpath)
            except FileExistsError:
                # Contention: roll back every lock created in this attempt and free slot.
                for p in created_paths:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._used_slots.discard(slot)
                return None

            port_base = self._config.port_base_start + slot * self._config.port_stride
            lease = ResourceLease(
                worker_id=worker_id,
                parent_session_id=parent_session_id,
                worker_slot=slot,
                port_base=port_base,
                port_stride=self._config.port_stride,
                locks=clean_locks,
                worktree_path=worktree_path,
            )
            self._leases[worker_id] = lease
            self._lock_files[worker_id] = created_paths
            return lease

    def get_lease(self, worker_id: str) -> ResourceLease | None:
        with self._lock:
            return self._leases.get(worker_id)

    def inspect_lock(self, resource: str) -> dict[str, Any] | None:
        """Read lock metadata for *resource*, or return None if unlocked."""
        fpath = self._lock_dir() / _lock_filename(resource)
        if not fpath.is_file():
            return None
        try:
            return json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"resource": resource, "corrupt": True}

    def release(self, worker_id: str) -> bool:
        """Release the port slot and all advisory locks owned by *worker_id*."""
        with self._lock:
            lease = self._leases.pop(worker_id, None)
            paths = self._lock_files.pop(worker_id, [])
            if lease is None:
                return False
            self._used_slots.discard(lease.worker_slot)

        for p in paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        return True

    def release_session(self, parent_session_id: str) -> list[str]:
        """Release all leases belonging to *parent_session_id*."""
        with self._lock:
            targets = [
                wid
                for wid, lease in self._leases.items()
                if lease.parent_session_id == parent_session_id
            ]
        for wid in targets:
            self.release(wid)
        return targets

    def active_leases(self) -> list[ResourceLease]:
        with self._lock:
            return list(self._leases.values())

    def _allocate_slot_locked(self) -> int | None:
        for slot in range(self._config.max_slots):
            if slot not in self._used_slots:
                self._used_slots.add(slot)
                return slot
        return None
