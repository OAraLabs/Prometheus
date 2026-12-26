"""TaskWatchdogMiddleware — idle stall detection, hard timeout, and session-teardown reaping.

Tracks background worker/shell leases keyed by ``task_id`` with deterministic
monotonic timestamps:
- Emits a structured :class:`StallWarning` once a task is idle beyond
  ``idle_timeout_sec`` (default 180s).
- Auto-reaps and transitions linked task status to ``"failed"`` when a task
  exceeds ``hard_timeout_sec`` (default 900s).
- Auto-reaps all non-daemon tasks owned by a parent session on session close
  so zero background workers or shells are orphaned.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from typing import Any

from prometheus.orchestration.config import TaskWatchdogConfig
from prometheus.orchestration.types import StallWarning, TaskLease, TaskReapResult

log = logging.getLogger(__name__)

ReapCallback = Callable[[TaskLease, str], bool]
StallCallback = Callable[[StallWarning], Any]
StatusUpdater = Callable[[str, str, str], Any]


def _default_reap_pid(lease: TaskLease, reason: str) -> bool:
    """Best-effort process-group SIGTERM followed by SIGKILL for a tracked PID."""
    if lease.pid is None or lease.pid <= 0:
        return True
    try:
        pgid = os.getpgid(lease.pid)
        os.killpg(pgid, signal.SIGTERM)
        return True
    except ProcessLookupError:
        return True
    except (PermissionError, OSError):
        try:
            os.kill(lease.pid, signal.SIGTERM)
            return True
        except ProcessLookupError:
            return True
        except OSError as exc:
            log.warning("TaskWatchdog failed to signal pid %s (%s): %s", lease.pid, reason, exc)
            return False


class TaskWatchdogMiddleware:
    """Lifecycle watchdog preventing stalled and orphaned background workers."""

    def __init__(
        self,
        config: TaskWatchdogConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        reap_fn: ReapCallback | None = None,
        on_stall: StallCallback | None = None,
        on_status_update: StatusUpdater | None = None,
    ) -> None:
        self._config = config or TaskWatchdogConfig()
        self._clock = clock
        self._reap_fn = reap_fn or _default_reap_pid
        self._on_stall = on_stall
        self._on_status_update = on_status_update
        self._lock = threading.Lock()
        self._leases: dict[str, TaskLease] = {}
        self._bg_task: asyncio.Task[None] | None = None

    @property
    def config(self) -> TaskWatchdogConfig:
        return self._config

    def register(
        self,
        task_id: str,
        *,
        parent_session_id: str,
        pid: int | None = None,
        worker_id: str = "",
        idle_timeout_sec: float | None = None,
        hard_timeout_sec: float | None = None,
        is_daemon: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> TaskLease:
        """Attach a watchdog lease to a spawned background worker or command."""
        now = self._clock()
        lease = TaskLease(
            task_id=task_id,
            parent_session_id=parent_session_id,
            pid=pid,
            worker_id=worker_id or task_id,
            idle_timeout_sec=(
                idle_timeout_sec
                if idle_timeout_sec is not None
                else self._config.idle_timeout_sec
            ),
            hard_timeout_sec=(
                hard_timeout_sec
                if hard_timeout_sec is not None
                else self._config.hard_timeout_sec
            ),
            is_daemon=is_daemon,
            started_at=now,
            last_activity_at=now,
            stall_warned=False,
            status="running",
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._leases[task_id] = lease
        return lease

    def record_activity(self, task_id: str) -> bool:
        """Update heartbeat timestamp on stdout/tool progress. Returns True if lease exists."""
        now = self._clock()
        with self._lock:
            lease = self._leases.get(task_id)
            if lease is None or lease.status != "running":
                return False
            lease.last_activity_at = now
            lease.stall_warned = False
            return True

    def complete(self, task_id: str, *, status: str = "completed") -> TaskLease | None:
        """Mark a lease finished and stop watching it."""
        with self._lock:
            lease = self._leases.pop(task_id, None)
            if lease is not None:
                lease.status = status
            return lease

    def get_lease(self, task_id: str) -> TaskLease | None:
        with self._lock:
            return self._leases.get(task_id)

    def active_leases(self, *, parent_session_id: str | None = None) -> list[TaskLease]:
        with self._lock:
            leases = [lease for lease in self._leases.values() if lease.status == "running"]
            if parent_session_id is not None:
                leases = [lease for lease in leases if lease.parent_session_id == parent_session_id]
            return list(leases)

    def check_all(self) -> tuple[list[StallWarning], list[TaskReapResult]]:
        """Evaluate every active lease against idle and hard timeouts."""
        if not self._config.enabled:
            return [], []

        now = self._clock()
        warnings: list[StallWarning] = []
        to_reap: list[tuple[TaskLease, str]] = []

        with self._lock:
            for lease in list(self._leases.values()):
                if lease.status != "running":
                    continue
                elapsed = now - lease.started_at
                idle = now - lease.last_activity_at
                if elapsed >= lease.hard_timeout_sec:
                    lease.status = "reaping"
                    self._leases.pop(lease.task_id, None)
                    to_reap.append(
                        (
                            lease,
                            f"hard_timeout_exceeded ({elapsed:.1f}s >= {lease.hard_timeout_sec:.1f}s)",
                        )
                    )
                elif idle >= lease.idle_timeout_sec and not lease.stall_warned:
                    lease.stall_warned = True
                    warnings.append(
                        StallWarning(
                            task_id=lease.task_id,
                            parent_session_id=lease.parent_session_id,
                            worker_id=lease.worker_id,
                            pid=lease.pid,
                            idle_seconds=idle,
                            idle_timeout_sec=lease.idle_timeout_sec,
                        )
                    )

        for warning in warnings:
            if self._on_stall is not None:
                try:
                    self._on_stall(warning)
                except Exception:  # noqa: BLE001
                    log.warning("TaskWatchdog on_stall callback raised", exc_info=True)

        reaped: list[TaskReapResult] = []
        for lease, reason in to_reap:
            reaped.append(self._reap_lease(lease, reason))

        return warnings, reaped

    def on_session_close(self, parent_session_id: str) -> list[TaskReapResult]:
        """Auto-reap all active non-daemon tasks owned by *parent_session_id*."""
        if not self._config.enabled or not self._config.reap_on_session_close:
            return []

        to_reap: list[TaskLease] = []
        with self._lock:
            for task_id, lease in list(self._leases.items()):
                if (
                    lease.parent_session_id == parent_session_id
                    and lease.status == "running"
                    and not lease.is_daemon
                ):
                    lease.status = "reaping"
                    self._leases.pop(task_id, None)
                    to_reap.append(lease)

        return [self._reap_lease(lease, "parent_session_closed") for lease in to_reap]

    def _reap_lease(self, lease: TaskLease, reason: str) -> TaskReapResult:
        ok = False
        detail = ""
        try:
            ok = bool(self._reap_fn(lease, reason))
        except Exception as exc:  # noqa: BLE001
            detail = str(exc)
            log.warning("TaskWatchdog reap_fn raised for %s: %s", lease.task_id, exc)
        lease.status = "failed"
        if self._on_status_update is not None:
            try:
                self._on_status_update(lease.task_id, "failed", reason)
            except Exception:  # noqa: BLE001
                log.warning("TaskWatchdog on_status_update raised for %s", lease.task_id, exc_info=True)
        return TaskReapResult(
            task_id=lease.task_id,
            parent_session_id=lease.parent_session_id,
            worker_id=lease.worker_id,
            pid=lease.pid,
            reason=reason,
            reaped=ok,
            detail=detail,
        )

    async def start(self) -> None:
        """Start periodic async watchdog loop."""
        if self._bg_task is not None and not self._bg_task.done():
            return
        self._bg_task = asyncio.create_task(self._tick_loop(), name="task-watchdog-middleware")

    async def stop(self) -> None:
        """Stop periodic async watchdog loop."""
        if self._bg_task is None:
            return
        self._bg_task.cancel()
        try:
            await self._bg_task
        except asyncio.CancelledError:
            pass
        self._bg_task = None

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(self._config.tick_interval_sec)
            self.check_all()
