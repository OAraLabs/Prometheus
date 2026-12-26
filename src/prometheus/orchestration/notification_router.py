"""ReactiveNotificationRouter — 2s burst coalescing and coordinator exit barrier.

Prevents dropped/stacked task notifications and premature coordinator exits:
- Buffers task completion notifications per parent session and coalesces bursts
  arriving within ``coalesce_window_ms`` (default 2,000 ms) into a single
  structured :class:`BatchCompletionEvent` with a compact summary table.
- Tracks owned non-daemon tasks per parent session; blocks clean coordinator
  exit while any owned non-daemon task is still ``running``, prompting an
  explicit join (``await_tasks``) or cancel (``stop_task``).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from prometheus.orchestration.config import ReactiveNotificationConfig
from prometheus.orchestration.types import (
    BatchCompletionEvent,
    ExitGateDecision,
    TaskCompletionNotification,
)

log = logging.getLogger(__name__)

BatchCallback = Callable[[BatchCompletionEvent], Any]


def _render_summary_table(events: tuple[TaskCompletionNotification, ...]) -> str:
    lines = [
        "| task_id | status | artifact | summary |",
        "|---|---|---|---|",
    ]
    for ev in events:
        artifact = ev.artifact_path or "-"
        summary = " ".join((ev.summary or "").split())[:120].replace("|", "\\|")
        lines.append(f"| {ev.task_id} | {ev.status} | {artifact} | {summary} |")
    return "\n".join(lines)


@dataclass
class _TrackedTask:
    task_id: str
    parent_session_id: str
    is_daemon: bool = False
    status: str = "running"


@dataclass
class _SessionQueue:
    pending: list[TaskCompletionNotification] = field(default_factory=list)
    first_event_at: float | None = None
    timer_handle: asyncio.TimerHandle | None = None


class ReactiveNotificationRouter:
    """Coalesce completion bursts and guard coordinator exit while tasks run."""

    def __init__(
        self,
        config: ReactiveNotificationConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        on_batch: BatchCallback | None = None,
    ) -> None:
        self._config = config or ReactiveNotificationConfig()
        self._clock = clock
        self._on_batch = on_batch
        self._lock = threading.Lock()
        self._tasks: dict[str, _TrackedTask] = {}
        self._queues: dict[str, _SessionQueue] = {}
        self._delivered: list[BatchCompletionEvent] = []

    @property
    def config(self) -> ReactiveNotificationConfig:
        return self._config

    @property
    def delivered_batches(self) -> list[BatchCompletionEvent]:
        with self._lock:
            return list(self._delivered)

    def register_task(
        self,
        task_id: str,
        *,
        parent_session_id: str,
        is_daemon: bool = False,
    ) -> None:
        """Register an owned background task for coordinator exit gating."""
        with self._lock:
            self._tasks[task_id] = _TrackedTask(
                task_id=task_id,
                parent_session_id=parent_session_id or "__default__",
                is_daemon=is_daemon,
                status="running",
            )

    def mark_task_stopped(self, task_id: str, *, status: str = "cancelled") -> None:
        """Transition a tracked task out of running state (without emitting a completion)."""
        with self._lock:
            t = self._tasks.get(task_id)
            if t is not None:
                t.status = status

    def running_tasks(self, parent_session_id: str, *, include_daemons: bool = False) -> list[str]:
        """Return IDs of running tasks owned by *parent_session_id*."""
        sess = parent_session_id or "__default__"
        with self._lock:
            return [
                t.task_id
                for t in self._tasks.values()
                if t.parent_session_id == sess
                and t.status == "running"
                and (include_daemons or not t.is_daemon)
            ]

    def record_completion(
        self,
        *,
        task_id: str,
        parent_session_id: str,
        status: str,
        summary: str = "",
        artifact_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        schedule_async_flush: bool = False,
    ) -> TaskCompletionNotification:
        """Queue a task completion notification into the session's coalesce window."""
        sess = parent_session_id or "__default__"
        now = self._clock()
        notif = TaskCompletionNotification(
            task_id=task_id,
            parent_session_id=sess,
            status=status,
            summary=summary,
            artifact_path=artifact_path,
            timestamp=now,
            metadata=dict(metadata or {}),
        )
        should_schedule = False
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id].status = status
            q = self._queues.setdefault(sess, _SessionQueue())
            if q.first_event_at is None:
                q.first_event_at = now
                should_schedule = schedule_async_flush
            q.pending.append(notif)

        if should_schedule and self._config.enabled:
            self._schedule_timer(sess)

        return notif

    def _schedule_timer(self, session_id: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay_s = self._config.coalesce_window_ms / 1000.0
        handle = loop.call_later(delay_s, lambda: self.flush_session(session_id))
        with self._lock:
            q = self._queues.get(session_id)
            if q is not None:
                q.timer_handle = handle

    def flush_ready(self) -> list[BatchCompletionEvent]:
        """Flush every session whose coalesce window has elapsed."""
        now = self._clock()
        window_s = self._config.coalesce_window_ms / 1000.0
        ready_sessions: list[str] = []
        with self._lock:
            for sess, q in self._queues.items():
                if q.pending and q.first_event_at is not None:
                    if not self._config.enabled or (now - q.first_event_at) >= window_s:
                        ready_sessions.append(sess)
        batches: list[BatchCompletionEvent] = []
        for sess in ready_sessions:
            batch = self.flush_session(sess)
            if batch is not None:
                batches.append(batch)
        return batches

    def flush_session(self, parent_session_id: str) -> BatchCompletionEvent | None:
        """Immediately flush all queued notifications for *parent_session_id*."""
        sess = parent_session_id or "__default__"
        with self._lock:
            q = self._queues.get(sess)
            if q is None or not q.pending:
                return None
            events = tuple(q.pending)
            q.pending.clear()
            q.first_event_at = None
            if q.timer_handle is not None:
                q.timer_handle.cancel()
                q.timer_handle = None

        batch = BatchCompletionEvent(
            parent_session_id=sess,
            events=events,
            summary_table=_render_summary_table(events),
            window_ms=self._config.coalesce_window_ms,
            coalesced=len(events) >= 2,
        )
        with self._lock:
            self._delivered.append(batch)

        if self._on_batch is not None:
            try:
                res = self._on_batch(batch)
                if asyncio.iscoroutine(res):
                    try:
                        asyncio.get_running_loop().create_task(res)
                    except RuntimeError:
                        pass
            except Exception:  # noqa: BLE001
                log.warning("ReactiveNotificationRouter on_batch callback raised", exc_info=True)
        return batch

    def check_coordinator_exit(self, parent_session_id: str) -> ExitGateDecision:
        """Block coordinator wrap-up while any owned non-daemon task is still running."""
        if not self._config.enabled or not self._config.block_exit_while_tasks_running:
            return ExitGateDecision(allowed=True)

        running = tuple(self.running_tasks(parent_session_id, include_daemons=False))
        if not running:
            return ExitGateDecision(allowed=True)

        listed = ", ".join(running)
        return ExitGateDecision(
            allowed=False,
            running_task_ids=running,
            prompt=(
                f"Cannot exit coordinator cleanly while {len(running)} owned background "
                f"task(s) are still running: {listed}. "
                "Await their completion (await_tasks) or explicitly cancel them (stop_task) before wrapping up."
            ),
        )
