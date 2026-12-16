"""Background task manager (managed-tasks sprint).

Owns the full lifecycle of background tasks across three detection modes:

- ``local_bash`` / ``local_agent`` — subprocess; completion via ``proc.wait()``.
- ``file_watch`` — a watchdog observer; completion on first matching file.
- ``poll`` — exponential-backoff predicate; fallback detector only.

On top of the original in-memory manager this adds, all backward-compatibly
(every new dependency is optional and defaults off):

- SecurityGate vetting at launch (origin="system", like cron) — closes the
  unvetted-bash gap and covers restart resume.
- A durable :class:`~prometheus.tasks.store.TaskStore` so ``running`` tasks can
  be resumed (file_watch/poll) or reaped (process) across a daemon restart.
- ``task_completed`` / ``task_failed`` SignalBus emission on resolution, so the
  completion handler (re-engagement) fires event-driven. Notification stays in
  the heartbeat.
- ``timeout_seconds`` enforcement on every mode.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import json
import logging
import os
import secrets
import shlex
import signal
import sys
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from prometheus.config.paths import get_tasks_dir
from prometheus.tasks.types import (
    TERMINAL_STATUSES,
    OnComplete,
    TaskRecord,
    TaskStatus,
    TaskType,
)
from prometheus.tasks.watchers import poll_until, watch_for_file
from prometheus.utils.child_python import prometheus_argv

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from prometheus.tasks.store import TaskStore

log = logging.getLogger(__name__)


def _why_process_ended(task: TaskRecord, return_code: int | None, *, timed_out: bool) -> str:
    """How a worker's process ended, in the words a person reads on a withdrawn approval."""
    if timed_out:
        return "its time limit ran out"
    if task.status == "killed" or (return_code is not None and return_code < 0):
        return "it was stopped"
    if return_code == 0:
        return "it finished"
    return f"it exited with code {return_code}"


def _signal_process_group(process: asyncio.subprocess.Process, sig: int) -> None:
    """Send ``sig`` to the task shell's whole process group (it + its children).

    Tasks are launched with ``start_new_session=True``, so the shell leads its
    own group; signalling the group kills the actual workload (a ``wget`` etc.),
    not just ``/bin/bash``. Best-effort and idempotent: falls back to signalling
    the process directly, and ignores a process/group that has already exited.
    """
    if process.returncode is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), sig)
    except (ProcessLookupError, PermissionError):
        try:
            process.send_signal(sig)
        except (ProcessLookupError, ValueError):
            pass


# Defaults; the daemon overrides from config["tasks"].
DEFAULT_TIMEOUT_SECONDS = 3600
#: A worker's limit until the daemon reads ``workers.timeout_minutes`` (tasks/worker_settings.py): an hour of working
#: time.
DEFAULT_WORKER_TIMEOUT_SECONDS = 3600
DEFAULT_POLL_INITIAL_INTERVAL = 5.0
DEFAULT_POLL_MAX_INTERVAL = 120.0


#: Every live BackgroundTaskManager, weakly held.
#:
#: A WeakSet so registration cannot itself leak. The consumer is
#: ``tests/conftest.py::_drain_task_managers``, which reaps every live manager
#: at teardown so no test has to remember to.
_LIVE_MANAGERS: "weakref.WeakSet[BackgroundTaskManager]" = weakref.WeakSet()


class _LeakState:
    """Two flags that outlive the manager they describe.

    Separate from the manager because a finaliser must not hold a strong
    reference to the object it is finalising — that would keep it alive and
    the callback would never run.
    """

    __slots__ = ("spawned", "drained", "label")

    def __init__(self, label: str) -> None:
        self.spawned = False
        self.drained = False
        self.label = label


#: Managers that were garbage-collected having spawned a process and never been
#: shut down. THE leak record.
#:
#: ⚠ Why a finaliser and not a scan of ``_LIVE_MANAGERS``: a leaked manager is
#: COLLECTED — that collection is exactly what runs the transport's ``__del__``
#: and raises "Event loop is closed" — so by the time any later assertion looks
#: at the WeakSet, the evidence has already dropped out of it. Two earlier
#: versions of the guard asserted over the live set and passed under mutation
#: for precisely that reason. The only place the fact is observable is at
#: collection time.
_LEAKED_MANAGERS: list[str] = []


def _note_if_leaked(state: "_LeakState") -> None:
    if state.spawned and not state.drained:
        _LEAKED_MANAGERS.append(state.label)


def leaked_managers() -> list[str]:
    """Managers collected while still holding unreaped processes."""
    return list(_LEAKED_MANAGERS)


def reset_leak_record() -> None:
    _LEAKED_MANAGERS.clear()


def live_managers() -> list["BackgroundTaskManager"]:
    """Every manager still alive. For test teardown and its guard."""
    return list(_LIVE_MANAGERS)


class BackgroundTaskManager:
    """Manage shell, agent, file-watch and poll tasks with full lifecycle tracking."""

    def __init__(
        self,
        *,
        signal_bus: Any | None = None,
        security_gate: Any | None = None,
        store: "TaskStore | None" = None,
        poll_initial_interval: float = DEFAULT_POLL_INITIAL_INTERVAL,
        poll_max_interval: float = DEFAULT_POLL_MAX_INTERVAL,
        default_timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._tasks: dict[str, TaskRecord] = {}
        self._processes: dict[str, asyncio.subprocess.Process] = {}
        self._waiters: dict[str, asyncio.Task[None]] = {}
        self._output_locks: dict[str, asyncio.Lock] = {}
        self._input_locks: dict[str, asyncio.Lock] = {}
        # Per-task environment overlay — CREDENTIALS LIVE HERE, NOWHERE ELSE.
        # In-memory by construction: there is no TaskRecord field for it, so
        # _persist has nothing to write, TaskStore has no column, the REST
        # serialisers have no key, and task_get has nothing to print. That is
        # the perimeter — not a redaction pass over a field that holds the
        # secret, but a shape in which the secret is never in that field.
        self._task_env: dict[str, dict[str, str]] = {}
        # Tasks whose command the DAEMON built (a sub-agent launch, a coding
        # run's launcher) and which therefore run WITHOUT the shell floor. In
        # memory only, and the default is the other way round: a task id that
        # is not here is floored, so a lost entry costs a refused launch, never
        # an unfloored model command. See security/shell_floor.py.
        self._unfloored: set[str] = set()
        # A session's own workspace roots, per task, for the write floor —
        # the same "session roots replace the configured ones" rule the bash
        # tool applies (item W). Absent = the configured roots.
        self._task_roots: dict[str, tuple[str, ...]] = {}
        self._generations: dict[str, int] = {}
        self._emitted: set[str] = set()
        #: A worker's time limit when its creator names none: ``workers.timeout_minutes``, set by the daemon. WORKING
        #: time: the clock stops while the worker waits for a person (``waiting_for_approval``).
        self.worker_timeout_seconds: int = DEFAULT_WORKER_TIMEOUT_SECONDS
        # The approval-wait clock, per task (monotonic): open waits, since when the clock has been stopped, and the
        # time already spent stopped by this process of the task.
        self._approval_waits: dict[str, int] = {}
        self._paused_since: dict[str, float] = {}
        self._paused_total: dict[str, float] = {}

        # Optional collaborators (wired by the daemon; None in lightweight use).
        self.signal_bus = signal_bus
        self.security_gate = security_gate
        self.store = store
        #: Flags live on a SEPARATE object so the finaliser can read them
        #: without keeping this manager alive. `_processes` is unusable for
        #: this: `_watch_process` pops an entry the moment its task completes,
        #: so a manager that ran short tasks and leaked every transport looks
        #: identical to one that never ran anything.
        self._leak_state = _LeakState(f"BackgroundTaskManager@{id(self):x}")
        weakref.finalize(self, _note_if_leaked, self._leak_state)
        _LIVE_MANAGERS.add(self)
        self.poll_initial_interval = poll_initial_interval
        self.poll_max_interval = poll_max_interval
        self.default_timeout_seconds = default_timeout_seconds
        #: The config file the daemon booted from, passed to every worker it
        #: starts so the child resolves its route against the SAME config
        #: (tasks/worker_route.py). None outside the daemon: the child searches.
        self.child_config_path: str | None = None
        #: Where a worker asks for approval (``POST /api/workers/approvals``),
        #: set by the web launcher. None: a worker has no one to ask, and its
        #: requests are denied (tasks/worker_approval docs in cli/worker_approval.py).
        self.worker_approval_url: str | None = None
        #: Per-worker approval tokens. IN MEMORY ONLY, like ``_task_env``: the
        #: child gets its token through the environment overlay, and nothing
        #: durable has a field for it.
        self._worker_tokens: dict[str, str] = {}
        #: Called with ``(task_id, why)`` the moment a WORKER's process ends, however it ended (see
        #: ``add_process_end_listener``).
        self._process_end_listeners: list[Callable[[str, str], Any]] = []

    def add_process_end_listener(self, listener: Callable[[str, str], Any]) -> None:
        """Be told, the moment a worker's process ends, which worker and why in plain words ("it finished", "its
        time limit ran out", "it was stopped", "it exited with code N").

        For every end: a normal exit, the time limit, a stop, a kill, a crash, and the process a context-overflow
        retry replaces. The web plane uses it to withdraw the worker's approval requests at once (nothing is left to
        act on an answer). A listener may be async (awaited); one that raises or stalls is logged and skipped, and
        never changes how the task ends.
        """
        self._process_end_listeners.append(listener)

    async def _tell_process_ended(self, task_id: str, why: str) -> None:
        for listener in tuple(self._process_end_listeners):
            try:
                result = listener(task_id, why)
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=10)
            except Exception:  # noqa: BLE001 - a listener never decides how a task ends
                log.warning("a process-end listener failed for task %s", task_id, exc_info=True)

    # ------------------------------------------------------------------
    # Creation
    # ------------------------------------------------------------------

    async def create_shell_task(
        self,
        *,
        command: str,
        description: str,
        cwd: str | Path,
        task_type: TaskType = "local_bash",
        session_id: str | None = None,
        notify_target: str | None = None,
        on_complete: OnComplete = "notify",
        reengage_prompt: str | None = None,
        timeout_seconds: int | None = None,
        env_overlay: Mapping[str, str] | None = None,
        workspace_roots: Sequence[str | Path] | None = None,
        floored: bool = True,
        task_id: str | None = None,
    ) -> TaskRecord:
        """Start a background shell command and return its TaskRecord.

        Vets *command* through the SecurityGate at system trust before spawning.
        A denied command yields a ``blocked`` record (error ``"blocked: ..."``)
        and NO process is launched. ``blocked`` is terminal but is NOT ``failed``:
        nothing ran, so there is nothing to debug — the repair is to approve or
        narrow the command. Callers must treat both as "did not start".

        ``env_overlay`` carries values into the child's ENVIRONMENT and is held
        in memory only. It is never written to the TaskRecord, never persisted,
        never serialised to REST, and never rendered into model context — which
        is the whole reason it exists. See ``create_agent_task``.

        ``floored`` (default True) runs the command behind the bash tool's
        read and write floors with its scrubbed environment
        (security/shell_floor.py) — every command a model wrote. Only a
        command the DAEMON built passes False. A floor that is required and
        unavailable yields a ``blocked`` record and no process, exactly like a
        gate refusal: nothing ran.
        """
        blocked = self._vet_command(command, model_written=floored)
        record = self._new_record(
            task_type=task_type,
            description=description,
            cwd=cwd,
            command=command,
            session_id=session_id,
            notify_target=notify_target,
            on_complete=on_complete,
            reengage_prompt=reengage_prompt,
            timeout_seconds=timeout_seconds,
            task_id=task_id,
        )
        if blocked is not None:
            record.status = "blocked"
            record.error = blocked
            record.ended_at = time.time()
            self._tasks[record.id] = record
            self._persist(record)
            log.warning("Task %s rejected at register: %s", record.id, blocked)
            return record

        record.output_file.write_text("", encoding="utf-8")
        self._tasks[record.id] = record
        self._output_locks[record.id] = asyncio.Lock()
        self._input_locks[record.id] = asyncio.Lock()
        # Registered BEFORE _persist and before the process starts. _persist
        # writes the record, which deliberately has nowhere to put this.
        if env_overlay:
            self._task_env[record.id] = dict(env_overlay)
        if not floored:
            self._unfloored.add(record.id)
        if workspace_roots:
            self._task_roots[record.id] = tuple(str(r) for r in workspace_roots)
        self._persist(record)
        from prometheus.security.shell_floor import ShellFloorRefused

        try:
            await self._start_process(record.id)
        except ShellFloorRefused as exc:
            record.status = "blocked"
            record.error = f"blocked: {exc}"
            record.ended_at = time.time()
            self._persist(record)
            log.warning("Task %s refused by the shell floor: %s", record.id,
                        exc.write_floor)
        return record

    async def create_agent_task(
        self,
        *,
        prompt: str,
        description: str,
        cwd: str | Path,
        task_type: TaskType = "local_agent",
        model: str | None = None,
        route: str | None = None,
        metadata: Mapping[str, str] | None = None,
        worker: bool = False,
        api_key: str | None = None,
        command: str | None = None,
        session_id: str | None = None,
        notify_target: str | None = None,
        on_complete: OnComplete = "notify",
        reengage_prompt: str | None = None,
        timeout_seconds: int | None = None,
    ) -> TaskRecord:
        """Start a Prometheus agent as a subprocess task.

        *route* is a picker key (``qwen``, ``4090``, ``local``) the child
        resolves as a full route against :attr:`child_config_path` — the spawn
        tools decide it (tasks/worker_route.py) and pass nothing else, so no
        endpoint or credential is ever on the command line. *model* is the
        older bare ``--model`` (a name for the configured provider), kept for
        callers that use it. *metadata* is added to the task record.

        *worker* starts it as a spawned worker (``--worker``): the prompt is
        its whole brief, one turn, stdin is closed after it, and the process
        exits with a result line the record keeps (``worker_result``).

        THE CREDENTIAL NEVER ENTERS ``command``.

        This used to build::

            cmd = ["python", "-m", "prometheus", "--headless",
                   "--api-key", effective_api_key]
            command = " ".join(shlex.quote(part) for part in cmd)

        ``command`` is a persisted field. One ``sessions_spawn`` therefore wrote
        the Anthropic key into the task database, into every REST list and get
        response, and into the model's own context window via ``task_get``,
        which prints ``command:`` verbatim.

        `shlex.quote` was doing its job perfectly — the string was correctly
        escaped, and correctly escaped is orthogonal to "must not be written
        down". Nothing about quoting a secret stops it being stored.

        There was a fourth sink nobody could have intended. Neither
        ``--headless`` nor ``--api-key`` EXISTS on this CLI, so argparse
        rejected the key as an invalid positional choice and echoed it back::

            oara: error: argument command: invalid choice: 'sk-ant-...'

        That message is the child's stderr, which is captured into the task's
        output file and read back by ``task_get`` and the REST output endpoint.
        The spawn path also never worked: every local_agent task died at
        argument parsing.

        Now the key travels in the child's ENVIRONMENT, via an overlay held in
        memory and attached to nothing durable, and the bogus flags are gone.
        The environment is where every other consumer of this key already
        reads it — including this very process, whose ``os.environ`` is the
        fallback source.
        """
        command_was_built = command is None
        worker_task_id: str | None = None
        if command is None:
            # No credential is required to START a worker: it runs on a route
            # (often a local box) and reads its own credential from the
            # environment it inherits, as the daemon does. A worker used to be
            # refused without ANTHROPIC_API_KEY whatever it would run on.
            # The daemon's OWN interpreter, not whatever `python` is on PATH.
            # A Mac has no `python` at all ("command not found"), and where
            # one exists it is rarely the interpreter Prometheus is installed
            # in (a Homebrew install lives in its own venv), so the child died
            # before it started: "No module named ..." (WP-X.24). And with -P -s, so a
            # module in the task's directory never shadows a real one (utils/child_python.py).
            cmd = prometheus_argv()
            if self.child_config_path:
                cmd.extend(["--config", self.child_config_path])
            if route:
                cmd.extend(["--route", route])
            if worker:
                cmd.append("--worker")
            if model:
                cmd.extend(["--model", model])
            command = " ".join(shlex.quote(part) for part in cmd)
            # A key the caller passed still travels only in the environment.
            env_overlay = {"ANTHROPIC_API_KEY": api_key} if api_key else None
            if worker and self.worker_approval_url:
                # The worker asks its parent conversation for approval with a
                # token minted here and held in memory only (PR-6, #704). It
                # goes to the worker on STDIN, never in its environment, which
                # /proc/<pid>/environ would show to the model's shell
                # (tasks/worker_auth.py). The id and URL are not secrets.
                worker_task_id = _task_id(task_type)
                self._mint_worker_token(worker_task_id)
                env_overlay = {
                    **(env_overlay or {}),
                    "PROMETHEUS_WORKER_TASK_ID": worker_task_id,
                    "PROMETHEUS_WORKER_APPROVAL_URL": self.worker_approval_url,
                }
            # The daemon built this command; nothing in it is the model's.
            # The sub-agent's own bash tool carries the floor.
            floored = False
        else:
            # An explicit command override is the caller's own string; it gets
            # no credential injected into it. Whose string it is cannot be
            # known here, so it is floored, with the bash tool's scrubbed
            # environment.
            env_overlay = None
            floored = True

        record = await self.create_shell_task(
            command=command,
            description=description,
            cwd=cwd,
            task_type=task_type,
            session_id=session_id,
            notify_target=notify_target,
            on_complete=on_complete,
            reengage_prompt=reengage_prompt,
            # A worker's limit is the owner's workers.timeout_minutes unless the caller names one.
            timeout_seconds=(timeout_seconds if timeout_seconds is not None
                             else self.worker_timeout_seconds if worker else None),
            env_overlay=env_overlay,
            floored=floored,
            task_id=worker_task_id,
        )
        # A refusal ("blocked") or a launch that failed outright — either way no
        # process is attached, so there is no stdin to write the prompt to.
        if record.status in ("blocked", "failed"):
            if worker_task_id:
                self._worker_tokens.pop(worker_task_id, None)
            return record
        updated = replace(record, prompt=prompt)
        if metadata:
            updated.metadata.update({str(k): str(v) for k, v in metadata.items()})
        if worker and command_was_built:
            # Set BEFORE the prompt is written: write_to_task closes a worker's
            # stdin after its one brief.
            updated.metadata["worker"] = "1"
        self._tasks[record.id] = updated
        self._persist(updated)
        await self.write_to_task(record.id, prompt)
        return updated

    async def create_file_watch_task(
        self,
        *,
        watch_dir: str,
        watch_pattern: str,
        description: str,
        cwd: str | Path,
        session_id: str | None = None,
        notify_target: str | None = None,
        on_complete: OnComplete = "notify",
        reengage_prompt: str | None = None,
        timeout_seconds: int | None = None,
    ) -> TaskRecord:
        """Watch *watch_dir* for the first file matching *watch_pattern*."""
        record = self._new_record(
            task_type="file_watch",
            description=description,
            cwd=cwd,
            session_id=session_id,
            notify_target=notify_target,
            on_complete=on_complete,
            reengage_prompt=reengage_prompt,
            timeout_seconds=timeout_seconds,
            # Resolved ONCE, at create, through the same resolver the
            # cwd uses. This is the load-bearing half: file_watch tasks
            # are PERSISTED AND RESUMED across restarts, so a stored
            # relative string would re-resolve against whatever process
            # cwd the daemon has after a move — a create-time gate on
            # that string would be decorative.
            spec={
                "dir": self.resolve_task_path(watch_dir, base=cwd),
                "pattern": watch_pattern,
            },
        )
        record.output_file.write_text("", encoding="utf-8")
        self._tasks[record.id] = record
        self._persist(record)
        self._waiters[record.id] = asyncio.create_task(self._run_file_watch(record.id))
        return record

    async def create_poll_task(
        self,
        *,
        poll_predicate: str,
        description: str,
        cwd: str | Path,
        session_id: str | None = None,
        notify_target: str | None = None,
        on_complete: OnComplete = "notify",
        reengage_prompt: str | None = None,
        timeout_seconds: int | None = None,
        workspace_roots: Sequence[str | Path] | None = None,
    ) -> TaskRecord:
        """Poll *poll_predicate* (a shell command) until it exits 0, or timeout.

        The predicate is always the model's, so it always runs behind the
        shell floor. The floor is checked HERE as well as on every run, so a
        required-but-unavailable floor refuses at register — where the model
        is told — rather than failing silently on each poll until timeout.
        """
        blocked = self._vet_command(poll_predicate)
        if blocked is None:
            from prometheus.security.shell_floor import (
                ShellFloorRefused,
                floored_argv,
            )

            try:
                floored_argv(poll_predicate, cwd=cwd, workspaces=workspace_roots)
            except ShellFloorRefused as exc:
                blocked = f"blocked: {exc}"
        record = self._new_record(
            task_type="poll",
            description=description,
            cwd=cwd,
            session_id=session_id,
            notify_target=notify_target,
            on_complete=on_complete,
            reengage_prompt=reengage_prompt,
            timeout_seconds=timeout_seconds,
            spec={"predicate_cmd": poll_predicate},
        )
        if blocked is not None:
            record.status = "blocked"
            record.error = blocked
            record.ended_at = time.time()
            self._tasks[record.id] = record
            self._persist(record)
            log.warning("Poll task %s rejected at register: %s", record.id, blocked)
            return record
        record.output_file.write_text("", encoding="utf-8")
        self._tasks[record.id] = record
        if workspace_roots:
            self._task_roots[record.id] = tuple(str(r) for r in workspace_roots)
        self._persist(record)
        self._waiters[record.id] = asyncio.create_task(self._run_poll(record.id))
        return record

    # ------------------------------------------------------------------
    # Queries / mutation (unchanged public surface)
    # ------------------------------------------------------------------

    def _load_task(self, task_id: str) -> TaskRecord | None:
        """Resolve a task by id: in-memory first, then the durable TaskStore.

        Restart survival: a task that finished BEFORE this daemon lifetime is
        durably in tasks.db (``_watch_process`` persists the terminal record)
        but absent from ``_tasks`` (``resume_running`` only re-reads *running*
        tasks). Falling back to ``store.get`` rehydrates completed/killed/failed
        tasks ON DEMAND — bounded, unlike eagerly loading every historical row
        at startup — and caches the hit so ``stop_task`` and repeat reads
        resolve without re-querying. Returns None only when the id is unknown
        to BOTH the live map and the durable store (a genuine 404).
        """
        task = self._tasks.get(task_id)
        if task is not None:
            return task
        if self.store is None:
            return None
        try:
            rec = self.store.get(task_id)
        except Exception:
            log.warning("TaskStore.get failed for %s", task_id, exc_info=True)
            return None
        if rec is not None:
            self._tasks[task_id] = rec  # cache the rehydrated record
        return rec

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Return one task record by ID (durable-store fallback; see _load_task)."""
        return self._load_task(task_id)

    def list_tasks(self, *, status: TaskStatus | None = None) -> list[TaskRecord]:
        """Return all tasks, newest first, optionally filtered by status.

        Reads the DURABLE STORE, not just this process's memory. ``self._tasks`` only ever holds
        tasks this process created or resumed, so before this fix the method answered "all tasks"
        with "the ones since the last restart" — and said so to three callers that had no way to
        tell: the agent's own ``task_list`` and ``sessions_list`` tools, and the heartbeat. On a
        box with 24 durable task records it returned an empty list, which reads as "nothing ever
        ran" rather than "I cannot see past the restart".

        ``get_task`` already fell back to the store (``_load_task``); the singular and plural
        forms simply disagreed about what counted as existing.

        In-memory records WIN on a conflicting id: they carry in-flight updates (progress,
        status_note) that may not have been persisted yet. The store's ``running`` set is
        trustworthy here because :meth:`resume_running` reconciles it at startup — orphaned
        process tasks are reaped to ``failed`` rather than left as zombie ``running`` rows.
        """
        records: dict[str, TaskRecord] = {}
        if self.store is not None:
            try:
                for rec in self.store.list():
                    records[rec.id] = rec
            except Exception:
                log.warning("list_tasks: TaskStore.list failed; falling back to memory", exc_info=True)
        records.update(self._tasks)
        tasks = list(records.values())
        if status is not None:
            tasks = [t for t in tasks if t.status == status]
        return sorted(tasks, key=lambda t: t.created_at, reverse=True)

    def running_tasks(self) -> list[TaskRecord]:
        """The tasks THIS process is running now, from memory only (no store read).

        For a caller that asks often (the Live Activity watcher, every 10 s): a running task is always in memory,
        because this process launched it or :meth:`resume_running` re-read it at startup.
        """
        return [t for t in list(self._tasks.values()) if t.status == "running"]

    def update_task(
        self,
        task_id: str,
        *,
        description: str | None = None,
        progress: int | None = None,
        status_note: str | None = None,
    ) -> TaskRecord:
        """Update mutable task metadata (description, progress, status note)."""
        task = self._require_task(task_id)
        if description is not None and description.strip():
            task.description = description.strip()
        if progress is not None:
            task.metadata["progress"] = str(progress)
        if status_note is not None:
            note = status_note.strip()
            if note:
                task.metadata["status_note"] = note
            else:
                task.metadata.pop("status_note", None)
        self._persist(task)
        return task

    @contextlib.asynccontextmanager
    async def waiting_for_approval(self, task_id: str) -> AsyncIterator[None]:
        """Stop *task_id*'s time-limit clock for as long as this block runs: the daemon wraps each approval request a
        worker files, so time spent waiting for a person never counts against the worker. Waits that overlap stop it
        once, and it starts again when the last one ends."""
        if self._approval_waits.get(task_id, 0) == 0:
            self._paused_since[task_id] = time.monotonic()
        self._approval_waits[task_id] = self._approval_waits.get(task_id, 0) + 1
        try:
            yield
        finally:
            left = self._approval_waits.get(task_id, 1) - 1
            if left > 0:
                self._approval_waits[task_id] = left
            else:
                self._approval_waits.pop(task_id, None)
                since = self._paused_since.pop(task_id, None)
                if since is not None and task_id in self._processes:      # a wait that outlived its process counts
                    self._paused_total[task_id] = self._paused_total.get(task_id, 0.0) + time.monotonic() - since

    def _waited(self, task_id: str) -> float:
        """Seconds *task_id*'s clock has been stopped, an open wait included."""
        since = self._paused_since.get(task_id)
        return self._paused_total.get(task_id, 0.0) + (time.monotonic() - since if since is not None else 0.0)

    async def stop_task(self, task_id: str) -> TaskRecord:
        """Terminate a running task (SIGTERM then SIGKILL, or cancel a watcher)."""
        task = self._require_task(task_id)
        process = self._processes.get(task_id)

        if process is None:
            if task.status in TERMINAL_STATUSES:
                return task
            # file_watch / poll: cancel the watcher coroutine.
            waiter = self._waiters.get(task_id)
            if waiter is not None and not waiter.done():
                waiter.cancel()
                task.status = "killed"
                task.ended_at = time.time()
                self._waiters.pop(task_id, None)
                self._persist(task)
                await self._emit_completion(task)
                return task
            raise ValueError(f"Task {task_id} is not running")

        _signal_process_group(process, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=3)
        except asyncio.TimeoutError:
            _signal_process_group(process, signal.SIGKILL)
            await process.wait()

        task.status = "killed"
        task.ended_at = time.time()
        # _watch_process sees the killed status and emits + persists.
        return task

    def _mint_worker_token(self, task_id: str) -> str:
        """A fresh approval token for *task_id*, replacing any earlier one."""
        token = secrets.token_urlsafe(32)
        self._worker_tokens[task_id] = token
        return token

    def _worker_stdin_text(self, task_id: str, data: str) -> str:
        """What a worker's stdin gets: its token line (if it has a token), then *data*."""
        from prometheus.tasks.worker_auth import token_line

        token = self._worker_tokens.get(task_id)
        body = data.rstrip("\n") + "\n"
        return (token_line(token) + body) if token else body

    def verify_worker_token(self, task_id: str, token: str) -> TaskRecord | None:
        """The RUNNING worker *task_id* if *token* is its approval token, else None."""
        expected = self._worker_tokens.get(task_id)
        record = self._tasks.get(task_id)
        if not expected or not token or record is None or record.status != "running":
            return None
        if not hmac.compare_digest(expected.encode(), token.encode()):
            return None
        return record

    async def write_to_task(self, task_id: str, data: str) -> None:
        """Write a line to the task's stdin.

        A WORKER takes exactly one brief: its stdin is closed after it, and a
        write while it runs is refused (its turn has its brief already). Once
        it has exited, a write starts it again with *data* as the new brief,
        as any agent task restarts.
        """
        task = self._require_task(task_id)
        is_worker = task.metadata.get("worker") == "1"
        async with self._input_locks[task_id]:
            running = self._processes.get(task_id)
            if (is_worker and running is not None and running.returncode is None
                    and (running.stdin is None or running.stdin.is_closing())):
                raise ValueError(
                    f"Task {task_id} is a worker: it takes one brief, and accepts no "
                    f"more input while it runs. Wait for its result, or stop it and "
                    f"spawn another.")
            process = await self._ensure_writable_process(task)

            def _text() -> bytes:
                # A worker's token line rides ahead of its brief; read per
                # write, because a restart mints a fresh token.
                if is_worker:
                    return self._worker_stdin_text(task_id, data).encode("utf-8")
                return (data.rstrip("\n") + "\n").encode("utf-8")

            process.stdin.write(_text())
            try:
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                if task.type not in {"local_agent", "remote_agent", "in_process_teammate"}:
                    raise ValueError(f"Task {task_id} does not accept input") from None
                process = await self._restart_agent_task(task)
                process.stdin.write(_text())
                await process.stdin.drain()
            if is_worker:
                process.stdin.close()

    def read_task_output(self, task_id: str, *, max_bytes: int = 12000) -> str:
        """Return the tail of a task's output log."""
        task = self._require_task(task_id)
        try:
            content = task.output_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        if len(content) > max_bytes:
            return content[-max_bytes:]
        return content

    # ------------------------------------------------------------------
    # Durability across restart
    # ------------------------------------------------------------------

    async def resume_running(self) -> None:
        """Resume or reap tasks left ``running`` by a previous daemon process.

        - file_watch / poll : the detector is stateless, so re-create the watcher.
        - process tasks      : the OS process handle is gone — reap to ``failed``
          (error ``"daemon_restart"``) and emit, so no zombie ``running`` rows
          remain.
        """
        if self.store is None:
            return
        try:
            stale = self.store.list(status="running")
        except Exception:
            log.warning("resume_running: TaskStore.list failed", exc_info=True)
            return

        orphans: list[TaskRecord] = []
        for rec in stale:
            self._tasks[rec.id] = rec
            if rec.type == "file_watch":
                self._waiters[rec.id] = asyncio.create_task(self._run_file_watch(rec.id))
                log.info("Resumed file_watch task %s", rec.id)
            elif rec.type == "poll":
                self._waiters[rec.id] = asyncio.create_task(self._run_poll(rec.id))
                log.info("Resumed poll task %s", rec.id)
            else:
                orphans.append(rec)
        # The OS process handle is gone with the old daemon, but the process
        # may not be: it runs in a session of its own. Stop it (Will's ruling,
        # 2026-09-20: "kill on reap"), then reap the record. Concurrently, so
        # several orphans cost one grace period, not one each.
        outcomes = await asyncio.gather(
            *(self._stop_orphan(rec) for rec in orphans), return_exceptions=True)
        for rec, outcome in zip(orphans, outcomes):
            rec.metadata["restart_reap"] = (
                outcome if isinstance(outcome, str) else f"could not be stopped: {outcome!r}")
            rec.status = "failed"
            rec.error = "daemon_restart"
            rec.ended_at = time.time()
            self._persist(rec)
            await self._emit_completion(rec)
            log.info("Reaped orphaned process task %s (daemon_restart): %s",
                     rec.id, rec.metadata["restart_reap"])

    async def _stop_orphan(self, rec: TaskRecord) -> str:
        """Stop a previous daemon's process for *rec*, if it is still that process.

        Returns what happened, for the record. Signals nothing it cannot show
        is ours: the recorded pid must still carry the recorded start marker.
        Then the whole tree goes — the task's process group and every
        descendant's, including one that started a session of its own (a
        worker's tool calls) — SIGTERM, then SIGKILL after the grace period.
        """
        try:
            pid = int(rec.metadata.get("pid") or 0)
        except ValueError:
            pid = 0
        if pid <= 1 or pid == os.getpid():
            return "no pid recorded"
        current = await _process_start_marker(pid)
        if current is None:
            return "already gone"
        if not rec.metadata.get("pid_started") or current != rec.metadata["pid_started"]:
            return "pid now belongs to another process; left alone"
        tree = await _process_tree(pid)
        members = set(tree)
        own_group = os.getpgrp()
        groups = set()
        for p in tree:
            try:
                g = os.getpgid(p)
            except OSError:
                continue
            if g in members and g != own_group:
                groups.add(g)
        _signal_all(groups, tree, signal.SIGTERM)
        deadline = time.monotonic() + ORPHAN_GRACE_SECONDS
        while time.monotonic() < deadline:
            if not [p for p in tree if await _process_start_marker(p) is not None]:
                break
            await asyncio.sleep(0.1)
        else:
            _signal_all(groups, tree, signal.SIGKILL)
        for p in tree:  # a re-exec in place keeps the pid: reap our own children
            try:
                os.waitpid(p, os.WNOHANG)
            except (ChildProcessError, OSError):
                pass
        log.warning("Stopped orphaned task %s: %d process(es) left by the previous daemon",
                    rec.id, len(tree))
        return "stopped"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_task(self, task_id: str) -> TaskRecord:
        # Durable-store fallback (see _load_task): a completed/killed task from a
        # prior daemon lifetime resolves here too, so stop_task on it returns the
        # terminal record rather than raising.
        task = self._load_task(task_id)
        if task is None:
            raise ValueError(f"No task found with ID: {task_id}")
        return task

    @staticmethod
    def resolve_task_path(value: str | Path, base: str | Path | None = None) -> str:
        """The ONE resolution every task path goes through.

        ``_new_record`` already did ``str(Path(cwd).resolve())`` for a task's
        cwd; this is that line, with ``expanduser()`` added and given a name so
        ``watch_dir`` can use it too rather than growing a second resolver.

        *base* is what a RELATIVE value resolves against, and passing it is
        not optional for ``watch_dir``: bare ``resolve()`` anchors to the
        PROCESS cwd, while the security gate resolves the same argument
        against ``context.cwd`` (see permissions/tool_paths.gate_path_for).
        Without a base the gate and the watcher rule on DIFFERENT directories
        — the gate clears one path and the observer watches another. Caught by
        outcome: a relative watch_dir landed under the daemon's checkout while
        the gate had cleared it under the task's cwd.

        ``expanduser`` is the bug fix riding on the same line: without it a
        ``~/logs`` watch_dir was a LITERAL directory named ``~`` under the
        process cwd, not the operator's home — so the watcher waited forever on
        a path nobody meant. It applies to ``cwd`` as well now, which is
        strictly what that line always intended.
        """
        candidate = Path(value).expanduser()
        if base is not None and not candidate.is_absolute():
            candidate = Path(base).expanduser() / candidate
        return str(candidate.resolve())

    def _new_record(
        self,
        *,
        task_type: TaskType,
        description: str,
        cwd: str | Path,
        command: str | None = None,
        session_id: str | None = None,
        notify_target: str | None = None,
        on_complete: OnComplete = "notify",
        reengage_prompt: str | None = None,
        timeout_seconds: int | None = None,
        spec: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> TaskRecord:
        task_id = task_id or _task_id(task_type)
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.default_timeout_seconds
        )
        return TaskRecord(
            id=task_id,
            type=task_type,
            status="running",
            description=description,
            cwd=self.resolve_task_path(cwd),
            output_file=get_tasks_dir() / f"{task_id}.log",
            command=command,
            created_at=time.time(),
            started_at=time.time(),
            session_id=session_id,
            notify_target=notify_target,
            on_complete=on_complete,
            reengage_prompt=reengage_prompt,
            timeout_seconds=effective_timeout,
            spec=spec or {},
        )

    def _vet_command(self, command: str, *, model_written: bool = True) -> str | None:
        """Return None if the command is allowed, else a ``"blocked: ..."`` reason.

        Vets at system trust (``origin="system"``), exactly like cron: anything
        other than an ALLOW verdict is blocked, since a background task has no
        human approver. Fails closed on any gate error.

        A model-written command with NO gate is blocked too. This used to return "allowed": only the daemon
        handed its manager a gate, so in a worker or CLI process (``task_create`` local_bash or poll from a
        worker that a ``local_agent`` task started) any command ran with no check at all, past cautious mode's
        "every shell command asks". A command the daemon built itself (``model_written=False``: the worker's
        own launch line) carries nothing of the model's and is not refused for want of a gate.

        A model-written command on a HELD run is blocked while a sensitive library is attached
        (``held_run_start_refusal``): the bash tool refuses it, and so does this.
        """
        if model_written:
            from prometheus.config.paths import held_run_start_refusal

            held_refusal = held_run_start_refusal()
            if held_refusal is not None:
                return f"blocked: {held_refusal}"
        if self.security_gate is None:
            if model_written:
                return ("blocked: no SecurityGate in this process, so a background shell command cannot be "
                        "vetted; it does not run")
            return None
        try:
            decision = self.security_gate.evaluate("bash", command=command, origin="system")
        except Exception as exc:  # noqa: BLE001 — fail closed
            return f"blocked: security gate error ({exc})"
        action = getattr(decision, "action", "DENY")
        if action == "ALLOW":
            return None
        if getattr(decision, "safety", False):
            # A safety check's detail would let a model probe the detector through this tool: the record (which
            # task_create and task_get return) says only that a safety check stopped it. The gate's audit row keeps
            # the full reason.
            from prometheus.permissions.checker import SAFETY_CHECK_TEXT

            return f"blocked: {SAFETY_CHECK_TEXT}"
        reason = getattr(decision, "reason", "") or f"SecurityGate verdict {action}"
        return f"blocked: {reason}"

    def _persist(self, record: TaskRecord) -> None:
        """Best-effort durable write — never raises into the task path."""
        if self.store is None:
            return
        try:
            self.store.upsert(record)
        except Exception:
            log.warning("TaskStore.upsert failed for %s", record.id, exc_info=True)

    async def shutdown(self, *, kill: bool = True) -> None:
        """Drain every subprocess and waiter this manager owns.

        WHY THIS EXISTS
        ---------------
        The manager spawned processes and ``asyncio.create_task`` waiters with
        no way to dispose of them. In the daemon that is survivable — it lives
        as long as the loop does. Anywhere with a SHORTER-LIVED loop it is not:
        the loop closes, and some time later the garbage collector finalises an
        ``asyncio`` subprocess transport whose ``__del__`` calls
        ``self._loop.call_soon(...)`` on a closed loop, raising
        ``RuntimeError: Event loop is closed`` from inside a finaliser.

        That lands as an unraisable exception attributed to whichever test was
        running when GC fired — usually not the one that leaked it — which is
        why it read as a 0-to-5-per-run flake for weeks and put failure-level
        annotations on innocent CI jobs.

        WHO CALLS IT, AND WHO DELIBERATELY DOES NOT
        -------------------------------------------
        Production does not, and that is intentional rather than an oversight.
        The only production instance is the module-level ``_DEFAULT_MANAGER``
        singleton, which lives exactly as long as the process; at exit the
        kernel reaps its children and no finaliser runs against a closed loop.
        Wiring this into a daemon shutdown would add a teardown path with no
        defect to fix.

        It exists for loops SHORTER than the process — every test that builds a
        manager today, and any future embedding. Do not delete it as unused:
        the caller is ``tests/test_tasks.py::_drain_task_managers``, and
        without it that file leaks twelve subprocess transports per run.

        Idempotent, and safe to call on a manager that never started anything.
        """
        for task_id, waiter in list(self._waiters.items()):
            waiter.cancel()
            try:
                await waiter
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                # A waiter cancelled mid-flight is the expected path, and a
                # waiter that failed for its own reasons must not stop us
                # draining the rest — shutdown is the last thing that runs.
                pass
            self._waiters.pop(task_id, None)

        for task_id, process in list(self._processes.items()):
            if process.returncode is None:
                if kill:
                    _signal_process_group(process, signal.SIGKILL)
                try:
                    # ALWAYS await. This is the reap: without it the transport
                    # is still live when the loop closes, which is the whole
                    # defect, and killing without reaping does not help.
                    await process.wait()
                except Exception:  # noqa: BLE001
                    pass
            self._processes.pop(task_id, None)

        self._leak_state.drained = True

    async def _retry_worker_on_parent_route(self, task: TaskRecord) -> bool:
        """Re-run a worker ONCE on its parent's route when it ran out of context
        on a smaller route the worker-model setting chose (Will's ruling D3).

        A worker already on its parent's route is not retried: the same prompt
        cannot fit the same window, and the code says so in its own words
        ("retrying unchanged will fail the same way"). That is recorded, so the
        report can say why. Returns True when the retry is running.
        """
        if task.status != "failed" or task.error not in _RETRY_ON_PARENT_REASONS:
            return False
        if task.metadata.get("worker_retry"):
            return False  # once
        parent = task.metadata.get("parent_route")
        current = task.metadata.get("worker_route")
        if not parent or not current or task.prompt is None or not task.command:
            return False
        if parent == current:
            task.metadata["worker_retry_skipped"] = (
                "it already ran on this conversation's route, and the same prompt "
                "cannot fit the same window")
            return False
        command = _swap_route(task.command, parent)
        if command is None:
            return False
        first = _json_or_none(task.metadata.get("worker_result"))
        task.metadata["worker_retry"] = json.dumps({
            "from_route": current, "to_route": parent,
            "first_error": task.error, "first_result": first,
        })
        task.metadata["worker_route"] = parent
        task.metadata.pop("worker_result", None)
        task.command = command
        task.status = "running"
        task.error = None
        task.return_code = None
        task.ended_at = None
        task.started_at = time.time()
        self._emitted.discard(task.id)
        self._persist(task)
        log.warning("worker %s ran out of context on %s; retrying once on its parent's "
                    "route %s", task.id, current, parent)
        if self.worker_approval_url:
            self._mint_worker_token(task.id)  # a new process, a new token
        try:
            process = await self._start_process(task.id)
            assert process.stdin is not None
            process.stdin.write(self._worker_stdin_text(task.id, task.prompt).encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
        except Exception as exc:  # noqa: BLE001 — the retry failed to start; report the first failure
            log.warning("worker %s retry could not start: %s", task.id, exc)
            task.status = "failed"
            task.error = f"retry on {parent} could not start"
            task.ended_at = time.time()
            return False
        return True

    def _record_worker_result(self, task: TaskRecord, *, timed_out: bool) -> None:
        """Copy a worker's result line onto its record; name its failure."""
        from prometheus.tasks.worker_result import parse_result

        result = parse_result(self.read_task_output(task.id, max_bytes=16000))
        if result is not None:
            task.metadata["worker_result"] = json.dumps(result)
        if timed_out or task.status == "killed" or task.status == "completed":
            return
        if result is not None and result.get("status") == "failed":
            task.error = str(result.get("reason") or "failed")
        elif task.error is None:
            task.error = f"worker exited {task.return_code} without a result"

    async def _emit_completion(self, task: TaskRecord) -> None:
        """Emit ``task_completed`` / ``task_failed`` once per terminal task."""
        if self.signal_bus is None or task.status not in TERMINAL_STATUSES:
            return
        if task.id in self._emitted:
            return
        self._emitted.add(task.id)
        # Only two frame kinds exist on the wire, so every non-"completed"
        # terminal status rides "task_failed". A refusal still has to reach the
        # operator — surfacing it under the legacy kind is the safe default, and
        # the payload's own ``status`` field is what tells the two apart.
        kind = "task_completed" if task.status == "completed" else "task_failed"
        try:
            from prometheus.sentinel.signals import ActivitySignal

            await self.signal_bus.emit(
                ActivitySignal(
                    kind=kind,
                    payload={
                        "task_id": task.id,
                        "type": task.type,
                        "status": task.status,
                        "description": task.description,
                        "return_code": task.return_code,
                        "exit_code": task.return_code,
                        "error": task.error,
                        "artifact_path": task.artifact_path,
                        "session_id": task.session_id,
                        "notify_target": task.notify_target,
                        "on_complete": task.on_complete,
                        "reengage_prompt": task.reengage_prompt,
                        "output_tail": self.read_task_output(task.id, max_bytes=4000),
                        # A worker's own result line, parsed (worker_result.py).
                        "worker_result": _json_or_none(task.metadata.get("worker_result")),
                        # Its route, and the retry on its parent's route if any.
                        "worker": _worker_view(task),
                    },
                    source="task_supervisor",
                )
            )
        except Exception:
            log.warning("task signal emit failed for %s", task.id, exc_info=True)

    async def _start_process(self, task_id: str) -> asyncio.subprocess.Process:
        task = self._require_task(task_id)
        if task.command is None:
            raise ValueError(f"Task {task_id} has no command")
        generation = self._generations.get(task_id, 0) + 1
        self._generations[task_id] = generation
        # start_new_session=True: the task shell leads its own process group so
        # stop_task / a timeout can kill the WHOLE job (e.g. a `wget` spawned by
        # the command), not just /bin/bash — otherwise children orphan and run
        # on. Same fix as tools/builtin/bash.py.
        # The overlay is in-memory only (see create_shell_task). When absent —
        # a task restarted after a daemon restart, say — the child reads its
        # provider key from the environment it gets, which is where the key
        # came from in the first place. Nothing silently swaps one credential
        # for another: the overlay only ever holds what this process was given.
        overlay = self._task_env.get(task_id)
        if task_id in self._unfloored:
            # Outside the floor, so no login file runs first (security/unconfined_shell.py).
            from prometheus.security.unconfined_shell import UNCONFINED_SHELL, unconfined_shell_env

            argv = [*UNCONFINED_SHELL, task.command]
            # A command the daemon built (a worker, a spawned agent, a coding
            # run): provider keys and nothing else secret. Never os.environ
            # whole, with or without an overlay: it holds the API token, and a
            # worker's model shell can read /proc/$PPID/environ
            # (tasks/child_env.py).
            from prometheus.tasks.child_env import task_child_env

            env = unconfined_shell_env(task_child_env(overlay, config_path=self.child_config_path))
        else:
            # A model-written command: the bash tool's read floor, write floor
            # and environment scrub. Raises ShellFloorRefused BEFORE anything
            # is spawned when a required floor is unavailable.
            from prometheus.security.shell_floor import floored_argv, model_shell_env

            argv, floors = floored_argv(
                task.command, cwd=task.cwd,
                workspaces=self._task_roots.get(task_id))
            env = model_shell_env(overlay)
            # Per task, so one that ran WITHOUT a floor says so where it ran.
            task.metadata["read_floor"] = floors.read_floor
            task.metadata["write_floor"] = floors.write_floor

        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=task.cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        self._leak_state.spawned = True
        self._processes[task_id] = process
        # Record WHICH process this is, durably, so a daemon that restarts
        # while it runs can find it and stop it (resume_running): the pid,
        # and its start time to tell it apart from a later process that
        # reuses the pid. "You can't kill what you can't find."
        task.metadata["pid"] = str(process.pid)
        task.metadata["pid_started"] = await _process_start_marker(process.pid) or ""
        self._persist(task)
        self._waiters[task_id] = asyncio.create_task(
            self._watch_process(task_id, process, generation)
        )
        return process

    async def _watch_process(
        self,
        task_id: str,
        process: asyncio.subprocess.Process,
        generation: int,
    ) -> None:
        reader = asyncio.create_task(self._copy_output(task_id, process))
        task = self._tasks[task_id]
        timed_out = False
        timeout = task.timeout_seconds
        started = time.monotonic()
        self._paused_total[task_id] = 0.0       # this process's clock; an earlier process of the task kept its own
        try:
            if timeout and timeout > 0:
                # WORKING time: wall time minus the time spent waiting for a person (waiting_for_approval). When the
                # wait runs out, look again: a wait for approval may have stopped the clock meanwhile.
                while True:
                    left = timeout - (time.monotonic() - started - self._waited(task_id))
                    if left <= 0:
                        raise asyncio.TimeoutError
                    if task_id in self._paused_since:
                        left = max(left, 1.0)   # stopped: nothing to count down, so do not spin
                    try:
                        return_code = await asyncio.wait_for(process.wait(), timeout=left)
                        break
                    except asyncio.TimeoutError:
                        continue
            else:
                return_code = await process.wait()
        except asyncio.TimeoutError:
            timed_out = True
            _signal_process_group(process, signal.SIGKILL)
            return_code = await process.wait()
            # What the parent's report says (completion_handler._worker_report): the limit, the time it worked and
            # the time it waited for a person. Recorded only for a stop for time, so no other record changes.
            waited = self._waited(task_id)
            task.metadata["time_limit_seconds"] = str(timeout)
            task.metadata["active_seconds"] = f"{max(0.0, time.monotonic() - started - waited):.1f}"
            task.metadata["approval_wait_seconds"] = f"{waited:.1f}" if waited >= 0.05 else "0"
        await reader
        if task.metadata.get("worker") == "1":
            # Before anything else, the generation check included: the process that asked is gone, whatever comes
            # next (a retry, a restart by input), and an answer to it can no longer reach anything.
            await self._tell_process_ended(task_id, _why_process_ended(task, return_code, timed_out=timed_out))
        if self._generations.get(task_id) != generation:
            return
        task.return_code = return_code
        if timed_out:
            task.status = "failed"
            task.error = "timeout"
        elif task.status != "killed":
            task.status = "completed" if return_code == 0 else "failed"
        if task.metadata.get("worker") == "1":
            self._record_worker_result(task, timed_out=timed_out)
        task.ended_at = time.time()
        self._processes.pop(task_id, None)
        self._waiters.pop(task_id, None)
        self._paused_total.pop(task_id, None)
        # After the pops: a retry registers its own process and waiter.
        if task.metadata.get("worker") == "1" and await self._retry_worker_on_parent_route(task):
            return
        self._worker_tokens.pop(task_id, None)
        self._persist(task)
        await self._emit_completion(task)

    async def _run_file_watch(self, task_id: str) -> None:
        task = self._tasks[task_id]
        directory = task.spec.get("dir", "")
        pattern = task.spec.get("pattern", "*")
        try:
            matched = await watch_for_file(
                directory, pattern, timeout_seconds=task.timeout_seconds
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            matched = None
            task.error = f"watch error: {exc}"
        if self._tasks.get(task_id) is not task or task.status in TERMINAL_STATUSES:
            return
        if matched is not None:
            task.status = "completed"
            task.artifact_path = matched
        else:
            task.status = "failed"
            if task.error is None:
                task.error = "timeout"
        task.ended_at = time.time()
        self._waiters.pop(task_id, None)
        self._persist(task)
        await self._emit_completion(task)

    async def _run_poll(self, task_id: str) -> None:
        task = self._tasks[task_id]
        predicate = task.spec.get("predicate_cmd", "")
        from prometheus.security.shell_floor import ShellFloorRefused

        refused = False
        try:
            ok = await poll_until(
                predicate,
                cwd=task.cwd,
                timeout_seconds=task.timeout_seconds,
                initial_interval=self.poll_initial_interval,
                max_interval=self.poll_max_interval,
                workspaces=self._task_roots.get(task_id),
            )
        except asyncio.CancelledError:
            raise
        except ShellFloorRefused as exc:
            # The floor was there at register and is gone now (a profile
            # unloaded, a resumed task on a host without it). Nothing ran.
            ok, refused = False, True
            task.error = f"blocked: {exc}"
        except Exception as exc:  # noqa: BLE001
            ok = False
            task.error = f"poll error: {exc}"
        if self._tasks.get(task_id) is not task or task.status in TERMINAL_STATUSES:
            return
        if ok:
            task.status = "completed"
        elif refused:
            task.status = "blocked"
        else:
            task.status = "failed"
            if task.error is None:
                task.error = "timeout"
        task.ended_at = time.time()
        self._waiters.pop(task_id, None)
        self._persist(task)
        await self._emit_completion(task)

    async def _copy_output(self, task_id: str, process: asyncio.subprocess.Process) -> None:
        if process.stdout is None:
            return
        while True:
            chunk = await process.stdout.read(4096)
            if not chunk:
                return
            async with self._output_locks[task_id]:
                with self._tasks[task_id].output_file.open("ab") as fh:
                    fh.write(chunk)

    async def _ensure_writable_process(self, task: TaskRecord) -> asyncio.subprocess.Process:
        process = self._processes.get(task.id)
        if process is not None and process.stdin is not None and process.returncode is None:
            return process
        if task.type not in {"local_agent", "remote_agent", "in_process_teammate"}:
            raise ValueError(f"Task {task.id} does not accept input")
        return await self._restart_agent_task(task)

    async def _restart_agent_task(self, task: TaskRecord) -> asyncio.subprocess.Process:
        if task.command is None:
            raise ValueError(f"Task {task.id} has no restart command")
        waiter = self._waiters.get(task.id)
        if waiter is not None and not waiter.done():
            await waiter
        restart_count = int(task.metadata.get("restart_count", "0")) + 1
        task.metadata["restart_count"] = str(restart_count)
        if task.metadata.get("worker") == "1" and self.worker_approval_url:
            # A relaunched worker is a new process: a fresh token, and the old
            # one stops working (#720 review).
            self._mint_worker_token(task.id)
        task.status = "running"
        task.started_at = time.time()
        task.ended_at = None
        task.return_code = None
        self._emitted.discard(task.id)
        self._persist(task)
        return await self._start_process(task.id)


# Singleton

_DEFAULT_MANAGER: BackgroundTaskManager | None = None
_DEFAULT_MANAGER_KEY: str | None = None


def get_task_manager() -> BackgroundTaskManager:
    """Return the process-wide singleton BackgroundTaskManager."""
    global _DEFAULT_MANAGER, _DEFAULT_MANAGER_KEY
    current_key = str(get_tasks_dir().resolve())
    if _DEFAULT_MANAGER is None or _DEFAULT_MANAGER_KEY != current_key:
        _DEFAULT_MANAGER = BackgroundTaskManager()
        _DEFAULT_MANAGER_KEY = current_key
    return _DEFAULT_MANAGER


#: A worker that failed for one of these on a route the worker-model setting
#: chose is retried once on its parent's route (Will's ruling D3).
_RETRY_ON_PARENT_REASONS = frozenset({"context_overflow", "context_preflight_refusal"})


#: How long an orphaned task's processes get after SIGTERM, at restart,
#: before SIGKILL.
ORPHAN_GRACE_SECONDS = 5.0


async def _process_start_marker(pid: int) -> str | None:
    """A token naming THIS process instance (its start time), or None when the
    pid is gone or a zombie. Linux reads /proc/<pid>/stat (start time in clock
    ticks since boot, field 22); elsewhere (macOS) ``ps -o stat=,lstart=``."""
    if sys.platform.startswith("linux"):
        try:
            data = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return None
        # comm (field 2) is parenthesised and may hold spaces: split after it.
        rest = data[data.rfind(")") + 2:].split()
        if len(rest) < 20 or rest[0] == "Z":
            return None
        return f"proc:{rest[19]}"
    try:
        proc = await asyncio.create_subprocess_exec(
            "ps", "-o", "stat=,lstart=", "-p", str(pid),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    except (OSError, asyncio.TimeoutError):
        return None
    text = out.decode("utf-8", "replace").strip()
    if not text or text.split()[0].startswith("Z"):
        return None
    return "ps:" + " ".join(text.split()[1:])


async def _process_tree(root: int) -> list[int]:
    """*root* and every descendant of it (``ps -A -o pid=,ppid=``)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ps", "-A", "-o", "pid=,ppid=",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
    except (OSError, asyncio.TimeoutError):
        return [root]
    children: dict[int, list[int]] = {}
    for line in out.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    tree, todo = [root], [root]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in tree:
                tree.append(child)
                todo.append(child)
    return tree


def _signal_all(groups: set[int], pids: list[int], sig: int) -> None:
    """*sig* to each process group in *groups*, then to each pid (best effort)."""
    for g in groups:
        try:
            os.killpg(g, sig)
        except OSError:
            pass
    for p in pids:
        try:
            os.kill(p, sig)
        except OSError:
            pass


def _swap_route(command: str, key: str) -> str | None:
    """*command* with its ``--route`` value replaced by *key*, or None."""
    parts = shlex.split(command)
    if "--route" not in parts:
        return None
    i = parts.index("--route")
    if i + 1 >= len(parts):
        return None
    parts[i + 1] = key
    return " ".join(shlex.quote(p) for p in parts)


def _worker_view(task: TaskRecord) -> dict[str, Any] | None:
    """The public facts about a worker's route for its completion payload."""
    if task.metadata.get("worker") != "1":
        return None
    md = task.metadata
    view: dict[str, Any] = {
        "route": md.get("worker_route"),
        "parent_route": md.get("parent_route"),
        "source": md.get("worker_route_source"),
        "retry": _json_or_none(md.get("worker_retry")),
        "retry_skipped": md.get("worker_retry_skipped"),
    }
    if md.get("time_limit_seconds"):
        # Only for a worker stopped for time: its limit and what it spent, for the plain report to its conversation.
        view["time_limit"] = {"limit_seconds": int(md["time_limit_seconds"]),
                              "active_seconds": float(md.get("active_seconds") or 0),
                              "waited_seconds": float(md.get("approval_wait_seconds") or 0)}
    return view


def _json_or_none(text: str | None) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _task_id(task_type: TaskType) -> str:
    prefixes = {
        "local_bash": "b",
        "local_agent": "a",
        "remote_agent": "r",
        "in_process_teammate": "t",
        "file_watch": "w",
        "poll": "p",
    }
    return f"{prefixes.get(task_type, 'b')}{uuid4().hex[:8]}"
