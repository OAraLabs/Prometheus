"""Background cron scheduler — embeddable async loop.

Source: Adapted from OpenHarness services/cron_scheduler.py (MIT).
Original path: OpenHarness/src/openharness/services/cron_scheduler.py
Modified: Import paths changed to prometheus.*; removed standalone daemon fork
(Prometheus daemon.py handles lifecycle).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus.config.paths import get_data_dir, get_logs_dir
from prometheus.gateway.cron_service import (
    load_cron_jobs,
    mark_job_run,
    validate_cron_expression,
)

logger = logging.getLogger(__name__)

TICK_INTERVAL_SECONDS = 30
"""How often the scheduler checks for due jobs."""

# ---------------------------------------------------------------------------
# Failure notifications (audit follow-up: cron failures must surface)
# ---------------------------------------------------------------------------
#
# The Heartbeat task-notification path watches BackgroundTaskManager only —
# cron jobs run via asyncio.create_subprocess_exec and never appear there. So
# without this hook, a failing cron job (like a broken daily briefing) is
# silent unless the user explicitly polls cron_list. The daemon wires a
# notifier at startup; if none is set, this is a no-op.

NOTIFY_COOLDOWN_SECONDS = 3600
"""Per-job throttle. Without it, a chronically broken hourly job would push
24 identical messages a day. One per hour per job is enough to surface
regressions without spamming."""

_NOTIFIER_GATEWAY: Any | None = None
_NOTIFIER_CHAT_ID: int | None = None
_LAST_NOTIFY: dict[str, float] = {}


def set_cron_notifier(gateway: Any | None, chat_id: int | None) -> None:
    """Register a Telegram-style gateway + destination chat id.

    Passing ``None`` for either argument disables notifications (the daemon
    does that when no chat target is configured). Subsequent successful calls
    replace the prior wiring; the per-job throttle map is NOT cleared so a
    restart-driven re-wiring doesn't re-spam in-flight failures.
    """
    global _NOTIFIER_GATEWAY, _NOTIFIER_CHAT_ID
    _NOTIFIER_GATEWAY = gateway
    _NOTIFIER_CHAT_ID = chat_id


MAX_UNDELIVERED = 100
"""Spool cap. A notification nobody could deliver is still worth keeping, but
not without bound — a gateway down for a week must not grow a file forever."""


def get_undelivered_path() -> Path:
    """Path to the spool of notifications the gateway could not deliver."""
    return get_data_dir() / "cron_undelivered.jsonl"


def load_undelivered() -> list[dict[str, Any]]:
    """Read the spool, oldest first. Corrupt lines are skipped, not fatal."""
    path = get_undelivered_path()
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _write_undelivered(entries: list[dict[str, Any]]) -> None:
    """Rewrite the spool, keeping the newest MAX_UNDELIVERED."""
    path = get_undelivered_path()
    kept = entries[-MAX_UNDELIVERED:]
    if not kept:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(e) + "\n" for e in kept), encoding="utf-8"
    )


def spool_undelivered(name: str, text: str, error: str | None) -> None:
    """Persist a notification the gateway refused, so it survives a restart."""
    entries = load_undelivered()
    entries.append(
        {"name": name, "text": text, "error": error, "queued_at": time.time()}
    )
    dropped = max(0, len(entries) - MAX_UNDELIVERED)
    _write_undelivered(entries)
    if dropped:
        logger.warning(
            "Undelivered cron notification spool is full — dropped %d oldest",
            dropped,
        )


async def _deliver(text: str) -> tuple[bool, str | None]:
    """Send via the wired gateway. Returns ``(delivered, error)``.

    The adapter's ``send()`` does NOT raise when delivery fails — it catches
    internally and returns ``SendResult(success=False, error=...)``. The old
    code awaited it inside a try/except and treated "it returned" as "it
    delivered", so a dead channel logged "notification sent". That is how a
    45-minute Telegram outage (2026-08-15) produced a cheerful success line
    for a message that never went anywhere.

    A gateway with no ``success`` attribute (the historical stub contract,
    and ``None``) is still treated as delivered — this hardens the failure
    signal that exists, it does not invent one where there is none.
    """
    if _NOTIFIER_GATEWAY is None or _NOTIFIER_CHAT_ID is None:
        return False, "no notifier wired"
    try:
        result = await _NOTIFIER_GATEWAY.send(_NOTIFIER_CHAT_ID, text)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if getattr(result, "success", True):
        return True, None
    return False, getattr(result, "error", None) or "send reported failure"


async def flush_undelivered() -> int:
    """Retry spooled notifications. Returns how many were delivered.

    Stops at the first failure: if the channel is still down the rest will
    fail too, and hammering a dead gateway once per tick helps nobody.
    """
    if _NOTIFIER_GATEWAY is None or _NOTIFIER_CHAT_ID is None:
        return 0
    entries = load_undelivered()
    if not entries:
        return 0
    delivered = 0
    for entry in list(entries):
        ok, _error = await _deliver(str(entry.get("text", "")))
        if not ok:
            break
        entries.pop(0)
        delivered += 1
    if delivered:
        _write_undelivered(entries)
        logger.info(
            "Replayed %d cron failure notification(s) queued while the "
            "gateway was down (%d still pending)",
            delivered,
            len(entries),
        )
    return delivered


async def _maybe_notify_failure(entry: dict[str, Any]) -> None:
    """Push a failure message if a notifier is wired and the throttle allows.

    No-op on success, no-op when the gateway/chat are unset, and throttled per
    job name by NOTIFY_COOLDOWN_SECONDS. Send errors are logged, never raised,
    so a flaky Telegram can't kill the scheduler.

    An UNDELIVERED notification is spooled and does NOT start the throttle —
    see the comment at the failure branch.
    """
    if entry.get("status") == "success":
        return
    if _NOTIFIER_GATEWAY is None or _NOTIFIER_CHAT_ID is None:
        return
    name = str(entry.get("name", "?"))
    now = time.time()
    if now - _LAST_NOTIFY.get(name, 0) < NOTIFY_COOLDOWN_SECONDS:
        logger.info("Cron failure notification throttled for %r", name)
        return
    stderr_tail = "\n".join(
        (entry.get("stderr") or "").strip().splitlines()[-5:]
    ) or "(no stderr)"
    cmd_preview = str(entry.get("command", ""))[:120]
    text = (
        f"⚠️ Cron job failed: {name}\n"
        f"status={entry.get('status')} rc={entry.get('returncode')}\n"
        f"command: {cmd_preview}\n"
        f"stderr (last 5 lines):\n{stderr_tail}"
    )
    delivered, error = await _deliver(text)
    if delivered:
        _LAST_NOTIFY[name] = now
        logger.info("Cron failure notification sent for %r", name)
        return
    # Deliberately NOT throttled. The cooldown exists to stop a chronically
    # broken job from spamming a working channel; applying it to a send that
    # never landed would mean one outage costs the notification AND silently
    # suppresses an hour of real failures behind it.
    logger.error(
        "Cron failure notification for %r NOT delivered (%s) — spooled for retry",
        name,
        error,
    )
    spool_undelivered(name, text, error)


# ---------------------------------------------------------------------------
# SecurityGate — cron runs UNATTENDED, so every command is vetted at SYSTEM
# (restricted) trust before a shell is spawned. This closes the gap where cron
# was a way to schedule command execution that bypassed the SecurityGate the
# agent's interactive/background commands all pass through: always-blocked
# patterns (rm -rf /, mkfs, fork bomb), denied_commands/paths, exfiltration,
# and network/install commands that need a human (no approver exists for an
# unattended job → refused). Only an ALLOW decision runs.
# ---------------------------------------------------------------------------

_SECURITY_GATE: Any | None = None


def set_cron_security_gate(gate: Any | None) -> None:
    """Wire the SecurityGate used to vet cron commands. The daemon passes its
    shared gate so cron enforces the same policy as the agent. Passing None
    resets to the lazily-built config default — cron is never left ungated."""
    global _SECURITY_GATE
    _SECURITY_GATE = gate


def _get_security_gate() -> Any | None:
    """Return the wired gate, else lazily build SecurityGate.from_config() so
    cron is ALWAYS gated — even if the daemon never wired one (or under tests)."""
    global _SECURITY_GATE
    if _SECURITY_GATE is None:
        try:
            from prometheus.permissions.checker import SecurityGate

            _SECURITY_GATE = SecurityGate.from_config()
        except Exception:
            logger.exception("Cron: could not build a default SecurityGate")
            return None
    return _SECURITY_GATE


def resolve_cron_cwd(cwd: str | None, *, base: Path | str | None = None) -> str:
    """Resolve a job's working directory to an ABSOLUTE string.

    ABSENT KEEPS ITS CURRENT VALUE, made explicit. Before this existed,
    ``execute_job`` did ``Path(job.get("cwd") or ".")`` — so a job with no
    ``cwd`` ran wherever the DAEMON's process happened to be, and that
    location silently moved when the daemon moved to the ff-only deploy
    clone. *base* defaults to the same ``Path.cwd()`` that ``"."`` resolved
    to, so behaviour is unchanged; the point is that the value now has a
    name, is written down, and passes through the gate. Whether the default
    SHOULD be the process cwd is a separate question on separate evidence —
    not decided here.

    Resolving ONCE, at create, is what makes the create-time and execute-time
    verdicts the same verdict. Persisting the relative string and re-resolving
    at execute would evaluate it under a different process cwd, so the two
    checks could disagree — a TOCTOU gap wearing a fix's clothes.
    """
    raw = (cwd or "").strip()
    anchor = Path(base).expanduser() if base is not None else Path.cwd()
    if not raw:
        return str(anchor.resolve())
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = anchor / candidate
    return str(candidate.resolve())


def vet_cron_command(command: str, cwd: str | None = None) -> tuple[bool, str]:
    """Vet a cron command through SecurityGate at SYSTEM (restricted) trust.

    Returns ``(allowed, reason)``. Used by BOTH the create/edit API (fail fast →
    400) and execute_job (the unattended backstop covering every path that runs
    a job, including the scheduler loop). Fails CLOSED: if no gate can be built
    or evaluation raises, the command is refused rather than run ungated.

    *cwd* must already be ABSOLUTE (see :func:`resolve_cron_cwd`) and is passed
    as the gate's ``file_path``. Two things follow, both intended:

    * ``denied_paths`` applies — unconditionally, and this is the whole fix. A
      gate that only inspects the command STRING cannot see danger delivered by
      LOCATION: ``cat id_rsa``, ``tar -cf - .`` and ``grep -r . .`` are
      unremarkable commands that become key exfiltration when the cwd is
      ``~/.ssh``.
    * ``workspace_root`` does NOT apply, because the gate's workspace prompt is
      gated on ``_APPROVE_TOOLS == {write_file, edit_file}`` and this evaluates
      ``"bash"``. Deliberate: a workspace lock for cron cwds was measured
      against one real sample and left unruled rather than shipped on no
      evidence.

    Note this call site hand-builds an ``evaluate("bash", ...)``, so it is NOT
    reached by the tool-schema path declarations added in #214 — declaring
    ``cron_create.cwd`` a path would not have gated anything here. The
    ``file_path`` has to be passed explicitly, which is the general point: a
    declared path param is only as good as the sites that pass it.
    """
    gate = _get_security_gate()
    if gate is None:
        return False, "SecurityGate unavailable — refusing to run a cron command ungated"
    try:
        decision = gate.evaluate(
            "bash", command=command, file_path=cwd, origin="system",
        )
    except Exception as exc:  # never let a gate error reopen the bypass
        logger.exception("Cron: SecurityGate.evaluate raised")
        return False, f"SecurityGate error: {exc}"
    if decision.action == "ALLOW":
        return True, ""
    if getattr(decision, "safety", False):
        # cron_create hands this text to the model: a safety check's detail would let it probe the detector. The
        # gate's audit row keeps the full reason.
        from prometheus.permissions.checker import SAFETY_CHECK_TEXT

        return False, SAFETY_CHECK_TEXT
    return False, decision.reason or f"blocked by SecurityGate ({decision.action})"


def normalize_and_vet_cron_job(
    command: str, cwd: str | None, *, base: Path | str | None = None,
) -> tuple[bool, str, str]:
    """THE CHOKE POINT. Returns ``(allowed, resolved_cwd, reason)``.

    Every path that creates or edits a job calls this — the ``cron_create``
    tool, ``POST /api/cron`` and the update route — so the resolution happens
    ONCE and identically. Three independent resolutions would be the two-store
    problem in a different costume: three places to fix, and drift between them
    invisible until a job runs somewhere nobody expected.

    ``execute_job`` re-vets the persisted value as the total invariant. That is
    what covers jobs written before this existed, and the fourth creation path
    somebody adds next year.
    """
    resolved = resolve_cron_cwd(cwd, base=base)
    allowed, reason = vet_cron_command(command, cwd=resolved)
    return allowed, resolved, reason


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------


def get_history_path() -> Path:
    """Return the path to the cron execution history file."""
    return get_data_dir() / "cron_history.jsonl"


def append_history(entry: dict[str, Any]) -> None:
    """Append one execution record to the history log."""
    path = get_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def load_history(
    *, limit: int = 50, job_name: str | None = None
) -> list[dict[str, Any]]:
    """Load the most recent execution history entries."""
    path = get_history_path()
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if job_name and entry.get("name") != job_name:
            continue
        entries.append(entry)
    return entries[-limit:]


# ---------------------------------------------------------------------------
# PID file helpers
# ---------------------------------------------------------------------------


def get_pid_path() -> Path:
    """Return the scheduler PID file path."""
    return get_data_dir() / "cron_scheduler.pid"


def read_pid() -> int | None:
    """Read the PID of a running scheduler, or None."""
    path = get_pid_path()
    if not path.exists():
        return None
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None
    try:
        os.kill(pid, 0)
    except OSError:
        logger.debug("Removed stale scheduler PID file (pid=%d)", pid)
        path.unlink(missing_ok=True)
        return None
    return pid


def write_pid() -> None:
    """Write the current process PID."""
    path = get_pid_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(os.getpid()) + "\n", encoding="utf-8")


def remove_pid() -> None:
    """Remove the PID file."""
    get_pid_path().unlink(missing_ok=True)


def is_scheduler_running() -> bool:
    """Return True if a scheduler process is alive."""
    return read_pid() is not None


def stop_scheduler() -> bool:
    """Send SIGTERM to the running scheduler. Returns True if killed."""
    pid = read_pid()
    if pid is None:
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        remove_pid()
        return False
    for _ in range(10):
        try:
            os.kill(pid, 0)
        except OSError:
            remove_pid()
            return True
        time.sleep(0.2)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    remove_pid()
    return True


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------


def _record_run(name: str, *, success: bool, entry: dict[str, Any]) -> None:
    """Persist the bookkeeping for one finished job. NEVER raises.

    ⚠ WHAT THIS FIXES, AND — READ THIS — WHAT IT DOES NOT.
    ------------------------------------------------------
    FIXES: `mark_job_run` and `append_history` were called bare at all four
    exit paths of `execute_job` (blocked / timeout / error / success). Either
    can raise — `save_cron_jobs` on a full disk, `next_run_time` on an invalid
    `gateway.cron_timezone` — and the exception escaped `execute_job` into the
    scheduler's `asyncio.gather(..., return_exceptions=True)`. Two consequences:
    the history row and the failure notification for that job were SKIPPED
    (they come after `mark_job_run`), and the tick logged a bare "Unexpected
    error executing cron job".

    DOES NOT FIX: THE RE-EXECUTION. When `mark_job_run` fails, `next_run` is
    not advanced in the store. The job is still due on the next tick and its
    command RUNS AGAIN, every TICK_INTERVAL_SECONDS, for as long as the store
    stays unwritable. Guarding the exception makes that loud instead of
    silent; it does not stop it. Nothing in this function could — the state
    that decides dueness lives on disk, and the disk is what failed.

    The runaway is stopped separately, by the in-process occurrence memory in
    `_already_fired_this_occurrence`. This commit is deliberately only half of
    that fix, and says so rather than reading like the whole one.
    """
    try:
        mark_job_run(name, success=success)
    except Exception:
        logger.exception(
            "Job %r: could not persist last_run/next_run. The history row and "
            "any failure notification below still happen, but next_run was NOT "
            "advanced — this job remains DUE and will be re-dispatched until "
            "the store is writable again.",
            name,
        )
    try:
        append_history(entry)
    except Exception:
        logger.exception("Job %r: could not append the history row", name)


async def execute_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run a single cron job and return a history entry."""
    name = job["name"]
    command = job["command"]
    # Resolved through the SAME function the create paths use. Jobs persisted
    # before that existed carry a relative value or no key at all, and this is
    # the line that gives them an absolute, gateable one WITHOUT rewriting
    # their stored row — the persisted data is left exactly as the operator
    # wrote it; only the evaluation is normalised.
    resolved_cwd = resolve_cron_cwd(job.get("cwd"))
    cwd = Path(resolved_cwd)
    started_at = datetime.now(timezone.utc)

    # PAUSE EVERYTHING (engine/pause.py): a job due while paused is skipped and recorded, never saved up. Its next
    # run moves on to the next time on its schedule; nothing failed, so nothing is notified.
    from prometheus.engine import pause as _pause

    if (_paused := _pause.current()) is not None:
        logger.info("Cron job %r skipped: Prometheus is paused", name)
        entry = {
            "name": name, "command": command, "cwd": resolved_cwd,
            "started_at": started_at.isoformat(), "ended_at": datetime.now(timezone.utc).isoformat(),
            "returncode": None, "status": "skipped", "stdout": "",
            "stderr": f"Skipped: Prometheus is paused (since {_paused.since:.0f}); not run, and not saved up.",
        }
        try:
            mark_job_run(name, success=False, status="skipped")
        except Exception:
            logger.exception("Job %r: could not record the skip", name)
        try:
            append_history(entry)
        except Exception:
            logger.exception("Job %r: could not append the history row", name)
        return entry

    # SECURITY: vet the command at system (restricted) trust BEFORE spawning a
    # shell. Cron is unattended, so a non-ALLOW decision refuses execution — cron
    # is not a SecurityGate bypass. Covers the scheduler loop, run-now, and any
    # job created outside the API.
    #
    # THIS IS THE TOTAL INVARIANT. The create paths reject a denied cwd up
    # front, but only this one covers jobs written before the check existed —
    # and the next creation path somebody adds. A create-only fix looks
    # complete and silently misses every row already on disk.
    allowed, reason = vet_cron_command(command, cwd=resolved_cwd)
    if not allowed:
        logger.warning(
            "Cron job %r BLOCKED by SecurityGate (cwd=%s): %s",
            name, resolved_cwd, reason,
        )
        entry = {
            "name": name,
            "command": command,
            "cwd": resolved_cwd,
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "returncode": 126,
            "status": "blocked",
            "stdout": "",
            "stderr": f"SecurityGate refused this command at system trust: {reason}",
        }
        _record_run(name, success=False, entry=entry)
        await _maybe_notify_failure(entry)
        return entry

    # THE SHELL FLOOR, BY PROVENANCE. A job the MODEL created (cron_create
    # stores origin "model") runs behind the bash tool's read and write floors
    # with its scrubbed environment (security/shell_floor.py); a required
    # floor that is unavailable refuses the run like the gate does. Every
    # other job — the operator's, and every job stored before origin existed —
    # runs as before: the operator's jobs need the environment and the
    # writes the floor removes. But not in a login shell: a login file a
    # floored shell could write would run here unconfined.
    #
    # `python3` in an OPERATOR's job is the daemon's own interpreter
    # (utils/job_python.py): bare python3 under the daemon's inherited
    # PYTHONNOUSERSITE=1 is the system interpreter without its packages.
    # NOT in a model's job: that is model-run code, and model-run code never
    # gets the daemon's venv interpreter (Will, 2026-10-04 — the reason
    # background tasks don't get it either: `python3 -m pip install` would
    # land in the production venv). Vetted, logged and recorded as written.
    from prometheus.gateway.cron_service import is_model_job
    from prometheus.security.shell_floor import (
        ShellFloorRefused,
        floored_argv,
        model_shell_env,
    )
    from prometheus.security.unconfined_shell import UNCONFINED_SHELL, unconfined_shell_env
    from prometheus.utils.job_python import job_shell_command

    try:
        if is_model_job(job):
            argv, _floors = floored_argv(command, cwd=resolved_cwd)
            env = model_shell_env()
        else:
            # Outside the floor, so no login file runs first (security/unconfined_shell.py): the daemon's own
            # environment, minus BASH_ENV and ENV.
            argv = [*UNCONFINED_SHELL, job_shell_command(command)]
            env = unconfined_shell_env()
    except ShellFloorRefused as exc:
        logger.warning("Cron job %r REFUSED by the shell floor: %s", name, exc)
        entry = {
            "name": name,
            "command": command,
            "cwd": resolved_cwd,
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "returncode": 126,
            "status": "blocked",
            "stdout": "",
            "stderr": str(exc),
        }
        _record_run(name, success=False, entry=entry)
        await _maybe_notify_failure(entry)
        return entry

    logger.info("Executing cron job %r: %s", name, command)
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=env,
            # Own session, no stdin. A cron job the model created runs behind the floor, but the daemon may be
            # started in a terminal (the README quick start runs `oara daemon` there); a child left in the daemon's
            # session could then type into that terminal. start_new_session severs the controlling terminal and
            # DEVNULL stops it reading the keyboard. Its own session also lets a timeout kill the whole job tree.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=300,
        )
    except asyncio.CancelledError:
        # Own session (above), so a terminal Ctrl+C or a daemon shutdown no longer reaches the job through the
        # terminal. Before, a signal to the daemon's process group stopped it; now nothing would, so kill its whole
        # group here — as the poll predicate does (tasks/watchers.py) — then let the cancellation propagate. Closing
        # the terminal while the job runs can still leave it, like the predicate.
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        raise
    except asyncio.TimeoutError:
        # start_new_session made the job its own process-group leader, so kill the whole tree, not just the shell:
        # a timed-out job leaves no child behind. A group whose process is already gone is harmless (ignored below).
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            try:
                await process.wait()
            except Exception:
                pass
        entry = {
            "name": name,
            "command": command,
            "cwd": resolved_cwd,
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "returncode": -1,
            "status": "timeout",
            "stdout": "",
            "stderr": "Job timed out after 300s",
        }
        _record_run(name, success=False, entry=entry)
        await _maybe_notify_failure(entry)
        return entry
    except Exception as exc:
        entry = {
            "name": name,
            "command": command,
            "cwd": resolved_cwd,
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "returncode": -1,
            "status": "error",
            "stdout": "",
            "stderr": str(exc),
        }
        _record_run(name, success=False, entry=entry)
        await _maybe_notify_failure(entry)
        return entry

    success = process.returncode == 0
    entry = {
        "name": name,
        "command": command,
        "cwd": resolved_cwd,
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "returncode": process.returncode,
        "status": "success" if success else "failed",
        "stdout": (
            stdout.decode("utf-8", errors="replace")[-2000:] if stdout else ""
        ),
        "stderr": (
            stderr.decode("utf-8", errors="replace")[-2000:] if stderr else ""
        ),
    }
    _record_run(name, success=success, entry=entry)
    await _maybe_notify_failure(entry)
    logger.info(
        "Job %r finished: %s (rc=%s)", name, entry["status"], process.returncode
    )
    return entry


# ---------------------------------------------------------------------------
# Scheduler loop
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# In-process occurrence memory — the thing that actually stops the runaway
# ---------------------------------------------------------------------------
#
# ⚠ THIS IS IN-PROCESS STATE AND NOT DURABLE, DELIBERATELY.
#
# It does NOT survive a daemon restart, and that is correct rather than a
# limitation to be fixed later. The durable record of what has run is the
# store; a restart re-reads it and starts from what it says. This map exists
# only to stop ONE process from dispatching the SAME scheduled occurrence
# twice while the store is unwritable. Do not mistake it for persistence and
# do not add persistence to it — a durable copy would need its own
# reconciliation with the store, which is the problem it is standing in for.
#
# WHY IT IS NEEDED. `mark_job_run` advances `next_run` and saves. If the save
# fails (full disk) or the recompute fails (invalid `gateway.cron_timezone`),
# `next_run` in the store stays at the instant that made the job due. The job
# is therefore still due on the next tick, and its COMMAND RUNS AGAIN — every
# TICK_INTERVAL_SECONDS, indefinitely. Measured: 5 ticks, 5 executions.
#
# Guarding the exception (see `_record_run`) makes that loud. It does not stop
# it, because the state that decides dueness is the state that failed to
# write.
#
# THE KEY IS THE SCHEDULED FIRE TIME, NOT THE WALL CLOCK, AND NOT `next_run`.
# Using the wall clock would suppress nothing (it differs every tick). Using
# the stored `next_run` would suppress EVERYTHING after the first failure —
# it is frozen precisely because persistence broke, so every later occurrence
# would look like a repeat of the first and the job would never run again.
# Deriving it from the cron expression gives one key per scheduled slot, which
# is what "this occurrence already fired" actually means: a job whose store is
# broken still runs once per slot, and never twice in one.
_fired_occurrences: dict[str, str] = {}


def _occurrence_key(job: dict[str, Any], now: datetime) -> str | None:
    """The most recent scheduled instant at or before *now*, as an ISO string.

    ``None`` when the schedule cannot be evaluated at all — the caller then
    declines to suppress, because a key it could not compute is not evidence
    that this occurrence already ran.
    """
    schedule = job.get("schedule", "")
    if not schedule:
        return None
    try:
        from croniter import croniter
    except Exception:  # pragma: no cover - croniter is a hard dependency
        return None

    base = now
    try:
        from prometheus.gateway.cron_service import _default_cron_tz

        base = now.astimezone(_default_cron_tz())
    except Exception:
        # An unresolvable `gateway.cron_timezone` is one of the two failures
        # that CAUSE the runaway, so this key has to be computable without it.
        # UTC is used only for DE-DUPLICATION: the key must be stable within a
        # slot and different between slots, and it is, in any timezone.
        #
        # This is NOT a silent fallback for scheduling. `_default_cron_tz`
        # still raises on the scheduling path and that behaviour is unchanged
        # and documented — the loud failure stays loud.
        base = now.astimezone(timezone.utc)

    try:
        return croniter(schedule, base).get_prev(datetime).isoformat()
    except Exception:
        return None


def _suppress_already_fired(
    due: list[dict[str, Any]], now: datetime
) -> list[dict[str, Any]]:
    """Drop jobs this process already dispatched for the same occurrence.

    Suppression is LOGGED AT WARNING with the job and the occurrence key. It
    is a symptom of a store that is not being written — silently swallowing a
    symptom is how the next invisible defect gets planted.
    """
    keep: list[dict[str, Any]] = []
    for job in due:
        name = job.get("name", "")
        key = _occurrence_key(job, now)
        if key is not None and _fired_occurrences.get(name) == key:
            logger.warning(
                "Cron job %r SUPPRESSED for occurrence %s: this process already "
                "dispatched that scheduled occurrence, but the job is still due "
                "in the store. next_run was not advanced — the store is not "
                "being written. The job will run again at its NEXT scheduled "
                "occurrence; fix the store to restore normal scheduling.",
                name, key,
            )
            continue
        keep.append(job)
    return keep


def _remember_dispatch(job: dict[str, Any], now: datetime) -> None:
    """Record the occurrence being dispatched. Called BEFORE execution.

    Before, not after: a job that crashes mid-execution has still consumed its
    occurrence, and re-running it on the next tick would be the same runaway
    by a different route.
    """
    key = _occurrence_key(job, now)
    if key is not None:
        _fired_occurrences[job.get("name", "")] = key


def _jobs_due(
    jobs: list[dict[str, Any]], now: datetime
) -> list[dict[str, Any]]:
    """Return jobs whose next_run is at or before *now*."""
    due: list[dict[str, Any]] = []
    for job in jobs:
        if not job.get("enabled", True):
            continue
        schedule = job.get("schedule", "")
        if not validate_cron_expression(schedule):
            continue
        next_run_str = job.get("next_run")
        if not next_run_str:
            continue
        try:
            next_run = datetime.fromisoformat(next_run_str)
            if next_run.tzinfo is None:
                next_run = next_run.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            continue
        if next_run <= now:
            due.append(job)
    return due


async def run_scheduler_loop(*, once: bool = False, own_signals: bool = True) -> None:
    """Main scheduler loop. Runs until cancelled or *once* is True (test mode).

    ``own_signals`` — asyncio allows exactly ONE callback per signal per
    loop, so registering here REPLACES whatever the embedding process
    installed. Standalone runs keep the default and own their shutdown;
    the daemon passes ``False`` (FIRSTLIGHT FL-1: this registration —
    running after the daemon's own — was silently stealing SIGTERM/SIGINT,
    so the daemon's shutdown_event never fired and the process hung until
    SIGKILL). Embedded, the loop ends via task cancellation like every
    other daemon task.
    """
    shutdown = asyncio.Event()

    def _on_signal() -> None:
        logger.info("Cron scheduler received shutdown signal")
        shutdown.set()

    if own_signals:
        try:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, _on_signal)
        except (NotImplementedError, RuntimeError):
            pass  # signal handlers may not work in all contexts

    write_pid()
    logger.info(
        "Cron scheduler started (pid=%d, tick=%ds)",
        os.getpid(),
        TICK_INTERVAL_SECONDS,
    )

    try:
        while not shutdown.is_set():
            now = datetime.now(timezone.utc)
            # Replay anything the gateway refused while it was down. Cheap
            # no-op on the empty spool, which is the normal case.
            try:
                await flush_undelivered()
            except Exception:
                logger.exception("Undelivered-notification replay failed")
            jobs = load_cron_jobs()
            due = _jobs_due(jobs, now)

            due = _suppress_already_fired(due, now)

            if due:
                logger.info("Tick: %d job(s) due", len(due))
                for job in due:
                    _remember_dispatch(job, now)
                results = await asyncio.gather(
                    *(execute_job(job) for job in due), return_exceptions=True
                )
                for result in results:
                    if isinstance(result, BaseException):
                        logger.error(
                            "Unexpected error executing cron job: %s", result
                        )

            if once:
                break

            try:
                await asyncio.wait_for(
                    shutdown.wait(), timeout=TICK_INTERVAL_SECONDS
                )
            except asyncio.TimeoutError:
                pass
    finally:
        remove_pid()
        logger.info("Cron scheduler stopped")


def scheduler_status() -> dict[str, Any]:
    """Return a status dict about the scheduler."""
    pid = read_pid()
    log_path = get_logs_dir() / "cron_scheduler.log"
    jobs = load_cron_jobs()
    enabled = [j for j in jobs if j.get("enabled", True)]
    return {
        "running": pid is not None,
        "pid": pid,
        "total_jobs": len(jobs),
        "enabled_jobs": len(enabled),
        "log_file": str(log_path),
        "history_file": str(get_history_path()),
    }
