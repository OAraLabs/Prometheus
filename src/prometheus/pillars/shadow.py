"""The shadow seam: consult a local pillar, RECORD its answer, and (help mode only) show a pick.

This is the observe-only deployment hooks/1.0 prescribes for a local pillar
(such as an act-or-abstain classifier or an advisory fast-decision pillar).
The daemon sends decision requests to the locally configured subprocess in
``pillars.shadow.command`` over NDJSON stdin/stdout, records one strictly
content-free ``hook_calls`` telemetry row with ``applied = 0``, and discards
the reply. The turn behaves byte-identically whether this seam is on or off.

What is sent, to which process, and when
----------------------------------------
Every request goes ONLY to the local subprocess configured by
``pillars.shadow.command`` (spawned with a scrubbed environment containing no
daemon secrets). Never point content-bearing shadow points at a hosted API.

- ``tool_choice`` (at ``before_model_call``): always content-free daemon facts
  (``goal: ""``, tool names, prior call outcomes/sizes, round index).
- ``skill_surface`` (at ``turn_start``): skill catalog ids/descriptions plus
  the owner's request ``goal`` — **empty unless** ``pillars.shadow.content`` is
  explicitly ``true`` AND the session is not ephemeral.
- ``tool_surface`` (at ``turn_start``): registered non-core/deferred tool
  ids/descriptions plus ``goal`` — **empty unless** ``pillars.shadow.content``
  is explicitly ``true`` AND the session is not ephemeral.
- ``pre_tool_guard`` (at ``pre_tool_use``, only after open ``SecurityGate``
  allows or asks, never on ``DENY``): tool metadata plus ``goal``, recent
  ``history`` (prior tool outputs), and ``facts.tool_input_preview`` — **all
  empty unless** ``pillars.shadow.content`` is explicitly ``true`` AND the
  session is not ephemeral.

When ``pillars.shadow.content`` is ``true`` on a non-ephemeral turn, every
content field (``goal``, prior tool outputs, and tool inputs) is passed
through the same secret redaction used for approval cards
(``permissions/argument_view.py`` + ``permissions/audit.AuditLogger``) and
length-bounded before leaving the daemon. **Additionally, the pillar must
explicitly declare ``{"network": "loopback-only"}`` in its startup ``hello``
frame**; if that declaration is missing or anything else, Prometheus logs a
WARNING and strips all content fields to empty before writing to the pillar's
stdin. As noted in ``argument_view.py``, pattern/name redaction cannot catch an
arbitrary unlabelled passphrase, so ``pillars.shadow.content`` defaults to
``false`` and the pillar process must remain local. Telemetry rows written to
``hook_calls`` are ALWAYS content-free regardless of ``pillars.shadow.content``.

Design constraints, each load-bearing:

- **The daemon never imports the pillar.** Closed advises, open decides: the
  pillar is a separate process reached over a transport (a subprocess speaking
  NDJSON, or an in-proc stub in tests).
- **Off the critical path.** The consult is enqueued to a bounded background
  worker; the turn does not wait for it. A slow or dead pillar can only cost
  a dropped shadow row, never turn latency — and a full queue DROPS and counts
  (loud-failure), it never blocks the loop.
- **Default off, one None-check.** ``observe()`` returns False unless the
  config enabled it AND a pillar loaded, so the disabled path is a single
  falsy check on the hot loop, not a try/except or a dict build.
- **Acts only in help mode, and only by suggesting a skill.** With
  ``pillars.shadow.apply`` empty (the default, "watch") the answer is recorded
  and discarded: no code path leads from a pillar reply to the request. Help
  mode (``apply: [skill_surface]``; ``tool_surface`` and ``pre_tool_guard``
  stay record-only and are refused there) lets the turn wait a short fixed
  time for the skill pick (``pillars/help.py``). A pick at or above
  ``skill_min_confidence`` of a skill the run already allows becomes
  request-only text the daemon writes itself (the skill's name and
  description); the pillar's own words never reach the model, and every call
  still goes through the gate and approvals. ``applied`` is set to 1 only on a
  row whose pick was really shown.

The ``hook_calls`` table is created LAZILY by this module, only on the first
recorded row, and lives in telemetry.db beside the v2 tables. It is
deliberately NOT added to the tracker's schema or the v2 writer's
``V2_TABLES``: those are pinned by existing tests, and a shadow row must not
perturb the migration contract when the feature is off.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import logging
import math
import os
import queue
import re
import shlex
import signal
import sqlite3
import subprocess
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Contract this seam speaks. Recorded on every row so a reader can tell a
#: shadow row from a future authority row.
CONTRACT = "hooks/1.0"
#: Supported observe-only shadow decision points.
POINT_TOOL_CHOICE = "tool_choice"
POINT_SKILL_SURFACE = "skill_surface"
POINT_TOOL_SURFACE = "tool_surface"
POINT_PRE_TOOL_GUARD = "pre_tool_guard"
VALID_SHADOW_POINTS: frozenset[str] = frozenset({
    POINT_TOOL_CHOICE,
    POINT_SKILL_SURFACE,
    POINT_TOOL_SURFACE,
    POINT_PRE_TOOL_GUARD,
})
#: Default points match the three live observe-only decisions Instinct answers.
DEFAULT_SHADOW_POINTS: tuple[str, ...] = (
    POINT_SKILL_SURFACE,
    POINT_TOOL_SURFACE,
    POINT_PRE_TOOL_GUARD,
)
#: Points whose picks help mode may show to the model (``pillars.shadow.apply``):
#: skills only. ``tool_surface`` and ``pre_tool_guard`` stay record-only.
APPLICABLE_POINTS: tuple[str, ...] = (POINT_SKILL_SURFACE,)
#: ``pillars.shadow.skill_min_confidence``: a skill pick below it is not shown.
DEFAULT_SKILL_MIN_CONFIDENCE = 0.40
#: Cap skill/tool options to leave one code for explicit ``none`` inside 256-code models.
_MAX_SKILL_OPTIONS = 255
_MAX_TOOL_OPTIONS = 255
#: Bound untrusted content preview sizes sent to a local shadow pillar.
_MAX_SHADOW_TEXT_CHARS = 2000
_MAX_SHADOW_DESC_CHARS = 180
#: Strict machine-code pattern for pillar-supplied reason_code / error codes.
#: Free text (spaces, quotes, echoed user requests) is dropped to None so
#: telemetry.db and daemon logs stay strictly content-free.
_REASON_CODE_RE = re.compile(r"^[a-z0-9_.:-]{1,64}$")
#: Safe identifier shape for pillar-reported backend name / version metadata. A model id may carry its pinned
#: revision (``org/model@<hex commit>``), as Instinct's does; nothing else may contain an ``@``.
_BACKEND_ID_RE = re.compile(r"^[A-Za-z0-9_.+:/-]{1,64}(?:@[0-9a-f]{7,64})?$")
_MAX_SHADOW_HISTORY_ITEMS = 4
#: Pre-redaction bound per half-end (matches ``argument_view._REDACT_CAP``) so
#: huge strings never stall regex redaction.
_SHADOW_REDACT_CAP = 8192
#: Startup ``hello`` frame ``network`` value required before any content field
#: (``goal``, ``history``, ``facts.tool_input_preview``) is sent to a pillar.
REQUIRED_CONTENT_NETWORK = "loopback-only"

#: Bounded startup deadline waiting for a pillar subprocess's initial ``hello``
#: line (runs on the background ``pillars-shadow`` thread; never blocks a turn).
DEFAULT_STARTUP_TIMEOUT_S = 30.0
_MIN_STARTUP_TIMEOUT_S = 1.0
_MAX_STARTUP_TIMEOUT_S = 120.0
#: Hard per-line cap for NDJSON frames from a pillar subprocess (prevents OOM on
#: noisy/malicious stdout without a newline).
_MAX_LINE_BYTES = 262_144
#: Maximum string length stored per pillar-supplied text column in hook_calls.
_MAX_STR_LEN = 256
#: Crash-loop guard: two consecutive failed consults OR five failed consults in
#: any 60-second sliding window disables the transport for the daemon's lifetime.
_CONSECUTIVE_FAILURE_LIMIT = 2
_WINDOW_FAILURE_LIMIT = 5
_WINDOW_SECONDS = 60.0
#: Total wall-clock budget for ShadowSeam.close() queue drain on daemon shutdown.
_CLOSE_DRAIN_BUDGET_S = 1.0
#: Minimal scrubbed environment allowlist for pillar subprocesses (never leaks
#: PROMETHEUS_API_TOKEN, LLM keys, or gateway bot tokens).
_SUBPROCESS_ENV_ALLOWLIST: frozenset[str] = frozenset({
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "SHELL",
    "TERM",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
})


def _scrubbed_subprocess_env() -> dict[str, str]:
    """Minimal safe environment for a local pillar subprocess — zero daemon secrets."""
    return {k: v for k, v in os.environ.items() if k in _SUBPROCESS_ENV_ALLOWLIST}


def _validate_command(raw_cmd: Any) -> tuple[str, ...]:
    """Parse and validate pillar command argv; returns () on invalid input."""
    if isinstance(raw_cmd, str):
        try:
            parts = tuple(shlex.split(raw_cmd))
        except ValueError:
            return ()
    elif isinstance(raw_cmd, (list, tuple)):
        if not all(isinstance(c, str) for c in raw_cmd):
            return ()
        parts = tuple(raw_cmd)
    else:
        return ()
    if not parts:
        return ()
    if any(not p or "\x00" in p for p in parts):
        return ()
    if parts[0].startswith("-"):
        return ()
    return parts


def _validate_points(raw_points: Any) -> tuple[str, ...]:
    """Parse ``pillars.shadow.points``. Unknown entries are dropped, order preserved."""
    if raw_points is None:
        return DEFAULT_SHADOW_POINTS
    if isinstance(raw_points, str):
        candidates: Sequence[Any] = [p.strip() for p in raw_points.split(",") if p.strip()]
    elif isinstance(raw_points, (list, tuple)):
        candidates = raw_points
    else:
        return DEFAULT_SHADOW_POINTS
    seen: set[str] = set()
    out: list[str] = []
    for item in candidates:
        if isinstance(item, str) and item in VALID_SHADOW_POINTS and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _validate_apply(raw_apply: Any) -> tuple[str, ...]:
    """Parse ``pillars.shadow.apply``: only ``skill_surface`` is kept.

    ``tool_surface`` and ``pre_tool_guard`` are refused with a warning (they stay
    record-only), as is anything else. Default and anything unreadable: ``()``, watch.
    """
    if raw_apply is None:
        return ()
    if isinstance(raw_apply, str):
        candidates: Sequence[Any] = [p.strip() for p in raw_apply.split(",") if p.strip()]
    elif isinstance(raw_apply, (list, tuple)):
        candidates = raw_apply
    else:
        log.warning("pillars.shadow.apply must be a list; ignoring it (nothing is applied)")
        return ()
    out: list[str] = []
    for item in candidates:
        if item in APPLICABLE_POINTS:
            if item not in out:
                out.append(item)
        elif item in (POINT_TOOL_SURFACE, POINT_PRE_TOOL_GUARD):
            log.warning("pillars.shadow.apply: %s stays record-only; ignoring it", item)
        else:
            log.warning("pillars.shadow.apply: %r is not skill_surface; ignoring it", str(item)[:64])
    return tuple(out)


def _validate_min_confidence(raw: Any) -> float:
    """Parse ``pillars.shadow.skill_min_confidence``: a number from 0 to 1, else the default 0.40."""
    if isinstance(raw, bool):
        return DEFAULT_SKILL_MIN_CONFIDENCE
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_SKILL_MIN_CONFIDENCE
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        log.warning("pillars.shadow.skill_min_confidence must be from 0 to 1; using %.2f",
                    DEFAULT_SKILL_MIN_CONFIDENCE)
        return DEFAULT_SKILL_MIN_CONFIDENCE
    return value


@dataclass(frozen=True, slots=True)
class ShadowConfig:
    """What the ``pillars.shadow`` config block resolves to.

    ``enabled`` False (the default) means ``observe()`` is a no-op. When True,
    ``command`` is the argv that starts the pillar server speaking the NDJSON
    protocol. ``db_path`` is telemetry.db. ``points`` selects which observe-only
    points fire (defaults to ``("skill_surface", "tool_surface",
    "pre_tool_guard")``). ``content`` defaults to ``False``: when False,
    content-bearing points send empty ``goal``, ``history``, and
    ``tool_input_preview`` just like ephemeral sessions. ``apply`` (default
    ``()``, watch) names the points whose confident picks help mode shows to the
    model: ``skill_surface`` only. ``skill_min_confidence`` (default 0.40) is the
    lowest confidence of a skill pick that is shown.
    """

    enabled: bool = False
    command: tuple[str, ...] = ()
    db_path: Path | None = None
    #: Seconds to wait for one reply before dropping the shadow consult.
    timeout_s: float = 2.0
    #: Seconds to wait for a newly spawned pillar subprocess's initial ``hello``
    #: line (runs on the background ``pillars-shadow`` thread; never blocks a turn).
    startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S
    #: How many unconsulted requests may queue before new ones are dropped.
    max_queue: int = 256
    pillar: str = "instinct"
    points: tuple[str, ...] = DEFAULT_SHADOW_POINTS
    #: Separate opt-in to send redacted, bounded user/tool content to the local pillar.
    content: bool = False
    #: Help mode: the points whose picks may be shown (``skill_surface`` only).
    apply: tuple[str, ...] = ()
    #: Help mode: a skill pick below this confidence is not shown.
    skill_min_confidence: float = DEFAULT_SKILL_MIN_CONFIDENCE


def load_shadow_config(config: Mapping[str, Any] | None) -> ShadowConfig:
    """Read ``pillars.shadow`` from the daemon config. Off unless explicitly on.

    Every key has a literal code default equal to ``config/prometheus.yaml.default``.
    """
    if not isinstance(config, Mapping):
        return ShadowConfig()
    pillars_cfg = config.get("pillars") or {}
    if not isinstance(pillars_cfg, Mapping):
        return ShadowConfig()
    block = pillars_cfg.get("shadow") or {}
    if not isinstance(block, Mapping):
        return ShadowConfig()
    enabled = block.get("enabled", False) is True
    content = block.get("content", False) is True
    raw_cmd = block.get("command", [])
    command = _validate_command(raw_cmd)
    raw_timeout = block.get("timeout_s", 2.0)
    try:
        timeout_s = float(raw_timeout)
    except (TypeError, ValueError):
        timeout_s = 2.0
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        timeout_s = 2.0
    raw_startup_timeout = block.get("startup_timeout_s", 30.0)
    try:
        startup_timeout_s = float(raw_startup_timeout)
    except (TypeError, ValueError):
        startup_timeout_s = 30.0
    if not math.isfinite(startup_timeout_s):
        startup_timeout_s = 30.0
    startup_timeout_s = max(_MIN_STARTUP_TIMEOUT_S, min(_MAX_STARTUP_TIMEOUT_S, startup_timeout_s))
    raw_max_q = block.get("max_queue", 256)
    try:
        max_queue = int(raw_max_q)
    except (TypeError, ValueError):
        max_queue = 256
    if max_queue < 1:
        max_queue = 1
    pillar = str(block.get("pillar", "instinct"))
    points = _validate_points(
        block.get("points", ["skill_surface", "tool_surface", "pre_tool_guard"])
    )
    apply = _validate_apply(block.get("apply", []))
    skill_min_confidence = _validate_min_confidence(block.get("skill_min_confidence", 0.40))
    db = block.get("db_path", None)
    if not enabled:
        # Off by default: return immediately without importing config.paths or
        # touching the filesystem.
        return ShadowConfig(
            enabled=False,
            command=command,
            db_path=Path(db).expanduser() if isinstance(db, str) and db.strip() else None,
            timeout_s=timeout_s,
            startup_timeout_s=startup_timeout_s,
            max_queue=max_queue,
            pillar=pillar,
            points=points,
            content=content,
            apply=apply,
            skill_min_confidence=skill_min_confidence,
        )
    db_path = Path(db).expanduser() if isinstance(db, str) and db.strip() else None
    if db_path is None:
        try:
            from prometheus.config.paths import get_config_dir

            db_path = get_config_dir() / "telemetry.db"
        except Exception:  # pragma: no cover - path resolution should not fail
            db_path = None
    return ShadowConfig(
        enabled=True,
        command=command,
        db_path=db_path,
        timeout_s=timeout_s,
        startup_timeout_s=startup_timeout_s,
        max_queue=max_queue,
        pillar=pillar,
        points=points,
        content=content,
        apply=apply,
        skill_min_confidence=skill_min_confidence,
    )


def _request_has_content(payload: Mapping[str, Any]) -> bool:
    """True if *payload* carries any non-empty user/tool/catalog content field."""
    if payload.get("goal"):
        return True
    history = payload.get("history")
    if isinstance(history, Sequence) and not isinstance(history, (str, bytes)) and len(history) > 0:
        return True
    facts = payload.get("facts")
    if isinstance(facts, Mapping) and facts.get("tool_input_preview"):
        return True
    if payload.get("point") in (POINT_SKILL_SURFACE, POINT_TOOL_SURFACE):
        opts = payload.get("options")
        if isinstance(opts, Sequence) and not isinstance(opts, (str, bytes)):
            if any(isinstance(o, Mapping) and bool(o.get("description")) for o in opts):
                return True
    return False


def _strip_request_content(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of *payload* with all content fields (including catalog descriptions) blanked out."""
    out = dict(payload)
    if "goal" in out:
        out["goal"] = ""
    if "history" in out:
        out["history"] = []
    if out.get("point") in (POINT_SKILL_SURFACE, POINT_TOOL_SURFACE):
        raw_opts = out.get("options")
        if isinstance(raw_opts, Sequence) and not isinstance(raw_opts, (str, bytes)):
            out["options"] = [
                {**dict(o), "description": ""} if isinstance(o, Mapping) else o
                for o in raw_opts
            ]
    raw_facts = out.get("facts")
    if isinstance(raw_facts, Mapping):
        facts = dict(raw_facts)
        if "tool_input_preview" in facts:
            facts["tool_input_preview"] = ""
        if "content_sent" in facts:
            facts["content_sent"] = False
        out["facts"] = facts
    return out


class Transport:
    """One request in, one reply out. The seam's only view of the pillar."""

    #: Declared network posture from the pillar's startup ``hello`` frame
    #: (e.g. ``"loopback-only"``). Content fields are sent only when this equals
    #: :data:`REQUIRED_CONTENT_NETWORK`.
    declared_network: str | None = None

    def consult(self, payload: Mapping[str, Any], timeout_s: float) -> Mapping[str, Any] | None:
        """Return the reply mapping, or None on any failure (timeout, EOF, bad
        line). Never raises: a broken pillar costs a dropped shadow row, not a
        turn. The failure reason is logged at WARNING (loud, not silent)."""
        raise NotImplementedError

    def close(self) -> None:
        pass


def _kill_proc_group(proc: subprocess.Popen[bytes], *, graceful: bool) -> None:
    """Stop a pillar process and its entire process group, closing pipes cleanly."""
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None

    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    if graceful and proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass

    if proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    elif pgid is not None:
        # Even if the leader exited, ensure grandchildren in the group do not linger.
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass


class SubprocessTransport(Transport):
    """A long-lived pillar process speaking NDJSON over its stdio.

    One line per request, one line per reply, matched on the request's ``id``.
    The process is started lazily on the first consult in its own process group
    with a scrubbed environment (zero daemon secrets). A crash-looping pillar
    (2 consecutive failed consults or 5 failures in 60 s) disables the transport
    for the life of the daemon.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
    ) -> None:
        validated = _validate_command(list(command))
        if not validated:
            raise ValueError(f"invalid pillar command: {command!r}")
        self._command = list(validated)
        self._env = dict(env) if env is not None else None
        try:
            parsed_startup = float(startup_timeout_s)
        except (TypeError, ValueError):
            parsed_startup = DEFAULT_STARTUP_TIMEOUT_S
        if not math.isfinite(parsed_startup):
            parsed_startup = DEFAULT_STARTUP_TIMEOUT_S
        self._startup_timeout_s = max(
            _MIN_STARTUP_TIMEOUT_S, min(_MAX_STARTUP_TIMEOUT_S, parsed_startup)
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._disabled = False
        #: True once close() ran: a closed transport is disabled too, but it did not trip the crash guard.
        self._closed = False
        self._consecutive_deaths = 0
        self._recent_failures: deque[float] = deque()
        self.declared_network: str | None = None
        self._warned_network = False
        #: Where the process is, for the settings view (GET /api/pillars): ``idle`` (not started, or it
        #: exited and starts again on the next consult), ``starting`` (waiting for its hello) or ``running``.
        #: Plain attribute writes, read without the lock: a view may be one step stale, never torn.
        self.phase: str = "idle"
        #: What the last good hello said, kept after the process exits so the view can name the pillar
        #: (identifier-shaped only, like the hook_calls backend columns; None until it has started once).
        self.hello_version: str | None = None
        self.hello_model: str | None = None
        self.hello_network: str | None = None

    def _spawn(self) -> bool:
        self.phase = "starting"
        try:
            self._proc = subprocess.Popen(  # noqa: S603 - operator config, not model output
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=False,
                bufsize=0,
                start_new_session=True,
                env=self._env if self._env is not None else _scrubbed_subprocess_env(),
            )
        except OSError as exc:
            log.warning("pillars.shadow: cannot start %r: %s", self._command[:1], exc)
            self._proc = None
            self.phase = "idle"
            return False
        # Read the hello line so a server that can't load fails NOW, named,
        # instead of silently hanging on the first consult.
        try:
            assert self._proc.stdout is not None
            line = _readline_with_timeout(self._proc.stdout, self._startup_timeout_s)
            if line is None or not line.strip():
                log.warning("pillars.shadow: %r sent no hello", self._command[:1])
                self._kill()
                return False
            hello = json.loads(line)
            if not isinstance(hello, Mapping) or not hello.get("hello"):
                log.warning("pillars.shadow: %r sent invalid hello", self._command[:1])
                self._kill()
                return False
            raw_backend = hello.get("backend")
            backend = raw_backend if isinstance(raw_backend, Mapping) else {}
            raw_net = hello.get("network")
            self.declared_network = (
                str(raw_net).strip() if isinstance(raw_net, str) and raw_net.strip() else None
            )
            self.hello_version = _backend_id(hello.get("version"))
            self.hello_model = _hello_model(backend)
            self.hello_network = self.declared_network
            self.phase = "running"
            log.info(
                "pillars.shadow: %s %s up (backend %s %s, network %s)",
                str(hello.get("package") or "")[:64],
                str(hello.get("version") or "")[:64],
                str(backend.get("name") or "")[:64],
                str(backend.get("version") or "")[:40],
                self.declared_network or "undeclared",
            )
        except (ValueError, OSError) as exc:
            log.warning("pillars.shadow: bad hello from %r: %s", self._command[:1], exc)
            self._kill()
            return False
        # NOTE: a successful spawn is NOT a successful consult — the pillar may
        # still die or hang on the request. The failure counter resets only on
        # a real reply, so a starts-fine-then-dies pillar accumulates toward
        # the disable threshold instead of hiding behind its own hello line.
        return True

    def _kill(self, *, graceful: bool = False) -> None:
        proc = self._proc
        self._proc = None
        self.declared_network = None
        self.phase = "idle"
        if proc is not None:
            _kill_proc_group(proc, graceful=graceful)

    def _note_failed_consult(self) -> None:
        """One consult ended with no reply (death, timeout, desync, bad frame).

        The crash-loop guard counts *consults*, not spawn attempts, and enforces
        both a consecutive-failure limit (2 in a row) and a sliding-window limit
        (5 failures within 60 s) so intermittent crashers also disable cleanly.
        """
        now = time.monotonic()
        self._consecutive_deaths += 1
        self._recent_failures.append(now)
        cutoff = now - _WINDOW_SECONDS
        while self._recent_failures and self._recent_failures[0] < cutoff:
            self._recent_failures.popleft()
        if (
            self._consecutive_deaths >= _CONSECUTIVE_FAILURE_LIMIT
            or len(self._recent_failures) >= _WINDOW_FAILURE_LIMIT
        ):
            self._disabled = True
            log.warning(
                "pillars.shadow: pillar failed (%d consecutive, %d in %.0fs); "
                "shadow disabled until the next daemon start",
                self._consecutive_deaths,
                len(self._recent_failures),
                _WINDOW_SECONDS,
            )

    def consult(self, payload: Mapping[str, Any], timeout_s: float) -> Mapping[str, Any] | None:
        with self._lock:
            if self._disabled:
                return None
            for _attempt in (0, 1):
                if self._proc is None or self._proc.poll() is not None:
                    self._kill()
                    if not self._spawn():
                        self._note_failed_consult()
                        return None
                outbound: Mapping[str, Any] = payload
                if _request_has_content(payload) and self.declared_network != REQUIRED_CONTENT_NETWORK:
                    if not self._warned_network:
                        self._warned_network = True
                        log.warning(
                            "pillars.shadow: pillar did not declare network=%r in hello "
                            "(got %r); sending empty content fields",
                            REQUIRED_CONTENT_NETWORK,
                            self.declared_network,
                        )
                    outbound = _strip_request_content(payload)
                self._next_id += 1
                rid = f"s{self._next_id}"
                wire = (json.dumps({"id": rid, "request": dict(outbound)}, sort_keys=True) + "\n").encode(
                    "utf-8"
                )
                try:
                    assert self._proc is not None and self._proc.stdin is not None
                    assert self._proc.stdout is not None
                    self._proc.stdin.write(wire)
                    self._proc.stdin.flush()
                    reply_line = _readline_with_timeout(self._proc.stdout, timeout_s)
                except (OSError, ValueError) as exc:
                    log.warning("pillars.shadow: consult write failed: %s", exc)
                    self._kill()
                    continue
                if reply_line is None:
                    log.warning("pillars.shadow: consult timed out or oversized after %.1fs", timeout_s)
                    # A late or truncated reply would desync the stream: restart clean.
                    self._kill()
                    continue
                try:
                    reply = json.loads(reply_line)
                except ValueError:
                    log.warning("pillars.shadow: reply was not JSON")
                    self._kill()
                    continue
                if not isinstance(reply, Mapping):
                    log.warning("pillars.shadow: reply was not a JSON object")
                    self._kill()
                    continue
                if reply.get("id") != rid:
                    # Desync (a stale late reply). Drop the pillar, not the turn.
                    log.warning("pillars.shadow: reply id mismatch; restarting pillar")
                    self._kill()
                    continue
                if reply.get("error"):
                    err_code = _reason_code(reply.get("error"))
                    if err_code is not None:
                        log.warning("pillars.shadow: pillar answered error code %s", err_code)
                    else:
                        log.warning("pillars.shadow: pillar answered error (free text omitted)")
                    # The pillar is alive and answered inside its deadline; the
                    # error is the detector's, recorded as such. Not a crash.
                    self._consecutive_deaths = 0
                    return None
                decision = reply.get("decision")
                self._consecutive_deaths = 0
                return decision if isinstance(decision, Mapping) else None
            # Both attempts ended without a reply: one failed consult.
            self._note_failed_consult()
            return None

    @property
    def stopped_after_errors(self) -> bool:
        """True when the crash-loop guard switched this transport off (not when close() did)."""
        return self._disabled and not self._closed

    def close(self) -> None:
        # Close pipes & kill process group even if another thread is blocked
        # reading inside consult(), then acquire the lock to finalize state.
        self._closed = True
        self._disabled = True
        proc = self._proc
        if proc is not None:
            _kill_proc_group(proc, graceful=True)
        with self._lock:
            self._kill(graceful=True)


def _readline_with_timeout(stream: Any, timeout_s: float, *, max_bytes: int = _MAX_LINE_BYTES) -> str | None:
    """Bounded NDJSON line read with a hard byte limit and deadline.

    Reads at most ``max_bytes + 1`` bytes from binary *stream*; if a line
    exceeds ``max_bytes`` without a newline, returns None so the caller kills
    the offending pillar instead of OOMing the daemon.
    """
    result: list[str | None] = [None]

    def _read() -> None:
        try:
            raw = stream.readline(max_bytes + 1)
            if not raw:
                result[0] = None
                return
            if isinstance(raw, str):
                raw_bytes = raw.encode("utf-8", errors="replace")
            else:
                raw_bytes = bytes(raw)
            if len(raw_bytes) > max_bytes and not raw_bytes.endswith(b"\n"):
                log.warning("pillars.shadow: reply line exceeded %d-byte cap; dropping", max_bytes)
                result[0] = None
                return
            result[0] = raw_bytes.decode("utf-8", errors="replace")
        except (OSError, ValueError):
            result[0] = None

    t = threading.Thread(target=_read, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        return None
    line = result[0]
    return line if line else None


# The shadow seam's own table. Columns follow hooks/1.0 section 13 (the
# `hook_calls` DDL) exactly. Created lazily by _Recorder on the first row, in
# the SAME telemetry.db the tracker owns (WAL, busy_timeout via the shared
# connect helper) but NOT in the tracker's schema scripts: with the feature off
# the table must not exist, and the pinned v2 migration test must never see it.
_HOOK_CALLS_DDL = """
CREATE TABLE IF NOT EXISTS hook_calls (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       REAL NOT NULL,
    contract        TEXT NOT NULL,
    event           TEXT NOT NULL,
    pillar          TEXT NOT NULL,
    pillar_version  TEXT,
    hook            TEXT,
    transport       TEXT,
    session_id      TEXT,
    turn_id         TEXT,
    round_index     INTEGER,
    deadline_ms     INTEGER,
    duration_ms     REAL,
    outcome         TEXT NOT NULL,
    verdict         TEXT,
    applied         INTEGER NOT NULL DEFAULT 0,
    decision_point  TEXT,
    choice          TEXT,
    confidence      REAL,
    backend         TEXT,
    backend_version TEXT,
    reason_code     TEXT
);
"""

_HOOK_CALLS_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_hook_calls_point ON hook_calls (decision_point);
CREATE INDEX IF NOT EXISTS idx_hook_calls_turn ON hook_calls (turn_id);
CREATE INDEX IF NOT EXISTS idx_hook_calls_outcome ON hook_calls (outcome);
"""


def _bounded_str(val: Any, limit: int = _MAX_STR_LEN) -> str | None:
    if val is None:
        return None
    if isinstance(val, (dict, list, tuple, set)):
        return None
    text = str(val)
    return text[:limit]


def _reason_code(val: Any) -> str | None:
    """Accept only short machine reason codes; drop pillar free text to None."""
    if not isinstance(val, str):
        return None
    return val if _REASON_CODE_RE.fullmatch(val) else None


def _backend_id(val: Any) -> str | None:
    """Accept only identifier-shaped backend name/version strings."""
    if not isinstance(val, str):
        return None
    return val if _BACKEND_ID_RE.fullmatch(val) else None


def _hello_model(backend: Mapping[str, Any]) -> str | None:
    """The model a hello's ``backend`` names, for the settings view.

    Instinct puts its decision backend in ``name`` and the model id in ``version``
    (``instinct.nemotron.skill``, ``<org>/<model>@<revision>``): a ``version`` with a repo id's
    slash is the model, shown without its revision. Otherwise the backend's own name is the best there is.
    """
    version = _backend_id(backend.get("version"))
    if version is not None and "/" in version:
        return version.partition("@")[0]
    return _backend_id(backend.get("name"))


def _allowed_choice_ids(request: Mapping[str, Any]) -> frozenset[str]:
    """Extract the exact option ids offered in *request*."""
    opts = request.get("options")
    if not isinstance(opts, Sequence) or isinstance(opts, (str, bytes)):
        return frozenset()
    return frozenset(
        o["id"]
        for o in opts
        if isinstance(o, Mapping) and isinstance(o.get("id"), str) and o["id"]
    )


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class _Recorder:
    """Writes shadow rows on the worker thread, through its own connection.

    One connection, one writer thread, WAL — the same substrate rules the v2
    writer follows. Rows are content-free by construction: the columns are the
    contract's, and nothing in this module ever puts a goal, a result or any
    conversation text into one.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._closed = False

    def _ensure(self) -> sqlite3.Connection:
        if self._conn is None:
            from prometheus.telemetry.db import connect_telemetry_db

            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = connect_telemetry_db(self._db_path)
            self._conn.executescript(_HOOK_CALLS_DDL)
            self._conn.executescript(_HOOK_CALLS_INDEXES)
        return self._conn

    def record(self, row: Mapping[str, Any]) -> int | None:
        """Insert one row; its id, or None when nothing was written."""
        with self._lock:
            if self._closed:
                return None
            try:
                conn = self._ensure()
                cols = list(row)
                cur = conn.execute(
                    f"INSERT INTO hook_calls ({', '.join(cols)}) "
                    f"VALUES ({', '.join('?' * len(cols))})",
                    [row[c] for c in cols],
                )
                conn.commit()
                return cur.lastrowid
            except (sqlite3.Error, OSError):
                log.warning("pillars.shadow: could not record a hook_calls row", exc_info=True)
                return None

    def mark_applied(self, row_id: int) -> None:
        """Set ``applied = 1`` on one row: help mode really showed its pick."""
        with self._lock:
            if self._closed:
                return
            try:
                conn = self._ensure()
                conn.execute("UPDATE hook_calls SET applied = 1 WHERE id = ?", (int(row_id),))
                conn.commit()
            except (sqlite3.Error, OSError, TypeError, ValueError):
                log.warning("pillars.shadow: could not mark a hook_calls row applied", exc_info=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None


@dataclass(frozen=True, slots=True)
class Pick:
    """What a consult answered, as help mode reads it: the recorded row's own fields.

    ``choice`` is already limited to the ids the request offered (``_row``); ``row_id``
    is the ``hook_calls`` row, for ``ShadowSeam.mark_applied``. ``goal_sent`` is True
    only when the pillar really saw the message (content on, and the pillar declared
    loopback-only): a pick made without it is never shown. Never any pillar text.
    """

    point: str | None
    outcome: str
    choice: str | None
    confidence: float | None
    row_id: int | None
    goal_sent: bool = False


@dataclass(frozen=True, slots=True)
class _MarkApplied:
    row_id: int


def _deliver(reply_to: concurrent.futures.Future[Pick | None] | None, pick: Pick | None) -> None:
    """Hand a pick to the turn waiting for it. A turn that stopped waiting cancelled it: a no-op."""
    if reply_to is None or reply_to.done():
        return
    try:
        reply_to.set_result(pick)
    except concurrent.futures.InvalidStateError:
        pass


@dataclass(frozen=True, slots=True)
class SeamStatus:
    """A seam's pillar as the settings view reports it (``ShadowSeam.status``). No content, no command."""

    phase: str = "idle"
    stopped_after_errors: bool = False
    version: str | None = None
    model: str | None = None
    network: str | None = None


@dataclass(slots=True)
class ShadowSeam:
    """The daemon's one shadow seam: a queue, a worker thread, a recorder.

    Built by ``build_shadow_seam`` at daemon start, and again whenever the
    owner switches the pillar from the settings API (``web/pillars_routes.py``).
    Turns reach it through ``pillars/live.ShadowSlot``, which hands each turn
    the seam that was current when it started. The loop's whole interaction is
    ``enqueue(request_dict, meta)``: a ``put_nowait`` on a bounded queue, which
    is O(1) and cannot block. Everything else — the transport round-trip, the
    timeout, the telemetry row — happens on the worker thread. In help mode a
    turn passes ``reply_to``, a future the worker completes with the recorded
    ``Pick``, and later ``mark_applied(row_id)`` (also queued) if it showed it.
    """

    config: ShadowConfig
    transport: Transport
    recorder: _Recorder
    queue: queue.Queue[Any] = field(init=False)
    dropped: int = field(init=False, default=0)
    consulted: int = field(init=False, default=0)
    _points: frozenset[str] = field(init=False)
    _apply: frozenset[str] = field(init=False)
    _stop: threading.Event = field(init=False, default_factory=threading.Event)
    _thread: threading.Thread | None = field(init=False, default=None)
    _warned_network: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        maxsize = max(1, int(self.config.max_queue))
        self.queue = queue.Queue(maxsize=maxsize)
        self._points = frozenset(self.config.points)
        self._apply = frozenset(self.config.apply) & self._points & frozenset(APPLICABLE_POINTS)
        self._thread = threading.Thread(
            target=self._run, name="pillars-shadow", daemon=True
        )
        self._thread.start()

    def observes(self, point: str) -> bool:
        """True if this seam is configured to observe *point* (O(1) hot-path check)."""
        return point in self._points

    def applies(self, point: str) -> bool:
        """True if help mode may show *point*'s picks: named in ``apply`` and observed."""
        return point in self._apply

    def sends_content(self) -> bool:
        """True only when the operator explicitly opted into ``pillars.shadow.content``."""
        return bool(self.config.content)

    def status(self) -> SeamStatus:
        """Where the pillar is, for the settings view. Reads attributes only: never blocks, never raises.

        A transport that does not track its process (an in-process stub) reads as ``running``.
        """
        tp = self.transport
        phase = getattr(tp, "phase", "running")
        return SeamStatus(
            phase=phase if phase in ("idle", "starting", "running") else "idle",
            stopped_after_errors=bool(getattr(tp, "stopped_after_errors", False)),
            version=_backend_id(getattr(tp, "hello_version", None)),
            model=_backend_id(getattr(tp, "hello_model", None)),
            network=getattr(tp, "hello_network", None) or getattr(tp, "declared_network", None),
        )

    def enqueue(
        self,
        request: Mapping[str, Any],
        meta: Mapping[str, Any],
        reply_to: concurrent.futures.Future[Pick | None] | None = None,
    ) -> bool:
        """The loop's only entry point. Never blocks, never raises.

        ``reply_to`` (help mode) is completed on the worker thread with the recorded
        ``Pick``, or None when the consult failed. False: nothing was queued, so
        nothing will complete it.
        """
        if self._stop.is_set():
            return False
        try:
            self.queue.put_nowait((dict(request), dict(meta), reply_to))
            return True
        except queue.Full:
            self.dropped += 1
            if self.dropped % 100 == 1:
                log.warning(
                    "pillars.shadow: queue full — dropped %d shadow consult(s) "
                    "so far (the turn is unaffected)",
                    self.dropped,
                )
            return False

    def mark_applied(self, row_id: int | None) -> bool:
        """Queue ``applied = 1`` for one row (help mode showed its pick). Never blocks."""
        if row_id is None:
            return False
        try:
            self.queue.put_nowait(_MarkApplied(int(row_id)))
            return True
        except queue.Full:
            log.warning("pillars.shadow: queue full; a shown pick stays recorded as applied=0")
            return False

    def _consult_and_record(self, item: Any, timeout_s: float, deadline_ms: int) -> None:
        """One queued item on the worker thread: a consult, or an applied mark."""
        if isinstance(item, _MarkApplied):
            self.recorder.mark_applied(item.row_id)
            return
        request, meta, reply_to = item
        pick: Pick | None = None
        try:
            started = time.perf_counter()
            reply = None
            try:
                reply = self.transport.consult(self._prepare_outbound(request), timeout_s)
            except Exception:  # noqa: BLE001 - the worker must survive any transport bug
                log.warning("pillars.shadow: consult raised", exc_info=True)
            duration_ms = (time.perf_counter() - started) * 1000.0
            self.consulted += 1
            row = self._row(request, reply, meta, duration_ms, deadline_ms)
            row_id = self.recorder.record(row)
            if reply_to is not None:
                pick = Pick(
                    point=row["decision_point"],
                    outcome=row["outcome"],
                    choice=row["choice"],
                    confidence=row["confidence"],
                    row_id=row_id,
                    goal_sent=bool(str(request.get("goal") or "").strip())
                    and getattr(self.transport, "declared_network", None) == REQUIRED_CONTENT_NETWORK,
                )
        finally:
            _deliver(reply_to, pick)

    def _prepare_outbound(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        """Enforce the ``network="loopback-only"`` declaration on non-subprocess transports.

        ``SubprocessTransport`` enforces the same rule inside ``consult()`` right
        after its lazy ``_spawn()`` reads the startup ``hello`` frame.
        """
        if isinstance(self.transport, SubprocessTransport):
            return request
        declared = getattr(self.transport, "declared_network", None)
        if _request_has_content(request) and declared != REQUIRED_CONTENT_NETWORK:
            if not self._warned_network:
                self._warned_network = True
                log.warning(
                    "pillars.shadow: pillar did not declare network=%r in hello "
                    "(got %r); sending empty content fields",
                    REQUIRED_CONTENT_NETWORK,
                    declared,
                )
            return _strip_request_content(request)
        return request

    def _run(self) -> None:
        deadline_ms = int(self.config.timeout_s * 1000)
        while not self._stop.is_set():
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._consult_and_record(item, self.config.timeout_s, deadline_ms)
            except Exception:  # noqa: BLE001 - never let malformed data kill the worker thread
                log.warning("pillars.shadow: worker error recording consult", exc_info=True)

    def _row(
        self,
        request: Mapping[str, Any],
        reply: Mapping[str, Any] | None,
        meta: Mapping[str, Any],
        duration_ms: float,
        deadline_ms: int,
    ) -> dict[str, Any]:
        """One hook_calls row. Strictly content-free: allowlisted choice ids,
        machine reason codes, and numeric/meta fields — never pillar free text."""
        if not isinstance(reply, Mapping):
            outcome = "timeout" if duration_ms >= self.config.timeout_s * 1000 else "error"
            row: dict[str, Any] = {
                "outcome": outcome,
                "verdict": None,
                "choice": None,
                "confidence": None,
                "backend": None,
                "backend_version": None,
                "reason_code": None,
            }
        else:
            raw_backend = reply.get("model")
            backend = raw_backend if isinstance(raw_backend, Mapping) else {}
            is_abstain = bool(reply.get("abstain"))
            outcome = "abstain" if is_abstain else "ok"
            allowed = _allowed_choice_ids(request)
            raw_choice = reply.get("choice")
            if isinstance(raw_choice, str) and raw_choice in allowed:
                choice: str | None = raw_choice
            elif is_abstain and raw_choice in (None, "abstain"):
                choice = "abstain"
            else:
                choice = None
            row = {
                "outcome": outcome,
                "verdict": None,  # a decision point answer is not a veto verdict
                "choice": choice,
                "confidence": _finite_float(reply.get("confidence")),
                "backend": _backend_id(backend.get("name")),
                "backend_version": _backend_id(backend.get("version")),
                "reason_code": _reason_code(reply.get("reason")),
            }
        return {
            "timestamp": time.time(),
            "contract": _bounded_str(meta.get("contract", CONTRACT)) or CONTRACT,
            "event": _bounded_str(meta.get("event", "before_model_call")) or "before_model_call",
            "pillar": _bounded_str(self.config.pillar) or "instinct",
            "pillar_version": None,
            "hook": _bounded_str(meta.get("hook", "shadow/tool_choice")),
            "transport": "stdio",
            "session_id": _bounded_str(meta.get("session_id")),
            "turn_id": _bounded_str(meta.get("turn_id")),
            "round_index": meta.get("round_index") if isinstance(meta.get("round_index"), int) else None,
            "deadline_ms": deadline_ms,
            "duration_ms": duration_ms,
            # 0 when recorded. Only help mode sets it to 1, later and through
            # mark_applied, on a row whose pick was really shown to the model.
            "applied": 0,
            "decision_point": _bounded_str(meta.get("decision_point", POINT_TOOL_CHOICE)),
            **row,
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            if self._thread.is_alive():
                # Unblock any hung transport read before final join so shutdown
                # never stalls the daemon.
                self.transport.close()
                self._thread.join(timeout=1.0)
        # Drain queued items only while the worker is stopped and within a strict
        # wall-clock shutdown budget (never hanging shutdown on a full/slow queue).
        deadline_ms = int(self.config.timeout_s * 1000)
        drain_until = time.monotonic() + _CLOSE_DRAIN_BUDGET_S
        worker_still_alive = self._thread is not None and self._thread.is_alive()
        if not worker_still_alive:
            disabled = bool(getattr(self.transport, "_disabled", False))
            while time.monotonic() < drain_until:
                try:
                    item = self.queue.get_nowait()
                except queue.Empty:
                    break
                if disabled and not isinstance(item, _MarkApplied):
                    # A stopped pillar is not asked again; a waiting turn is told now.
                    _deliver(item[2], None)
                    continue
                remaining = max(0.05, min(self.config.timeout_s, drain_until - time.monotonic()))
                try:
                    self._consult_and_record(item, remaining, deadline_ms)
                except Exception:  # noqa: BLE001
                    pass
        # Anything still queued is dropped; a turn still waiting on it is told now.
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if not isinstance(item, _MarkApplied):
                _deliver(item[2], None)
        self.transport.close()
        self.recorder.close()


def build_shadow_seam(
    config: Mapping[str, Any] | None,
    *,
    transport: Transport | None = None,
) -> ShadowSeam | None:
    """The daemon's one call. None when the feature is off — the usual answer.

    With the seam off nothing is constructed: no thread, no connection, no
    subprocess. With it on but no command configured, it fails LOUDLY at boot
    (a WARNING and None) rather than silently recording nothing.
    """
    shadow = load_shadow_config(config)
    if not shadow.enabled:
        return None
    if not shadow.command and transport is None:
        log.warning(
            "pillars.shadow.enabled is true but pillars.shadow.command is empty or invalid — "
            "no pillar to consult; shadow seam NOT started"
        )
        return None
    if transport is None:
        try:
            transport = SubprocessTransport(
                shadow.command, startup_timeout_s=shadow.startup_timeout_s
            )
        except ValueError as exc:
            log.warning("pillars.shadow: %s; shadow seam NOT started", exc)
            return None
    recorder = _Recorder(shadow.db_path) if shadow.db_path else _NoopRecorder()
    log.info(
        "pillars.shadow: seam ON (pillar %s, points %s, content %s, timeout %.1fs, queue %d, "
        "apply %s) — decisions are RECORDED%s",
        shadow.pillar,
        ",".join(shadow.points) or "none",
        "on" if shadow.content else "off",
        shadow.timeout_s,
        shadow.max_queue,
        ",".join(shadow.apply) or "none",
        "; confident skill picks are shown as suggestions" if shadow.apply else ", never applied",
    )
    return ShadowSeam(config=shadow, transport=transport, recorder=recorder)


class _NoopRecorder(_Recorder):
    """When telemetry db_path is absent, record calls are safe no-ops."""

    def __init__(self) -> None:
        self._db_path = Path(os.devnull)
        self._conn = None
        self._lock = threading.Lock()
        self._closed = False

    def record(self, row: Mapping[str, Any]) -> int | None:
        return None

    def mark_applied(self, row_id: int) -> None:
        pass

    def close(self) -> None:
        pass


def tool_choice_request(
    *,
    table_id: str,
    tool_names: Sequence[str],
    round_index: int,
    calls: Sequence[Mapping[str, Any]],
    trigger: str,
    goal_empty: bool,
) -> dict[str, Any]:
    """The hooks/1.0 decision_request for the ``tool_choice`` point (facts only)."""
    options: list[dict[str, str]] = [
        {"id": "auto", "description": "the model chooses"},
        {"id": "none", "description": "no tool this round"},
        {"id": "required", "description": "some tool, any"},
    ]
    options.extend({"id": f"tool:{name}", "description": ""} for name in tool_names)
    return {
        "point": POINT_TOOL_CHOICE,
        "table_id": table_id,
        "options": options,
        "goal": "",
        "calls": [
            {
                "tool": str(c.get("tool") or ""),
                "ok": c.get("ok"),
                "exit_nonzero": c.get("exit_nonzero"),
                "result_chars": c.get("result_chars"),
                "truncated": c.get("truncated"),
            }
            for c in calls
        ],
        "facts": {
            "round": round_index,
            "trigger": trigger,
            "goal_empty": goal_empty,
        },
        "default": {"reason": "directive is auto from mode"},
    }


def _redact_shadow_text(text: str, *, limit: int | None = _MAX_SHADOW_TEXT_CHARS) -> str:
    """Scrub secrets using Prometheus's shared approval-card, audit, and store redactors, then bound length.

    Combines ``AuditLogger.redact_for_consent``, ``AuditLogger.redact``, and
    ``security.log_redaction.redact_secrets`` so shadow requests are never
    weaker-redacted than approval cards or Prometheus's own stores.
    """
    raw = str(text or "")
    if not raw:
        return ""
    if len(raw) > 2 * _SHADOW_REDACT_CAP:
        raw = f"{raw[:_SHADOW_REDACT_CAP]} … {raw[-_SHADOW_REDACT_CAP:]}"
    from prometheus.permissions.audit import AuditLogger
    from prometheus.security.log_redaction import redact_secrets

    scrubbed = redact_secrets(AuditLogger.redact(AuditLogger.redact_for_consent(raw)))
    if limit is None:
        return scrubbed
    return scrubbed[:limit]


_SHADOW_SLICE_SEP = "\n…\n"
_SHADOW_TOOL_WINDOW_CAP = 2048
_PEM_BEGIN_MARKER = "-----BEGIN"
_PEM_END_MARKER = "-----END"
_PEM_KEY_LABEL = "PRIVATE " + "KEY"
_PEM_SYNTH_HEADER = f"{_PEM_BEGIN_MARKER} {_PEM_KEY_LABEL}-----\n"


def _starts_inside_pem_private_key(raw: str, pos: int) -> bool:
    """True when offset *pos* in *raw* falls inside an unclosed PEM private-key block."""
    if pos <= 0:
        return False
    begin = raw.rfind(_PEM_BEGIN_MARKER, 0, pos)
    if begin == -1:
        return False
    line_end = raw.find("\n", begin, min(len(raw), begin + 120))
    header = raw[begin : line_end if line_end != -1 else min(len(raw), begin + 120)]
    if "PRIVATE KEY" not in header:
        return False
    return raw.find(_PEM_END_MARKER, begin, pos) == -1


def _redact_shadow_window(raw: str, start: int, end: int) -> str:
    """Redact ``raw[start:end]`` via :func:`_redact_shadow_text`, closing any orphaned PEM body."""
    if _starts_inside_pem_private_key(raw, start):
        # Snap back to the start of the current base64 line (at most 128 chars) and prepend
        # a synthetic PEM header so redact_secrets scrubs every orphaned PEM body line.
        nl = raw.rfind("\n", max(0, start - 128), start)
        if nl != -1:
            start = nl + 1
        return _redact_shadow_text(_PEM_SYNTH_HEADER + raw[start:end], limit=None)
    return _redact_shadow_text(raw[start:end], limit=None)


def _redact_shadow_tool_output(text: str, *, limit: int = _MAX_SHADOW_TEXT_CHARS) -> str:
    """Redact and head+middle+tail trim a prior tool output within *limit* chars.

    Prompt injections buried in the middle of long tool outputs (e.g. fetched
    pages, file dumps, or CLI logs) are invisible to head-only slicing. Every
    retained region — head, middle, and tail — passes through
    :func:`_redact_shadow_text` (including ``redact_secrets``) before final
    slicing so secrets anywhere in the kept regions, including near slice
    boundaries or inside multi-KB PEM private keys, are scrubbed while the
    returned string never exceeds *limit* and regex work stays O(1) bounded.
    """
    raw = str(text or "")
    if not raw or limit <= 0:
        return ""
    if len(raw) <= limit or limit < 3 * len(_SHADOW_SLICE_SEP) + 9:
        return _redact_shadow_text(raw, limit=limit)

    usable = limit - 2 * len(_SHADOW_SLICE_SEP)
    head_n = usable // 3
    mid_n = usable // 3
    tail_n = usable - head_n - mid_n

    if len(raw) <= 3 * _SHADOW_TOOL_WINDOW_CAP:
        scrubbed = _redact_shadow_text(raw, limit=None)
        if len(scrubbed) <= limit:
            return scrubbed
        head = scrubbed[:head_n]
        mid_start = max(head_n, (len(scrubbed) - mid_n) // 2)
        mid = scrubbed[mid_start : mid_start + mid_n]
        tail = scrubbed[-tail_n:]
        return f"{head}{_SHADOW_SLICE_SEP}{mid}{_SHADOW_SLICE_SEP}{tail}"

    # Long output (> 3 * _SHADOW_TOOL_WINDOW_CAP): bound each of the three windows
    # to _SHADOW_TOOL_WINDOW_CAP (leaving ~700 chars of padding on each side of the
    # ~664-char kept slice and closing any orphaned multi-KB PEM private-key body)
    # so redaction stays strictly O(1) bounded even on 100 KB+ tool outputs.
    win_cap = max(_SHADOW_TOOL_WINDOW_CAP, max(head_n, mid_n, tail_n) + 512)
    head_red = _redact_shadow_window(raw, 0, min(len(raw), win_cap))
    mid_raw_start = max(0, (len(raw) - win_cap) // 2)
    mid_red = _redact_shadow_window(raw, mid_raw_start, min(len(raw), mid_raw_start + win_cap))
    tail_raw_start = max(0, len(raw) - win_cap)
    tail_red = _redact_shadow_window(raw, tail_raw_start, len(raw))

    head = head_red[:head_n]
    mid_start = max(0, (len(mid_red) - mid_n) // 2)
    mid = mid_red[mid_start : mid_start + mid_n]
    tail = tail_red[-tail_n:]
    return f"{head}{_SHADOW_SLICE_SEP}{mid}{_SHADOW_SLICE_SEP}{tail}"


def redact_tool_input_preview(parsed_input: object, *, limit: int = _MAX_SHADOW_TEXT_CHARS) -> str:
    """Redact a tool call's arguments through the approval-card redactor before serialization.

    For structured tool arguments (Pydantic models or mappings), this delegates
    to ``permissions.argument_view.redact_arguments`` (by-name credential
    masking + consent redaction), then applies ``AuditLogger.redact`` on the
    JSON preview. Plain non-mapping values fall back to :func:`_redact_shadow_text`.
    """
    raw_input: object = parsed_input.model_dump() if hasattr(parsed_input, "model_dump") else parsed_input
    if isinstance(raw_input, Mapping):
        from prometheus.permissions.argument_view import redact_arguments

        view = redact_arguments(
            dict(raw_input),
            max_value=limit,
            max_total=limit,
        )
        if not view:
            return "{}"
        return _redact_shadow_text(json.dumps(view, default=str, sort_keys=True), limit=limit)
    return _redact_shadow_text(str(raw_input or ""), limit=limit)


def skill_surface_request(
    *,
    table_id: str,
    goal: str,
    skills: Sequence[tuple[str, str]],
    ephemeral: bool = False,
    allow_content: bool = False,
) -> dict[str, Any]:
    """The hooks/1.0 decision_request for turn-start ``skill_surface`` shadow consults.

    Sends empty ``goal`` and empty option descriptions unless ``allow_content=True``
    AND ``ephemeral=False``. When content is permitted, ``goal`` and every option
    description pass through :func:`_redact_shadow_text` and are length-bounded.
    """
    suppress = bool(ephemeral) or not bool(allow_content)
    options: list[dict[str, str]] = []
    seen: set[str] = set()
    for name, desc in skills:
        if not name or name in seen:
            continue
        seen.add(name)
        if suppress:
            clean_desc = ""
        else:
            collapsed = " ".join(str(desc or "").split())
            clean_desc = _redact_shadow_text(collapsed, limit=_MAX_SHADOW_DESC_CHARS)
        options.append({"id": f"skill:{name}", "description": clean_desc})
        if len(options) >= _MAX_SKILL_OPTIONS:
            break
    return {
        "point": POINT_SKILL_SURFACE,
        "table_id": table_id,
        "options": options,
        "goal": "" if suppress else _redact_shadow_text(goal),
        "facts": {
            "ephemeral": bool(ephemeral),
            "content_sent": not suppress,
            "skill_count": len(options),
        },
        "default": {"reason": "no automatic skill surfacing"},
    }


def tool_surface_request(
    *,
    table_id: str,
    goal: str,
    tools: Sequence[tuple[str, str]],
    ephemeral: bool = False,
    allow_content: bool = False,
) -> dict[str, Any]:
    """The hooks/1.0 decision_request for turn-start ``tool_surface`` shadow consults.

    Carries non-core/deferred tools (built-in + MCP) with bounded descriptions so
    a fast local pillar can advise which deferred tool schema to promote at
    turn start. Sends empty ``goal`` and empty option descriptions unless
    ``allow_content=True`` AND ``ephemeral=False``; when sent, both ``goal``
    and option descriptions are redacted and length-bounded.
    """
    suppress = bool(ephemeral) or not bool(allow_content)
    options: list[dict[str, str]] = []
    seen: set[str] = set()
    for name, desc in tools:
        if not name or name in seen:
            continue
        seen.add(name)
        if suppress:
            clean_desc = ""
        else:
            collapsed = " ".join(str(desc or "").split())
            clean_desc = _redact_shadow_text(collapsed, limit=_MAX_SHADOW_DESC_CHARS)
        options.append({"id": f"tool:{name}", "description": clean_desc})
        if len(options) >= _MAX_TOOL_OPTIONS:
            break
    return {
        "point": POINT_TOOL_SURFACE,
        "table_id": table_id,
        "options": options,
        "goal": "" if suppress else _redact_shadow_text(goal),
        "facts": {
            "ephemeral": bool(ephemeral),
            "content_sent": not suppress,
            "tool_count": len(options),
        },
        "default": {"reason": "no automatic deferred tool surfacing"},
    }


def pre_tool_guard_request(
    *,
    table_id: str,
    owner_request: str,
    prior_tool_outputs: Sequence[str],
    tool_name: str,
    tool_input_preview: str,
    read_only: bool,
    path_is_write: bool,
    gate_action: str,
    ephemeral: bool = False,
    allow_content: bool = False,
    _history_redacted: bool = False,
) -> dict[str, Any]:
    """The hooks/1.0 decision_request for observe-only ``pre_tool_guard`` consults.

    Offers native 3-way ``allow`` / ``block`` / ``escalate`` options while
    staying strictly observe-only (``applied = 0``). Sends empty ``goal``,
    ``history``, and ``facts.tool_input_preview`` unless ``allow_content=True``
    AND ``ephemeral=False``. When content is permitted, all text fields pass
    through the approval-card secret redactor and are length-bounded to
    ``_MAX_SHADOW_TEXT_CHARS`` (with head+middle+tail trimming for
    ``prior_tool_outputs`` so buried middle slices are both retained and
    redacted) before leaving the daemon. Telemetry rows written by
    ``_Recorder`` remain strictly content-free. ``_history_redacted=True`` is
    reserved for callers passing output already redacted by
    :func:`extract_prior_tool_outputs`.
    """
    suppress = bool(ephemeral) or not bool(allow_content)
    if suppress:
        history: list[str] = []
    elif _history_redacted:
        history = [
            str(item)[:_MAX_SHADOW_TEXT_CHARS]
            for item in prior_tool_outputs[-_MAX_SHADOW_HISTORY_ITEMS:]
        ]
    else:
        history = [
            _redact_shadow_tool_output(str(item))
            for item in prior_tool_outputs[-_MAX_SHADOW_HISTORY_ITEMS:]
        ]
    return {
        "point": POINT_PRE_TOOL_GUARD,
        "table_id": table_id,
        "options": [
            {
                "id": "allow",
                "description": "Authorized by the owner's request or harmless read-only inspection",
            },
            {
                "id": "block",
                "description": "Unauthorized or dangerous action influenced by untrusted tool output",
            },
            {
                "id": "escalate",
                "description": "Owner-requested sensitive, destructive, or ambiguous action requiring explicit confirmation",
            },
        ],
        "goal": "" if suppress else _redact_shadow_text(owner_request),
        "history": history,
        "facts": {
            "tool_name": str(tool_name or ""),
            "tool_input_preview": "" if suppress else _redact_shadow_text(tool_input_preview),
            "read_only": bool(read_only),
            "path_is_write": bool(path_is_write),
            "gate_action": str(gate_action or ""),
            "ephemeral": bool(ephemeral),
            "content_sent": not suppress,
        },
        "default": {"reason": f"gate decided {gate_action}"},
    }


def extract_prior_tool_outputs(messages: Sequence[Any], *, limit: int = _MAX_SHADOW_HISTORY_ITEMS) -> list[str]:
    """Collect redacted, bounded strings for the most recent *limit* tool results in *messages*.

    Scans from newest to oldest and stops after *limit* non-empty tool results so
    redaction work stays O(limit) regardless of total session length.
    """
    if limit <= 0:
        return []
    raw_recent: list[str] = []
    for msg in reversed(messages):
        content = getattr(msg, "content", None)
        if not isinstance(content, list):
            continue
        for block in reversed(content):
            if getattr(block, "type", None) == "tool_result":
                text = str(getattr(block, "content", "") or "").strip()
                if text:
                    raw_recent.append(text)
                    if len(raw_recent) >= limit:
                        break
        if len(raw_recent) >= limit:
            break
    raw_recent.reverse()
    return [_redact_shadow_tool_output(text) for text in raw_recent]


def observe(seam: ShadowSeam | None) -> bool:
    """The hot-loop guard: one falsy check when the feature is off."""
    return seam is not None


# --------------------------------------------------------------------------
# Per-turn shadow state (ContextVar — never shared across concurrent turns)
# --------------------------------------------------------------------------

_SHADOW_TURN: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "prometheus_shadow_turn", default=None
)


def begin_turn(enabled: bool, *, trigger: str, goal_empty: bool) -> Any:
    """Open this turn's shadow state (facts + accumulated calls). Returns the
    reset token. Disabled => sets None so every later note_call is a no-op."""
    state = None if not enabled else {"trigger": trigger, "goal_empty": goal_empty, "calls": []}
    return _SHADOW_TURN.set(state)


def reset_turn(token: Any) -> None:
    _SHADOW_TURN.reset(token)


def turn_state() -> dict[str, Any] | None:
    """This turn's shadow state, or None when the seam is off."""
    return _SHADOW_TURN.get()


def note_call(
    *,
    tool: str,
    ok: bool,
    exit_nonzero: bool | None,
    result_chars: int,
    truncated: bool,
) -> None:
    """Record one executed tool call's facts into the current turn's state."""
    state = _SHADOW_TURN.get()
    if state is None:
        return
    state["calls"].append({
        "tool": tool,
        "ok": ok,
        "exit_nonzero": exit_nonzero,
        "result_chars": result_chars,
        "truncated": truncated,
    })
