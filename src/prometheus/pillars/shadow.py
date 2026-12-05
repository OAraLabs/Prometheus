"""The shadow seam: consult a local pillar, RECORD its answer, never act on it.

This is the observe-only deployment hooks/1.0 prescribes for a local pillar
(such as an act-or-abstain classifier or an advisory mission coordinator). The
daemon builds a content-free decision request from facts it computed itself,
hands it to the pillar over a transport, and writes one ``hook_calls``
telemetry row with ``applied = 0``. The turn behaves byte-identically whether
this is on or off.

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
- **Never acts.** The answer is recorded and discarded. There is no code path
  from a pillar reply to the request the loop sends.

The ``hook_calls`` table is created LAZILY by this module, only on the first
recorded row, and lives in telemetry.db beside the v2 tables. It is
deliberately NOT added to the tracker's schema or the v2 writer's
``V2_TABLES``: those are pinned by existing tests, and a shadow row must not
perturb the migration contract when the feature is off.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import queue
import sqlite3
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Contract this seam speaks. Recorded on every row so a reader can tell a
#: shadow row from a future authority row.
CONTRACT = "hooks/1.0"
#: The one decision point the shadow seam consults today.
POINT_TOOL_CHOICE = "tool_choice"


@dataclass(frozen=True, slots=True)
class ShadowConfig:
    """What the ``pillars.shadow`` config block resolves to.

    ``enabled`` False (the default) means ``observe()`` is a no-op. When True,
    ``command`` is the argv that starts the pillar server speaking the NDJSON
    protocol. ``db_path`` is telemetry.db.
    """

    enabled: bool = False
    command: tuple[str, ...] = ()
    db_path: Path | None = None
    #: Seconds to wait for one reply before dropping the shadow consult.
    timeout_s: float = 2.0
    #: How many unconsulted requests may queue before new ones are dropped.
    max_queue: int = 256
    pillar: str = "instinct"


def load_shadow_config(config: Mapping[str, Any] | None) -> ShadowConfig:
    """Read ``pillars.shadow`` from the daemon config. Off unless explicitly on.

    Every key has a literal code default equal to ``config/prometheus.yaml.default``.
    """
    if not config:
        return ShadowConfig()
    block = (config.get("pillars") or {}).get("shadow") or {}
    enabled = block.get("enabled", False) is True
    raw_cmd = block.get("command", [])
    if isinstance(raw_cmd, str):
        command = tuple(raw_cmd.split())
    elif isinstance(raw_cmd, (list, tuple)):
        command = tuple(str(c) for c in raw_cmd)
    else:
        command = ()
    db = block.get("db_path")
    db_path = Path(db).expanduser() if db else None
    if db_path is None:
        try:
            from prometheus.config.paths import get_config_dir

            db_path = get_config_dir() / "telemetry.db"
        except Exception:  # pragma: no cover - path resolution should not fail
            db_path = None
    return ShadowConfig(
        enabled=enabled,
        command=command,
        db_path=db_path,
        timeout_s=float(block.get("timeout_s", 2.0)),
        max_queue=int(block.get("max_queue", 256)),
        pillar=str(block.get("pillar", "instinct")),
    )


class Transport:
    """One request in, one reply out. The seam's only view of the pillar."""

    def consult(self, payload: Mapping[str, Any], timeout_s: float) -> Mapping[str, Any] | None:
        """Return the reply mapping, or None on any failure (timeout, EOF, bad
        line). Never raises: a broken pillar costs a dropped shadow row, not a
        turn. The failure reason is logged at WARNING (loud, not silent)."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class SubprocessTransport(Transport):
    """A long-lived pillar process speaking NDJSON over its stdio.

    One line per request, one line per reply, matched on the request's ``id``.
    The process is started lazily on the first consult and restarted once if it
    dies mid-run; a second consecutive failed consult disables the transport
    for the life of the seam (a crash-looping pillar must not spin).
    """

    def __init__(self, command: Sequence[str], *, env: Mapping[str, str] | None = None) -> None:
        self._command = list(command)
        self._env = dict(env) if env is not None else None
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._disabled = False
        self._consecutive_deaths = 0

    def _spawn(self) -> bool:
        try:
            self._proc = subprocess.Popen(  # noqa: S603 - operator config, not model output
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,  # line-buffered
                env=self._env if self._env is not None else os.environ.copy(),
            )
        except OSError as exc:
            log.warning("pillars.shadow: cannot start %r: %s", self._command[:1], exc)
            self._proc = None
            return False
        # Read the hello line so a server that can't load fails NOW, named,
        # instead of silently hanging on the first consult.
        try:
            assert self._proc.stdout is not None
            line = _readline_with_timeout(self._proc.stdout, 5.0)
            hello = json.loads(line) if line and line.strip() else {}
            if not hello.get("hello"):
                log.warning("pillars.shadow: %r sent no hello", self._command[:1])
                self._kill()
                return False
            log.info(
                "pillars.shadow: %s %s up (backend %s %s)",
                hello.get("package"),
                hello.get("version"),
                (hello.get("backend") or {}).get("name"),
                ((hello.get("backend") or {}).get("version") or "")[:40],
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

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._proc = None

    def _note_failed_consult(self) -> None:
        """One consult ended with no reply (death, timeout, desync).

        The crash-loop guard counts *consults*, not spawn attempts: a pillar
        that starts fine and then dies or hangs re-spawns successfully every
        time, so counting deaths at the spawn site never accumulates and the
        guard is unreachable — the seam would respawn forever. Two consecutive
        failed consults disables the transport for the life of the daemon.
        """
        self._consecutive_deaths += 1
        if self._consecutive_deaths >= 2:
            self._disabled = True
            log.warning(
                "pillars.shadow: the pillar failed %d consults in a row; shadow "
                "disabled until the next daemon start",
                self._consecutive_deaths,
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
                self._next_id += 1
                rid = f"s{self._next_id}"
                line = json.dumps({"id": rid, "request": dict(payload)}, sort_keys=True)
                try:
                    assert self._proc is not None and self._proc.stdin is not None
                    assert self._proc.stdout is not None
                    self._proc.stdin.write(line + "\n")
                    self._proc.stdin.flush()
                    reply_line = _readline_with_timeout(self._proc.stdout, timeout_s)
                except (OSError, ValueError) as exc:
                    log.warning("pillars.shadow: consult write failed: %s", exc)
                    self._kill()
                    continue
                if reply_line is None:
                    log.warning("pillars.shadow: consult timed out after %.1fs", timeout_s)
                    # A late reply would desync the stream: restart clean.
                    self._kill()
                    continue
                try:
                    reply = json.loads(reply_line)
                except ValueError:
                    log.warning("pillars.shadow: reply was not JSON")
                    self._kill()
                    continue
                if reply.get("id") != rid:
                    # Desync (a stale late reply). Drop the pillar, not the turn.
                    log.warning("pillars.shadow: reply id mismatch; restarting pillar")
                    self._kill()
                    continue
                if reply.get("error"):
                    log.warning(
                        "pillars.shadow: pillar answered error %s", reply.get("error")
                    )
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

    def close(self) -> None:
        with self._lock:
            self._kill()


def _readline_with_timeout(stream: Any, timeout_s: float) -> str | None:
    """A readline that gives up. The pillar is trusted local code, but a hung
    one must not hang the shadow worker: read in a helper thread, bounded."""
    result: list[str | None] = [None]

    def _read() -> None:
        try:
            result[0] = stream.readline()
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

    def _ensure(self) -> sqlite3.Connection:
        if self._conn is None:
            from prometheus.telemetry.db import connect_telemetry_db

            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = connect_telemetry_db(self._db_path)
            self._conn.executescript(_HOOK_CALLS_DDL)
            self._conn.executescript(_HOOK_CALLS_INDEXES)
        return self._conn

    def record(self, row: Mapping[str, Any]) -> None:
        try:
            conn = self._ensure()
            cols = list(row)
            conn.execute(
                f"INSERT INTO hook_calls ({', '.join(cols)}) "
                f"VALUES ({', '.join('?' * len(cols))})",
                [row[c] for c in cols],
            )
            conn.commit()
        except sqlite3.Error:
            log.warning("pillars.shadow: could not record a hook_calls row", exc_info=True)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None


@dataclass(slots=True)
class ShadowSeam:
    """The daemon's one shadow seam: a queue, a worker thread, a recorder.

    Built once at daemon start (``build_shadow_seam``), shared by every turn
    like the other services on LoopContext. The loop's whole interaction is
    ``enqueue(request_dict, meta)``: a ``put_nowait`` on a bounded queue, which
    is O(1) and cannot block. Everything else — the transport round-trip, the
    timeout, the telemetry row — happens on the worker thread.
    """

    config: ShadowConfig
    transport: Transport
    recorder: _Recorder
    queue: queue.Queue[tuple[dict[str, Any], dict[str, Any]]] = field(init=False)
    dropped: int = field(init=False, default=0)
    consulted: int = field(init=False, default=0)
    _stop: threading.Event = field(init=False, default_factory=threading.Event)
    _thread: threading.Thread | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.queue = queue.Queue(maxsize=self.config.max_queue)
        self._thread = threading.Thread(
            target=self._run, name="pillars-shadow", daemon=True
        )
        self._thread.start()

    def enqueue(self, request: Mapping[str, Any], meta: Mapping[str, Any]) -> bool:
        """The loop's only entry point. Never blocks, never raises."""
        if self._stop.is_set():
            return False
        try:
            self.queue.put_nowait((dict(request), dict(meta)))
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

    def _run(self) -> None:
        deadline_ms = int(self.config.timeout_s * 1000)
        while not self._stop.is_set():
            try:
                request, meta = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            started = time.perf_counter()
            reply = None
            try:
                reply = self.transport.consult(request, self.config.timeout_s)
            except Exception:  # noqa: BLE001 - the worker must survive any transport bug
                log.warning("pillars.shadow: consult raised", exc_info=True)
            duration_ms = (time.perf_counter() - started) * 1000.0
            self.consulted += 1
            self.recorder.record(self._row(reply, meta, duration_ms, deadline_ms))

    def _row(
        self,
        reply: Mapping[str, Any] | None,
        meta: Mapping[str, Any],
        duration_ms: float,
        deadline_ms: int,
    ) -> dict[str, Any]:
        """One hook_calls row. Content-free: ids, choices, numbers, codes."""
        backend = reply.get("model") if reply else None
        if reply is None:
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
            outcome = "abstain" if reply.get("abstain") else "ok"
            row = {
                "outcome": outcome,
                "verdict": None,  # a decision point answer is not a veto verdict
                "choice": reply.get("choice"),
                "confidence": reply.get("confidence"),
                "backend": (backend or {}).get("name"),
                "backend_version": (backend or {}).get("version"),
                "reason_code": reply.get("reason"),
            }
        return {
            "timestamp": time.time(),
            "contract": meta.get("contract", CONTRACT),
            "event": meta.get("event", "before_model_call"),
            "pillar": self.config.pillar,
            "pillar_version": None,
            "hook": meta.get("hook", "shadow/tool_choice"),
            "transport": "stdio",
            "session_id": meta.get("session_id"),
            "turn_id": meta.get("turn_id"),
            "round_index": meta.get("round_index"),
            "deadline_ms": deadline_ms,
            "duration_ms": duration_ms,
            # NEVER 1: the shadow seam does not act.
            "applied": 0,
            "decision_point": meta.get("decision_point", POINT_TOOL_CHOICE),
            **row,
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        # Drain what is already queued so a shutdown doesn't lose rows the
        # loop believed recorded — bounded, because the transport may be dead.
        while True:
            try:
                request, meta = self.queue.get_nowait()
            except queue.Empty:
                break
            reply = None
            try:
                reply = self.transport.consult(request, self.config.timeout_s)
            except Exception:  # noqa: BLE001
                pass
            self.recorder.record(
                self._row(reply, meta, 0.0, int(self.config.timeout_s * 1000))
            )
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
            "pillars.shadow.enabled is true but pillars.shadow.command is empty — "
            "no pillar to consult; shadow seam NOT started"
        )
        return None
    if transport is None:
        transport = SubprocessTransport(shadow.command)
    recorder = _Recorder(shadow.db_path) if shadow.db_path else _NoopRecorder()
    log.info(
        "pillars.shadow: observe-only seam ON (pillar %s, point %s, timeout %.1fs, "
        "queue %d) — decisions are RECORDED, never applied",
        shadow.pillar,
        POINT_TOOL_CHOICE,
        shadow.timeout_s,
        shadow.max_queue,
    )
    return ShadowSeam(config=shadow, transport=transport, recorder=recorder)


class _NoopRecorder(_Recorder):
    """When telemetry db_path is absent, record calls are safe no-ops."""

    def __init__(self) -> None:
        self._db_path = Path(os.devnull)
        self._conn = None

    def record(self, row: Mapping[str, Any]) -> None:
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
