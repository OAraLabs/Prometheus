"""What a pillar has done lately, as counts: the ``stats`` block of ``GET /api/pillars``.

Read from the shadow seam's own ``hook_calls`` table, joined to the tracker's ``tool_calls`` on ``turn_id`` to say
whether the turn went on to use what the pillar picked. COUNTS AND TIMINGS ONLY: no message text, no skill or tool
names leave this module (the names are compared inside SQLite and never selected).

* Read-only. The database is opened ``mode=ro`` with ``query_only`` on, so a read can never create the file, the
  table or a journal entry. A missing file, a missing ``hook_calls`` table or an empty window reads as ``None``
  ("nothing recorded"); a missing ``tool_calls`` table (telemetry off) reads as zero uses.
* Blocking (SQLite). The route calls :func:`read_stats` in a thread, never on the event loop.

Definitions (each a count over the last :data:`WINDOW_DAYS` days, for this pillar only):

* ``decisions``: consults at that point (skill_surface / tool_surface), whatever the outcome.
* ``picked``: answers that chose an option (``outcome = 'ok'`` and an allowlisted ``skill:``/``tool:`` choice);
  abstains, errors and timeouts are not picks.
* ``used``: picks whose turn also called that tool, or loaded that skill through the ``skill`` tool.
* ``guard.checked``: pre_tool_guard consults; ``guard.flagged``: answers of ``block`` or ``escalate`` (recorded only;
  the guard never acts).
* ``median_ms``: the median consult time over answered consults (ok or abstain); ``errors``: errors and timeouts.
* A point with no consults in the window (``skills``, ``tools`` or ``guard``) is ``null``, not zeros.

Source: novel code for Prometheus, 2026-12-23.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import urllib.parse
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

WINDOW_DAYS = 7
_BUSY_MS = 2000

_COUNTS_SQL = """
SELECT
  COUNT(*),
  COALESCE(SUM(decision_point = 'skill_surface'), 0),
  COALESCE(SUM(decision_point = 'skill_surface' AND outcome = 'ok' AND choice LIKE 'skill:_%'), 0),
  COALESCE(SUM(decision_point = 'tool_surface'), 0),
  COALESCE(SUM(decision_point = 'tool_surface' AND outcome = 'ok' AND choice LIKE 'tool:_%'), 0),
  COALESCE(SUM(decision_point = 'pre_tool_guard'), 0),
  COALESCE(SUM(decision_point = 'pre_tool_guard' AND outcome = 'ok' AND choice IN ('block', 'escalate')), 0),
  COALESCE(SUM(outcome IN ('error', 'timeout')), 0)
FROM hook_calls
WHERE pillar = ? AND timestamp >= ?
"""

_DURATIONS_SQL = """
SELECT duration_ms FROM hook_calls
WHERE pillar = ? AND timestamp >= ? AND outcome IN ('ok', 'abstain') AND duration_ms IS NOT NULL
ORDER BY duration_ms
"""

# A pick counts as used once, however many times its turn called the tool. The choice ids are the seam's own
# allowlisted option ids ("tool:<name>", "skill:<name>"), compared here and never selected.
#
# Only the window's tool calls are read, once, into a lookup (an uncorrelated ``IN``): ``tool_calls`` is indexed on
# timestamp, not on turn_id, so probing it per pick took minutes on a large telemetry.db. A pick's turn calls its
# tools after the pick's row is stamped, so starting the calls an hour before the window loses nothing.
_CALLS_SLACK_S = 3600.0

_TOOLS_USED_SQL = """
SELECT COUNT(*) FROM {hook} h
WHERE h.pillar = ? AND h.timestamp >= ? AND h.decision_point = 'tool_surface' AND h.outcome = 'ok'
  AND h.choice LIKE 'tool:_%' AND h.turn_id IS NOT NULL
  AND (h.turn_id, substr(h.choice, 6)) IN (
    SELECT t.turn_id, t.tool_name FROM {calls} t WHERE t.timestamp >= ? AND t.turn_id IS NOT NULL
  )
"""

_SKILLS_USED_SQL = """
SELECT COUNT(*) FROM {hook} h
WHERE h.pillar = ? AND h.timestamp >= ? AND h.decision_point = 'skill_surface' AND h.outcome = 'ok'
  AND h.choice LIKE 'skill:_%' AND h.turn_id IS NOT NULL
  AND (h.turn_id, lower(substr(h.choice, 7))) IN (
    SELECT t.turn_id, lower(json_extract(t.parsed_tool_call, '$.input.name')) FROM {calls} t
    WHERE t.timestamp >= ? AND t.turn_id IS NOT NULL AND t.tool_name = 'skill' AND json_valid(t.parsed_tool_call)
  )
"""


def _ro_uri(path: Path) -> str:
    return f"file:{urllib.parse.quote(str(path))}?mode=ro"


def _has_table(conn: sqlite3.Connection, schema: str, table: str) -> bool:
    row = conn.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    mid = len(values) // 2
    if len(values) % 2:
        return float(values[mid])
    return (float(values[mid - 1]) + float(values[mid])) / 2.0


def read_stats(
    db_path: Path | None,
    pillar: str,
    *,
    tracker_db: Path | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """The ``stats`` block for *pillar*, or None when nothing is recorded in the window. Never raises.

    *db_path* holds ``hook_calls`` (the seam's ``db_path``). ``tool_calls`` is read from the same file, or from
    *tracker_db* (attached read-only) when the seam records elsewhere.
    """
    if db_path is None or not Path(db_path).is_file():
        return None
    since = (time.time() if now is None else now) - WINDOW_DAYS * 86400.0
    try:
        conn = sqlite3.connect(_ro_uri(Path(db_path)), uri=True, timeout=_BUSY_MS / 1000.0)
    except sqlite3.Error:
        log.warning("pillars: could not open %s read-only for stats", db_path)
        return None
    try:
        conn.execute("PRAGMA query_only = ON")
        if not _has_table(conn, "main", "hook_calls"):
            return None
        row = conn.execute(_COUNTS_SQL, (pillar, since)).fetchone()
        total = int(row[0] or 0)
        if total == 0:
            return None
        durations = [float(r[0]) for r in conn.execute(_DURATIONS_SQL, (pillar, since))]

        calls_table: str | None = None
        if _has_table(conn, "main", "tool_calls"):
            calls_table = "main.tool_calls"
        elif tracker_db is not None and Path(tracker_db).is_file() and Path(tracker_db) != Path(db_path):
            try:
                conn.execute("ATTACH DATABASE ? AS tracker", (_ro_uri(Path(tracker_db)),))
                if _has_table(conn, "tracker", "tool_calls"):
                    calls_table = "tracker.tool_calls"
            except sqlite3.Error:
                log.warning("pillars: could not attach the tracker database read-only for stats")
        tools_used = skills_used = 0
        if calls_table is not None:
            fmt = {"hook": "main.hook_calls", "calls": calls_table}
            used_args = (pillar, since, since - _CALLS_SLACK_S)
            tools_used = int(conn.execute(_TOOLS_USED_SQL.format(**fmt), used_args).fetchone()[0] or 0)
            try:
                skills_used = int(
                    conn.execute(_SKILLS_USED_SQL.format(**fmt), used_args).fetchone()[0] or 0
                )
            except sqlite3.OperationalError:
                # An SQLite built without JSON functions: say zero rather than drop the whole block.
                log.warning("pillars: this SQLite cannot read skill loads (no JSON functions); skills used = 0")
        median = _median(durations)
        # A point with no consults in the window is null, not zeros: "flagged 0 commands" would claim a guard
        # that was never asked.
        return {
            "window_days": WINDOW_DAYS,
            "since": round(since, 3),
            "skills": {"decisions": int(row[1]), "picked": int(row[2]), "used": skills_used} if row[1] else None,
            "tools": {"decisions": int(row[3]), "picked": int(row[4]), "used": tools_used} if row[3] else None,
            "guard": {"checked": int(row[5]), "flagged": int(row[6])} if row[5] else None,
            "median_ms": None if median is None else int(round(median)),
            "errors": int(row[7]),
        }
    except sqlite3.Error:
        log.warning("pillars: could not read stats from %s", db_path, exc_info=True)
        return None
    finally:
        conn.close()
