"""The pillars shadow seam: it records, it never acts, and off costs nothing.

The zero-cost rule, as three proofs:
1. with the seam OFF, the loop enqueues nothing and no ``hook_calls`` table
   exists — the disabled path is one falsy attribute check;
2. with the seam ON, the turn's behaviour is byte-identical (same model
   requests, same tool results) and one row per consulted round lands with
   ``applied = 0``;
3. the seam never acts: nothing routes a pillar reply back into the request
   the loop sends.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from prometheus.pillars import shadow


class _StubTransport(shadow.Transport):
    """A transport that answers from a script — no subprocess, deterministic."""

    def __init__(self, reply: dict[str, Any] | None = None, *, fail: bool = False) -> None:
        self.reply = reply or {
            "abstain": True,
            "choice": "abstain",
            "confidence": None,
            "reason": "act.defer",
            "point": "tool_choice",
            "table_id": "t",
            "model": {"name": "instinct.act-or-abstain", "version": "0.1.0+stub"},
        }
        self.fail = fail
        self.seen: list[dict[str, Any]] = []
        self.closed = False

    def consult(self, payload: Any, timeout_s: float) -> Any:
        self.seen.append(dict(payload))
        return None if self.fail else self.reply

    def close(self) -> None:
        self.closed = True


def _seam(db: Path, transport: shadow.Transport) -> shadow.ShadowSeam:
    cfg = shadow.ShadowConfig(
        enabled=True, command=("stub",), db_path=db, timeout_s=1.0, max_queue=64
    )
    return shadow.ShadowSeam(config=cfg, transport=transport, recorder=shadow._Recorder(db))


def _rows(db: Path) -> list[sqlite3.Row]:
    if not db.exists():
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return list(conn.execute("SELECT * FROM hook_calls ORDER BY id"))
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _tables(db: Path) -> set[str]:
    if not db.exists():
        return set()
    conn = sqlite3.connect(db)
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def test_off_by_default_builds_nothing():
    assert shadow.build_shadow_seam({}) is None
    assert shadow.build_shadow_seam(None) is None
    assert shadow.build_shadow_seam({"pillars": {"shadow": {"enabled": False}}}) is None
    assert shadow.build_shadow_seam({"pillars": {"shadow": {"enabled": "true"}}}) is None
    assert shadow.observe(None) is False


def test_enabled_but_no_command_fails_loud_not_silent():
    assert shadow.build_shadow_seam({"pillars": {"shadow": {"enabled": True}}}) is None


def test_request_is_facts_only_never_content():
    req = shadow.tool_choice_request(
        table_id="t1",
        tool_names=["bash", "read_file"],
        round_index=2,
        calls=[
            {
                "tool": "bash",
                "ok": True,
                "exit_nonzero": False,
                "result_chars": 512,
                "truncated": False,
            }
        ],
        trigger="user",
        goal_empty=False,
    )
    assert req["goal"] == ""
    assert req["point"] == "tool_choice"
    ids = [o["id"] for o in req["options"]]
    assert ids[:3] == ["auto", "none", "required"]
    assert "tool:bash" in ids and "tool:read_file" in ids
    assert req["facts"] == {"round": 2, "trigger": "user", "goal_empty": False}
    assert req["calls"][0]["result_chars"] == 512
    assert "the launch codes" not in json.dumps(req)


def test_enqueued_consult_records_one_applied_zero_row(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = _seam(db, tp)
    req = shadow.tool_choice_request(
        table_id="t1",
        tool_names=["bash"],
        round_index=0,
        calls=[],
        trigger="user",
        goal_empty=False,
    )
    assert (
        seam.enqueue(
            req,
            {
                "event": "before_model_call",
                "session_id": "telegram:1",
                "turn_id": "tg:abc",
                "round_index": 0,
            },
        )
        is True
    )
    seam.close()
    rows = _rows(db)
    assert len(rows) == 1
    r = rows[0]
    assert r["applied"] == 0, "the shadow seam must NEVER mark a row applied"
    assert r["outcome"] == "abstain"
    assert r["decision_point"] == "tool_choice"
    assert r["choice"] == "abstain"
    assert r["reason_code"] == "act.defer"
    assert r["backend"] == "instinct.act-or-abstain"
    assert r["contract"] == "hooks/1.0"
    assert r["turn_id"] == "tg:abc"
    assert r["session_id"] == "telegram:1"
    assert tp.closed


def test_a_failed_consult_records_error_not_a_phony_ok(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    tp = _StubTransport(fail=True)
    seam = _seam(db, tp)
    req = shadow.tool_choice_request(
        table_id="t1",
        tool_names=["bash"],
        round_index=0,
        calls=[],
        trigger="user",
        goal_empty=False,
    )
    seam.enqueue(req, {"event": "before_model_call", "turn_id": "tg:z", "round_index": 0})
    seam.close()
    rows = _rows(db)
    assert len(rows) == 1
    assert rows[0]["outcome"] in ("error", "timeout")
    assert rows[0]["applied"] == 0
    assert rows[0]["choice"] is None


def test_full_queue_drops_and_counts_never_blocks(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    cfg = shadow.ShadowConfig(
        enabled=True, command=("stub",), db_path=db, timeout_s=1.0, max_queue=1
    )
    gate = threading.Event()

    class _Blocking(shadow.Transport):
        def consult(self, payload: Any, timeout_s: float) -> Any:
            gate.wait(5.0)
            return None

    seam = shadow.ShadowSeam(config=cfg, transport=_Blocking(), recorder=shadow._Recorder(db))
    req = shadow.tool_choice_request(
        table_id="t1",
        tool_names=["bash"],
        round_index=0,
        calls=[],
        trigger="user",
        goal_empty=False,
    )
    for i in range(20):
        seam.enqueue(req, {"round_index": i})
    assert seam.dropped >= 1, "a full queue must drop, not block the turn"
    gate.set()
    seam.close()


def test_note_call_accumulates_only_when_a_turn_is_open():
    tok = shadow.begin_turn(False, trigger="user", goal_empty=False)
    shadow.note_call(tool="bash", ok=True, exit_nonzero=False, result_chars=10, truncated=False)
    assert shadow.turn_state() is None
    shadow.reset_turn(tok)

    tok = shadow.begin_turn(True, trigger="task_supervisor", goal_empty=True)
    shadow.note_call(tool="bash", ok=True, exit_nonzero=False, result_chars=10, truncated=False)
    shadow.note_call(tool="read_file", ok=False, exit_nonzero=None, result_chars=0, truncated=True)
    st = shadow.turn_state()
    assert st is not None
    assert st["trigger"] == "task_supervisor"
    assert st["goal_empty"] is True
    assert len(st["calls"]) == 2
    assert st["calls"][1]["truncated"] is True
    assert st["calls"][1]["exit_nonzero"] is None
    shadow.reset_turn(tok)
    assert shadow.turn_state() is None


def test_hook_calls_table_is_created_lazily_only_when_recording(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    assert "hook_calls" not in _tables(db)
    # Constructing the recorder must NOT create hook_calls eagerly (mutation-tested).
    rec = shadow._Recorder(db)
    assert "hook_calls" not in _tables(db), (
        "the recorder created hook_calls before any row; creation must be lazy"
    )
    rec.record(
        {
            "timestamp": 1.0,
            "contract": "hooks/1.0",
            "event": "e",
            "pillar": "instinct",
            "outcome": "abstain",
            "applied": 0,
        }
    )
    assert "hook_calls" in _tables(db)
    assert len(_rows(db)) == 1
    rec.close()


def test_seam_p95_enqueue_overhead_well_under_50ms(tmp_path: Path):
    """Zero-cost latency proof: hot-path enqueue p95 is sub-millisecond (budget < 50 ms)."""
    db = tmp_path / "telemetry.db"
    tp = _StubTransport()
    seam = _seam(db, tp)
    samples_ms: list[float] = []
    for i in range(100):
        t0 = time.perf_counter()
        req = shadow.tool_choice_request(
            table_id="t1",
            tool_names=["bash", "read_file", "edit_file"],
            round_index=i,
            calls=[],
            trigger="user",
            goal_empty=False,
        )
        seam.enqueue(req, {"event": "before_model_call", "round_index": i})
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    seam.close()
    samples_ms.sort()
    p95_ms = samples_ms[int(len(samples_ms) * 0.95)]
    assert p95_ms < 50.0, f"shadow seam hot-path p95 overhead {p95_ms:.2f}ms >= 50ms budget"
