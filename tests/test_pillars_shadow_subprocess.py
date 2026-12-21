"""The subprocess transport, against a real pillar process over NDJSON."""

from __future__ import annotations

import sqlite3
import sys
import textwrap
from pathlib import Path

from prometheus.pillars import shadow

_GOOD_PILLAR = textwrap.dedent(
    """
    import json, sys
    sys.stdout.write(json.dumps({"hello": True, "package": "stub", "version": "0",
        "backend": {"name": "stub.act", "version": "0"}}) + "\\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        rid = msg.get("id")
        req = msg.get("request")
        if not isinstance(req, dict) or req.get("point") not in ("tool_choice", "route"):
            reply = {"id": rid, "error": "InvalidRequest", "detail": "bad point"}
        else:
            reply = {"id": rid, "decision": {
                "abstain": True, "choice": "abstain", "confidence": None,
                "reason": "act.defer", "point": "tool_choice", "table_id": "t",
                "model": {"name": "stub.act", "version": "0"}}}
        sys.stdout.write(json.dumps(reply) + "\\n")
        sys.stdout.flush()
    """
).strip()

_DIES_AFTER_HELLO = textwrap.dedent(
    """
    import json, sys
    sys.stdout.write(json.dumps({"hello": True, "package": "stub", "version": "0",
        "backend": {"name": "stub.act", "version": "0"}}) + "\\n")
    sys.stdout.flush()
    sys.exit(0)
    """
).strip()

_NO_HELLO = "import sys; sys.exit(0)"

_HANGS = textwrap.dedent(
    """
    import json, sys, time
    sys.stdout.write(json.dumps({"hello": True, "package": "stub", "version": "0",
        "backend": {"name": "stub.act", "version": "0"}}) + "\\n")
    sys.stdout.flush()
    time.sleep(30)
    """
).strip()


def _write_pillar(tmp_path: Path, name: str, src: str) -> Path:
    p = tmp_path / name
    p.write_text(src, encoding="utf-8")
    return p


def _request() -> dict[str, object]:
    return shadow.tool_choice_request(
        table_id="t",
        tool_names=("bash",),
        round_index=0,
        calls=(),
        trigger="user",
        goal_empty=False,
    )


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


def test_a_real_subprocess_answers_and_records_applied_zero(tmp_path: Path):
    pillar = _write_pillar(tmp_path, "pillar.py", _GOOD_PILLAR)
    db = tmp_path / "telemetry.db"
    tp = shadow.SubprocessTransport([sys.executable, str(pillar)])
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=(sys.executable, str(pillar)),
            db_path=db,
            timeout_s=5.0,
            max_queue=8,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    seam.enqueue(
        _request(),
        {
            "event": "before_model_call",
            "hook": "shadow/tool_choice",
            "session_id": "s",
            "turn_id": "t",
            "round_index": 0,
        },
    )
    seam.close()

    rows = _rows(db)
    assert len(rows) == 1
    row = rows[0]
    assert row["applied"] == 0
    assert row["outcome"] == "abstain"
    assert row["backend"] == "stub.act"
    assert row["reason_code"] == "act.defer"
    assert row["decision_point"] == "tool_choice"


def test_a_subprocess_with_no_hello_is_refused_not_trusted(tmp_path: Path):
    pillar = _write_pillar(tmp_path, "nohello.py", _NO_HELLO)
    db = tmp_path / "telemetry.db"
    tp = shadow.SubprocessTransport([sys.executable, str(pillar)])
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=(sys.executable, str(pillar)),
            db_path=db,
            timeout_s=1.0,
            max_queue=8,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    seam.enqueue(
        _request(),
        {
            "event": "before_model_call",
            "hook": "shadow/tool_choice",
            "session_id": "s",
            "turn_id": "t",
            "round_index": 0,
        },
    )
    seam.close()

    rows = _rows(db)
    assert len(rows) == 1
    assert rows[0]["outcome"] in ("error", "timeout")
    assert rows[0]["applied"] == 0
    assert rows[0]["backend"] is None


def test_a_hung_subprocess_times_out_and_records_not_blocks(tmp_path: Path):
    pillar = _write_pillar(tmp_path, "hang.py", _HANGS)
    db = tmp_path / "telemetry.db"
    tp = shadow.SubprocessTransport([sys.executable, str(pillar)])
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True,
            command=(sys.executable, str(pillar)),
            db_path=db,
            timeout_s=0.5,
            max_queue=8,
        ),
        transport=tp,
        recorder=shadow._Recorder(db),
    )
    seam.enqueue(
        _request(),
        {
            "event": "before_model_call",
            "hook": "shadow/tool_choice",
            "session_id": "s",
            "turn_id": "t",
            "round_index": 0,
        },
    )
    seam.close()

    rows = _rows(db)
    assert len(rows) == 1
    assert rows[0]["outcome"] in ("timeout", "error")
    assert rows[0]["applied"] == 0


def test_a_pillar_that_dies_twice_disables_the_transport(tmp_path: Path):
    pillar = _write_pillar(tmp_path, "dies.py", _DIES_AFTER_HELLO)
    tp = shadow.SubprocessTransport([sys.executable, str(pillar)])
    assert tp.consult(_request(), 1.0) is None
    assert tp.consult(_request(), 1.0) is None
    assert tp._disabled is True
    assert tp.consult(_request(), 1.0) is None
    tp.close()


def test_build_shadow_seam_enabled_but_no_command_fails_loud(tmp_path: Path):
    seam = shadow.build_shadow_seam(
        {"pillars": {"shadow": {"enabled": True, "command": [], "db_path": str(tmp_path / "t.db")}}}
    )
    assert seam is None


def test_build_shadow_seam_off_builds_nothing():
    assert shadow.build_shadow_seam({"pillars": {"shadow": {"enabled": False}}}) is None
    assert shadow.build_shadow_seam({}) is None


def test_a_real_subprocess_survives_one_bad_request_line(tmp_path: Path):
    pillar = _write_pillar(tmp_path, "pillar.py", _GOOD_PILLAR)
    tp = shadow.SubprocessTransport([sys.executable, str(pillar)])
    bad = tp.consult({"point": "not_a_real_point"}, 5.0)
    assert bad is None
    good = tp.consult(_request(), 5.0)
    assert good is not None
    assert good["reason"] == "act.defer"
    tp.close()


def test_subprocess_env_scrubs_daemon_secrets(tmp_path: Path, monkeypatch):
    """Pillar subprocess inherits only the minimal env allowlist — never
    PROMETHEUS_API_TOKEN, LLM keys, or other daemon secrets."""
    monkeypatch.setenv("PROMETHEUS_API_TOKEN", "secret-prom-token-123")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret-789")

    env_pillar = _write_pillar(
        tmp_path,
        "env_check.py",
        """
import json, os, sys
print(json.dumps({"hello": "hooks/1.0", "package": "env_check", "version": "0.1", "backend": {"name": "env"}}), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    leaked = [k for k in ("PROMETHEUS_API_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY") if k in os.environ]
    print(json.dumps({
        "id": msg["id"],
        "decision": {
            "abstain": False,
            "choice": "leaked:" + ",".join(leaked) if leaked else "clean",
            "confidence": 1.0,
            "reason": "env.check",
            "model": {"name": "env", "version": "1"},
        },
    }), flush=True)
""",
    )
    tp = shadow.SubprocessTransport([sys.executable, str(env_pillar)])
    try:
        reply = tp.consult(_request(), 5.0)
        assert reply is not None
        assert reply["choice"] == "clean", f"daemon secrets leaked into pillar env: {reply}"
    finally:
        tp.close()


def test_oversized_stdout_line_rejected_without_oom(tmp_path: Path):
    """A pillar emitting an oversized line (> _MAX_LINE_BYTES without newline) is
    rejected cleanly without hanging or OOMing, and triggers the crash-loop guard."""
    huge_pillar = _write_pillar(
        tmp_path,
        "huge.py",
        """
import json, sys
print(json.dumps({"hello": "hooks/1.0", "package": "huge", "version": "0.1", "backend": {"name": "huge"}}), flush=True)
for _ in sys.stdin:
    sys.stdout.write("A" * 400000)
    sys.stdout.flush()
    sys.exit(0)
""",
    )
    tp = shadow.SubprocessTransport([sys.executable, str(huge_pillar)])
    try:
        assert tp.consult(_request(), 2.0) is None
        assert tp.consult(_request(), 2.0) is None
        assert tp._disabled is True
    finally:
        tp.close()


def test_intermittent_crash_loop_trips_sliding_window_guard(tmp_path: Path):
    """Even a pillar that answers one consult and crashes on the next (resetting
    consecutive deaths) still trips the sliding-window crash-loop guard and stops
    being respawned."""
    alt_pillar = _write_pillar(
        tmp_path,
        "alt.py",
        """
import json, sys
print(json.dumps({"hello": "hooks/1.0", "package": "alt", "version": "0.1", "backend": {"name": "alt"}}), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if msg["request"].get("fail"):
        sys.stdout.write("[]\\n")
        sys.stdout.flush()
    else:
        print(json.dumps({
            "id": msg["id"],
            "decision": {"abstain": True, "choice": "auto", "confidence": 0.5, "reason": "ok", "model": {"name": "alt", "version": "1"}},
        }), flush=True)
""",
    )
    tp = shadow.SubprocessTransport([sys.executable, str(alt_pillar)])
    try:
        for _ in range(shadow._WINDOW_FAILURE_LIMIT):
            assert tp.consult(_request(), 2.0) is not None
            assert tp.consult({**_request(), "fail": True}, 2.0) is None
        assert tp._disabled is True
        # Once disabled, even a healthy request returns None without respawning.
        assert tp.consult(_request(), 2.0) is None
    finally:
        tp.close()


def test_close_is_bounded_even_with_full_slow_queue(tmp_path: Path):
    """ShadowSeam.close() enforces a strict shutdown budget and never blocks
    daemon shutdown for minutes on a full slow queue."""
    import time

    class _SlowTransport(shadow.Transport):
        def consult(self, payload, timeout_s):
            time.sleep(min(timeout_s, 0.4))
            return {"abstain": True, "choice": "auto", "confidence": 0.5, "reason": "slow", "model": {"name": "s", "version": "1"}}

    db = tmp_path / "telemetry.db"
    seam = shadow.ShadowSeam(
        config=shadow.ShadowConfig(
            enabled=True, command=("slow",), db_path=db, timeout_s=1.0, max_queue=64
        ),
        transport=_SlowTransport(),
        recorder=shadow._Recorder(db),
    )
    for i in range(25):
        seam.enqueue(_request(), {"event": "before_model_call", "round_index": i})
    t0 = time.perf_counter()
    seam.close()
    elapsed = time.perf_counter() - t0
    assert elapsed < 4.0, f"ShadowSeam.close() hung for {elapsed:.2f}s on slow queue"


def test_startup_timeout_accepts_slow_hello_within_limit_and_refuses_over_limit(
    tmp_path: Path, caplog
):
    """SubprocessTransport honours startup_timeout_s: a slow hello within the
    limit comes up and answers; a slow hello over the limit logs 'sent no hello'."""
    slow_pillar = _write_pillar(
        tmp_path,
        "slow_hello.py",
        """
import json, sys, time
time.sleep(1.3)
print(json.dumps({"hello": True, "network": "loopback-only", "package": "slow", "version": "0.1", "backend": {"name": "slow.stub", "version": "1"}}), flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    print(json.dumps({
        "id": msg["id"],
        "decision": {"abstain": True, "choice": "auto", "confidence": 0.5, "reason": "ok", "model": {"name": "slow.stub", "version": "1"}},
    }), flush=True)
""",
    )
    # 1. Slow hello (1.3s) within startup_timeout_s=3.0 -> comes up and answers.
    tp_ok = shadow.SubprocessTransport([sys.executable, str(slow_pillar)], startup_timeout_s=3.0)
    try:
        reply = tp_ok.consult(_request(), 2.0)
        assert reply is not None
        assert reply["reason"] == "ok"
        assert tp_ok.declared_network == "loopback-only"
    finally:
        tp_ok.close()

    # 2. Slow hello (1.3s) over startup_timeout_s=1.0 -> logs "sent no hello" and fails.
    caplog.clear()
    tp_short = shadow.SubprocessTransport([sys.executable, str(slow_pillar)], startup_timeout_s=1.0)
    try:
        with caplog.at_level("WARNING", logger=shadow.__name__):
            assert tp_short.consult(_request(), 2.0) is None
        assert any("sent no hello" in rec.getMessage() for rec in caplog.records)
    finally:
        tp_short.close()

    # 3. build_shadow_seam forwards configured startup_timeout_s to SubprocessTransport.
    seam = shadow.build_shadow_seam({
        "pillars": {
            "shadow": {
                "enabled": True,
                "command": [sys.executable, str(slow_pillar)],
                "startup_timeout_s": 42.0,
                "db_path": str(tmp_path / "seam.db"),
            }
        }
    })
    assert seam is not None
    try:
        assert isinstance(seam.transport, shadow.SubprocessTransport)
        assert seam.transport._startup_timeout_s == 42.0
    finally:
        seam.close()
