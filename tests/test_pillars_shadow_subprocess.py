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
