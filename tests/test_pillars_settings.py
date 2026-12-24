"""The Pillars settings API (capability ``pillars``; Pillars settings contract v1) and its live switch.

THE RULES PINNED HERE
---------------------
* ``GET /api/pillars`` / ``PUT /api/pillars/{id}`` are the OWNER's: a chat-only device is ``403 operator_only``.
* The switch works live: a PUT builds or closes the shadow seam with no restart, OFF the event loop, and a turn
  already running finishes with the seam it started with (``pillars/live.py``).
* The save is the comment-preserving config edit and touches only ``pillars.shadow.enabled`` / ``.content``. The
  runtime config (which carries merged secrets) is never written to disk. A change that cannot be saved is not
  applied.
* The pillar's command line is never returned and never accepted.
* Stats are counts only, read-only, off the event loop, and ``null`` when nothing is recorded (or the table is
  missing).
* ``modes_available`` is ``off``, ``watch`` and ``help``; ``help`` saves ``apply: [skill_surface]`` and ``watch``
  takes it back (what help does in a turn: ``test_pillars_help.py``).
* With nothing in the slot a turn is byte-identical to ``shadow_seam=None``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from prometheus.engine.agent_loop import AgentLoop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.pillars import shadow
from prometheus.pillars.live import ShadowSlot
from prometheus.pillars.stats import read_stats
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest, ModelProvider
from tests.test_pillars_shadow import _StubTransport
from tests.test_pillars_shadow_loop import _context, _drain, _registry, _requests_bytes

pytest.importorskip("fastapi")

SENTINEL_CMD = "/opt/pillar-cmd-sentinel-7f3a/bin/serve"
CONTRACT_KEYS = {
    "id", "name", "mode", "modes_available", "state", "state_detail", "version", "model", "local_only",
    "reads_messages", "applies", "stats",
}


def _seam(db: Path | None = None, *, content: bool = False, transport: Any = None,
          points: tuple[str, ...] = ("tool_choice",)) -> shadow.ShadowSeam:
    return shadow.ShadowSeam(
        config=shadow.ShadowConfig(enabled=True, command=("stub",), db_path=db, timeout_s=1.0, max_queue=64,
                                   points=points, content=content),
        transport=transport if transport is not None else _StubTransport(),
        recorder=shadow._Recorder(db) if db is not None else shadow._NoopRecorder(),
    )


def _wait_for(pred, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


# ── the slot ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_an_empty_slot_leases_none_and_release_is_harmless():
    slot = ShadowSlot()
    lease = slot.lease()
    assert lease.seam is None
    lease.release()
    lease.release()


def test_a_swap_with_no_turn_holding_the_old_seam_closes_it_at_once():
    old, new = _seam(), _seam()
    slot = ShadowSlot(old)
    slot.swap(new)
    assert old.transport.closed is True
    assert slot.seam is new and new.transport.closed is False
    slot.close()
    assert new.transport.closed is True


def test_a_held_seam_stays_open_until_the_last_turn_releases_it():
    old = _seam()
    slot = ShadowSlot(old)
    first, second = slot.lease(), slot.lease()
    slot.swap(None)
    assert slot.seam is None
    assert old.transport.closed is False, "a turn still holds it"
    first.release()
    first.release()  # idempotent: does not count twice
    assert old.transport.closed is False and slot.held(old) == 1
    second.release()
    assert _wait_for(lambda: old.transport.closed), "closed (on a background thread) after the last release"
    assert slot.lease().seam is None


def test_shutdown_closes_the_current_and_every_retired_seam():
    a, b = _seam(), _seam()
    slot = ShadowSlot(a)
    held = slot.lease()
    slot.swap(b)
    slot.close()
    assert a.transport.closed and b.transport.closed
    held.release()  # after shutdown: nothing left to close, nothing raised


# ── the loop ────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_turn_through_an_empty_slot_is_byte_identical_to_no_seam():
    off_ctx, off_provider = _context(None)
    off_events = _drain(off_ctx)
    slot_ctx, slot_provider = _context(ShadowSlot())
    slot_events = _drain(slot_ctx)
    assert len(_requests_bytes(off_provider)) >= 2
    assert _requests_bytes(slot_provider) == _requests_bytes(off_provider)
    assert slot_events == off_events
    # The shared context still holds the slot: only the turn's own copy had it resolved.
    assert isinstance(slot_ctx.shadow_seam, ShadowSlot)


class _SwitchingProvider(ModelProvider):
    """Round 1 calls bash and, while it is being answered, the owner switches the pillar (slot.swap)."""

    def __init__(self, on_first_round) -> None:
        self.on_first_round = on_first_round
        self.requests: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        if len(self.requests) == 1:
            self.on_first_round()
            msg = ConversationMessage(role="assistant", content=[ToolUseBlock(name="bash", input={})])
            stop = "tool_calls"
        else:
            msg = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
            stop = "stop"
        yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(input_tokens=5, output_tokens=2),
                                      stop_reason=stop)


def _run(ctx) -> None:
    from prometheus.engine.agent_loop import run_loop

    async def go() -> None:
        async for _ev, _u in run_loop(ctx, [ConversationMessage.from_user_text("run a command")]):
            pass

    asyncio.run(go())


def test_a_running_turn_finishes_with_the_seam_it_started_with(tmp_path: Path):
    old = _seam(tmp_path / "telemetry.db")
    slot = ShadowSlot(old)
    switched: list[Any] = []

    def _switch_off() -> None:
        # Switched OFF in round 1, before round 2's consult. With a turn holding the seam, swap only retires it.
        slot.swap(None)
        switched.append(slot.seam)
        assert old.transport.closed is False

    provider = _SwitchingProvider(_switch_off)
    ctx, _ = _context(slot)
    ctx.provider = provider
    _run(ctx)
    assert switched == [None]
    # Both rounds of the turn were consulted on the seam it started with, although the switch came in round 1.
    assert _wait_for(lambda: len(old.transport.seen) == 2), old.transport.seen
    assert _wait_for(lambda: old.transport.closed), "the retired seam closes when the turn releases it"
    # The next turn starts with the pillar off: nothing is consulted.
    ctx2, _ = _context(slot)
    _run(ctx2)
    assert len(old.transport.seen) == 2


def test_a_pillar_switched_on_mid_turn_starts_with_the_next_turn(tmp_path: Path):
    new = _seam(tmp_path / "telemetry.db")
    slot = ShadowSlot()
    provider = _SwitchingProvider(lambda: slot.swap(new))
    ctx, _ = _context(slot)
    ctx.provider = provider
    _run(ctx)
    time.sleep(0.2)
    assert new.transport.seen == [], "a turn that started with it off never sees it"
    ctx2, _ = _context(slot)
    _run(ctx2)
    assert _wait_for(lambda: len(new.transport.seen) == 2)
    slot.close()


def test_agent_loop_run_async_reaches_the_same_slot(tmp_path: Path):
    """Telegram, Slack, Discord and POST /api/chat run through AgentLoop.run_async: they are observed too."""
    seam = _seam(tmp_path / "telemetry.db")
    slot = ShadowSlot(seam)
    provider = _SwitchingProvider(lambda: None)
    loop = AgentLoop(provider=provider, model="stub-model", tool_registry=_registry(), shadow_seam=slot)
    asyncio.run(loop.run_async("", "run a command", session_id="telegram:pillars-test"))
    assert _wait_for(lambda: len(seam.transport.seen) == 2)
    assert slot.held(seam) == 0, "the run released its lease"
    slot.close()


# ── stats ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _stats_db(path: Path) -> None:
    """A telemetry.db with the tracker's real schema and the seam's real hook_calls table."""
    from prometheus.telemetry.tracker import ToolCallTelemetry

    tracker = ToolCallTelemetry(db_path=path)
    tracker.close()
    rec = shadow._Recorder(path)
    rec._ensure()
    rec.close()


def _hook(conn, *, point, outcome="ok", choice=None, ms=10.0, turn="t1", pillar="instinct", age_days=0.0):
    conn.execute(
        "INSERT INTO hook_calls (timestamp, contract, event, pillar, outcome, applied, decision_point, choice, "
        "duration_ms, turn_id) VALUES (?, 'hooks/1.0', 'turn_start', ?, ?, 0, ?, ?, ?, ?)",
        (time.time() - age_days * 86400, pillar, outcome, point, choice, ms, turn),
    )


def _call(conn, *, tool, turn, call_input=None, age_days=0.0):
    conn.execute(
        "INSERT INTO tool_calls (id, timestamp, model, tool_name, success, turn_id, parsed_tool_call) "
        "VALUES (?, ?, 'm', ?, 1, ?, ?)",
        (f"{tool}-{turn}-{time.monotonic_ns()}", time.time() - age_days * 86400, tool, turn,
         json.dumps({"name": tool, "input": call_input or {}})),
    )


def test_stats_are_null_without_a_database_and_never_create_one(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    assert read_stats(db, "instinct") is None
    assert not db.exists()
    assert read_stats(None, "instinct") is None


def test_stats_are_null_without_the_table_and_the_read_changes_nothing(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    from prometheus.telemetry.tracker import ToolCallTelemetry

    ToolCallTelemetry(db_path=db).close()
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    assert read_stats(db, "instinct") is None
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert "hook_calls" not in tables


def test_stats_count_picks_and_uses_joined_on_turn_id(tmp_path: Path):
    db = tmp_path / "telemetry.db"
    _stats_db(db)
    conn = sqlite3.connect(db)
    # Skills: 3 decisions, 2 picked (one abstain), 1 used (t1 loaded it; t2 loaded a different one).
    _hook(conn, point="skill_surface", choice="skill:docx", turn="t1", ms=10)
    _hook(conn, point="skill_surface", choice="skill:pdf", turn="t2", ms=30)
    _hook(conn, point="skill_surface", outcome="abstain", choice="abstain", turn="t3", ms=20)
    _call(conn, tool="skill", turn="t1", call_input={"name": "DOCX"})
    _call(conn, tool="skill", turn="t2", call_input={"name": "xlsx"})
    # Tools: 3 decisions, 2 picked, 1 used (t4 called it twice: counted once), 1 timeout.
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="t4", ms=12)
    _hook(conn, point="tool_surface", choice="tool:image_generate", turn="t5", ms=14)
    _hook(conn, point="tool_surface", outcome="timeout", turn="t6", ms=2000)
    _call(conn, tool="web_fetch", turn="t4")
    _call(conn, tool="web_fetch", turn="t4")
    _call(conn, tool="bash", turn="t5")
    # Guard: 3 checked, 2 flagged (block + escalate), 1 error.
    _hook(conn, point="pre_tool_guard", choice="allow", turn="t4", ms=8)
    _hook(conn, point="pre_tool_guard", choice="block", turn="t5", ms=9)
    _hook(conn, point="pre_tool_guard", choice="escalate", turn="t5", ms=11)
    _hook(conn, point="pre_tool_guard", outcome="error", turn="t5", ms=1)
    # Outside the window, and another pillar's: not counted.
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="t4", age_days=8)
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="t4", pillar="other")
    conn.commit()
    conn.close()

    stats = read_stats(db, "instinct")
    assert stats is not None
    assert stats["window_days"] == 7
    assert abs(stats["since"] - (time.time() - 7 * 86400)) < 60
    assert stats["skills"] == {"decisions": 3, "picked": 2, "used": 1}
    assert stats["tools"] == {"decisions": 3, "picked": 2, "used": 1}
    assert stats["guard"] == {"checked": 4, "flagged": 2}
    assert stats["errors"] == 2
    # Median over answered consults only (ok/abstain): 8 9 10 11 12 14 20 30 -> (11 + 12) / 2.
    assert stats["median_ms"] == 12
    text = json.dumps(stats)
    for name in ("docx", "pdf", "web_fetch", "image_generate", "bash", "skill:", "tool:"):
        assert name not in text, "counts only: no skill or tool names"


def test_uses_read_only_the_windows_tool_calls(tmp_path: Path):
    """A call stamped before the window (plus its hour of slack) is not read, even on a pick's own turn id."""
    db = tmp_path / "telemetry.db"
    _stats_db(db)
    conn = sqlite3.connect(db)
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="old", age_days=6.9)
    _call(conn, tool="web_fetch", turn="old", age_days=7.1)
    _hook(conn, point="skill_surface", choice="skill:docx", turn="old", age_days=6.9)
    _call(conn, tool="skill", turn="old", call_input={"name": "docx"}, age_days=7.1)
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="edge", age_days=6.99)
    _call(conn, tool="web_fetch", turn="edge", age_days=7.01)  # 14 minutes before the window: within the slack
    _hook(conn, point="skill_surface", choice="skill:pdf", turn="edge", age_days=6.99)
    _call(conn, tool="skill", turn="edge", call_input={"name": "PDF"}, age_days=7.01)
    conn.commit()
    conn.close()
    stats = read_stats(db, "instinct")
    assert stats is not None
    assert stats["tools"] == {"decisions": 2, "picked": 2, "used": 1}
    assert stats["skills"] == {"decisions": 2, "picked": 2, "used": 1}


def test_a_point_never_consulted_is_null_and_telemetry_off_means_zero_uses(tmp_path: Path):
    db = tmp_path / "hooks.db"
    rec = shadow._Recorder(db)
    rec._ensure()
    rec.close()
    conn = sqlite3.connect(db)
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="t1")
    conn.commit()
    conn.close()
    stats = read_stats(db, "instinct")
    assert stats is not None
    assert stats["tools"] == {"decisions": 1, "picked": 1, "used": 0}
    assert stats["skills"] is None and stats["guard"] is None


def test_stats_attach_the_tracker_when_the_seam_records_elsewhere(tmp_path: Path):
    hooks, tracker = tmp_path / "hooks.db", tmp_path / "telemetry.db"
    rec = shadow._Recorder(hooks)
    rec._ensure()
    rec.close()
    from prometheus.telemetry.tracker import ToolCallTelemetry

    ToolCallTelemetry(db_path=tracker).close()
    conn = sqlite3.connect(hooks)
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="t1")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(tracker)
    _call(conn, tool="web_fetch", turn="t1")
    conn.commit()
    conn.close()
    assert read_stats(hooks, "instinct", tracker_db=tracker)["tools"]["used"] == 1


# ── the routes ──────────────────────────────────────────────────────────────────────────────────────────────────

CONFIG_TEXT = f"""\
# Prometheus config (test copy). Comments must survive every save.
model:
  provider: llama_cpp   # the local model

# Local pillars.
pillars:
  shadow:
    enabled: false
    content: false       # opt-in: send redacted user/tool content (local pillar only)
    command: ["{SENTINEL_CMD}", "serve"]   # argv; set here only
    pillar: instinct
    points: [skill_surface, tool_surface, pre_tool_guard]
    timeout_s: 2.0
"""

GLOBAL = "glob-pillars-test-token"


class _App:
    """A daemon's web app with a config file, a runtime config dict and a live slot."""

    def __init__(self, tmp_path: Path, monkeypatch, *, text: str = CONFIG_TEXT, slot: ShadowSlot | None = None,
                 config_path: bool = True) -> None:
        import yaml
        from fastapi.testclient import TestClient

        from prometheus.config.device_store import DeviceStore
        from prometheus.web.server import create_app

        self.path = tmp_path / "prometheus.yaml"
        self.path.write_text(text)
        self.config: dict[str, Any] = yaml.safe_load(text) or {}
        # What env_override merges into the RUNTIME dict: a secret that must never reach the file.
        self.config.setdefault("providers", {})["anthropic"] = {"api_key": "sk-ant-runtime-secret-0000"}
        self.config["web"] = {"api_token": GLOBAL}
        self.devices = DeviceStore(tmp_path / "devices.db")
        self.app = create_app(self.config, device_store=self.devices)
        self.app.state.config_path = str(self.path) if config_path else None
        self.slot = slot if slot is not None else ShadowSlot()
        self.app.state.shadow_slot = self.slot
        self.client = TestClient(self.app)
        self.builds: list[dict[str, Any]] = []
        self.applies: list[tuple[str, ...]] = []
        self.built: list[shadow.ShadowSeam] = []

        def _fake_build(config, *, transport=None):
            # Where it runs: never on the event loop thread (there is no running loop here).
            try:
                asyncio.get_running_loop()
                on_loop = True
            except RuntimeError:
                on_loop = False
            cfg = shadow.load_shadow_config(config)
            self.builds.append({"on_loop": on_loop, "content": cfg.content, "enabled": cfg.enabled})
            self.applies.append(cfg.apply)
            seam = _seam(content=cfg.content)
            self.built.append(seam)
            return seam

        monkeypatch.setattr(shadow, "build_shadow_seam", _fake_build)

    def hdr(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {GLOBAL}"}

    def get(self):
        return self.client.get("/api/pillars", headers=self.hdr())

    def put(self, body: Any, pid: str = "instinct", **kw):
        if isinstance(body, (dict, list, str, int)) or body is None:
            return self.client.put(f"/api/pillars/{pid}", headers=self.hdr(), json=body, **kw)
        return self.client.put(f"/api/pillars/{pid}", headers=self.hdr(), content=body, **kw)


def _changed_lines(before: str, after: str) -> list[tuple[str, str]]:
    a, b = before.splitlines(), after.splitlines()
    assert len(a) == len(b), "a save never adds or removes lines from an existing block"
    return [(x, y) for x, y in zip(a, b) if x != y]


def test_get_lists_the_pillar_in_the_contract_shape_and_never_its_command(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    r = w.get()
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "no-store"
    body = r.json()
    assert list(body) == ["pillars"] and len(body["pillars"]) == 1
    item = body["pillars"][0]
    assert set(item) == CONTRACT_KEYS
    assert item["id"] == "instinct" and item["name"] == "Instinct"
    assert item["mode"] == "off" and item["state"] == "off" and item["state_detail"] is None
    assert item["modes_available"] == ["off", "watch", "help"]
    assert item["version"] is None and item["model"] is None and item["local_only"] is False
    assert item["reads_messages"] is False and item["applies"] == "next message"
    assert item["stats"] is None
    assert SENTINEL_CMD not in r.text and "command" not in r.text and "serve" not in r.text


def test_a_pillar_with_no_program_is_listed_as_not_set_up_and_cannot_be_turned_on(tmp_path, monkeypatch):
    text = CONFIG_TEXT.replace(f'command: ["{SENTINEL_CMD}", "serve"]', "command: []")
    w = _App(tmp_path, monkeypatch, text=text)
    item = w.get().json()["pillars"][0]
    assert item["state"] == "not_set_up"
    for body in ({"mode": "watch"}, {"mode": "help"}, {"reads_messages": True}):
        r = w.put(body)
        assert r.status_code == 409 and r.json()["error"] == "not_set_up", r.text
    assert w.path.read_text() == text
    # Turning things off always works.
    assert w.put({"mode": "off", "reads_messages": False}).status_code == 200


def test_watch_builds_the_seam_live_off_the_event_loop_and_saves_one_line(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    r = w.put({"mode": "watch"})
    assert r.status_code == 200, r.text
    item = r.json()
    assert set(item) == CONTRACT_KEYS and item["mode"] == "watch"
    assert item["state"] == "running"  # the stub transport does not track a process
    assert w.builds == [{"on_loop": False, "content": False, "enabled": True}]
    assert w.slot.seam is w.built[0]
    assert w.config["pillars"]["shadow"]["enabled"] is True
    changed = _changed_lines(CONFIG_TEXT, w.path.read_text())
    assert changed == [("    enabled: false", "    enabled: true")]
    assert "sk-ant-runtime-secret" not in w.path.read_text()
    # The same answer from GET, and a repeat changes nothing (no rebuild, no write).
    assert w.get().json()["pillars"][0] == item
    mtime = w.path.stat().st_mtime_ns
    assert w.put({"mode": "watch"}).status_code == 200
    assert len(w.builds) == 1 and w.path.stat().st_mtime_ns == mtime


def test_reads_messages_rebuilds_the_seam_with_content_and_saves_only_that_key(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    w.put({"mode": "watch"})
    first = w.slot.seam
    r = w.put({"reads_messages": True})
    assert r.status_code == 200 and r.json()["reads_messages"] is True
    assert w.builds[-1] == {"on_loop": False, "content": True, "enabled": True}
    assert w.slot.seam is not first and w.slot.seam.sends_content() is True
    assert first.transport.closed is True, "the old seam was closed (no turn held it)"
    changed = _changed_lines(CONFIG_TEXT, w.path.read_text())
    assert changed == [
        ("    enabled: false", "    enabled: true"),
        ("    content: false       # opt-in: send redacted user/tool content (local pillar only)",
         "    content: true  # opt-in: send redacted user/tool content (local pillar only)"),
    ]


def test_off_closes_the_seam_and_a_turn_holding_it_keeps_it(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    w.put({"mode": "watch"})
    seam = w.slot.seam
    held = w.slot.lease()  # a turn that started before the switch
    r = w.put({"mode": "off"})
    assert r.status_code == 200 and r.json()["mode"] == "off" and r.json()["state"] == "off"
    assert w.slot.seam is None
    assert seam.transport.closed is False
    held.release()
    assert _wait_for(lambda: seam.transport.closed)
    assert w.config["pillars"]["shadow"]["enabled"] is False


@pytest.mark.parametrize("body", [
    {"command": ["/bin/sh", "-c", "id"]},
    {"mode": "watch", "command": "/bin/sh"},
    {"mode": "on"},
    {"mode": None},
    {"reads_messages": "yes"},
    {"reads_messages": 1},
    {},
    [],
    "watch",
    None,
    b"{not json",
])
def test_unknown_fields_and_values_are_400_and_change_nothing(tmp_path, monkeypatch, body):
    w = _App(tmp_path, monkeypatch)
    r = w.put(body)
    assert r.status_code == 400, r.text
    assert w.path.read_text() == CONFIG_TEXT
    assert w.slot.seam is None and w.builds == []
    assert w.config["pillars"]["shadow"]["enabled"] is False
    assert SENTINEL_CMD not in r.text


def test_an_oversized_body_is_413(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    r = w.put(b'{"mode": "watch", "x": "' + b"a" * 2000 + b'"}')
    assert r.status_code == 413


def test_an_unknown_pillar_is_404(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    r = w.put({"mode": "watch"}, pid="other")
    assert r.status_code == 404 and r.json()["error"] == "not_found"
    assert w.path.read_text() == CONFIG_TEXT


def test_help_saves_skills_only_and_watch_takes_it_back(tmp_path, monkeypatch):
    import yaml

    w = _App(tmp_path, monkeypatch)
    r = w.put({"mode": "help", "reads_messages": True})
    assert r.status_code == 200, r.text
    item = r.json()
    assert item["mode"] == "help" and item["reads_messages"] is True and item["state"] == "running"
    assert w.applies[-1] == ("skill_surface",) and w.builds[-1]["on_loop"] is False
    assert w.config["pillars"]["shadow"]["apply"] == ["skill_surface"]
    text = w.path.read_text()
    saved = yaml.safe_load(text)["pillars"]["shadow"]
    assert saved["enabled"] is True and saved["content"] is True and saved["apply"] == ["skill_surface"]
    assert saved["command"] == [SENTINEL_CMD, "serve"] and saved["points"] == yaml.safe_load(CONFIG_TEXT)["pillars"]["shadow"]["points"]
    assert [ln for ln in CONFIG_TEXT.splitlines() if "#" in ln and "content:" not in ln] == \
        [ln for ln in text.splitlines() if "#" in ln and "content:" not in ln], "every comment kept"
    assert "sk-ant-runtime-secret" not in text
    assert w.get().json()["pillars"][0]["mode"] == "help"

    r = w.put({"mode": "watch"})
    assert r.status_code == 200 and r.json()["mode"] == "watch"
    assert w.applies[-1] == ()
    saved = yaml.safe_load(w.path.read_text())["pillars"]["shadow"]
    assert saved["apply"] == [] and saved["enabled"] is True
    mtime = w.path.stat().st_mtime_ns
    assert w.put({"mode": "watch"}).status_code == 200
    assert w.path.stat().st_mtime_ns == mtime, "watch after watch writes nothing"


def test_help_in_a_file_with_a_block_list_is_not_saved_and_not_applied(tmp_path, monkeypatch):
    text = CONFIG_TEXT.replace("    timeout_s: 2.0\n", "    timeout_s: 2.0\n    apply:\n      - skill_surface\n")
    text = text.replace("    enabled: false\n", "    enabled: true\n")
    w = _App(tmp_path, monkeypatch, text=text)
    assert w.get().json()["pillars"][0]["mode"] == "help"
    r = w.put({"mode": "watch"})
    assert r.status_code == 409 and r.json()["error"] == "not_saved"
    assert w.path.read_text() == text
    assert w.config["pillars"]["shadow"]["apply"] == ["skill_surface"] and w.builds == []


def test_a_change_that_cannot_be_saved_is_not_applied(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch, config_path=False)
    r = w.put({"mode": "watch", "reads_messages": True})
    assert r.status_code == 409 and r.json()["error"] == "not_saved"
    assert w.slot.seam is None and w.builds == []
    assert w.config["pillars"]["shadow"] == {
        "enabled": False, "content": False, "command": [SENTINEL_CMD, "serve"], "pillar": "instinct",
        "points": ["skill_surface", "tool_surface", "pre_tool_guard"], "timeout_s": 2.0,
    }


def test_a_file_without_the_block_gets_only_the_two_keys(tmp_path, monkeypatch):
    text = "# minimal\nmodel:\n  provider: llama_cpp\n"
    w = _App(tmp_path, monkeypatch, text=text)
    # The runtime config has a command (as if from a pins/env layer); the file has no pillars block at all.
    w.config["pillars"] = {"shadow": {"enabled": False, "command": [SENTINEL_CMD]}}
    r = w.put({"mode": "watch"})
    assert r.status_code == 200, r.text
    saved = w.path.read_text()
    assert saved.startswith(text)
    assert saved[len(text):] == "pillars:\n  shadow:\n    enabled: true\n"
    assert SENTINEL_CMD not in saved


def test_stopped_after_errors_is_reported_and_watch_again_retries(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    w.put({"mode": "watch"})
    w.slot.seam.transport.stopped_after_errors = True
    item = w.get().json()["pillars"][0]
    assert item["state"] == "stopped_after_errors"
    assert item["state_detail"] and "Turn it off and on" in item["state_detail"]
    r = w.put({"mode": "watch"})
    assert r.status_code == 200 and r.json()["state"] == "running"
    assert len(w.builds) == 2


def test_the_process_phase_and_hello_facts_are_reported_and_kept(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    w.put({"mode": "watch"})
    tp = w.slot.seam.transport
    tp.phase = "starting"
    assert w.get().json()["pillars"][0]["state"] == "starting"
    tp.phase, tp.hello_version, tp.hello_model, tp.hello_network = (
        "running", "0.2.1", "example/pillar-model-1.7B", "loopback-only")
    item = w.get().json()["pillars"][0]
    assert (item["state"], item["version"], item["model"], item["local_only"]) == (
        "running", "0.2.1", "example/pillar-model-1.7B", True)
    # Free text from the pillar never reaches the view.
    tp.hello_model = "evil model; rm -rf /"
    assert w.get().json()["pillars"][0]["model"] == "example/pillar-model-1.7B"
    # After a switch the new seam has not started, and the pillar is still named.
    w.put({"reads_messages": True})
    w.slot.seam.transport.phase = "idle"
    item = w.get().json()["pillars"][0]
    assert item["state"] == "idle" and item["version"] == "0.2.1" and item["local_only"] is True


def test_the_model_is_read_from_a_real_hello_frame(tmp_path):
    """The hello Instinct 0.2.1 sends: ``backend.name`` is its decision backend, ``backend.version`` the model."""
    from prometheus.pillars.shadow import SubprocessTransport, _backend_id, _hello_model

    revision = "e386b6e59c26"
    model = "example/pillar-model-1.7B"
    hello = {"hello": True, "package": "instinct", "version": "0.2.1", "network": "loopback-only",
             "backend": {"name": "instinct.nemotron.skill", "version": f"{model}@{revision}"}}
    script = ("import json, sys\n"
              f"print(json.dumps({hello!r}), flush=True)\n"
              "for line in sys.stdin:\n"
              "    print(json.dumps({'id': json.loads(line)['id'], 'decision': {'abstain': True}}), flush=True)\n")
    tp = SubprocessTransport([sys.executable, "-c", script], startup_timeout_s=30.0)
    try:
        assert tp.consult({"point": "tool_surface", "options": []}, 5.0) == {"abstain": True}
        assert (tp.hello_version, tp.hello_model, tp.hello_network) == ("0.2.1", model, "loopback-only")
    finally:
        tp.close()
    # hook_calls keeps the revision, so a week of rows can be told apart by model.
    assert _backend_id(f"{model}@{revision}") == f"{model}@{revision}"
    # A backend that names its model itself, and free text, which still never passes.
    assert _hello_model({"name": "example/pillar-model", "version": "1.2"}) == "example/pillar-model"
    assert _hello_model({"name": "a b", "version": "owner said hi/there @ noon"}) is None
    assert _backend_id("someone@example.com") is None


def test_stats_reach_the_view(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    from prometheus.config.paths import get_config_dir

    db = get_config_dir() / "telemetry.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    _stats_db(db)
    conn = sqlite3.connect(db)
    _hook(conn, point="tool_surface", choice="tool:web_fetch", turn="t1", ms=16)
    _call(conn, tool="web_fetch", turn="t1")
    conn.commit()
    conn.close()
    stats = w.get().json()["pillars"][0]["stats"]
    assert stats["tools"] == {"decisions": 1, "picked": 1, "used": 1}
    assert stats["median_ms"] == 16 and stats["errors"] == 0


def test_a_chat_only_device_is_refused_both_routes(tmp_path, monkeypatch):
    w = _App(tmp_path, monkeypatch)
    phone = w.devices.mint("phone", "ios")
    hdr = {"Authorization": f"Bearer {phone['token']}"}
    assert w.client.get("/api/pillars", headers=hdr).status_code == 403
    r = w.client.put("/api/pillars/instinct", headers=hdr, json={"mode": "watch"})
    assert r.status_code == 403
    assert w.path.read_text() == CONFIG_TEXT and w.slot.seam is None
    owner = w.devices.mint_owner("Beacon on this Mac", "macos", by="test")
    assert w.client.get("/api/pillars", headers={"Authorization": f"Bearer {owner['token']}"}).status_code == 200


def test_the_capability_is_advertised():
    from prometheus.web.ws_server import WebSocketBridge

    bridge = WebSocketBridge(api_token="x", config={})
    assert "pillars" in bridge._server_capabilities()
