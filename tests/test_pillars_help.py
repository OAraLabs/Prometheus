"""Help mode (``pillars.shadow.apply``): a confident skill pick becomes a suggestion, and nothing else changes.

THE RULES PINNED HERE
---------------------
* Skills only: ``apply`` accepts ``skill_surface``; ``tool_surface`` and ``pre_tool_guard`` are refused there and
  stay record-only. ``skill_min_confidence`` (default 0.40) is the floor.
* At turn start the loop waits at most ``HELP_WAIT_S`` for the picks. Late, abstaining, failed, below the floor, or
  made without the message: no suggestion, and the requests are byte-identical to watch.
* A tool that already fits wins: when the (record-only) tool pick confidently names a tool this run has, and is at
  least as sure as the skill pick, no skill is suggested ("Send 'running late' to my Slack" must still use the
  message tool). The tool pick is never shown.
* A bot's unattended run (routine, webhook, hand-off) gets no suggestion.
* A suggestion is request-only text on the turn's own message: the skill's name and description. The advertised
  tools and the system prompt do not change; history does not carry it.
* A skill is shown only if the run already allows it: the skill tool advertised, the skill known, and in a bot
  run one of the bot's skills.
* ``applied = 1`` only on the row whose pick was really shown.
* With ``apply`` empty (watch), nothing waits and nothing changes.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.pillars import help as help_mode
from prometheus.pillars import shadow
from prometheus.skills.loader import load_skill_registry
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult
from prometheus.tools.builtin.skill import SkillTool
from tests.test_pillars_shadow import _StubTransport
from tests.test_pillars_shadow_loop import _ExitNonzeroBash, _requests_bytes, _ToolThenText


class _CalInput(BaseModel):
    title: str
    when: str


class _CalendarAdd(BaseTool):
    name = "calendar_add"
    description = "Add an event to the calendar"
    input_model = _CalInput

    async def execute(self, arguments: Any, context: Any) -> ToolResult:
        return ToolResult(output="added")


def _skill() -> Any:
    skills = load_skill_registry(None).list_skills()
    assert skills, "the package ships builtin skills"
    return skills[0]


class _PickTransport(_StubTransport):
    """Answers each point from a table; optionally slow."""

    def __init__(self, answers: dict[str, dict[str, Any]], *, delay_s: float = 0.0, **kw: Any) -> None:
        super().__init__(**kw)
        self.answers = answers
        self.delay_s = delay_s

    def consult(self, payload: Any, timeout_s: float) -> Any:
        self.seen.append(dict(payload))
        if self.delay_s:
            time.sleep(self.delay_s)
        point = payload.get("point")
        if point in self.answers:
            return {"point": point, "table_id": "t", "model": {"name": "stub", "version": "1"}, **self.answers[point]}
        return {"abstain": True, "choice": "abstain", "confidence": None, "point": point, "table_id": "t"}


def _seam(db: Path, transport: shadow.Transport, *, apply: tuple[str, ...] = ("skill_surface",),
          content: bool = True, points: tuple[str, ...] = ("skill_surface", "tool_surface"),
          floor: float = 0.40) -> shadow.ShadowSeam:
    return shadow.ShadowSeam(
        config=shadow.ShadowConfig(enabled=True, command=("stub",), db_path=db, timeout_s=2.0, max_queue=64,
                                   points=points, content=content, apply=apply, skill_min_confidence=floor),
        transport=transport,
        recorder=shadow._Recorder(db),
    )


def _registry(*, skill_tool: bool = True, calendar: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(_ExitNonzeroBash())
    if skill_tool:
        reg.register(SkillTool())
    if calendar:
        reg.register(_CalendarAdd())
    return reg


def _run(seam: Any, *, registry: ToolRegistry | None = None, message: ConversationMessage | None = None,
         session_id: str = "telegram:help-test") -> tuple[_ToolThenText, list[ConversationMessage]]:
    provider = _ToolThenText()
    ctx = LoopContext(
        provider=provider, model="stub-model", system_prompt="", max_tokens=256,
        tool_registry=registry if registry is not None else _registry(), tool_result_max=4000,
        shadow_seam=seam, session_id=session_id,
    )
    history = [message if message is not None else ConversationMessage.from_user_text("plan my week please")]

    async def go() -> None:
        async for _ev, _usage in run_loop(ctx, history):
            pass

    asyncio.run(go())
    return provider, history


def _rows(db: Path) -> list[dict[str, Any]]:
    if not db.exists():
        return []
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM hook_calls ORDER BY id")]
    finally:
        conn.close()


def _wait_rows(db: Path, pred, timeout: float = 3.0) -> list[dict[str, Any]]:
    end = time.monotonic() + timeout
    rows = _rows(db)
    while time.monotonic() < end and not pred(rows):
        time.sleep(0.02)
        rows = _rows(db)
    return rows


def _tail_texts(request: Any) -> list[str]:
    """Text blocks after the first on the request's first user message."""
    first_user = next(m for m in request.messages if m.role == "user")
    return [b.text for b in first_user.content[1:] if isinstance(b, TextBlock)]


# ── config ────────────────────────────────────────────────────────────────────────────────────────────────────


def test_apply_accepts_skill_surface_only(caplog):
    with caplog.at_level(logging.WARNING, logger="prometheus.pillars.shadow"):
        cfg = shadow.load_shadow_config({"pillars": {"shadow": {
            "enabled": True, "command": ["x"], "apply": ["skill_surface", "pre_tool_guard", "tool_surface", "nope"],
        }}})
    assert cfg.apply == ("skill_surface",)
    assert "pre_tool_guard stays record-only" in caplog.text
    assert "tool_surface stays record-only" in caplog.text
    assert shadow.load_shadow_config({"pillars": {"shadow": {"enabled": True}}}).apply == ()
    assert shadow.load_shadow_config({"pillars": {"shadow": {"apply": "skill_surface"}}}).apply == ("skill_surface",)
    assert shadow.load_shadow_config({"pillars": {"shadow": {"apply": ["tool_surface"]}}}).apply == ()
    assert shadow.load_shadow_config({"pillars": {"shadow": {"apply": {"a": 1}}}}).apply == ()


@pytest.mark.parametrize("raw,want", [
    (None, 0.40), (0.15, 0.15), (0, 0.0), (1, 1.0), ("0.3", 0.3),
    (2, 0.40), (-0.1, 0.40), ("x", 0.40), (True, 0.40), (float("nan"), 0.40), ([0.2], 0.40),
])
def test_the_skill_floor_is_a_config_key_from_0_to_1(raw, want):
    block: dict[str, Any] = {"enabled": True, "command": ["x"]}
    if raw is not None:
        block["skill_min_confidence"] = raw
    assert shadow.load_shadow_config({"pillars": {"shadow": block}}).skill_min_confidence == pytest.approx(want)


def test_the_seam_applies_only_skills_it_also_observes(tmp_path):
    seam = _seam(tmp_path / "t.db", _StubTransport(), points=("skill_surface", "pre_tool_guard"))
    try:
        assert seam.applies("skill_surface")
        assert not seam.applies("tool_surface")
        assert not seam.applies("pre_tool_guard")
    finally:
        seam.close()
    for point in ("pre_tool_guard", "tool_surface"):
        hand_built = shadow.ShadowSeam(  # a hand-built config still cannot apply them
            config=shadow.ShadowConfig(enabled=True, command=("s",), points=(point,), apply=(point,)),
            transport=_StubTransport(), recorder=shadow._NoopRecorder())
        try:
            assert not hand_built.applies(point)
        finally:
            hand_built.close()
    unobserved = _seam(tmp_path / "u.db", _StubTransport(), points=("tool_surface",))
    try:
        assert not unobserved.applies("skill_surface")
    finally:
        unobserved.close()


def test_the_default_config_ships_watch_mode():
    import yaml

    text = (Path(__file__).resolve().parents[1] / "config" / "prometheus.yaml.default").read_text()
    block = yaml.safe_load(text)["pillars"]["shadow"]
    assert block["apply"] == [] and block["skill_min_confidence"] == 0.40
    cfg = shadow.load_shadow_config({"pillars": {"shadow": block}})
    assert cfg.apply == () and cfg.skill_min_confidence == 0.40


# ── the seam's reply and the applied mark ─────────────────────────────────────────────────────────────────────


def test_a_reply_future_gets_the_recorded_pick_and_only_a_shown_row_is_marked(tmp_path):
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": {"choice": "skill:plan", "confidence": 0.9}}))
    try:
        req = {"point": "skill_surface", "goal": "plan my week", "options": [{"id": "skill:plan"}]}
        meta = {"decision_point": "skill_surface", "event": "turn_start"}
        fut: concurrent.futures.Future = concurrent.futures.Future()
        assert seam.enqueue(req, meta, fut)
        pick = fut.result(timeout=3)
        assert pick.choice == "skill:plan" and pick.outcome == "ok" and pick.goal_sent and pick.row_id
        seam.enqueue(req, meta)  # a second row, never shown
        rows = _wait_rows(db, lambda r: len(r) == 2)
        assert [r["applied"] for r in rows] == [0, 0]
        assert seam.mark_applied(pick.row_id)
        rows = _wait_rows(db, lambda r: r and r[0]["applied"] == 1)
        assert [r["applied"] for r in rows] == [1, 0]
    finally:
        seam.close()


def test_a_pick_made_without_the_message_says_so(tmp_path):
    seam = _seam(tmp_path / "t.db", _PickTransport({"skill_surface": {"choice": "skill:plan", "confidence": 0.9}},
                                                   declared_network=None))
    try:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        seam.enqueue({"point": "skill_surface", "goal": "plan", "options": [{"id": "skill:plan"}]},
                     {"decision_point": "skill_surface"}, fut)
        pick = fut.result(timeout=3)
        assert pick.goal_sent is False
        assert help_mode.picked_name(pick, "skill_surface") is None
    finally:
        seam.close()


def test_a_failed_consult_and_a_closing_seam_answer_none(tmp_path):
    seam = _seam(tmp_path / "t.db", _StubTransport(fail=True))
    fut: concurrent.futures.Future = concurrent.futures.Future()
    seam.enqueue({"point": "skill_surface", "options": []}, {"decision_point": "skill_surface"}, fut)
    pick = fut.result(timeout=3)
    assert pick is not None and pick.outcome == "error" and pick.choice is None

    gate = threading.Event()

    class _Blocking(_StubTransport):
        def consult(self, payload: Any, timeout_s: float) -> Any:
            gate.wait(5)
            return None

    blocked = _seam(tmp_path / "b.db", _Blocking())
    first: concurrent.futures.Future = concurrent.futures.Future()
    queued: concurrent.futures.Future = concurrent.futures.Future()
    blocked.enqueue({"point": "skill_surface", "options": []}, {}, first)
    time.sleep(0.2)  # the worker is now inside the first consult
    blocked.enqueue({"point": "tool_surface", "options": []}, {}, queued)
    threading.Timer(0.3, gate.set).start()
    blocked.close()
    seam.close()
    assert queued.done(), "a turn waiting on a closed seam is told at once"


def test_wait_for_picks_returns_what_came_in_time_and_cancels_the_rest():
    on_time: concurrent.futures.Future = concurrent.futures.Future()
    late: concurrent.futures.Future = concurrent.futures.Future()
    pick = shadow.Pick(point="skill_surface", outcome="ok", choice="skill:a", confidence=0.9, row_id=1, goal_sent=True)
    on_time.set_result(pick)
    t0 = time.monotonic()
    got = asyncio.run(help_mode.wait_for_picks({"skill_surface": on_time, "tool_surface": late}, 0.15))
    assert time.monotonic() - t0 < 1.0
    assert got == {"skill_surface": pick}
    assert late.cancelled()
    shadow._deliver(late, pick)  # the worker answering after the turn moved on is a no-op


@pytest.mark.parametrize("pick", [
    None,
    shadow.Pick("skill_surface", "abstain", "abstain", 0.99, 1, True),
    shadow.Pick("skill_surface", "error", None, None, 1, True),
    shadow.Pick("skill_surface", "ok", "skill:a", 0.39, 1, True),
    shadow.Pick("skill_surface", "ok", "skill:a", float("nan"), 1, True),
    shadow.Pick("skill_surface", "ok", "skill:a", None, 1, True),
    shadow.Pick("skill_surface", "ok", "tool:a", 0.9, 1, True),
    shadow.Pick("skill_surface", "ok", "skill:", 0.9, 1, True),
    shadow.Pick("skill_surface", "ok", "skill:a", 0.9, 1, False),
])
def test_only_a_confident_answer_made_with_the_message_is_shown(pick):
    assert help_mode.picked_name(pick, "skill_surface") is None


def test_a_confident_pick_names_its_skill_or_tool():
    assert help_mode.picked_name(shadow.Pick("s", "ok", "skill:plan", 0.4, 1, True), "skill_surface") == "plan"
    assert help_mode.picked_name(shadow.Pick("s", "ok", "skill:plan", 0.2, 1, True), "skill_surface",
                                 min_confidence=0.15) == "plan"
    assert help_mode.picked_name(shadow.Pick("t", "ok", "tool:calendar_add", 0.9, 1, True),
                                 "tool_surface") == "calendar_add"
    assert help_mode.picked_name(shadow.Pick("t", "ok", "tool:x", 0.9, 1, True), "pre_tool_guard") is None


def test_the_floor_is_read_from_the_seam():
    class _S:
        config = shadow.ShadowConfig(skill_min_confidence=0.15)

    assert help_mode.min_confidence_of(_S()) == 0.15
    assert help_mode.min_confidence_of(object()) == help_mode.MIN_CONFIDENCE == 0.40


def _skill_pick(name: str, conf: float = 0.9) -> shadow.Pick:
    return shadow.Pick("skill_surface", "ok", f"skill:{name}", conf, 7, True)


def _tool_pick(name: str, conf: float = 0.99) -> shadow.Pick:
    return shadow.Pick("tool_surface", "ok", f"tool:{name}", conf, 8, True)


def test_a_tool_that_already_fits_holds_the_skill_back():
    sk = _skill()
    reg = load_skill_registry(None)
    adv = ["bash", "skill", "message"]
    shown = help_mode.suggestions({"skill_surface": _skill_pick(sk.name)}, advertised=adv, skill_registry=reg)
    assert [s.name for s in shown] == [sk.name]
    assert help_mode.suggestions({"skill_surface": _skill_pick(sk.name), "tool_surface": _tool_pick("message")},
                                 advertised=adv, skill_registry=reg, tool_pick_expected=True) == []
    # Not this run's tool, or not confident: it does not count.
    assert help_mode.suggestions({"skill_surface": _skill_pick(sk.name), "tool_surface": _tool_pick("calendar_add")},
                                 advertised=adv, skill_registry=reg, tool_pick_expected=True)
    assert help_mode.suggestions({"skill_surface": _skill_pick(sk.name), "tool_surface": _tool_pick("message", 0.3)},
                                 advertised=adv, skill_registry=reg, tool_pick_expected=True)
    # Asked for and not in: no suggestion (late is no answer).
    assert help_mode.suggestions({"skill_surface": _skill_pick(sk.name)}, advertised=adv, skill_registry=reg,
                                 tool_pick_expected=True) == []
    # Below the configured floor; above a lower one.
    assert help_mode.suggestions({"skill_surface": _skill_pick(sk.name, 0.2)}, advertised=adv,
                                 skill_registry=reg) == []
    assert help_mode.suggestions({"skill_surface": _skill_pick(sk.name, 0.2)}, advertised=adv,
                                 skill_registry=reg, min_confidence=0.15)


def test_a_skill_needs_the_skill_tool_and_in_a_bot_run_the_bots_say(monkeypatch):
    sk = _skill()
    reg = load_skill_registry(None)
    assert help_mode.allowed_skill(sk.name, advertised=["skill"], registry=reg) is not None
    assert help_mode.allowed_skill(sk.name, advertised=["bash"], registry=reg) is None
    assert help_mode.allowed_skill("no-such-skill", advertised=["skill"], registry=reg) is None
    from prometheus.engine import tool_context

    monkeypatch.setattr(tool_context, "active_bot_skills", lambda: frozenset({"some-other-skill"}))
    assert help_mode.allowed_skill(sk.name, advertised=["skill"], registry=reg) is None
    monkeypatch.setattr(tool_context, "active_bot_skills", lambda: frozenset({sk.name.lower()}))
    assert help_mode.allowed_skill(sk.name, advertised=["skill"], registry=reg) is not None


def test_only_a_turn_a_person_started_has_an_anchor():
    person = ConversationMessage.from_user_text("hello")
    assert help_mode.turn_anchor([person]) is person
    assert help_mode.turn_anchor([]) is None
    assert help_mode.turn_anchor([ConversationMessage.from_member_text("hi", author="m")]) is None
    task = ConversationMessage(role="user", content=[TextBlock(text="done")], provenance="cron")
    assert help_mode.turn_anchor([person, task]) is None
    assert help_mode.turn_anchor([person, ConversationMessage(role="assistant", content=[TextBlock(text="x")])]) is None
    assert help_mode.turn_anchor([ConversationMessage(role="user", content=[TextBlock(text="  ")])]) is None


def test_with_tail_copies_and_never_edits():
    anchor = ConversationMessage.from_user_text("hello")
    msgs = [anchor]
    out, shown = help_mode.with_tail(msgs, anchor, "\n\nTAIL")
    assert shown and out is not msgs and out[0] is not anchor
    assert [b.text for b in out[0].content] == ["hello", "\n\nTAIL"]
    assert [b.text for b in anchor.content] == ["hello"] and msgs == [anchor]
    other = ConversationMessage.from_user_text("hello")
    same, shown = help_mode.with_tail(msgs, other, "\n\nTAIL")
    assert same is msgs and not shown
    assert help_mode.with_tail(msgs, anchor, "") == (msgs, False)


# ── the turn ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_confident_skill_pick_is_shown_on_the_turns_message_and_nothing_else_changes(tmp_path):
    sk = _skill()
    prov_off, _ = _run(None)
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": {"choice": f"skill:{sk.name}", "confidence": 0.9}}))
    try:
        prov_on, history = _run(seam)
    finally:
        seam.close()
    assert len(prov_on.requests) == len(prov_off.requests) == 2
    for on, off in zip(prov_on.requests, prov_off.requests):
        assert on.tools == off.tools, "the advertised tool list never changes (prompt cache)"
        assert on.system_prompt == off.system_prompt
        tails = _tail_texts(on)
        assert len(tails) == 1, "every round of the turn carries the suggestion"
        assert tails[0].startswith("\n\n" + help_mode.HEADER)
        assert f"The skill `{sk.name}`" in tails[0] and f'name="{sk.name}"' in tails[0]
        assert " ".join(sk.description.split())[:80] in tails[0]
    # History, the session's copy, never carries it.
    assert [b.text for b in history[0].content if isinstance(b, TextBlock)] == ["plan my week please"]
    rows = _wait_rows(db, lambda r: any(x["applied"] for x in r))
    by_point = {r["decision_point"]: r for r in rows}
    assert by_point["skill_surface"]["applied"] == 1
    assert by_point["tool_surface"]["applied"] == 0


def test_running_late_to_slack_still_gets_its_tool(tmp_path):
    """A confident skill pick next to a confident pick of a tool this run has: no suggestion at all."""
    sk = _skill()
    prov_off, _ = _run(None)
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": {"choice": f"skill:{sk.name}", "confidence": 0.69},
                                     "tool_surface": {"choice": "tool:calendar_add", "confidence": 0.99}}))
    try:
        prov_on, _ = _run(seam)
    finally:
        seam.close()
    assert _requests_bytes(prov_on) == _requests_bytes(prov_off)
    rows = _wait_rows(db, lambda r: len(r) >= 2)
    assert {r["decision_point"]: r["applied"] for r in rows} == {"skill_surface": 0, "tool_surface": 0}
    assert {r["decision_point"]: r["choice"] for r in rows}["tool_surface"] == "tool:calendar_add"


@pytest.mark.parametrize("author", ["paperclip", "scoped-device"])
def test_a_caller_that_is_not_the_owner_gets_no_anchor(author):
    """Paperclip's heartbeat and a scoped device are stored as provenance user, but the owner did not type them."""
    from prometheus.engine.messages import NOT_THE_OWNER

    assert author in NOT_THE_OWNER
    theirs = ConversationMessage(role="user", content=[TextBlock(text="plan my week please")], author=author)
    assert theirs.provenance == "user"
    assert help_mode.turn_anchor([theirs]) is None
    mine = ConversationMessage(role="user", content=[TextBlock(text="plan my week please")])
    assert help_mode.turn_anchor([mine]) is mine


def test_a_paperclip_turn_is_byte_identical_to_watch(tmp_path):
    """The loop path: a confident, allowed pick on a turn the Paperclip gateway ran is never shown."""
    sk = _skill()
    theirs = ConversationMessage(role="user", content=[TextBlock(text="plan my week please")], author="paperclip")
    prov_off, _ = _run(None, message=theirs.model_copy())
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": {"choice": f"skill:{sk.name}", "confidence": 0.9}}))
    try:
        prov_on, _ = _run(seam, message=theirs.model_copy())
    finally:
        seam.close()
    assert _requests_bytes(prov_on) == _requests_bytes(prov_off)
    rows = _wait_rows(db, lambda r: len(r) >= 1)
    assert rows and not any(r["applied"] for r in rows), "recorded, never applied"


def test_a_surer_skill_pick_is_shown_next_to_a_less_sure_tool(tmp_path):
    """An Excalidraw diagram: the skill at 0.96, a tool this run has at 0.94. A tie goes to the tool."""
    sk = _skill()
    for skill_conf, tool_conf, shown in ((0.96, 0.94, 1), (0.94, 0.94, 0), (0.90, 0.94, 0)):
        db = tmp_path / f"{skill_conf}-{tool_conf}.db"
        seam = _seam(db, _PickTransport({"skill_surface": {"choice": f"skill:{sk.name}", "confidence": skill_conf},
                                         "tool_surface": {"choice": "tool:calendar_add", "confidence": tool_conf}}))
        try:
            prov, _ = _run(seam)
        finally:
            seam.close()
        assert len(_tail_texts(prov.requests[0])) == shown, (skill_conf, tool_conf)


@pytest.mark.parametrize("unattended", [True, False])
def test_a_bots_own_run_gets_no_suggestion_but_a_chat_with_it_does(tmp_path, unattended):
    """A routine's prompt is stored as a user message (``bots/runner.py``), but nobody typed it."""
    from prometheus.engine.tool_context import bot_budget_meter_context, bot_run_context

    class _Meter:
        def wrap_provider(self, provider: Any) -> Any:
            return provider

    sk = _skill()
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": {"choice": f"skill:{sk.name}", "confidence": 0.9}}))
    try:
        with (bot_run_context("bot-a", unattended=unattended, allowed_skills=[sk.name]),
              bot_budget_meter_context(_Meter())):
            prov, _ = _run(seam)
    finally:
        seam.close()
    assert len(_tail_texts(prov.requests[0])) == (0 if unattended else 1)
    rows = _wait_rows(db, lambda r: len(r) >= 2)
    assert rows, "the picks are recorded either way"
    assert any(r["applied"] for r in rows) is not unattended


def test_the_configured_floor_decides(tmp_path):
    sk = _skill()
    answers = {"skill_surface": {"choice": f"skill:{sk.name}", "confidence": 0.2}}
    db = tmp_path / "low.db"
    seam = _seam(db, _PickTransport(answers), floor=0.15)
    try:
        prov, _ = _run(seam)
    finally:
        seam.close()
    assert len(_tail_texts(prov.requests[0])) == 1
    db2 = tmp_path / "default.db"
    seam = _seam(db2, _PickTransport(answers))
    try:
        prov2, _ = _run(seam)
    finally:
        seam.close()
    assert _tail_texts(prov2.requests[0]) == []


@pytest.mark.parametrize("case", ["watch", "low_confidence", "abstain", "no_skill_tool", "content_off",
                                  "not_a_person", "bot_without_the_skill"])
def test_anything_short_of_a_confident_allowed_pick_is_byte_identical_to_watch(tmp_path, monkeypatch, case):
    sk = _skill()
    answer = {"choice": f"skill:{sk.name}", "confidence": 0.9}
    if case == "low_confidence":
        answer = {"choice": f"skill:{sk.name}", "confidence": 0.2}
    if case == "abstain":
        answer = {"abstain": True, "choice": "abstain", "confidence": 0.99}
    registry_kw: dict[str, Any] = {"skill_tool": case != "no_skill_tool"}
    message = None
    if case == "not_a_person":
        message = ConversationMessage(role="user", content=[TextBlock(text="plan my week please")], provenance="cron")
    if case == "bot_without_the_skill":
        from prometheus.engine import tool_context

        monkeypatch.setattr(tool_context, "active_bot_skills", lambda: frozenset({"some-other-skill"}))
    prov_off, _ = _run(None, registry=_registry(**registry_kw), message=message)
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": answer}),
                 apply=() if case == "watch" else ("skill_surface",),
                 content=case != "content_off")
    try:
        prov_on, _ = _run(seam, registry=_registry(**registry_kw), message=message)
    finally:
        seam.close()
    assert _requests_bytes(prov_on) == _requests_bytes(prov_off)
    rows = _wait_rows(db, lambda r: len(r) >= 2)
    assert rows and all(r["applied"] == 0 for r in rows)


def test_a_late_pick_is_not_waited_for_and_not_shown(tmp_path, monkeypatch):
    sk = _skill()
    monkeypatch.setattr(help_mode, "HELP_WAIT_S", 0.05)
    prov_off, _ = _run(None)
    db = tmp_path / "t.db"
    seam = _seam(db, _PickTransport({"skill_surface": {"choice": f"skill:{sk.name}", "confidence": 0.9}},
                                    delay_s=0.4))
    try:
        t0 = time.monotonic()
        prov_on, _ = _run(seam)
        took = time.monotonic() - t0
    finally:
        seam.close()
    assert took < 0.4, f"the turn waited {took:.2f}s for a pick it should have given up on"
    assert _requests_bytes(prov_on) == _requests_bytes(prov_off)
    rows = _wait_rows(db, lambda r: len(r) >= 1)
    assert rows and all(r["applied"] == 0 for r in rows)


def test_watch_mode_never_passes_a_reply_future(tmp_path):
    calls: list[int] = []

    class _Seam:
        def observes(self, point: str) -> bool:
            return point in ("skill_surface", "tool_surface")

        def applies(self, point: str) -> bool:
            return False

        def sends_content(self) -> bool:
            return True

        def enqueue(self, request: Any, meta: Any, *rest: Any) -> bool:
            calls.append(len(rest))
            return True

    _run(_Seam())
    assert calls and set(calls) == {0}
