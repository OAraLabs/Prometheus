"""One quiet push when a bot's run that nobody is watching ends with something in its chat (Beacon iOS "Piece 25").

The push passes through Apple, so the first thing held here is what it may hold: the bot's id, the chat's id, that the
run failed, and nothing else. Then who gets it (owner devices with no open socket), how often (once per bot and device
in 30 minutes), for which runs, and that a bot without the switch sends nothing.
"""

from __future__ import annotations

import asyncio
import json
import time
import types
from pathlib import Path
from typing import Any

import pytest

from prometheus.bots.crud import create_bot, detect_power_widening, update_bot
from prometheus.bots.manifest import (
    BotManifest,
    BotManifestError,
    load_bot_manifest,
    parse_bot_manifest,
    serialize_manifest_yaml,
)
from prometheus.bots.runner import BotRunner, BotTurnExecution
from prometheus.bots.runtime import BotBudgetExceededError, BotRegistry, BotSpendLedger
from prometheus.config.device_store import DeviceStore
from prometheus.engine import pause as _pause
from prometheus.push.apns import SendResult
from prometheus.push.bot_news import BOT_NEWS_WINDOW_SECONDS, REMEMBERED, BotRunEnd
from prometheus.push.dispatcher import PushDispatcher

NAME, TITLE, REPLY, PROMPT = "Community Scout", "Threads worth a look", "CANARY three new threads", "CANARY look for threads"
CHAT = "bot:scout:routine-threads"


class _Sender:
    config = types.SimpleNamespace(topic="ai.test.beacon")

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.outcomes: dict[str, str] = {}
        self.hold: asyncio.Event | None = None

    async def send(self, **kwargs):
        self.sent.append(kwargs)
        if self.hold is not None:
            await self.hold.wait()
        outcome = self.outcomes.get(kwargs["apns_token"], "ok")
        if outcome == "raises":
            raise RuntimeError("the network is gone")
        return SendResult(outcome=outcome, status=200 if outcome == "ok" else 500)

    @property
    def to(self) -> list[str]:
        return [s["apns_token"] for s in self.sent]

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [s["payload"] for s in self.sent]


class _World:
    """An owner's phone and tablet, a chat-only phone, one marked for computer use and a revoked owner, each with an
    alert registration, and a clock."""

    def __init__(self, tmp_path: Path) -> None:
        self.store = DeviceStore(tmp_path / "devices.db")
        self.ids: dict[str, str] = {}
        for name, owner in (("phone", True), ("tablet", True), ("gone", True), ("chat-only", False), ("marked", False)):
            d = self.store.mint_owner(name, "ios", by="test") if owner else self.store.mint(name, "ios")
            assert self.store.set_push(d["id"], f"tok-{name}", "sandbox", "ai.test.beacon")
            self.ids[name] = d["id"]
        assert self.store.set_computer(self.ids["marked"], True, by="test")
        self.store.claim_session(CHAT, self.ids["chat-only"])          # even a chat that was somehow its own
        self.store.revoke(self.ids["gone"])
        self.sender = _Sender()
        self.bridge = types.SimpleNamespace(_ws_identity={})
        self.now = 1_000_000.0
        self.push = PushDispatcher(self.store, self.sender, self.bridge, now=lambda: self.now, node_pub=lambda: None)

    def opens(self, *names: str) -> None:
        self.bridge._ws_identity = {n: types.SimpleNamespace(id=self.ids.get(n, n)) for n in names}

    async def signal(self, kind: str, **payload: Any) -> None:
        await self.push.on_signal(types.SimpleNamespace(kind=kind, payload=payload))


@pytest.fixture
def world(tmp_path: Path) -> _World:
    return _World(tmp_path)


def _end(bot: str = "scout", chat: str = CHAT, *, began_at: float = 1.0, failed: bool = False) -> BotRunEnd:
    return BotRunEnd(bot, chat, began_at=began_at, failed=failed)


# ── what the push holds ──────────────────────────────────────────────────────

async def test_the_push_holds_exactly_this(world):
    await world.push.push_bot_news(_end())
    assert world.sender.bodies[0] == {
        "aps": {
            "alert": {"title": "Prometheus", "body": "A bot has news"},
            "category": "BOT_NEWS", "thread-id": "bot:scout", "interruption-level": "passive", "mutable-content": 1,
        },
        "bot_id": "scout",
        "session_id": CHAT,
    }, "every key and every value: it passes through Apple, and there is no sound"
    assert world.sender.sent[0]["push_type"] == "alert"


async def test_a_run_that_failed_says_so_and_no_more(world):
    await world.push.push_bot_news(_end(failed=True))
    failed = world.sender.bodies[0]
    assert failed.pop("failed") is True
    world.now += BOT_NEWS_WINDOW_SECONDS
    world.sender.sent.clear()
    await world.push.push_bot_news(_end())
    assert world.sender.bodies[0] == failed, "the same push but for the one word"


async def test_it_says_which_prometheus_sent_it(world):
    import base64

    pub = base64.b64encode(bytes(range(32))).decode()
    world.push._node_pub = lambda: pub
    await world.push.push_bot_news(_end())
    assert world.sender.bodies[0]["node_pub"] == pub


@pytest.mark.parametrize("chat", [
    "", "main", "bot:scout", "bot:scout:", "bot:other:main", "bot:scouty:main", "web:1", "bot:scout:two words",
    "bot:scout:a:b", "bot:scout:über", "bot:scout:main\n", "bot:scout:" + "x" * 101, "bot:scout:a/../b", None, 5,
])
async def test_a_chat_id_that_is_not_a_plain_one_of_that_bots_is_left_out(world, chat):
    """Left out, never cut: a cut id would open another chat. That a bot has news is still said."""
    await world.push.push_bot_news(_end(chat=chat))
    body = world.sender.bodies[0]
    assert "session_id" not in body and body["bot_id"] == "scout"


@pytest.mark.parametrize("suffix", ["main", "routine-" + "r" * 64, "trigger-new_mail", "folder-inbox", "Notes-2"])
async def test_the_chats_prometheus_files_runs_under_are_said_whole(world, suffix):
    await world.push.push_bot_news(_end(chat=f"bot:scout:{suffix}"))
    assert world.sender.bodies[0]["session_id"] == f"bot:scout:{suffix}"


@pytest.mark.parametrize("bot", ["", "Scout", "sc out", "scout\n", "a/b", "x" * 65, None, 5])
async def test_a_bot_id_that_is_not_one_sends_nothing(world, bot):
    await world.push.push_bot_news(_end(bot=bot, chat=f"bot:{bot}:main"))
    assert world.sender.sent == []


async def test_the_longest_push_is_far_under_apples_limit(world):
    await world.push.push_bot_news(_end(bot="b" * 64, chat=f"bot:{'b' * 64}:{'s' * 100}", failed=True))
    assert "session_id" in world.sender.bodies[0]
    assert len(json.dumps(world.sender.bodies[0]).encode()) < 1000


# ── who gets it ──────────────────────────────────────────────────────────────

async def test_owner_devices_get_it_and_no_other(world):
    """Not a chat-only phone, which may not know which bots there are, whoever the chat belongs to; not one marked for
    computer use; not a revoked owner."""
    await world.push.push_bot_news(_end())
    assert sorted(world.sender.to) == ["tok-phone", "tok-tablet"]


async def test_a_device_with_an_open_socket_gets_none(world):
    world.opens("phone", "global")
    await world.push.push_bot_news(_end())
    assert world.sender.to == ["tok-tablet"]


async def test_a_device_that_was_watching_hears_of_the_next_run(world):
    """Having been skipped is not having been told."""
    world.opens("phone", "tablet")
    await world.push.push_bot_news(_end())
    world.opens()
    world.now += 60
    await world.push.push_bot_news(_end())
    assert sorted(world.sender.to) == ["tok-phone", "tok-tablet"]


async def test_a_store_that_cannot_name_its_owners_sends_none(world):
    def broken():
        raise RuntimeError("database is locked")

    world.store.owner_device_ids = broken
    await world.push.push_bot_news(_end())
    assert world.sender.sent == []


async def test_one_device_that_fails_does_not_keep_it_from_the_others(world):
    world.sender.outcomes["tok-phone"] = "raises"
    await world.push.push_bot_news(_end())
    assert sorted(world.sender.to) == ["tok-phone", "tok-tablet"]


# ── how often ────────────────────────────────────────────────────────────────

async def test_three_runs_in_ten_minutes_are_one_push(world):
    world.opens("tablet")
    for _ in range(3):
        await world.push.push_bot_news(_end())
        world.now += 200
    assert world.sender.to == ["tok-phone"]


async def test_the_next_one_goes_after_thirty_minutes_and_not_before(world):
    world.opens("tablet")
    await world.push.push_bot_news(_end())
    world.now += 30 * 60 - 1
    await world.push.push_bot_news(_end(chat="bot:scout:main", failed=True))
    assert len(world.sender.sent) == 1, "another chat, or a failure, is the same bot"
    world.now += 1
    await world.push.push_bot_news(_end())
    assert len(world.sender.sent) == 2


async def test_each_bot_and_each_device_has_its_own_thirty_minutes(world):
    world.opens("tablet")
    await world.push.push_bot_news(_end())
    await world.push.push_bot_news(_end(bot="mail", chat="bot:mail:main"))
    world.opens()
    await world.push.push_bot_news(_end())
    assert world.sender.to == ["tok-phone", "tok-phone", "tok-tablet"]


async def test_a_send_that_failed_counts_and_a_clock_set_back_does_not_silence_a_bot(world):
    world.opens("tablet")
    world.sender.outcomes["tok-phone"] = "failed"
    for _ in range(3):
        await world.push.push_bot_news(_end())
    assert len(world.sender.sent) == 1
    world.now -= 86400
    await world.push.push_bot_news(_end())
    assert len(world.sender.sent) == 2


async def test_what_is_remembered_is_bounded(world):
    world.opens("tablet")
    for i in range(REMEMBERED + 20):
        await world.signal("approval_pending", bot_id=f"b{i}", request_id=f"r{i}", created_at=1.0)
        await world.push.push_bot_news(_end(bot=f"c{i}", chat=f"bot:c{i}:main"))
    assert len(world.push._bot_news._told_at) == REMEMBERED == len(world.push._bot_news._asked)


# ── a run that ended in a question ───────────────────────────────────────────

def _news(world) -> list[dict[str, Any]]:
    return [b for b in world.sender.bodies if b["aps"].get("category") == "BOT_NEWS"]


async def _asks(world, *, bot="scout", at=10.0, rid="r1") -> None:
    await world.signal("approval_pending", request_id=rid, tool_name="bash", description="ls", bot_id=bot, created_at=at,
                       expires_at=99.0)


@pytest.mark.parametrize("expired", [True, False])
async def test_a_run_that_ended_in_a_question_sends_only_the_approval_push(world, expired):
    """Asked, and nobody answered: the owner's phone has the request already."""
    await _asks(world)
    if expired:
        await world.signal("approval_resolved", request_id="r1", resolution="expired")
    world.sender.sent = [s for s in world.sender.sent if "approval_resolved" not in s["payload"]]
    await world.push.push_bot_news(_end(began_at=5.0))
    assert sorted(world.sender.to) == ["tok-phone", "tok-tablet"]
    assert {b["aps"]["category"] for b in world.sender.bodies} == {"APPROVAL"}


@pytest.mark.parametrize("resolution", ["approved", "denied", "withdrawn"])
async def test_a_question_that_was_answered_is_over_and_the_end_is_news(world, resolution):
    await _asks(world)
    await world.signal("approval_resolved", request_id="r1", resolution=resolution)
    await world.push.push_bot_news(_end(began_at=5.0))
    assert len(_news(world)) == 2


async def test_only_the_last_question_of_this_run_of_this_bot_counts(world):
    world.opens("tablet")
    await _asks(world, at=10.0)
    await world.push.push_bot_news(_end(began_at=11.0))
    assert len(_news(world)) == 1, "asked before this run began"
    await _asks(world, bot="mail", at=20.0, rid="r2")
    world.now += BOT_NEWS_WINDOW_SECONDS
    await world.push.push_bot_news(_end(began_at=11.0))
    assert len(_news(world)) == 2, "another bot's question"
    await _asks(world, at=30.0, rid="r3")
    await world.signal("approval_resolved", request_id="r3", resolution="expired")
    await _asks(world, at=31.0, rid="r4")
    await world.signal("approval_resolved", request_id="r4", resolution="approved")
    world.now += BOT_NEWS_WINDOW_SECONDS
    await world.push.push_bot_news(_end(began_at=11.0))
    assert len(_news(world)) == 3, "the last one was answered"


# ── which runs ───────────────────────────────────────────────────────────────

def _doc(tmp_path: Path, bot_id: str = "scout", **extra: Any) -> dict[str, Any]:
    return {
        "id": bot_id, "name": NAME, "soul": "Look around.", "profile": "coder", "exposure": "internal",
        "workspace": str(tmp_path / "bots" / bot_id / "workspace"), "model": {"backend": "local"}, "notify": "news",
        "routines": [{"id": "threads", "schedule": "0 9 * * *", "prompt": PROMPT, "enabled": True}], **extra,
    }


class _Bots:
    """A real runner over real manifests, whose turn is a function, telling a list."""

    def __init__(self, tmp_path: Path, **manifest: Any) -> None:
        self.dir = tmp_path / "bots"
        self.dir.mkdir()
        self.tmp_path = tmp_path
        self.told: list[BotRunEnd] = []
        self.turn: Any = lambda: BotTurnExecution(reply=REPLY)
        self.add(**manifest)

        async def on_news(end: BotRunEnd) -> None:
            self.told.append(end)

        async def turn(_m: Any, _sid: str, _prompt: str, _turns: int, _soul: str) -> BotTurnExecution:
            out = self.turn()
            return await out if asyncio.iscoroutine(out) else out

        self.ledger = BotSpendLedger(tmp_path / "spend.db")
        self.runner = BotRunner(registry=BotRegistry(bots_dir=self.dir), spend_ledger=self.ledger, turn_executor=turn,
                                on_news=on_news)

    def add(self, bot_id: str = "scout", **manifest: Any) -> None:
        create_bot(self.dir, _doc(self.tmp_path, bot_id, **manifest))

    async def settle(self) -> list[BotRunEnd]:
        while self.runner._news_tasks:
            await asyncio.gather(*self.runner._news_tasks, return_exceptions=True)
            await asyncio.sleep(0)
        return self.told


@pytest.fixture
def bots(tmp_path: Path):
    made: list[_Bots] = []

    def make(**manifest: Any) -> _Bots:
        made.append(_Bots(tmp_path, **manifest))
        return made[-1]

    yield make
    for b in made:
        b.ledger.close()


def _raises(exc: BaseException):
    def turn():
        raise exc
    return turn


async def test_a_routines_end_is_news_of_that_bot_and_that_chat(bots):
    b = bots()
    before = time.time()
    await b.runner.run_routine("scout", "threads")
    (end,) = await b.settle()
    assert (end.bot_id, end.session_id, end.failed) == ("scout", CHAT, False)
    assert before <= end.began_at <= time.time(), "or a question of an earlier run would count as this one's"


@pytest.mark.parametrize("suffix", ["trigger-mail", "folder-inbox", "main"])
async def test_a_trigger_a_folder_and_a_run_started_elsewhere_are_news(bots, suffix):
    b = bots()
    await b.runner.run_turn("scout", PROMPT, session_suffix=suffix)
    (end,) = await b.settle()
    assert end.session_id == f"bot:scout:{suffix}"


@pytest.mark.parametrize("switch", [{"notify": "none"}, {"notify": None}])
async def test_a_bot_without_the_switch_sends_nothing(bots, switch):
    b = bots(**switch)
    await b.runner.run_routine("scout", "threads")
    b.turn = _raises(RuntimeError("no"))
    with pytest.raises(RuntimeError):
        await b.runner.run_routine("scout", "threads")
    assert await b.settle() == []


async def test_the_switch_counts_as_it_is_when_the_run_ends(bots):
    b = bots()

    def switched_off():
        update_bot(b.dir, "scout", {"notify": "none"})
        return BotTurnExecution(reply=REPLY)

    b.turn = switched_off
    await b.runner.run_routine("scout", "threads")
    assert await b.settle() == []


async def test_a_run_that_said_nothing_is_no_news(bots):
    b = bots()
    b.turn = lambda: BotTurnExecution(reply=" \n")
    await b.runner.run_routine("scout", "threads")
    assert await b.settle() == []


async def test_a_run_that_reached_its_turn_limit_is_news_and_not_a_failure(bots):
    from prometheus.engine.agent_loop import MaxTurnsExhausted

    b = bots()
    b.turn = lambda: BotTurnExecution(reply=REPLY, stop_reason="max_turns")
    await b.runner.run_routine("scout", "threads")
    b.turn = _raises(MaxTurnsExhausted(3, [], "I stopped here"))
    with pytest.raises(MaxTurnsExhausted):
        await b.runner.run_routine("scout", "threads")
    assert [e.failed for e in await b.settle()] == [False, False]


@pytest.mark.parametrize("exc", [RuntimeError(REPLY), BotBudgetExceededError("over its cap"), asyncio.TimeoutError()])
async def test_a_run_that_broke_off_is_news_that_it_failed(bots, exc):
    b = bots()
    b.turn = _raises(exc)
    with pytest.raises(type(exc)):
        await b.runner.run_routine("scout", "threads")
    (end,) = await b.settle()
    assert end.failed is True and end.session_id == CHAT


async def test_a_run_over_its_time_is_news_that_it_failed(bots):
    b = bots()
    b.turn = lambda: asyncio.sleep(30)
    with pytest.raises(asyncio.TimeoutError):
        await b.runner.run_turn("scout", PROMPT, timeout_seconds=0.05)
    assert [e.failed for e in await b.settle()] == [True]


async def test_a_run_that_gave_up_waiting_for_the_local_model_is_news_that_it_failed(bots):
    from prometheus.bots.local_queue import LocalModelQueueTimeout

    b = bots()

    async def gives_up(task, *_a, **_kw):
        await asyncio.sleep(0)                             # let it begin to queue, as the real one has by then
        raise LocalModelQueueTimeout("waited two hours")

    b.runner._await_run = gives_up
    with pytest.raises(LocalModelQueueTimeout):
        await b.runner.run_routine("scout", "threads")
    assert [e.failed for e in await b.settle()] == [True]


async def test_a_run_that_was_stopped_is_no_news(bots):
    b = bots()
    b.turn = lambda: asyncio.sleep(30)
    run = asyncio.create_task(b.runner.run_routine("scout", "threads"))
    while not b.runner.active_count("scout"):
        await asyncio.sleep(0)
    await asyncio.sleep(0.02)
    b.runner.cancel_bot("scout")
    with pytest.raises(asyncio.CancelledError):
        await run
    assert await b.settle() == []


async def test_a_run_that_never_began_is_no_news(bots):
    """Refused before it began: paused, disabled, out of budget. Nothing is in its chat."""
    b = bots()
    b.turn = _raises(_pause.Paused(_pause.PauseInfo(since=1.0, by="owner")))
    with pytest.raises(_pause.Paused):
        await b.runner.run_routine("scout", "threads")
    b.turn = lambda: BotTurnExecution(reply=REPLY)
    b.ledger.record_spend("scout", 1_000_000.0)
    with pytest.raises(BotBudgetExceededError):
        await b.runner.run_routine("scout", "threads")
    update_bot(b.dir, "scout", {"enabled": False})
    with pytest.raises(BotManifestError):
        await b.runner.run_routine("scout", "threads")
    assert await b.settle() == []


async def test_a_run_a_person_attends_is_no_news(bots):
    b = bots()
    await b.runner.run_turn("scout", PROMPT, unattended=False)
    assert await b.settle() == []


async def test_the_owners_own_chat_with_a_bot_is_no_news(bots):
    b = bots()

    async def turn(*_a: Any):
        return "said", BotTurnExecution(reply=REPLY)

    assert await b.runner.run_guarded_session_turn("scout", "bot:scout:main", turn) == "said"
    assert await b.settle() == []


async def test_work_another_bot_handed_over_is_no_news_of_its_own(bots):
    """It ends in the run that handed it over, and that one tells."""
    b = bots()
    b.add("mail")
    await b.runner.run_turn("scout", PROMPT, session_suffix="handoff-mail", delegation_chain=("mail",))
    assert await b.settle() == []


async def test_a_push_that_hangs_or_breaks_holds_up_no_run(bots):
    b = bots()
    hold = asyncio.Event()

    async def hangs(end: BotRunEnd) -> None:
        await hold.wait()
        raise RuntimeError("no network")

    b.runner._on_news = hangs
    for _ in range(2):
        result = await asyncio.wait_for(b.runner.run_routine("scout", "threads"), 5)
        assert result.reply == REPLY
    assert len(b.runner._news_tasks) == 2
    hold.set()
    await b.settle()
    assert not b.runner._news_tasks


async def test_a_listener_that_cannot_be_called_changes_nothing_about_the_run(bots):
    b = bots()
    b.runner._on_news = lambda _end: 1 / 0
    assert (await b.runner.run_routine("scout", "threads")).reply == REPLY


# ── the switch ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("written", "read"), [
    ("news", "news"), (" news ", "news"), ("none", "none"), ("off", "none"), (False, "none"), (None, "none"),
])
def test_the_switch_reads_what_an_owner_would_write(tmp_path, written, read):
    assert parse_bot_manifest(_doc(tmp_path, notify=written)).notify == read


@pytest.mark.parametrize("bad", [True, "on", "News", "all", "", 1, ["news"], {"news": True}])
def test_the_switch_takes_nothing_else(tmp_path, bad):
    with pytest.raises(BotManifestError, match="notify"):
        parse_bot_manifest(_doc(tmp_path, notify=bad))


def test_the_switch_is_off_by_default_and_then_not_in_the_file(tmp_path):
    doc = _doc(tmp_path)
    on = parse_bot_manifest(doc)
    del doc["notify"]
    off = parse_bot_manifest(doc)
    assert off.notify == "none" and "notify" not in serialize_manifest_yaml(off)
    assert BotManifest.__dataclass_fields__["notify"].default == "none", "a manifest made in code is off too"
    assert "notify: news" in serialize_manifest_yaml(on)
    assert detect_power_widening(off, on) == [] == detect_power_widening(on, off)


def test_the_switch_outlives_an_edit_of_something_else(tmp_path):
    (tmp_path / "bots").mkdir()
    create_bot(tmp_path / "bots", _doc(tmp_path))
    manifest, _ = update_bot(tmp_path / "bots", "scout", {"group": "Mornings"})
    assert manifest.notify == "news"
    assert load_bot_manifest(tmp_path / "bots" / "scout" / "bot.yaml", bots_dir=tmp_path / "bots").notify == "news"


# ── the whole way, over the real routes ──────────────────────────────────────

def _every_value(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [s for k, v in node.items() for s in (str(k), *_every_value(v))]
    return [s for v in node for s in _every_value(v)] if isinstance(node, list) else [str(node)]


async def test_the_whole_way_from_the_switch_to_the_phones(tmp_path, world, monkeypatch):
    """An owner switches it on over REST, a routine runs, the owner's phones get one push each and the chat-only phone
    none, and no field of any body holds the bot's name, the chat's title, what was asked or what was said."""
    pytest.importorskip("fastapi")
    import httpx

    from prometheus.web.server import create_app

    async def turn(*_a: Any, **_kw: Any) -> BotTurnExecution:
        return BotTurnExecution(reply=REPLY)

    monkeypatch.setattr("prometheus.bots.runner.default_app_turn_executor", turn)
    app = create_app({"web": {"api_token": "t" * 32}}, device_store=world.store)
    app.state.ws_bridge = types.SimpleNamespace(push_dispatcher=world.push)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                                 headers={"Authorization": f"Bearer {'t' * 32}"}) as client:
        doc = {k: v for k, v in _doc(tmp_path).items() if k not in ("notify", "workspace")}
        made = await client.post("/api/bots", json={**doc, "confirm": True})
        assert made.status_code in (200, 201), made.text

        async def run() -> None:
            ran = await client.post("/api/bots/scout/run", json={"routine_id": "threads"})
            assert ran.status_code == 200 and ran.json()["reply"] == REPLY, ran.text
            while app.state.bot_runner._news_tasks:
                await asyncio.sleep(0)

        assert (await client.get("/api/bots/scout")).json()["bot"]["notify"] == "none"
        await run()
        assert world.sender.sent == [], "the switch is off until it is switched on"

        put = await client.put("/api/bots/scout", json={"notify": "news"})
        assert put.status_code == 200, "a switch for a notification asks for no second yes: " + put.text
        assert put.json()["bot"]["notify"] == "news"
        listed = (await client.get("/api/bots")).json()["bots"]
        assert [b["notify"] for b in listed] == ["news"]
        for _ in range(3):
            await run()
        assert (await client.put("/api/bots/scout", json={"notify": "loud"})).status_code == 400

        assert sorted(world.sender.to) == ["tok-phone", "tok-tablet"], "three runs, one push to each of the owner's"
        for body in world.sender.bodies:
            words = " ".join(_every_value(body))
            assert CHAT in words, "the walk reads nothing"
            for secret in (NAME, "Community", TITLE, "CANARY", REPLY, PROMPT, "Look around"):
                assert secret not in words

        scoped = {"Authorization": "Bearer " + world.store.mint("another", "ios")["token"]}
        refused = await client.put("/api/bots/scout", json={"notify": "none"}, headers=scoped)
        assert refused.status_code == 403


async def test_with_push_off_a_bot_with_the_switch_runs_as_before(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    import httpx

    from prometheus.web.server import create_app

    async def turn(*_a: Any, **_kw: Any) -> BotTurnExecution:
        return BotTurnExecution(reply=REPLY)

    monkeypatch.setattr("prometheus.bots.runner.default_app_turn_executor", turn)
    app = create_app({"web": {"api_token": "t" * 32}}, device_store=DeviceStore(tmp_path / "d.db"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                                 headers={"Authorization": f"Bearer {'t' * 32}"}) as client:
        doc = {k: v for k, v in _doc(tmp_path).items() if k != "workspace"}
        assert (await client.post("/api/bots", json={**doc, "confirm": True})).status_code in (200, 201)
        for bridge in (None, types.SimpleNamespace(push_dispatcher=None)):
            app.state.ws_bridge = bridge
            assert (await client.post("/api/bots/scout/run", json={"routine_id": "threads"})).status_code == 200


@pytest.mark.parametrize("push_on", [True, False])
def test_the_capabilities_say_the_switch_exists_only_while_push_is_on(world, push_on):
    pytest.importorskip("websockets")
    from prometheus.web.ws_server import WebSocketBridge

    bridge = WebSocketBridge(session_mgr=None, loop_context=None, config={})
    if push_on:
        bridge.push_dispatcher = world.push
    assert ("bot_news_push" in bridge._server_capabilities()) is push_on
