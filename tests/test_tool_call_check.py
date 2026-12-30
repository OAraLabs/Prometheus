"""Do tool calls work on this OpenAI-compatible server? Tried, never assumed (providers/tool_check.py, tool_watch.py).

A fake server on loopback answers in every way a real one is known to. Imports of the new modules are inside the
tests, so on main each test is collected and fails on its own.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
import pytest

from prometheus.__main__ import create_adapter, create_model_router
from prometheus.engine.agent_loop import AgentLoop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest, ModelProvider
from prometheus.providers.registry import ProviderRegistry
from tests.support.fake_tool_server import FakeToolServer

UNLISTED = "my-tune"                 # no registry entry can know a fine-tune's name
LISTED = "qwen3.8-27b"               # config/model_registry.yaml: native tool calling
LOCAL = ("vllm", "lm_studio", "tensorfold", "openai_compatible")


@pytest.fixture
def server():
    with FakeToolServer() as s:
        yield s


def provider_for(server: FakeToolServer, name: str = "vllm", model: str = UNLISTED, **more: Any) -> Any:
    return ProviderRegistry.create({"provider": name, "base_url": server.base_url, "model": model, **more})


# ── the test call ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", LOCAL)
async def test_a_proper_call_plain_and_streamed_is_native(server, name):
    verdict = await provider_for(server, name).detect_tool_template(UNLISTED)
    assert (verdict.native, verdict.evidence) == (True, "a test tool call worked")
    assert [c["stream"] for c in server.chats] == [False, True], "once plain, once streamed, nothing more"


@pytest.mark.parametrize("mode, says", [
    ("refuses_400", "refuses a request that offers a tool (HTTP 400)"),
    ("refuses_422", "refuses a request that offers a tool (HTTP 422)"),
    ("raw_deepseek", "left in the answer"),
    ("raw_gemma", "left in the answer"),
    ("raw_kimi", "left in the answer"),
    ("raw_thinking_in_the_answer", "left in the thinking"),
    ("raw_answer", "left in the answer"),
    ("raw_json_answer", "left in the answer"),
    ("raw_call_answer", "left in the answer"),
    ("raw_reasoning", "left in the thinking"),
    ("raw_reasoning_content", "left in the thinking"),
    ("damaged", "arguments came back damaged"),
    ("no_arguments", "arguments came back damaged"),
    ("name_twice", "name came back damaged"),
    ("damaged_stream_only", "arguments came back damaged (streamed"),
    ("raw_answer_stream_only", "left in the answer (streamed"),
    ("raw_reasoning_stream_only", "left in the thinking (streamed"),
    ("raw_reasoning_content_stream_only", "left in the thinking (streamed"),
])
async def test_a_call_the_server_loses_is_not_native_and_says_which(server, mode, says):
    server.mode = mode
    verdict = await provider_for(server).detect_tool_template(UNLISTED)
    assert verdict.native is False
    assert says in verdict.evidence


@pytest.mark.parametrize("mode", [
    "talks", "empty", "cut_off", "cut_off_thinking", "cut_off_thinking_in_the_answer", "plans_in_the_answer",
    "small_window", "refuses_500", "http_400", "http_401", "http_404", "http_500", "http_503"])
async def test_what_proves_nothing_is_unknown(server, mode):
    """http_400 refuses every request, tool or not, and small_window our answer's length: neither is about tools."""
    server.mode = mode
    verdict = await provider_for(server).detect_tool_template(UNLISTED)
    assert verdict.native is None


async def test_a_timeout_is_unknown_and_is_not_tried_again(server):
    server.mode = "hangs"
    verdict = await provider_for(server).detect_tool_template(UNLISTED, timeout_s=0.2)
    assert verdict.native is None and "in time" in verdict.evidence
    assert len(server.chats) == 1


async def test_a_server_that_is_down_is_unknown():
    with FakeToolServer() as s:
        provider = provider_for(s)
    verdict = await provider.detect_tool_template(UNLISTED)
    assert verdict.native is None


@pytest.mark.parametrize("mode", [
    "works_after_planning_in_markup", "works_after_planning_in_the_answer", "works_and_says_so"])
async def test_a_proper_call_counts_whatever_is_written_around_it(server, mode):
    server.mode = mode
    assert (await provider_for(server).detect_tool_template(UNLISTED)).native is True


async def test_the_test_carries_fixed_text_only(server):
    from prometheus.providers.tool_check import QUESTION, TOOL

    await provider_for(server).detect_tool_template(UNLISTED)
    for body in server.chats:
        assert body.pop("stream") in (True, False)
        assert body == {"model": UNLISTED, "messages": [{"role": "user", "content": QUESTION}], "temperature": 0,
                        "max_tokens": 1024, "tools": [TOOL], "tool_choice": "auto"}


async def test_a_redirect_is_never_followed(server):
    with FakeToolServer() as elsewhere:
        server.redirect_to = f"http://127.0.0.1:{elsewhere.port}"
        provider = provider_for(server)
        assert (await provider.detect_tool_template(UNLISTED)).native is None
        assert await provider.served_models() is None
        assert elsewhere.requests == []


@pytest.mark.parametrize("cfg", [
    {"provider": "openai", "model": "gpt-4o"},
    {"provider": "openrouter", "model": "some/model"},
    {"provider": "openai_compatible", "base_url": "https://models.example.com/v1", "model": UNLISTED},
    {"provider": "openai_compatible", "base_url": "http://8.8.8.8:8000/v1", "model": UNLISTED},
])
async def test_a_paid_or_internet_service_is_never_asked(monkeypatch, cfg):
    from prometheus.__main__ import watch_tool_calls
    from prometheus.cli.doctor import check_tool_calls

    asked: list[str] = []

    async def record(self, request, **kw):   # noqa: ANN001
        asked.append(str(request.url))
        raise httpx.ConnectError("not in a test")

    monkeypatch.setattr(httpx.AsyncClient, "send", record)
    cfg = {**cfg, "api_key": "k"}
    provider = ProviderRegistry.create(cfg)
    assert (await provider.detect_tool_template(cfg["model"])).native is None
    assert await provider.served_models() is None
    assert watch_tool_calls(provider, cfg["model"], cfg, {}, None) is None
    assert await asyncio.to_thread(check_tool_calls, {"model": cfg}) is None
    assert asked == []


# ── asked again, in the background ──────────────────────────────────────────


class Main:
    """The main model as the daemon wires it: adapter, router, loop and watch, with a clock the test moves."""

    def __init__(self, provider: Any, model: str = UNLISTED, name: str = "vllm", adapter_cfg: dict | None = None) -> None:
        from prometheus.__main__ import watch_tool_calls
        from prometheus.providers.tool_check import NOT_ASKED_YET

        cfg = {"provider": name, "model": model}
        self.first = create_adapter(cfg, adapter_cfg, template=NOT_ASKED_YET)
        self.router = create_model_router({"model": cfg}, provider, self.first, model)
        self.loop = AgentLoop(provider=provider, model=model, adapter=self.first, model_router=self.router)
        self.watch = watch_tool_calls(provider, model, cfg, adapter_cfg, self.router, self.loop)
        self.now = 0.0
        self.watch._clock = lambda: self.now

    @property
    def tier(self) -> str:
        adapter = self.router.route("hello", {"session_id": None}).adapter
        assert adapter is self.loop._adapter, "the loop (and its subagents) and the router agree"
        return adapter.tier


async def test_an_unlisted_model_on_a_working_server_ends_up_light(server):
    main = Main(provider_for(server))
    assert main.tier == "full" and "in the background" in main.first.tier_decision.detail
    await main.watch.look()
    assert main.tier == "light"
    decision = main.router.primary_adapter.tier_decision
    assert (decision.source, decision.detail) == ("template", "a test tool call worked")
    assert main.router.primary_adapter.retry.router is main.router


async def test_down_at_boot_and_up_later(server):
    with FakeToolServer() as gone:
        provider, port = provider_for(gone), gone.port
    main = Main(provider)
    await main.watch.look()
    assert main.tier == "full"
    with FakeToolServer(port=port, models=[]):       # answers, nothing loaded yet
        await main.watch.look()
        assert main.tier == "full"
    with FakeToolServer(port=port) as up:
        await main.watch.look()
        assert main.tier == "light"
        asked = len(up.chats)
        for _ in range(5):
            main.now += 10_000
            await main.watch.look()
        assert len(up.chats) == asked, "a good answer is not asked for again"


async def test_no_usable_answer_is_asked_again_less_often_and_not_for_ever(server):
    server.mode = "talks"
    main = Main(provider_for(server))
    for _ in range(100):
        await main.watch.look()
        main.now += 15
    assert len(server.chats) == 5
    server.mode = "works"
    main.now += 120
    server.models = [{"id": UNLISTED, "root": "/models/other"}]
    await main.watch.look()
    assert main.tier == "light"


async def test_another_model_under_the_same_name_is_asked_about(server):
    main = Main(provider_for(server))
    await main.watch.look()
    assert main.tier == "light"
    server.models, server.mode, main.now = [{"id": UNLISTED, "root": "/models/another"}], "raw_answer", 120.0
    await main.watch.look()
    assert main.tier == "full"
    assert main.router.primary_adapter.tier_decision.source == "template"


async def test_a_restart_with_the_right_parser_is_noticed():
    with FakeToolServer("refuses_400") as s:
        main = Main(provider_for(s))
        await main.watch.look()
        port = s.port
        assert main.tier == "full"
    await main.watch.look()
    await main.watch.look()
    main.now += 120
    with FakeToolServer(port=port):
        await main.watch.look()
        assert main.tier == "light"


async def test_a_server_error_that_passes_does_not_stick(server):
    server.mode = "refuses_500"
    main = Main(provider_for(server))
    await main.watch.look()
    assert main.tier == "full"
    server.mode, main.now = "works", 60.0
    await main.watch.look()
    assert main.tier == "light"


async def test_a_bad_answer_is_asked_about_again(server):
    server.mode = "raw_answer"
    main = Main(provider_for(server))
    for _ in range(100):
        await main.watch.look()
        main.now += 15
    assert len(server.chats) == 5, "less often, and not for ever"


@pytest.mark.parametrize("pattern, most", [("up up up down", 5), ("up down down", 31), ("a b", 31)])
async def test_a_server_that_comes_and_goes_is_not_flooded(pattern, most):
    """An hour of looks. One missed look is no restart; a real coming and going is asked every two minutes at most."""
    from prometheus.adapter.tier import ToolTemplate
    from prometheus.providers.tool_watch import ToolCallWatch

    class Flaky:
        looks = asked = 0

        async def served_models(self):   # noqa: ANN202
            self.looks += 1
            now = pattern.split()[self.looks % len(pattern.split())]
            return None if now == "down" else [("m", now)]

        async def detect_tool_template(self, name):   # noqa: ANN001, ANN202
            self.asked += 1
            return ToolTemplate(native=None, call_format=None, evidence="the model just talked")

    flaky, now = Flaky(), [0.0]
    watch = ToolCallWatch(flaky, "m", on_answer=lambda *a: None, clock=lambda: now[0])
    for _ in range(240):
        await watch.look()
        now[0] += 15
    assert 0 < flaky.asked <= most


async def test_the_watch_pauses_between_looks_and_outlives_an_error(monkeypatch):
    from prometheus.providers import tool_watch

    class Broken:
        looks = 0

        async def served_models(self):   # noqa: ANN202
            self.looks += 1
            raise RuntimeError("boom")

    pauses: list[float] = []

    async def pause(seconds):   # noqa: ANN001, ANN202
        pauses.append(seconds)
        if len(pauses) == 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(tool_watch.asyncio, "sleep", pause)
    broken = Broken()
    with pytest.raises(asyncio.CancelledError):
        await tool_watch.ToolCallWatch(broken, "m", on_answer=lambda *a: None).run_forever()
    assert broken.looks == 3 and pauses == [tool_watch.SOON_S] * 3


async def test_a_known_answer_survives_a_busy_moment():
    with FakeToolServer() as s:
        main = Main(provider_for(s))
        await main.watch.look()
        port = s.port
    await main.watch.look()
    with FakeToolServer("http_503", port=port):
        await main.watch.look()
        assert main.tier == "light"


async def test_another_model_beside_ours_is_no_change(server):
    main = Main(provider_for(server))
    await main.watch.look()
    asked = len(server.chats)
    server.models = [*server.models, {"id": "one-more", "root": "/models/one-more"}]
    await main.watch.look()
    assert len(server.chats) == asked


async def test_the_registry_still_wins(server):
    server.mode, server.models = "raw_answer", [{"id": LISTED, "root": ""}]
    main = Main(provider_for(server, model=LISTED), model=LISTED)
    await main.watch.look()
    assert main.tier == "light"
    decision = main.router.primary_adapter.tier_decision
    assert decision.source == "registry" and "the registry decides" in decision.disagreement


@pytest.mark.parametrize("pinned, mode", [("full", "works"), ("light", "refuses_400"), ("off", "raw_answer")])
async def test_model_tiers_still_wins(server, pinned, mode):
    server.mode = mode
    main = Main(provider_for(server), adapter_cfg={"model_tiers": {UNLISTED: pinned}})
    await main.watch.look()
    assert main.tier == pinned
    assert main.router.primary_adapter.tier_decision.source == "override"


async def test_a_blank_model_name_is_decided_by_what_is_served(server):
    """Blank means "whatever is served". A server up at boot is asked for the name then; a late one here."""
    server.models = [{"id": LISTED, "root": ""}]
    main = Main(provider_for(server, model=""), model="")
    await main.watch.look()
    assert server.chats[0]["model"] == LISTED
    assert main.tier == "light"
    assert main.router.primary_adapter.tier_decision.source == "registry"


async def test_a_blank_model_name_means_the_loaded_one_never_a_model_that_would_have_to_load(server):
    from prometheus.cli.doctor import check_tool_calls

    server.models = [{"id": "huge-not-loaded"}, {"id": "small-loaded"}]
    server.loaded = ""   # an LM Studio with nothing loaded
    main = Main(provider_for(server, "lm_studio", model=""), model="", name="lm_studio")
    await main.watch.look()
    row = await asyncio.to_thread(
        check_tool_calls, {"model": {"provider": "lm_studio", "base_url": server.base_url, "model": ""}})
    assert row.status == "info" and server.chats == []
    server.loaded = "small-loaded"
    await main.watch.look()
    assert main.tier == "light" and {c["model"] for c in server.chats} == {"small-loaded"}
    server.loaded, server.mode, main.now = "huge-not-loaded", "raw_answer", 120.0
    await main.watch.look()
    assert main.tier == "full", "another model was loaded; the list is the same"


async def test_one_bad_reply_about_what_is_loaded_names_no_model(server):
    server.models = [{"id": "huge-not-loaded"}, {"id": "small-loaded"}]
    provider = provider_for(server, "lm_studio", model="")
    assert await provider.model_in_use() == ""   # /api/v0/models answers 404 here
    server.loaded = "small-loaded"
    assert await provider.model_in_use() == "small-loaded"


async def test_an_ollama_with_nothing_loaded_is_not_made_to_load(server):
    server.models, server.ollama = [{"id": "huge:70b"}, {"id": "small:7b"}], True
    assert await provider_for(server, "openai_compatible", model="").model_in_use() == ""


async def test_a_bot_and_the_web_pages_follow_the_new_adapter(server, tmp_path):
    """Their shared context keeps the adapter from boot."""
    from types import SimpleNamespace

    from prometheus.bots.runner import build_bot_loop_context
    from prometheus.engine.agent_loop import LoopContext
    from prometheus.web.toolsets_routes import next_run_context
    from tests.test_local_bot_on_any_home_engine import _manifest

    provider = provider_for(server)
    main = Main(provider)
    shared = LoopContext(provider=provider, model=UNLISTED, system_prompt="S", max_tokens=1024, cwd=tmp_path,
                         adapter=main.first, model_router=main.router)
    await main.watch.look()
    now = main.router.primary_adapter
    manifest = _manifest(tmp_path)
    bot = build_bot_loop_context(shared, manifest, session_id=manifest.session_id("main"), effective_max_turns=4,
                                 soul_text="hi", unattended=True)
    assert now.tier == "light" and bot.adapter is now
    assert next_run_context(SimpleNamespace(_turn_context=lambda *a: shared), "web:1", None).adapter is now
    assert shared.adapter is main.first


async def test_the_warning_is_said_once_and_carries_no_secret(caplog):
    with FakeToolServer("refuses_400") as s:
        address = s.base_url.replace("127.0.0.1", "owner:hunter2@127.0.0.1")
        provider = ProviderRegistry.create(
            {"provider": "vllm", "base_url": address, "model": UNLISTED, "api_key": "sk-secret"})
        main = Main(provider)
        with caplog.at_level(logging.DEBUG, logger="prometheus"):
            await main.watch.look()
            s.models, main.now = [{"id": UNLISTED, "root": "/models/another"}], 120.0
            await main.watch.look()
    said = [r for r in caplog.records if "Tool calls don't work on this server" in r.getMessage()]
    assert len(said) == 1 and said[0].levelno == logging.WARNING
    assert "--tool-call-parser" in said[0].getMessage()
    assert not any(word in r.getMessage() for r in caplog.records for word in ("hunter2", "sk-secret"))


# ── never in the middle of a turn ───────────────────────────────────────────


class Scripted(ModelProvider):
    """Calls a tool that does not exist, then answers. ``before_second`` runs between the two."""

    provider_name = "vllm"

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.before_second: Any = None

    async def stream_message(self, request: ApiMessageRequest):   # noqa: ANN201
        self.prompts.append(request.system_prompt or "")
        if len(self.prompts) == 1:
            block: Any = ToolUseBlock(id="t1", name="glob", input={"pattern": "*"})
        else:
            block = TextBlock(text="Done.")
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=[block]),
            usage=UsageSnapshot(input_tokens=1, output_tokens=1), stop_reason="stop")
        if len(self.prompts) == 1 and self.before_second is not None:
            self.before_second()


async def test_the_adapter_is_never_swapped_in_the_middle_of_a_turn(tmp_path):
    from prometheus.tools.base import ToolRegistry
    from prometheus.tools.builtin.glob import GlobTool

    registry = ToolRegistry()
    registry.register(GlobTool())
    provider = Scripted()
    cfg = {"provider": "vllm", "model": UNLISTED}
    full = create_adapter(cfg)
    light = create_adapter(cfg, {"model_tiers": {UNLISTED: "light"}})
    router = create_model_router({"model": cfg}, provider, full, UNLISTED)
    loop = AgentLoop(provider=provider, model=UNLISTED, adapter=full, model_router=router,
                     tool_registry=registry, cwd=tmp_path)

    def swap() -> None:
        router.use_primary_adapter(light)
        loop.use_adapter(light)

    provider.before_second = swap
    await loop.run_async("SYSTEM", "List the files.")
    assert len(provider.prompts) == 2
    assert all("JSON" in p for p in provider.prompts), "both rounds of the turn ran on the adapter it started with"
    await loop.run_async("SYSTEM", "And again.")
    assert "JSON" not in provider.prompts[-1], "the next turn has the new one"


def test_subagents_follow_the_new_adapter():
    from prometheus.coordinator.subagent import attach_subagent_spawner

    old, new = create_adapter({"provider": "vllm", "model": "a"}), create_adapter({"provider": "vllm", "model": "b"})
    loop = AgentLoop(provider=Scripted(), model="a", adapter=old)
    spawner = attach_subagent_spawner(loop)
    loop.use_adapter(new)
    assert loop._adapter is new and spawner._adapter is new


# ── tier light leaves the system prompt alone ───────────────────────────────

TOOLS = [{"name": "glob", "description": "Find files", "input_schema": {"type": "object", "properties": {}}}]


@pytest.mark.parametrize("name", LOCAL)
@pytest.mark.parametrize("model", ["gemma4-26b", "my-gemma-tune", UNLISTED, "Zephyrine-9B-AWQ", "acme/unknown.v2", ""])
def test_light_leaves_the_prompt_unchanged_for_every_model(name, model):
    adapter = create_adapter({"provider": name, "model": model}, {"model_tiers": {model or "x": "light"}},
                             template=_worked())
    assert adapter.tier == "light"
    assert adapter.format_request("SYSTEM", TOOLS) == ("SYSTEM", TOOLS)


@pytest.mark.parametrize("name", ["llama_cpp", "ollama"])
def test_gemma_on_llama_cpp_and_ollama_is_as_before(name):
    adapter = create_adapter({"provider": name, "model": "gemma4-26b"})
    prompt, tools = adapter.format_request("SYSTEM", TOOLS)
    assert adapter.tier == "light" and tools == TOOLS
    assert prompt.startswith("SYSTEM\n\nAvailable functions:\n- glob: Find files")


def test_gemma_at_full_still_gets_its_instructions():
    adapter = create_adapter({"provider": "vllm", "model": "gemma-x"}, {"model_tiers": {"gemma-x": "full"}})
    assert "Available functions" in adapter.format_request("SYSTEM", TOOLS)[0]


def _worked() -> Any:
    from prometheus.adapter.tier import ToolTemplate

    return ToolTemplate(native=True, call_format=None, evidence="a test tool call worked")


# ── doctor, and the wiring ──────────────────────────────────────────────────


@pytest.mark.parametrize("mode, status", [("works", "ok"), ("refuses_400", "warning"), ("talks", "info")])
def test_oara_doctor_tries_a_call_and_says_so_plainly(server, mode, status):
    from prometheus.cli.doctor import check_tool_calls

    server.mode = mode
    address = server.base_url.replace("127.0.0.1", "owner:hunter2@127.0.0.1")
    row = check_tool_calls({"model": {"provider": "vllm", "base_url": address, "model": "", "api_key": "sk-secret"}})
    assert row.status == status
    if status == "warning":
        assert "tool calls don't work on this server" in row.message and "--tool-call-parser" in row.fix
    assert "hunter2" not in json.dumps([row.message, row.fix]) and "sk-secret" not in json.dumps([row.message, row.fix])


def test_doctor_does_not_test_a_server_whose_template_is_read():
    from prometheus.cli.doctor import check_tool_calls

    for name in ("llama_cpp", "ollama"):
        assert check_tool_calls({"model": {"provider": name, "base_url": "http://127.0.0.1:9"}}) is None


async def test_the_daemons_doctor_reads_the_known_answer_and_asks_nothing(server):
    from prometheus.infra.doctor import check_known_tool_calls
    from prometheus.providers.tool_watch import set_main_watch

    assert check_known_tool_calls() is None
    server.mode = "refuses_400"
    main = Main(provider_for(server))
    await main.watch.look()
    asked = len(server.requests)
    set_main_watch(main.watch)
    try:
        assert check_known_tool_calls().status == "warning"
    finally:
        set_main_watch(None)
    assert len(server.requests) == asked


def test_the_daemon_asks_in_the_background_and_never_waits():
    """run_daemon cannot be called in a test, so the wiring is pinned on its source."""
    import inspect

    import prometheus.daemon as daemon

    source = inspect.getsource(daemon.run_daemon)
    assert "tasks.append(asyncio.create_task(_tool_watch.run_forever()))" in source
    waits = source.index("await provider.detect_tool_template(model_name)")
    assert source.rindex("isinstance(provider, OpenAICompatProvider)", 0, waits) < source.rindex(
        'elif hasattr(provider, "detect_tool_template")', 0, waits), "the only wait is in the other branch"


def test_both_doctors_and_every_long_run_are_wired():
    """These callers need a whole install to run, so the wiring is pinned on its source."""
    import inspect

    import prometheus.__main__ as main_module
    from prometheus.cli import doctor as cli_doctor
    from prometheus.infra.doctor import Doctor

    extended = inspect.getsource(cli_doctor.run_extended_checks)
    assert "check_tool_calls(config) if reach.status == \"ok\"" in extended
    assert "*([tool_row] if tool_row is not None else [])" in extended
    assert "check_known_tool_calls()" in inspect.getsource(Doctor)
    assert "_try_tool_call_or_none(provider, model_cfg" in inspect.getsource(main_module.run_coding_task)
    chat = inspect.getsource(main_module.main)
    assert "_try_tool_call_or_none(provider, model_cfg" in chat
    assert "if model_router is not None:\n                    _watch_tool_calls_in_a_thread(" in chat


def test_a_terminal_chat_is_watched_from_a_thread(server, monkeypatch):
    from prometheus.__main__ import _watch_tool_calls_in_a_thread
    from prometheus.providers.tool_watch import ToolCallWatch

    monkeypatch.setattr(ToolCallWatch, "run_forever", ToolCallWatch.look)   # one look, so the thread ends

    cfg = {"provider": "vllm", "model": UNLISTED}
    provider = provider_for(server)
    router = create_model_router({"model": cfg}, provider, create_adapter(cfg), UNLISTED)
    thread = _watch_tool_calls_in_a_thread(provider, UNLISTED, cfg, {}, router)
    thread.join(10)
    assert thread.daemon and not thread.is_alive()
    assert router.primary_adapter.tier == "light"


def test_a_worker_or_coding_run_asks_first_unless_the_tier_is_decided(server):
    from prometheus.__main__ import _try_tool_call_or_none

    cfg = {"provider": "vllm", "model": UNLISTED}
    assert _try_tool_call_or_none(provider_for(server), {**cfg, "model": LISTED}, None) is None
    assert _try_tool_call_or_none(provider_for(server), cfg, {"model_tiers": {UNLISTED: "full"}}) is None
    assert server.requests == []
    assert _try_tool_call_or_none(provider_for(server), cfg, None).native is True
    llama = ProviderRegistry.create({"provider": "llama_cpp", "base_url": server.base_url})
    asked = len(server.requests)
    assert _try_tool_call_or_none(llama, {"provider": "llama_cpp", "model": "x"}, None) is None and len(server.requests) == asked


def test_the_deferred_tools_page_reads_the_new_adapter():
    pytest.importorskip("fastapi")
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    seen: list[Any] = []
    loader = SimpleNamespace(resolve_deferred=lambda adapter: (seen.append(adapter), (False, "x"))[1],
                             schemas_for_run=lambda deferred: [], catalog_mode=None)
    boot, now = SimpleNamespace(tier="full"), SimpleNamespace(tier="light")
    app = create_app({})
    app.state.ws_bridge = SimpleNamespace(loop_context=SimpleNamespace(
        tool_loader=loader, adapter=boot, model_router=SimpleNamespace(primary_adapter=now)))
    assert TestClient(app).get("/api/tools/deferred").status_code == 200
    assert seen == [now]
