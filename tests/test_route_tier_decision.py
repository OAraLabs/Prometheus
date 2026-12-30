"""Every way to a local model decides its adapter tier like the main model does (router/model_router.py).

A per-chat pick, a rule, the cheap model, the escalation and a fallback used to get tier ``full`` on every local
server, whatever the registry, adapter.model_tiers or the server said.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest

from prometheus.__main__ import create_adapter, create_model_router
from prometheus.engine.fallback import build_fallback_target  # noqa: F401 - imported as the daemon does
from tests.support.fake_tool_server import FakeToolServer

LISTED = "qwen2.5:7b-instruct"       # config/model_registry.yaml: native tool calling
UNLISTED = "my-tune"
NATIVE_PROPS = {"chat_template_caps": {"supports_tools": True, "supports_tool_calls": True}}
WAYS = ("pick", "rule", "simple", "escalation", "fallback")


class Primary:
    provider_name = "stub"


def router_to(way: str, cfg: dict[str, Any], adapter_cfg: dict[str, Any] | None = None) -> Any:
    """A router with one other route, and a call that takes it."""
    config: dict[str, Any] = {"adapter": adapter_cfg or {}, "router": {}}
    if way == "rule":
        config["router"] = {"rules": [{"task_type": "code_generation", "min_confidence": 0.0, **cfg}]}
    elif way == "simple":
        config["router"] = {"smart_routing": {"enabled": True, "simple_provider": cfg}}
    elif way == "escalation":
        config["router"] = {"escalation": {"enabled": True, "provider": cfg}}
    elif way == "fallback":
        config["router"] = {"fallback": [cfg]}
    router = create_model_router(config, Primary(), create_adapter({"provider": "stub", "model": "p"}), "p")
    if way == "pick":
        router.set_override("s1", cfg, persist=False)

    def take() -> Any:
        if way == "fallback":
            return router.get_fallback("stub").adapter
        if way == "escalation":
            return router.get_escalation_decision().adapter
        message = "write a python function that sorts a list" if way == "rule" else "hi"
        decision = router.route(message, {"session_id": "s1"})
        assert decision.provider_name == cfg["provider"], f"the {way} route was not taken"
        return decision.adapter

    return take


async def settle(take: Any, tier: str) -> Any:
    """Take the route until its background question is answered (a second at most)."""
    for _ in range(100):
        adapter = take()
        if adapter.tier == tier:
            return adapter
        await asyncio.sleep(0.01)
    raise AssertionError(f"still {adapter.tier}: {adapter.tier_decision}")


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("provider", ["ollama", "llama_cpp", "vllm"])
def test_a_listed_model_gets_the_registrys_tier_on_every_route(way, provider):
    cfg = {"provider": provider, "model": LISTED, "base_url": "http://127.0.0.1:9"}
    adapter = router_to(way, cfg)()
    assert adapter.tier == create_adapter(cfg).tier == "light"
    assert adapter.tier_decision.source == "registry"
    assert adapter.format_request("SYSTEM", [])[0] == "SYSTEM"


@pytest.mark.parametrize("way", WAYS)
def test_model_tiers_wins_on_every_route(way):
    cfg = {"provider": "ollama", "model": LISTED, "base_url": "http://127.0.0.1:9"}
    assert router_to(way, cfg, {"model_tiers": {LISTED: "full"}})().tier_decision.source == "override"
    assert router_to(way, cfg, {"model_tiers": {LISTED: "full"}})().tier == "full"


@pytest.mark.parametrize("way", WAYS)
async def test_an_unlisted_model_is_asked_about_in_the_background(way):
    with FakeToolServer() as server:
        take = router_to(way, {"provider": "vllm", "model": UNLISTED, "base_url": server.base_url})
        assert take().tier == "full", "the first turn does not wait"
        adapter = await settle(take, "light")
        assert adapter.tier_decision.detail == "a test tool call worked"
        again = take()
        assert again.tier_decision is adapter.tier_decision, "decided once while the answer stands"
        assert (again is adapter) == (way == "pick"), "a pick keeps its chat's adapter; other routes share none"
        assert len(server.chats) == 2


@pytest.fixture
def template_server():
    """llama.cpp's /props and Ollama's /api/show, both saying the model calls tools natively."""
    asked: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _answer(self) -> None:
            asked.append(self.path)
            body = json.dumps({"/props": NATIVE_PROPS, "/api/show": {"capabilities": ["tools"]},
                               "/v1/models": {"data": [{"id": m} for m in server.model.split()]}}[self.path]).encode()
            if self.path == "/props":
                time.sleep(server.slow)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._answer()

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self._answer()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.model, server.slow = UNLISTED, 0.0
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", asked, server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("provider, path", [("llama_cpp", "/props"), ("ollama", "/api/show")])
async def test_an_unlisted_model_follows_its_template(way, provider, path, template_server):
    url, asked, _ = template_server
    take = router_to(way, {"provider": provider, "model": UNLISTED, "base_url": url})
    adapter = await settle(take, "light")
    assert adapter.tier_decision.source == "template"
    assert asked.count(path) == 1


async def test_a_model_with_no_name_is_decided_by_the_name_its_server_gives(template_server):
    """As for the main model, whose name comes from the server too: a Gemma gets Gemma's formatter, and an
    adapter.model_tiers key finds it."""
    url, _, server = template_server
    server.model = "gemma-4-26b"
    take = router_to("fallback", {"provider": "llama_cpp", "base_url": url})
    adapter = await settle(take, "light")
    assert (adapter.tier_decision.source, type(adapter.formatter).__name__) == ("registry", "GemmaFormatter")
    pinned = router_to("fallback", {"provider": "llama_cpp", "base_url": url}, {"model_tiers": {"gemma-4": "full"}})
    for _ in range(100):
        if pinned().tier_decision.source == "override":
            break
        await asyncio.sleep(0.01)
    assert pinned().tier_decision.source == "override"
    with FakeToolServer("talks", models=[{"id": "qwen3.8-27b"}]) as vllm:
        adapter = await settle(router_to("simple", {"provider": "vllm", "base_url": vllm.base_url}), "light")
        assert adapter.tier_decision.source == "registry"


async def test_a_picked_model_beside_another_is_decided_by_its_own_name(template_server, monkeypatch):
    """The chat asks for the picked model, so its name decides, not the first one listed."""
    from prometheus.providers import backends

    url, _, server = template_server
    server.model = f"gemma-4-26b {UNLISTED}"
    pins = {"model_tiers": {UNLISTED: "off"}}
    llama = {"provider": "llama_cpp", "model": UNLISTED, "base_url": url}
    adapter = await settle(router_to("pick", llama), "light")
    assert (adapter.tier_decision.decided_for, type(adapter.formatter).__name__) == (UNLISTED, "QwenFormatter")
    with FakeToolServer(models=[{"id": "gemma-4-26b"}, {"id": UNLISTED}]) as fold:
        cfg = {"provider": "tensorfold", "model": UNLISTED, "base_url": fold.base_url}
        table = backends.BackendRegistry.from_config({"backends": {
            "one": {**cfg, "model": "gemma-4-26b"}, "two": cfg}})
        for name, model in (("one", "gemma-4-26b"), ("two", UNLISTED)):
            table.status(name).ok, table.status(name).model = True, model
        monkeypatch.setattr(backends, "_REGISTRY", table)
        adapter = await settle(router_to("pick", cfg), "light")
        assert adapter.tier_decision.decided_for == UNLISTED
        assert {c["model"] for c in fold.chats} == {UNLISTED}
        assert router_to("pick", cfg, pins)().tier == "off"


async def test_a_swapped_model_is_never_paired_with_the_old_answer(template_server, monkeypatch):
    from prometheus.router import route_tool_calls

    monkeypatch.setattr(route_tool_calls, "SELDOM_S", 0.0)
    url, _, server = template_server
    server.model = "tune-a"
    take = router_to("pick", {"provider": "llama_cpp", "base_url": url})
    await settle(take, "light")
    # A question still running would read the old name before the swap and the new template after it.
    for thread in threading.enumerate():
        if thread.name == "route-tool-call-check":
            thread.join(10)
    server.model, server.slow = "tune-b", 0.1
    monkeypatch.setitem(NATIVE_PROPS, "chat_template_caps", {"supports_tools": False, "supports_tool_calls": False})
    seen = set()
    for _ in range(100):
        adapter = take()
        seen.add((adapter.tier_decision.decided_for, adapter.tier))
        if adapter.tier == "full":
            break
        await asyncio.sleep(0.01)
    assert seen == {("tune-a", "light"), ("tune-b", "full")}


@pytest.mark.parametrize("name", ["", "my-hint"])
async def test_a_short_outage_keeps_the_answer_and_asks_nothing_more(name):
    """The model list cannot be read then, and the configured name is not the server's: that is no other model."""
    from prometheus.providers.registry import ProviderRegistry
    from prometheus.router.route_tool_calls import RouteToolCalls, _Route

    with FakeToolServer(models=[{"id": UNLISTED}]) as fold:
        provider = ProviderRegistry.create({"provider": "tensorfold", "model": name, "base_url": fold.base_url})
        calls, route = RouteToolCalls(), _Route()
        await calls._ask(route, provider, name)
        assert route.known[0].native is True and route.known[1] == UNLISTED
        asked, models = len(fold.chats), fold.models
        for _ in range(3):
            fold.models = []
            await calls._ask(route, provider, name)
            fold.models = models
            await calls._ask(route, provider, name)
        assert route.known[0].native is True and route.known[1] == UNLISTED
        assert len(fold.chats) == asked


async def test_a_llama_cpp_that_goes_down_keeps_its_answer(template_server):
    from prometheus.providers.registry import ProviderRegistry
    from prometheus.router.route_tool_calls import RouteToolCalls, _Route

    url, _, _ = template_server
    provider = ProviderRegistry.create({"provider": "llama_cpp", "base_url": url})
    calls, route = RouteToolCalls(), _Route()
    await calls._ask(route, provider, "")
    before = route.known
    provider._base_url = "http://127.0.0.1:9"
    await calls._ask(route, provider, "")
    assert before[1] == UNLISTED and route.known == before


async def test_the_question_leaves_the_chats_provider_as_it_is():
    from prometheus.providers.registry import ProviderRegistry
    from prometheus.router.route_tool_calls import RouteToolCalls

    with FakeToolServer(models=[{"id": "other"}]) as fold:
        cfg = {"provider": "tensorfold", "model": "", "base_url": fold.base_url}
        provider = ProviderRegistry.create(cfg)
        before = (provider._model, provider.detected_model)
        calls = RouteToolCalls()
        for _ in range(100):
            if calls.known(cfg, provider)[1] == "other":
                break
            await asyncio.sleep(0.01)
        assert calls.known(cfg, provider)[1] == "other"
        assert (provider._model, provider.detected_model) == before


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("model", [None, 42, True, ["a"]], ids=repr)
def test_a_model_that_is_not_text_never_makes_a_route_raise(way, model):
    adapter = router_to(way, {"provider": "llama_cpp", "model": model, "base_url": "http://127.0.0.1:9"})()
    assert adapter is not None and adapter.tier == "full"


@pytest.mark.parametrize("way", [w for w in WAYS if w != "pick"])
def test_two_turns_on_a_shared_route_share_no_retry_count_or_strictness(way):
    take = router_to(way, {"provider": "ollama", "model": LISTED, "base_url": "http://127.0.0.1:9"})
    one = take()
    for _ in range(12):
        one.retry.handle_failure("bash", "bad", None)
        one.record_tool_call("bash", success=False)
    two = take()
    assert two.retry._state == {} and two._tool_call_history == {} and two._tool_strictness == {}
    assert one.retry._state and one._tool_call_history


def test_a_number_too_long_to_print_as_the_model_never_makes_a_route_raise():
    adapter = router_to("simple", {"provider": "vllm", "model": 1 << 20_000, "base_url": "http://127.0.0.1:9"})()
    assert adapter.tier == "full"


async def test_a_corrected_key_is_used_for_the_question_too():
    with FakeToolServer("http_401") as server:
        cfg = {"provider": "vllm", "model": UNLISTED, "base_url": server.base_url, "api_key": "wrong"}
        router = create_model_router({}, Primary(), create_adapter({"provider": "stub", "model": "p"}), "p")
        router.set_override("s1", cfg, persist=False)
        take = lambda: router.route("hi", {"session_id": "s1"}).adapter  # noqa: E731
        take()
        for _ in range(100):
            if server.chats:
                break
            await asyncio.sleep(0.01)
        server.mode = "works"
        router.set_override("s1", {**cfg, "api_key": "right"}, persist=False)
        await settle(take, "light")
        assert server.requests[-1][2]["Authorization"] == "Bearer right"


async def test_the_question_is_answered_while_the_loop_stands_still():
    """A terminal chat waits for the person's next line in the middle of its event loop."""
    with FakeToolServer() as server:
        take = router_to("pick", {"provider": "vllm", "model": UNLISTED, "base_url": server.base_url})
        assert take().tier == "full"
        for _ in range(200):
            time.sleep(0.01)   # noqa: ASYNC251 - on purpose: nothing else on this loop runs
            if take().tier == "light":
                return
    raise AssertionError("the question waited for the loop")


async def test_an_old_reading_of_the_backend_table_is_used_but_asked_about_again(monkeypatch, template_server):
    from prometheus.providers import backends

    url, asked, _ = template_server
    table = backends.BackendRegistry.from_config(
        {"backends": {"box": {"provider": "llama_cpp", "base_url": url, "model": UNLISTED}}})
    status = table.status("box")
    status.ok, status.model, status.probed_at = True, UNLISTED, table._clock()
    status.extra["tool_template"] = {"native": False, "call_format": None, "evidence": "from the table"}
    monkeypatch.setattr(backends, "_REGISTRY", table)
    take = router_to("pick", {"provider": "llama_cpp", "model": UNLISTED, "base_url": url})
    assert take().tier == "full"
    await asyncio.sleep(0.05)
    assert asked == [], "a fresh reading answers"
    status.probed_at -= table.ttl_s + 1
    adapter = await settle(take, "light")
    assert adapter.tier_decision.source == "template"


def test_what_the_backend_table_already_knows_is_used_at_once(monkeypatch):
    from prometheus.providers import backends

    table = backends.BackendRegistry.from_config(
        {"backends": {"box": {"provider": "llama_cpp", "base_url": "http://127.0.0.1:9", "model": UNLISTED}}})
    status = table.status("box")
    status.ok, status.model = True, UNLISTED
    status.extra["tool_template"] = {"native": True, "call_format": "qwen-xml", "evidence": "from the table"}
    monkeypatch.setattr(backends, "_REGISTRY", table)
    adapter = router_to("pick", {"provider": "llama_cpp", "model": UNLISTED, "base_url": "http://127.0.0.1:9"})()
    assert (adapter.tier, adapter.tier_decision.source) == ("light", "template")
    # Another address is another server: nothing is known about it.
    other = router_to("pick", {"provider": "llama_cpp", "model": UNLISTED, "base_url": "http://127.0.0.1:10"})()
    assert other.tier == "full"


@pytest.mark.parametrize("cfg", [
    {"provider": "openai", "model": "gpt-4o", "api_key": "k"},
    {"provider": "openrouter", "model": "acme/qwen-tune", "api_key": "k"},
])
async def test_a_cloud_route_is_as_before_and_asked_nothing(cfg, monkeypatch):
    import httpx

    asked: list[Any] = []

    async def record(self, request, **kw):   # noqa: ANN001
        asked.append(request.url)
        raise httpx.ConnectError("not in a test")

    monkeypatch.setattr(httpx.AsyncClient, "send", record)
    adapter = router_to("pick", cfg)()
    await asyncio.sleep(0.05)
    assert adapter.tier == "off" and asked == []


async def test_an_internet_openai_compatible_route_is_asked_nothing(monkeypatch):
    import httpx

    asked: list[Any] = []

    async def record(self, request, **kw):   # noqa: ANN001
        asked.append(request.url)
        raise httpx.ConnectError("not in a test")

    monkeypatch.setattr(httpx.AsyncClient, "send", record)
    take = router_to("pick", {"provider": "openai_compatible", "model": UNLISTED, "api_key": "k",
                              "base_url": "https://models.example.com/v1"})
    assert take().tier == "full"
    await asyncio.sleep(0.05)
    assert asked == []
