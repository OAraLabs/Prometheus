"""Every way to a local model decides its adapter tier like the main model does (router/model_router.py).

A per-chat pick, a rule, the cheap model, the escalation and a fallback used to get tier ``full`` on every local
server, whatever the registry, adapter.model_tiers or the server said.
"""

from __future__ import annotations

import asyncio
import json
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
        assert take() is adapter, "the adapter is kept while the answer stands"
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
            body = json.dumps({"/props": NATIVE_PROPS, "/api/show": {"capabilities": ["tools"]}}[self.path]).encode()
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
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("provider, path", [("llama_cpp", "/props"), ("ollama", "/api/show")])
async def test_an_unlisted_model_follows_its_template(way, provider, path, template_server):
    url, asked = template_server
    take = router_to(way, {"provider": provider, "model": UNLISTED, "base_url": url})
    adapter = await settle(take, "light")
    assert adapter.tier_decision.source == "template"
    assert asked == [path]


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
