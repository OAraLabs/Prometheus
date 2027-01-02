"""OpenRouter requests identify OAra Prometheus; other providers' requests do not."""

from __future__ import annotations

import httpx
import pytest

from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.providers.base import ApiMessageRequest
from prometheus.providers.key_check import check_provider_key
from prometheus.providers.openrouter_attribution import openrouter_attribution

EXPECTED = {
    "http-referer": "https://github.com/OAraLabs/Prometheus",
    "x-openrouter-title": "OAra Prometheus",
    "x-openrouter-categories": "cli-agent,personal-agent",
}
OR = "https://openrouter.ai/api/v1"
KEY = "test-key-12345678"


def attribution(request: httpx.Request) -> dict[str, str]:
    return {k: request.headers[k] for k in EXPECTED if k in request.headers}


@pytest.fixture
def sent(monkeypatch):
    requests: list[httpx.Request] = []

    def response(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "test/model"}]})
        if request.url.path.endswith("/messages"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"")
        body = request.content.decode() if request.content else ""
        if '"stream":true' in body:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "4"}, "finish_reason": "stop"}]})

    async def async_send(self, request, **kwargs):
        return response(request)

    def sync_send(self, request, **kwargs):
        return response(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_send)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", sync_send)
    return requests


def chat() -> ApiMessageRequest:
    return ApiMessageRequest(model="test/model", messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])])


@pytest.mark.parametrize("provider,base,attributed", [
    ("openrouter", OR, True),
    ("openai_compatible", OR, True),
    ("openai", "https://api.openai.com/v1", False),
    ("openai_compatible", "http://localhost:8080/v1", False),
    ("openai_compatible", "https://openrouter.ai.example.com/v1", False),
    ("openrouter", "http://localhost:9999/v1", False),
])
async def test_chat_attribution(sent, provider, base, attributed):
    from prometheus.providers.openai_compat import OpenAICompatProvider

    p = OpenAICompatProvider(base_url=base, api_key=KEY, model="test/model", provider_name=provider)
    events = [e async for e in p.stream_message(chat())]
    assert events
    assert len(sent) == 1
    assert attribution(sent[0]) == (EXPECTED if attributed else {})
    assert sent[0].headers["authorization"] == f"Bearer {KEY}"
    assert "x-openrouter-app-visibility" not in sent[0].headers


def test_key_check_attribution():
    """The check Beacon asks for after Sign in with OpenRouter."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert check_provider_key("openrouter", KEY, client=client).result == "ok"
        assert check_provider_key("openai", KEY, client=client).result == "ok"
    assert [(r.method, r.url.path) for r in seen[:2]] == [
        ("GET", "/api/v1/key"),
        ("POST", "/api/v1/chat/completions"),
    ]
    assert all(attribution(r) == EXPECTED for r in seen[:2])
    assert attribution(seen[2]) == {}


@pytest.mark.parametrize("base,attributed", [(OR, True), ("https://api.openai.com/v1", False)])
def test_setup_wizard_smoke_test(sent, monkeypatch, base, attributed):
    from prometheus.setup_wizard import SetupWizard

    monkeypatch.setenv("TEST_ATTRIBUTION_KEY", KEY)
    w = SetupWizard.__new__(SetupWizard)
    w._provider = "openrouter"
    w._api_key_env = "TEST_ATTRIBUTION_KEY"
    w._base_url = base
    w._model_name = "test/model"
    assert w._run_smoke_test()
    assert attribution(sent[0]) == (EXPECTED if attributed else {})


@pytest.mark.parametrize("base,attributed", [("https://openrouter.ai/api", True), ("http://localhost:8080", False)])
async def test_judge_attribution(sent, base, attributed):
    from prometheus.evals.judge import PrometheusJudge

    judge = PrometheusJudge(base_url=base)
    assert await judge._call_llm("system", "user") == "4"
    assert [r.url.path for r in sent][-2:] == [
        httpx.URL(base + "/v1/models").path,
        httpx.URL(base + "/v1/chat/completions").path,
    ]
    assert all(attribution(r) == (EXPECTED if attributed else {}) for r in sent)


async def test_model_discovery_and_tool_checks(sent, monkeypatch):
    from prometheus.computer.vlm_chooser import VLMGrounderConfig
    from prometheus.providers import tool_check
    from prometheus.providers.backends import BackendSpec, probe_backend
    from prometheus.providers.openai_compat import OpenAICompatProvider

    p = OpenAICompatProvider(base_url=OR, api_key=KEY, model="test/model", provider_name="openai_compatible")
    monkeypatch.setattr(p, "is_own_server", lambda: True)
    await p.served_models()
    await probe_backend(BackendSpec(name="b", provider="openai_compatible", base_url=OR), timeout_s=2)
    await tool_check.check_tool_calls(OR + "/chat/completions", {"Authorization": f"Bearer {KEY}"}, "test/model")
    assert len(sent) >= 3
    assert all(attribution(r) == EXPECTED for r in sent)

    headers = VLMGrounderConfig(base_url=OR).auth_headers()
    assert {k.lower(): v for k, v in headers.items() if k.lower() in EXPECTED} == EXPECTED
    assert "HTTP-Referer" not in VLMGrounderConfig().auth_headers()


async def test_other_configurable_providers(sent):
    from prometheus.providers.anthropic import AnthropicProvider
    from prometheus.providers.llama_cpp import LlamaCppProvider

    for p in (
        AnthropicProvider(api_key=KEY, base_url=OR),
        LlamaCppProvider(base_url="https://openrouter.ai/api"),
    ):
        try:
            _ = [e async for e in p.stream_message(chat())]
        except Exception:
            # Only the outgoing request matters here; the recorded response may not fit this wire format.
            pass
    assert len(sent) >= 2
    assert all(attribution(r) == EXPECTED for r in sent)


@pytest.mark.parametrize("url", [
    "", "not a url", "https://[invalid", "https://api.openai.com/v1",
    "https://example.com/openrouter.ai", "https://openrouter.ai@example.com/v1",
    "https://notopenrouter.ai/api/v1", "http://localhost:8080/v1",
])
def test_non_openrouter_urls(url):
    assert openrouter_attribution(url) == {}


def test_hostname_matching():
    assert openrouter_attribution("https://OPENROUTER.AI/api/v1")["X-OpenRouter-Title"] == "OAra Prometheus"
