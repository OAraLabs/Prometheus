"""Outbound provider requests identify OAra Prometheus and its running version."""

from __future__ import annotations

import time

import httpx
import pytest

import prometheus
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.providers.base import ApiMessageRequest
from prometheus.user_agent import user_agent, with_user_agent

UA = f"OAra-Prometheus/{prometheus.__version__} (+https://oara.ai)"
KEY = "test-key-12345678"


@pytest.fixture
def sent(monkeypatch):
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "auth.x.ai":
            if request.url.path.endswith("openid-configuration"):
                return httpx.Response(200, json={"token_endpoint": "https://auth.x.ai/oauth2/token"})
            return httpx.Response(200, json={
                "device_code": "device", "user_code": "user",
                "verification_uri": "https://auth.x.ai/device",
                "access_token": "access", "refresh_token": "refresh",
                "expires_in": 3600, "interval": 1,
            })
        return httpx.Response(200, json={"data": [], "models": []},
                              headers={"content-type": "text/event-stream"} if request.url.path.endswith(
                                  ("/chat/completions", "/messages", "/api/chat")) else None)

    async def async_handle(self, request):
        return handle(request)

    def sync_handle(self, request):
        return handle(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", async_handle)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", sync_handle)
    return requests


def test_user_agent_reads_package_version(monkeypatch):
    assert user_agent() == UA
    monkeypatch.setattr(prometheus, "__version__", "9.8.7")
    assert user_agent() == "OAra-Prometheus/9.8.7 (+https://oara.ai)"


def test_preserves_existing_headers():
    original = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
    assert with_user_agent(original) == {**original, "User-Agent": UA}
    assert "User-Agent" not in original
    explicit = {"user-agent": "provider-required/1", "Accept": "application/json"}
    assert with_user_agent(explicit) == explicit


@pytest.mark.parametrize("kind", ["openrouter", "openai", "xai", "gemini", "anthropic", "llama_cpp", "ollama", "stub"])
async def test_model_provider_requests(sent, kind):
    from prometheus.providers.anthropic import AnthropicProvider
    from prometheus.providers.llama_cpp import LlamaCppProvider
    from prometheus.providers.ollama import OllamaProvider
    from prometheus.providers.openai_compat import OpenAICompatProvider
    from prometheus.providers.stub import StubProvider

    bases = {
        "openrouter": "https://openrouter.ai/api/v1",
        "openai": "https://api.openai.com/v1",
        "xai": "https://api.x.ai/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    }
    if kind in bases:
        p = OpenAICompatProvider(base_url=bases[kind], api_key=KEY, model="test", provider_name=kind)
    elif kind == "anthropic":
        p = AnthropicProvider(api_key=KEY, model="test")
    else:
        p = {"llama_cpp": LlamaCppProvider, "ollama": OllamaProvider, "stub": StubProvider}[kind]()

    req = ApiMessageRequest(model="test", messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])])
    try:
        _ = [e async for e in p._call_once(req)]
    except Exception:
        # The response is generic; this test is about the outgoing request.
        pass
    assert sent
    r = sent[0]
    assert r.headers.get_list("user-agent") == [UA]
    if kind in bases:
        assert r.headers["authorization"] == f"Bearer {KEY}"
    if kind == "anthropic":
        assert r.headers["x-api-key"] == KEY
        assert r.headers["anthropic-version"]
    if kind == "openrouter":
        assert r.headers["http-referer"] == "https://github.com/OAraLabs/Prometheus"
        assert r.headers["x-openrouter-title"] == "OAra Prometheus"
        assert r.headers["x-openrouter-categories"] == "cli-agent,personal-agent"


def test_xai_oauth_requests(sent, monkeypatch):
    from prometheus.providers import xai_oauth

    stored = []
    monkeypatch.setattr(xai_oauth, "_write_store", lambda data: stored.append(data))
    begin = xai_oauth.begin_device_login()
    xai_oauth.complete_device_login(begin)

    monkeypatch.setattr(xai_oauth, "_read_store", lambda: {
        "access_token": "old", "refresh_token": "refresh", "expires_at": time.time() - 10,
    })
    assert xai_oauth.get_access_token() == "access"

    paths = [r.url.path for r in sent]
    assert paths == [
        "/.well-known/openid-configuration",
        "/oauth2/device/code",
        "/oauth2/token",
        "/.well-known/openid-configuration",
        "/oauth2/token",
    ]
    assert all(r.headers.get_list("user-agent") == [UA] for r in sent)
    assert all(r.headers["accept"] == "application/json" for r in sent)
    assert all(r.headers["content-type"] == "application/x-www-form-urlencoded"
               for r in sent if r.method == "POST")


@pytest.mark.parametrize("provider", ["anthropic", "openai", "openrouter", "gemini", "xai"])
def test_key_checks_with_injected_client(provider):
    from prometheus.providers.key_check import check_provider_key

    seen: list[httpx.Request] = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json={"data": []})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert check_provider_key(provider, KEY, client=client).result == "ok"
    assert seen
    assert all(r.headers.get_list("user-agent") == [UA] for r in seen)
    if provider == "anthropic":
        assert seen[0].headers["x-api-key"] == KEY


async def test_discovery_and_evaluation(sent):
    from prometheus.evals.judge import PrometheusJudge
    from prometheus.gym.ladder.runner import served_ids

    await served_ids("http://localhost:8080")
    await PrometheusJudge(base_url="http://localhost:8080")._detect_model()
    assert len(sent) == 2
    assert all(r.headers.get_list("user-agent") == [UA] for r in sent)
