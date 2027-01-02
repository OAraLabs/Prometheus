"""Hugging Face Inference Providers as an opt-in cloud provider."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml

from prometheus.cli import init
from prometheus.config.env_file import parse_env_file
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest, ApiTextDeltaEvent
from prometheus.providers.registry import CLOUD_DEFAULTS, ProviderRegistry

KEY = "test-huggingface-credential"
BASE = "https://router.huggingface.co/v1"
MODEL = "zai-org/GLM-5.3-Flash"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for env, _model, _limit in init._CLOUD_FAST_PROVIDERS.values():
        monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("HUGGINGFACE_BASE_URL", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PROMETHEUS_ENV_FILE", raising=False)


@pytest.fixture
def hf(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", KEY)


def request(tools=None, model=""):
    return ApiMessageRequest(
        model=model,
        messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])],
        max_tokens=64,
        tools=tools or [],
    )


def mock_router(monkeypatch, *, status=200):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if status != 200:
            return httpx.Response(status, json={"error": "invalid credentials"})
        payload = json.loads(req.content)
        delta = {"content": "Hello"}
        finish = "stop"
        if payload.get("tools"):
            delta = {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                     "function": {"name": "lookup", "arguments": '{"q": "x"}'}}]}
            finish = "tool_calls"
        chunks = [
            {"model": payload["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"model": payload["model"], "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield body.encode()

        return httpx.Response(200, stream=Stream(), headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient

    class Patched(real):
        def __init__(self, *a, **k):
            k["transport"] = httpx.MockTransport(handler)
            super().__init__(*a, **k)

    monkeypatch.setattr(httpx, "AsyncClient", Patched)
    return seen


def run(provider, req):
    async def collect():
        return [event async for event in provider._call_once(req)]

    return asyncio.run(collect())


def test_registered_as_cloud_and_not_the_default(hf):
    assert "huggingface" in ProviderRegistry.list_providers()
    assert ProviderRegistry.is_cloud("huggingface")
    provider = ProviderRegistry.create({"provider": "huggingface"})
    assert provider.provider_name == "huggingface"
    assert provider._base_url == BASE
    assert provider._model == MODEL
    assert provider.is_own_server() is False
    default = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "config" / "prometheus.yaml.default").read_text()
    )
    assert default["model"]["provider"] == "llama_cpp"


def test_missing_token_fails_even_with_another_providers_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "another-test-credential")
    with pytest.raises(ValueError, match="HF_TOKEN"):
        ProviderRegistry.create({"provider": "huggingface"})


def test_custom_token_variable_and_endpoint(monkeypatch, hf):
    monkeypatch.setenv("MY_HF_TOKEN", "custom-test-credential")
    monkeypatch.setenv("HUGGINGFACE_BASE_URL", "https://gateway.example.invalid/v1")
    provider = ProviderRegistry.create({"provider": "huggingface", "api_key_env": "MY_HF_TOKEN"})
    assert provider._resolve_bearer() == "custom-test-credential"
    assert provider._base_url == "https://gateway.example.invalid/v1"
    explicit = ProviderRegistry.create({"provider": "huggingface", "base_url": "https://other.example.invalid/v1/"})
    assert explicit._base_url == "https://other.example.invalid/v1"


def test_streams_text_from_the_hf_router(monkeypatch, hf):
    seen = mock_router(monkeypatch)
    provider = ProviderRegistry.create({"provider": "huggingface"})
    events = run(provider, request())
    assert len(seen) == 1
    assert str(seen[0].url) == BASE + "/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    payload = json.loads(seen[0].content)
    assert payload["model"] == MODEL
    assert payload["stream"] is True
    assert "tools" not in payload
    assert "".join(e.text for e in events if isinstance(e, ApiTextDeltaEvent)) == "Hello"


@pytest.mark.parametrize("suffix", ["", ":fastest", ":cheapest", ":novita"])
def test_tool_calls_and_routing_suffixes(monkeypatch, hf, suffix):
    seen = mock_router(monkeypatch)
    provider = ProviderRegistry.create({"provider": "huggingface", "model": MODEL + suffix})
    tool = {"name": "lookup", "description": "Look something up",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
    events = run(provider, request(tools=[tool]))
    payload = json.loads(seen[0].content)
    assert payload["model"] == MODEL + suffix
    assert payload["tools"][0]["function"]["name"] == "lookup"
    assert payload["tool_choice"] == "auto"
    done = [e for e in events if isinstance(e, ApiMessageCompleteEvent)][-1]
    calls = [b for b in done.message.content if isinstance(b, ToolUseBlock)]
    assert len(calls) == 1 and calls[0].name == "lookup"


def test_rejected_token_raises_without_showing_the_token(monkeypatch, hf):
    mock_router(monkeypatch, status=401)
    provider = ProviderRegistry.create({"provider": "huggingface"})
    with pytest.raises(httpx.HTTPStatusError) as caught:
        run(provider, request())
    assert caught.value.response.status_code == 401
    assert KEY not in str(caught.value)


def test_cli_setup_saves_token_outside_yaml(tmp_path, hf):
    target = tmp_path / "cfg"
    result = init.run_init(noninteractive=True, target_dir=target, candidates=[],
                           provider="huggingface", model=MODEL + ":cheapest")
    assert result is not None
    text = (target / "prometheus.yaml").read_text()
    section = yaml.safe_load(text)["model"]
    assert KEY not in text
    assert parse_env_file(target / "env")["HF_TOKEN"] == KEY
    assert section["provider"] == "huggingface"
    assert section["api_key_env"] == "HF_TOKEN"
    provider = ProviderRegistry.create(section)
    assert provider._base_url == BASE
    assert provider._model == MODEL + ":cheapest"


def test_hf_token_alone_does_not_automatically_select_cloud(tmp_path, hf):
    target = tmp_path / "cfg"
    assert init.run_init(noninteractive=True, target_dir=target, candidates=[]) is None
    assert not (target / "prometheus.yaml").exists()


def test_existing_auto_selection_is_unchanged_by_hf_token(tmp_path, hf, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "another-test-credential")
    target = tmp_path / "cfg"
    result = init.run_init(noninteractive=True, target_dir=target, candidates=[])
    assert result is not None
    written = yaml.safe_load((target / "prometheus.yaml").read_text())
    assert written["model"]["provider"] == "gemini"


def test_setup_and_registry_agree():
    assert init._CLOUD_FAST_PROVIDERS["huggingface"][:2] == (
        CLOUD_DEFAULTS["huggingface"]["default_env"], CLOUD_DEFAULTS["huggingface"]["model"],
    )


def test_token_is_a_secret(hf):
    from prometheus.config.env_override import ENV_OVERRIDES
    from prometheus.infra.doctor import Doctor
    from prometheus.security.env_scrub import is_secret_name, scrubbed_env
    from prometheus.tasks.child_env import provider_key_names

    assert ENV_OVERRIDES["HF_TOKEN"] == ("providers", "huggingface", "api_key")
    assert is_secret_name("HF_TOKEN")
    assert "HF_TOKEN" not in scrubbed_env({"HF_TOKEN": KEY})
    # A worker gets it only where Hugging Face is used (tests/test_task_child_env.py has both cases).
    assert "HF_TOKEN" not in provider_key_names(env={})
    assert "HF_TOKEN" in provider_key_names(env={"PROMETHEUS_PROVIDER": "huggingface"})
    message = Doctor({})._check_cloud_keys().message
    assert "Hugging Face set" in message and KEY not in message


def test_hub_model_ids_are_not_counted_as_free_local_models(hf):
    from prometheus.telemetry.cost import billing_stamp

    provider = ProviderRegistry.create({"provider": "huggingface"})
    # Prices differ between the providers behind the router, so none is recorded.
    assert billing_stamp(MODEL, provider) == "unknown"
    assert billing_stamp("/models/local.gguf", provider) == "local"


def test_uses_native_cloud_tool_adapter():
    from prometheus.adapter import ModelAdapter
    from prometheus.router.model_router import _build_adapter_for

    assert _build_adapter_for("huggingface").tier == ModelAdapter.TIER_OFF


def test_openshell_policy_allows_only_the_hf_router():
    policy = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "packaging" / "openshell" / "policy.yaml").read_text()
    )
    hosts = [e["host"] for e in policy["network_policies"]["model_providers"]["endpoints"]]
    assert "router.huggingface.co" in hosts
    assert "huggingface.co" not in hosts
