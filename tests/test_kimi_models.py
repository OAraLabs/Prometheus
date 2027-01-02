"""Kimi's default is kimi-k3.2-flash; a K3 model is never sent a field it refuses; a saved kimi-k2.6 says what to do.

Moonshot closed kimi-k2.6 (and the other K2 models) to accounts made since 2026-11-01 and was due to retire them at
the end of December 2026. Every K3 model fixes temperature, top_p, n and both penalties ("passing any other value
returns an error") and always thinks (``thinking`` is "Not supported"). Facts from platform.kimi.ai, read 2027-01-01;
see providers/kimi_models.py.

Every request here goes to a stand-in on 127.0.0.1 that answers the way those pages say Moonshot does. No real key.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from prometheus.api.turn_errors import classify_turn_error
from prometheus.engine.messages import ConversationMessage
from prometheus.providers import kimi_models
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest
from prometheus.providers.kimi_models import (
    FIXED_FIELDS,
    KIMI_CURRENT,
    KIMI_DEFAULT,
    KIMI_RETIRED,
    KIMI_RETIRING,
    THINKING_OFF_FIELDS,
)
from prometheus.providers.openai_compat import GoneModelError, OpenAICompatProvider
from prometheus.providers.registry import ProviderRegistry
from prometheus.providers.thinking import OFF, STEPS, off_fields

ROOT = Path(__file__).resolve().parents[1]
STAND_IN_KEY = "sk-standin-kimi-not-a-real-key"
#: Every field a K3 model refuses, as one request would carry them.
REFUSED = {**{f: 0.3 for f in FIXED_FIELDS}, "n": 2, "thinking": {"type": "disabled"}, **OFF}
#: Moonshot's documented answer for a model that is "retired, non-existent, or not accessible to the current account".
GONE_BODY = {"error": {"type": "resource_not_found_error",
                       "message": "Not found the model kimi-k2.6 or Permission denied"}}


class Moonshot:
    """A stand-in for api.moonshot.ai/v1: keeps every request, and refuses what Moonshot's pages say it refuses."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []
        #: True: an account made before 1 November, before the retirement: K2 still answers.
        self.serves_k2 = False
        #: A fixed answer for every request, when set: (status, body).
        self.always: tuple[int, dict[str, Any]] | None = None
        box = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def error(self, status: int, kind: str, message: str) -> None:
                self.send(status, json.dumps({"error": {"type": kind, "message": message}}).encode())

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                box.asked.append(body)
                if self.headers.get("Authorization") != f"Bearer {STAND_IN_KEY}":
                    return self.error(401, "invalid_authentication_error", "Invalid Authentication")
                if box.always:
                    return self.send(box.always[0], json.dumps(box.always[1]).encode())
                model = str(body.get("model"))
                if kimi_models.is_gone(model) and not box.serves_k2:
                    return self.send(404, json.dumps(GONE_BODY).encode())
                if kimi_models.is_k3(model):
                    for name in (*FIXED_FIELDS, "thinking", "chat_template_kwargs"):
                        if name in body:
                            return self.error(400, "invalid_request_error", f"invalid {name} for model {model}")
                    effort = body.get("reasoning_effort")
                    if effort is not None and effort not in kimi_models.REASONING_EFFORTS[model]:
                        return self.error(400, "invalid_request_error", f"invalid reasoning_effort {effort!r}")
                chunks = [{"model": model, "choices": [{"delta": {"reasoning_content": "Thinking it over."}}]},
                          {"model": model, "choices": [{"delta": {"content": "Here it is."}, "finish_reason": "stop"}]}]
                self.send(200, "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n",
                          "text/event-stream")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def moonshot(monkeypatch: pytest.MonkeyPatch) -> Iterator[Moonshot]:
    monkeypatch.setenv("MOONSHOT_API_KEY", STAND_IN_KEY)
    monkeypatch.delenv("MOONSHOT_BASE_URL", raising=False)
    box = Moonshot()
    yield box
    box.server.shutdown()
    box.server.server_close()


def kimi(box: Moonshot, model: str = KIMI_DEFAULT, provider: str = "kimi") -> Any:
    """The provider the daemon builds for ``provider: kimi``, pointed at the stand-in."""
    return ProviderRegistry.create({"provider": provider, "api_key_env": "MOONSHOT_API_KEY",
                                    "base_url": box.url, "model": model})


def request(model: str = KIMI_DEFAULT, **kw: Any) -> ApiMessageRequest:
    return ApiMessageRequest(model=model, messages=[ConversationMessage.from_user_text("What is in the notes?")],
                             max_tokens=64, **kw)


READ_NOTES = {"type": "function", "function": {"name": "read_notes", "description": "Read the notes.",
                                               "parameters": {"type": "object", "properties": {}}}}


async def reply(provider: Any, req: ApiMessageRequest) -> ApiMessageCompleteEvent:
    return [e async for e in provider.stream_message(req)][-1]


# ── the default, everywhere ──────────────────────────────────────────────────


def test_the_default_is_kimi_k3_2_flash_in_every_place_that_names_one() -> None:
    from prometheus.cli.init import _CLOUD_FAST_PROVIDERS
    from prometheus.providers.registry import CLOUD_DEFAULTS
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS

    shipped = yaml.safe_load((ROOT / "config" / "prometheus.yaml.default").read_text())
    keys_route = json.loads((ROOT / "tests" / "fixtures" / "provider_plans" / "get_keys.json").read_text())
    [kimi_card] = [p for p in keys_route["services"] if p["id"] == "kimi"]
    assert KIMI_DEFAULT == "kimi-k3.2-flash"
    assert {
        "registry": CLOUD_DEFAULTS["kimi"]["model"],
        "preset": OVERRIDE_PRESETS["kimi"]["model"],
        "picker first": PRESET_MODEL_CHOICES["kimi"][0],
        "wizard first": CLOUD_PROVIDER_MODELS["kimi"][0][0],
        "CLI fast path": _CLOUD_FAST_PROVIDERS["kimi"][1],
        "shipped config": shipped["slash_commands"]["kimi"]["model"],
        "keys route": kimi_card["default_model"],
    } == dict.fromkeys(("registry", "preset", "picker first", "wizard first", "CLI fast path", "shipped config",
                        "keys route"), KIMI_DEFAULT)
    assert PRESET_MODEL_CHOICES["kimi"] == KIMI_CURRENT == (
        "kimi-k3.2-flash", "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3")


def test_no_retiring_or_retired_kimi_model_is_offered_or_a_default() -> None:
    from tests.test_catalog_retired_models import RETIRED, _offered_and_defaults

    gone = set(KIMI_RETIRING) | KIMI_RETIRED
    assert gone <= set(RETIRED), "the catalog-wide retired test must cover the Kimi ids too"
    offered = {where: sorted(names & gone) for where, names in _offered_and_defaults().items() if names & gone}
    assert offered == {}


@pytest.mark.parametrize(("model", "price"), [
    ("kimi-k3.2-flash", (0.30, 1.20)),
    ("kimi-k3.1-pro", (2.00, 10.00)),
    ("kimi-k3.1-pro-highspeed", (4.00, 20.00)),
    ("kimi-k3", (3.00, 15.00)),
    ("kimi-k2.6", (0.95, 4.00)),   # old usage rows still cost out
])
def test_each_kimi_model_costs_what_moonshots_pricing_page_says(model: str, price: tuple[float, float]) -> None:
    from prometheus.telemetry.cost import price_for

    assert price_for(model) == price


@pytest.mark.parametrize("model", KIMI_CURRENT)
def test_each_current_kimi_model_has_its_window_and_output_limit(model: str) -> None:
    from prometheus.context.budget import KNOWN_CLOUD_WINDOWS
    from prometheus.infra.doctor import match_model
    from prometheus.providers.output_caps import MODEL_OUTPUT_LIMITS

    assert KNOWN_CLOUD_WINDOWS[model] == 1_048_576
    assert MODEL_OUTPUT_LIMITS[model].maximum == 1_048_576
    assert MODEL_OUTPUT_LIMITS[model].cap == 32768     # it always thinks, and thinking spends the same cap
    registry = yaml.safe_load((ROOT / "config" / "model_registry.yaml").read_text())
    family = match_model(model, registry)
    assert family["display_name"] == "Kimi K3 (Moonshot cloud API)"
    assert family["capabilities"]["function_calling"]["supported"] is True
    assert 1_048_576 in family["context_sizes"]


def test_the_moonshot_host_is_named_in_an_error() -> None:
    from prometheus.api.turn_errors import _provider_from_host

    assert _provider_from_host("api.moonshot.ai") == _provider_from_host("api.moonshot.cn") == "kimi"


# ── what a K3 model is sent ──────────────────────────────────────────────────


@pytest.mark.parametrize("model", KIMI_CURRENT)
async def test_a_chat_and_a_side_call_to_k3_carry_no_temperature_and_no_thinking_field(
    moonshot: Moonshot, model: str,
) -> None:
    provider = kimi(moonshot, model)
    chat = await reply(provider, request(model, tools=[READ_NOTES]))
    side = await reply(provider, request(model, side_call=True, suppress_tools=True, tool_choice="none"))
    assert chat.message.text == side.message.text == "Here it is."
    assert [body["model"] for body in moonshot.asked] == [model, model]
    for body in moonshot.asked:
        assert not {*FIXED_FIELDS, *THINKING_OFF_FIELDS, "reasoning_effort"} & body.keys(), body


@pytest.mark.parametrize("step", STEPS[:-1])
async def test_a_request_to_turn_thinking_off_never_reaches_k3(moonshot: Moonshot, step: tuple[str, ...]) -> None:
    """What a thinking setting of "off" adds (providers/thinking.py), forced onto a K3 request: none of it is sent."""
    provider = kimi(moonshot)
    events = [e async for e in provider._call_once(request(side_call=True), off_fields(step))]
    assert events[-1].message.text == "Here it is."
    assert not set(OFF) & moonshot.asked[0].keys()


async def test_an_openai_compatible_address_serving_k3_sends_no_thinking_off_on_a_side_call(
    moonshot: Moonshot,
) -> None:
    """A plain OpenAI-style server is asked not to think on side calls (#1148). Serving K3, it is asked nothing."""
    provider = OpenAICompatProvider(base_url=moonshot.url, api_key=STAND_IN_KEY, model="kimi-k3.1-pro",
                                    provider_name="openai_compatible")
    side = await reply(provider, request("kimi-k3.1-pro", side_call=True))
    assert side.message.text == "Here it is."
    assert len(moonshot.asked) == 1 and not set(OFF) & moonshot.asked[0].keys()


def test_only_the_fields_k3_refuses_are_taken_out() -> None:
    flash = {"model": "kimi-k3.2-flash", "messages": [], "max_tokens": 64, "stream": True, **REFUSED}
    assert set(kimi_models.drop_refused_fields(flash)) == set(REFUSED)
    assert flash == {"model": "kimi-k3.2-flash", "messages": [], "max_tokens": 64, "stream": True}
    # A level the model takes stays; one it does not is taken out.
    assert kimi_models.drop_refused_fields({"model": "kimi-k3.2-flash", "reasoning_effort": "medium"}) == ()
    assert kimi_models.drop_refused_fields({"model": "kimi-k3.1-pro", "reasoning_effort": "medium"}) == (
        "reasoning_effort",)
    # Every other model, kimi-k2.6 included (it takes thinking off and its own temperature), is left as it is.
    for model in ("kimi-k2.6", "qwen3.8-max", "moonshotai/kimi-k3.2-flash", "kimi-k30-something"):
        body = {"model": model, **REFUSED}
        assert kimi_models.drop_refused_fields(body) == () and body == {"model": model, **REFUSED}


def test_the_computer_use_chooser_sends_no_temperature_to_k3() -> None:
    from prometheus.computer.chooser import RuleChooser
    from prometheus.computer.types import ChoiceRequest
    from prometheus.computer.vlm_chooser import VLMGrounderChooser, VLMGrounderConfig

    sent: list[dict[str, Any]] = []

    def transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        sent.append(payload)
        return {"choices": [{"message": {"role": "assistant", "content": '{"candidate_id": "c1", "confidence": 0.9}'}}]}

    choice = ChoiceRequest(goal="click Save", snapshot_id="s", candidates=[{"id": "c1", "description": "Save"}],
                           history=[])
    for model in ("kimi-k3.2-flash", "fara-7b"):
        cfg = VLMGrounderConfig(enabled=True, base_url="http://127.0.0.1:8080/v1", model=model)
        VLMGrounderChooser(cfg, fallback=RuleChooser(), transport=transport).choose(choice)
    assert "temperature" not in sent[0]
    assert sent[1]["temperature"] == 0.0


# ── a saved kimi-k2.6 ────────────────────────────────────────────────────────


SAVED = {"slash_commands": {"kimi": {"provider": "kimi", "api_key_env": "MOONSHOT_API_KEY", "model": "kimi-k2.6"}}}


def saved_provider(box: Moonshot) -> Any:
    """What /kimi builds for someone whose prometheus.yaml still says kimi-k2.6."""
    from prometheus.router.model_router import resolve_slash_command_target

    target = resolve_slash_command_target("kimi", SAVED)
    assert target is not None and target["model"] == "kimi-k2.6"
    return ProviderRegistry.create({**target, "base_url": box.url})


async def test_a_saved_kimi_k2_6_gets_a_clear_message_not_a_bare_error(moonshot: Moonshot) -> None:
    provider = saved_provider(moonshot)
    with pytest.raises(GoneModelError) as caught:
        await reply(provider, request("kimi-k2.6"))
    exc = caught.value
    # What a chat shows (the gateways print ``Error: {exc}``):
    text = str(exc)
    assert text.startswith("kimi-k2.6 is no longer available: Moonshot closed the K2 models to accounts made since "
                           "1 November 2026")
    assert "kimi-k3.2-flash" in text and "/kimi kimi-k3.2-flash" in text and "slash_commands.kimi.model" in text
    assert "404" not in text and "Client error" not in text and moonshot.url not in text
    # Still the HTTP error it was, so every classifier and the fallback read it as before.
    assert isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404
    detail = classify_turn_error(exc)
    assert detail["kind"] == "bad_request" and detail["status"] == 404
    assert detail["message"] == "Not found the model kimi-k2.6 or Permission denied"
    assert detail["hint"] == text
    assert len(moonshot.asked) == 1, "asked once: a retired model is not retried"


async def test_a_saved_kimi_k2_6_still_works_while_moonshot_serves_it_to_that_account(moonshot: Moonshot) -> None:
    moonshot.serves_k2 = True
    done = await reply(saved_provider(moonshot), request("kimi-k2.6"))
    assert done.message.text == "Here it is."


@pytest.mark.parametrize(("status", "body"), [
    (403, {"error": {"type": "permission_denied_error", "message": "Your IP is not allowed to access this organization"}}),
    (403, {"error": {"type": "permission_denied_error",
                     "message": "model “kimi-k2.6” is not allowed by the model access policy bound to this API key"}}),
    (401, {"error": {"type": "invalid_authentication_error", "message": "Invalid Authentication"}}),
    (400, {"error": {"type": "invalid_request_error", "message": "Input token length too long"}}),
])
async def test_another_refusal_of_kimi_k2_6_is_not_called_a_retirement(
    moonshot: Moonshot, status: int, body: dict[str, Any],
) -> None:
    moonshot.always = (status, body)
    with pytest.raises(httpx.HTTPStatusError) as caught:
        await reply(saved_provider(moonshot), request("kimi-k2.6"))
    assert not isinstance(caught.value, GoneModelError)
    assert "no longer available" not in classify_turn_error(caught.value)["hint"]


async def test_a_404_for_a_current_model_is_not_called_a_retirement(moonshot: Moonshot) -> None:
    moonshot.always = (404, {"error": {"type": "resource_not_found_error",
                                       "message": "Not found the model kimi-k3.2-flash or Permission denied"}})
    with pytest.raises(httpx.HTTPStatusError) as caught:
        await reply(kimi(moonshot), request())
    assert not isinstance(caught.value, GoneModelError)


async def test_a_404_for_kimi_k2_6_from_another_service_is_left_alone(moonshot: Moonshot) -> None:
    """Only Moonshot's answer is read this way: a local server with a model of that name says what it says."""
    provider = OpenAICompatProvider(base_url=moonshot.url, api_key=STAND_IN_KEY, model="kimi-k2.6",
                                    provider_name="vllm")
    with pytest.raises(httpx.HTTPStatusError) as caught:
        await reply(provider, request("kimi-k2.6"))
    assert not isinstance(caught.value, GoneModelError)


def test_the_moonshot_host_alone_is_enough_to_read_the_refusal() -> None:
    assert kimi_models.is_moonshot("openai_compatible", "https://api.moonshot.ai/v1")
    assert kimi_models.is_moonshot("openai_compatible", "https://api.moonshot.cn/v1")
    assert not kimi_models.is_moonshot("openai_compatible", "http://127.0.0.1:8000/v1")
    assert not kimi_models.is_moonshot("openrouter", "https://openrouter.ai/api/v1")


class _Router:
    class config:
        overrides_enabled = True

    def __init__(self) -> None:
        self.overrides: dict[str, dict[str, Any]] = {}

    def set_override(self, session: str, preset: dict[str, Any], **_: Any) -> None:
        self.overrides[session] = preset


class _Loop:
    def __init__(self) -> None:
        self._model_router = _Router()


@pytest.mark.parametrize(("config", "note"), [(SAVED, True), ({}, False)])
def test_choosing_kimi_with_kimi_k2_6_saved_says_so_at_once(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, Any], note: bool,
) -> None:
    from prometheus.gateway.commands import cmd_provider_override

    monkeypatch.setenv("MOONSHOT_API_KEY", STAND_IN_KEY)
    text, applied = cmd_provider_override(_Loop(), config, "telegram:1", "kimi")
    assert applied
    assert ("Note: kimi-k2.6 is no longer available" in text) is note
    assert "kimi-k3.2-flash" in text   # the model, or the note's advice and the list of others
    assert STAND_IN_KEY not in text


@pytest.mark.parametrize(("config", "where"), [
    (SAVED, ["slash_commands.kimi.model"]),
    ({"model": {"provider": "kimi", "model": "kimi-k2.6"}}, ["model.model"]),
    ({"slash_commands": {"kimi": {"models": ["kimi-k3.2-flash", "kimi-k2.7-code"]}}}, ["slash_commands.kimi.models"]),
    ({"model": {"provider": "qwen", "model": "kimi-k2.6"}}, []),
    (yaml.safe_load((ROOT / "config" / "prometheus.yaml.default").read_text()), []),
])
def test_the_daemon_says_at_start_which_saved_kimi_model_is_going(config: dict[str, Any], where: list[str]) -> None:
    warnings = kimi_models.config_warnings(config)
    assert [w.split(" is ", 1)[0] for w in warnings] == where
    assert all("kimi-k3.2-flash" in w for w in warnings)
    assert "from prometheus.providers.kimi_models import config_warnings" in (
        ROOT / "src" / "prometheus" / "daemon.py").read_text()
