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
from datetime import date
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
#: Kimi Code's ids for the K3 models, and the reasoning_effort values its mapping table takes (kimi.com/code/docs/en/
#: kimi-code/models.html, read 2027-01-01): "off", "none" and "disabled" are refused, anything unknown is a 400.
KIMI_CODE_K3 = ("k3.2-flash", "k3.1-pro", "k3.1-pro-highspeed", "k3", "k3-256k")
KIMI_CODE_EFFORTS = {"low", "minimum", "light", "medium", "high", "xhigh", "max", "ultra"}
#: Kimi Code's 400 for a tool-call message sent back without its reasoning (…/kimi-code/error-reference.html).
NO_REASONING = "thinking is enabled but reasoning_content is missing in assistant tool call message at index {i}"


class Moonshot:
    """A stand-in for api.moonshot.ai/v1: keeps every request, and refuses what Moonshot's pages say it refuses."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []
        #: True: an account made before 1 November, before the retirement: K2 still answers.
        self.serves_k2 = False
        #: A fixed answer for every request, when set: (status, body).
        self.always: tuple[int, dict[str, Any]] | None = None
        #: True: answer as Kimi Code does. A tool-call message sent back without reasoning_content is a 400.
        self.kimi_code = False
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
                    return self.error(404, "resource_not_found_error", f"Not found the model {model} or Permission denied")
                if kimi_models.is_k3(model):
                    for name in (*FIXED_FIELDS, "thinking", "chat_template_kwargs"):
                        if name in body:
                            return self.error(400, "invalid_request_error", f"invalid {name} for model {model}")
                    effort = body.get("reasoning_effort")
                    levels = KIMI_CODE_EFFORTS if model in KIMI_CODE_K3 else kimi_models.REASONING_EFFORTS[model]
                    if effort is not None and effort not in levels:
                        return self.error(400, "invalid_request_error", f"invalid reasoning_effort {effort!r}")
                if box.kimi_code:
                    for i, sent in enumerate(body.get("messages") or ()):
                        if sent.get("role") == "assistant" and sent.get("tool_calls") and "reasoning_content" not in sent:
                            return self.error(400, "invalid_request_error", NO_REASONING.format(i=i))
                last = (body.get("messages") or [{}])[-1]
                if body.get("tools") and last.get("role") == "user" and body.get("tool_choice") != "none":
                    call = {"index": 0, "id": "call_1", "type": "function",
                            "function": {"name": "read_notes", "arguments": "{}"}}
                    chunks = [{"model": model, "choices": [{"delta": {"reasoning_content": "I should read them."}}]},
                              {"model": model, "choices": [{"delta": {"tool_calls": [call]},
                                                            "finish_reason": "tool_calls"}]}]
                else:
                    chunks = [{"model": model, "choices": [{"delta": {"reasoning_content": "Thinking it over."}}]},
                              {"model": model, "choices": [{"delta": {"content": "Here it is."},
                                                            "finish_reason": "stop"}]}]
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
    assert [t.name for t in chat.message.tool_uses] == ["read_notes"]
    assert side.message.text == "Here it is."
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


# ── Kimi Code (the membership plan: its own host, its own ids) ─────────────────
#
# kimi.com/code/docs/en/kimi-code/models.html and …/error-reference.html, read 2027-01-01: kimi-for-coding and
# kimi-for-coding-highspeed retire on 2027-01-12, k3 and k3-256k are "retiring soon"; k3.2-flash and k3.1-pro(-highspeed)
# refuse thinking off; a tool-call message sent back without reasoning_content is a 400.

KIMI_CODE_URL = "https://api.kimi.ai/coding/v1"


@pytest.fixture
def kimi_code(moonshot: Moonshot) -> Moonshot:
    moonshot.kimi_code = True
    return moonshot


def test_the_kimi_code_plan_offers_only_the_models_that_are_not_retiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from prometheus.providers.plans import plan_by_id
    from prometheus.router.model_router import resolve_model_choices, resolve_model_target

    plan = plan_by_id("kimi", "kimi-code")
    assert plan is not None and plan.models == ("k3.2-flash", "k3.1-pro", "k3.1-pro-highspeed")
    assert not set(plan.models) & set(kimi_models.KIMI_CODE_RETIRING)
    monkeypatch.setenv("MOONSHOT_BASE_URL", KIMI_CODE_URL)
    assert resolve_model_choices("kimi", {}) == plan.models
    assert resolve_model_target("kimi", {})["model"] == "k3.2-flash"


@pytest.mark.parametrize("model", ["k3.2-flash", "k3.1-pro", "k3.1-pro-highspeed"])
async def test_a_side_call_to_kimi_code_is_answered_and_asks_for_no_thinking_off(kimi_code: Moonshot, model: str) -> None:
    """k3.1-pro was left off the plan because it refuses thinking off; no request to it carries any."""
    provider = kimi(kimi_code, model)
    side = await reply(provider, request(model, side_call=True, suppress_tools=True, tool_choice="none"))
    forced = [e async for e in provider._call_once(request(model, side_call=True), off_fields(STEPS[0]))][-1]
    assert side.message.text == forced.message.text == "Here it is."
    for body in kimi_code.asked:
        assert not {*FIXED_FIELDS, *THINKING_OFF_FIELDS} & body.keys(), body


@pytest.mark.parametrize(("model", "kimi_code_rules"), [
    ("k3.1-pro", True), ("k3.2-flash", True), ("kimi-k3.2-flash", False), ("kimi-k3.1-pro", False),
])
async def test_a_tool_loop_sends_each_tool_call_back_with_its_reasoning(
    moonshot: Moonshot, model: str, kimi_code_rules: bool,
) -> None:
    moonshot.kimi_code = kimi_code_rules
    provider = kimi(moonshot, model)
    first = await reply(provider, request(model, tools=[READ_NOTES]))
    (call,) = first.message.tool_uses
    from prometheus.engine.messages import ToolResultBlock

    follow = ApiMessageRequest(model=model, max_tokens=64, tools=[READ_NOTES], messages=[
        ConversationMessage.from_user_text("What is in the notes?"),
        first.message,
        ConversationMessage(role="user", content=[ToolResultBlock(tool_use_id=call.id, content="Buy milk.")]),
    ])
    second = await reply(provider, follow)
    assert second.message.text == "Here it is."
    sent_back = moonshot.asked[1]["messages"][1]
    assert sent_back["role"] == "assistant" and sent_back["tool_calls"]
    assert sent_back["reasoning_content"] == "I should read them."


async def test_a_tool_call_whose_reasoning_was_not_kept_is_sent_back_with_an_empty_one(kimi_code: Moonshot) -> None:
    from prometheus.engine.messages import ToolResultBlock, ToolUseBlock

    follow = ApiMessageRequest(model="k3.1-pro", max_tokens=64, tools=[READ_NOTES], messages=[
        ConversationMessage.from_user_text("What is in the notes?"),
        ConversationMessage(role="assistant", content=[ToolUseBlock(id="call_1", name="read_notes")]),
        ConversationMessage(role="user", content=[ToolResultBlock(tool_use_id="call_1", content="Buy milk.")]),
    ])
    assert (await reply(kimi(kimi_code, "k3.1-pro"), follow)).message.text == "Here it is."
    assert kimi_code.asked[0]["messages"][1]["reasoning_content"] == ""


def test_reasoning_goes_back_only_to_moonshot_and_kimi_code() -> None:
    from prometheus.engine.messages import ThinkingBlock, ToolUseBlock
    from prometheus.providers.stub import _build_openai_messages

    wants = kimi_models.wants_reasoning_back
    assert wants("kimi", "https://api.moonshot.ai/v1", "kimi-k3.2-flash")
    assert wants("kimi", KIMI_CODE_URL, "k3.1-pro") and wants("kimi", KIMI_CODE_URL, "kimi-for-coding")
    assert wants("openai_compatible", KIMI_CODE_URL, "k3.2-flash")
    assert not wants("kimi", "https://api.moonshot.ai/v1", "kimi-k2.6")
    assert not wants("vllm", "http://127.0.0.1:8000/v1", "kimi-k3.2-flash")     # K3 served at home: as before
    assert not wants("openrouter", "https://openrouter.ai/api/v1", "moonshotai/kimi-k3.2-flash")
    # Off, the wire is what it always was (#333): no reasoning_content on any message.
    req = ApiMessageRequest(model="qwen3.8-max", max_tokens=64, messages=[
        ConversationMessage.from_user_text("hi"),
        ConversationMessage(role="assistant", content=[ThinkingBlock(thinking="hmm"), ToolUseBlock(name="x")]),
    ])
    assert not any("reasoning_content" in m for m in _build_openai_messages(req))
    assert _build_openai_messages(req, reasoning_back=True)[1]["reasoning_content"] == "hmm"


async def test_a_retired_kimi_code_model_says_what_to_use_on_kimi_code(kimi_code: Moonshot) -> None:
    with pytest.raises(GoneModelError) as caught:
        await reply(kimi(kimi_code, "kimi-for-coding"), request("kimi-for-coding"))
    text = str(caught.value)
    assert text.startswith("kimi-for-coding is no longer available: Kimi Code retires it on 12 January 2027")
    assert "/kimi k3.2-flash" in text and "kimi-k3.2-flash" not in text and "k3.1-pro is there" in text
    assert caught.value.response.status_code == 404


async def test_kimi_codes_model_id_does_not_exist_answer_counts_for_a_retired_model(moonshot: Moonshot) -> None:
    moonshot.always = (400, {"error": {"type": "invalid_request_error", "message": (
        "Your model id does not exist, recognized as kimi-for-coding-highspeed. Please set model id as `k3`.")}})
    with pytest.raises(GoneModelError) as caught:
        await reply(kimi(moonshot, "kimi-for-coding-highspeed"), request("kimi-for-coding-highspeed"))
    assert "Switch to k3.2-flash" in str(caught.value)
    # The same words for a current model are a typo or a bad request, not a retirement.
    moonshot.always = (400, {"error": {"type": "invalid_request_error", "message": (
        "Your model id does not exist, recognized as k3.2-flash. Please set model id as `k3`.")}})
    with pytest.raises(httpx.HTTPStatusError) as other:
        await reply(kimi(moonshot, "k3.2-flash"), request("k3.2-flash"))
    assert not isinstance(other.value, GoneModelError)


@pytest.mark.parametrize(("model", "today", "said"), [
    ("kimi-for-coding", date(2027, 1, 5), "kimi-for-coding is being retired: Kimi Code retires it on 12 January 2027"),
    ("kimi-for-coding", date(2027, 1, 13), "kimi-for-coding is no longer available: Kimi Code retires it on 12 Jan"),
    ("k3", date(2027, 1, 5), "k3 is being retired: Kimi Code lists it as retiring soon. Switch to k3.2-flash"),
    ("k3-256k", date(2027, 6, 1), "k3-256k is being retired: Kimi Code lists it as retiring soon. Switch to k3.2-fl"),
    ("kimi-k2.6", date(2027, 1, 5), "kimi-k2.6 is no longer available: Moonshot closed the K2 models"),
])
def test_a_saved_retiring_model_is_told_the_date_and_the_replacement(model: str, today: date, said: str) -> None:
    assert kimi_models.saved_model_note(model, today=today).startswith("Note: " + said)
    assert kimi_models.saved_model_note("k3.2-flash") == kimi_models.saved_model_note("kimi-k3.2-flash") == ""


def test_a_saved_kimi_code_model_is_warned_about_at_start() -> None:
    warnings = kimi_models.config_warnings({"slash_commands": {"kimi": {"model": "kimi-for-coding"}}})
    assert len(warnings) == 1 and warnings[0].startswith("slash_commands.kimi.model is kimi-for-coding: ")
    assert "Switch to k3.2-flash" in warnings[0]


def test_kimi_codes_k3_ids_are_sent_no_thinking_off_and_no_level_they_refuse() -> None:
    body = {"model": "k3.1-pro", "temperature": 0, "thinking": {"type": "disabled"}, "reasoning_effort": "none"}
    assert set(kimi_models.drop_refused_fields(body)) == {"temperature", "thinking", "reasoning_effort"}
    assert body == {"model": "k3.1-pro"}
    # Kimi Code maps medium to high, so it stays (the pay-as-you-go kimi-k3.1-pro does not take it: test above).
    assert kimi_models.drop_refused_fields({"model": "k3.1-pro", "reasoning_effort": "medium"}) == ()
    assert kimi_models.drop_refused_fields({"model": "kimi-for-coding", "temperature": 0}) == ()


# ── a saved choice is never changed ─────────────────────────────────────────


def _cloud_router() -> Any:
    from prometheus.router.model_router import ModelRouter, RouterConfig

    return ModelRouter(RouterConfig(), primary_provider=object(), primary_adapter=object(), primary_model="local")


@pytest.mark.parametrize(("plan_url", "kept", "moved"), [
    (None, ["kimi:kimi-k2.6", "kimi:kimi-k2.7-code", "kimi:kimi-k3.1-pro"], ["kimi:kimi-for-coding", "kimi:made-up"]),
    (KIMI_CODE_URL, ["kimi:kimi-for-coding", "kimi:k3", "kimi:k3-256k", "kimi:k3.1-pro"],
     ["kimi:kimi-k2.6", "kimi:made-up"]),
])
def test_a_session_that_chose_a_retiring_kimi_model_keeps_it_across_a_restart(
    monkeypatch: pytest.MonkeyPatch, plan_url: str | None, kept: list[str], moved: list[str],
) -> None:
    """A stored choice the vetted list refuses is deleted at boot; one that is only retiring is kept, on its plan."""
    from prometheus.router.model_router import RESTORE_NOT_CONFIGURED, restore_cloud_overrides

    monkeypatch.setenv("MOONSHOT_API_KEY", STAND_IN_KEY)
    if plan_url:
        monkeypatch.setenv("MOONSHOT_BASE_URL", plan_url)
    else:
        monkeypatch.delenv("MOONSHOT_BASE_URL", raising=False)
    router = _cloud_router()
    bindings = {f"s{i}": key for i, key in enumerate(kept + moved)}
    restored, skipped = restore_cloud_overrides(router, bindings, {})
    assert restored == len(kept)
    assert sorted(key for _sid, key, why in skipped if why == RESTORE_NOT_CONFIGURED) == sorted(moved)
    for sid, key in bindings.items():
        if key in kept:
            assert router._overrides[sid].provider_config["model"] == key.split(":", 1)[1]
    # Still never offered.
    from prometheus.router.model_router import resolve_model_choices

    assert not {k.split(":", 1)[1] for k in kept if kimi_models.is_gone(k.split(":", 1)[1])} & set(
        resolve_model_choices("kimi", {}))
