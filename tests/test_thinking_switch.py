"""The owner's thinking setting: what each server is sent for it, whether it works there, and the API that changes it.

The two promises that are easy to break: a llama.cpp request without the setting stays byte for byte what it was, and
finding out whether the switch works never loads a model or wakes a machine.
"""
from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.engine.messages import ConversationMessage, TextBlock  # noqa: E402
from prometheus.providers import thinking as th  # noqa: E402
from prometheus.providers import thinking_check as tc  # noqa: E402
from prometheus.providers.backends import BackendRegistry  # noqa: E402
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest  # noqa: E402
from prometheus.providers.registry import _OPENAI_COMPAT_PROVIDERS, ProviderRegistry  # noqa: E402
from prometheus.router.model_router import ModelRouter, RouterConfig, _build_adapter_for  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

LOCAL = ("vllm", "tensorfold", "lm_studio", "openai_compatible", "ollama", "llama_cpp")
TEMPLATE, EFFORT = "chat_template_kwargs", "reasoning_effort"


class Engine:
    """One server of a given kind. It thinks when its rules say so, and keeps every request."""

    def __init__(self, kind: str, *, loaded: tuple[str, ...] = ("m",), models: tuple[str, ...] = ("m",)) -> None:
        self.kind, self.loaded, self.models = kind, list(loaded), models
        self.default, self.can_stop, self.can_start = True, True, True
        self.refuses: set[str] = set()
        self.reads = {TEMPLATE, EFFORT} if kind != "lm_studio" else {EFFORT}
        self.asked: list[dict[str, Any]] = []
        self.loads: list[str] = []
        self.looked = 0
        self.as_text, self.cut = "", False
        self.owner = {"vllm": "vllm", "llama_cpp": "llamacpp"}.get(kind, "me")
        self.router_status: str | None = None
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def send(self, status: int, body: Any, kind: str = "application/json") -> None:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                engine.looked += 1
                if self.path == "/api/ps":
                    return self.send(200, {"models": [{"name": m, "model": m, "context_length": 32768} for m in engine.loaded]})
                if self.path == "/api/v0/models":
                    return self.send(200, {"data": [{"id": m, "state": "loaded" if m in engine.loaded else "not-loaded"}
                                                    for m in engine.models]})
                if self.path == "/v1/models":
                    rows = [{"id": m, "owned_by": engine.owner} for m in engine.models]
                    if engine.router_status:
                        rows = [r | {"status": {"value": engine.router_status}} for r in rows]
                    return self.send(200, {"data": rows})
                self.send(404, {"error": "not found"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    can = ["thinking"] if engine.default or engine.can_start else []
                    return self.send(200, {"capabilities": ["completion", *can], "model_info": {"x.context_length": 32768}})
                if (model := body.get("model") or "m") not in engine.loaded:
                    engine.loads.append(model)
                    engine.loaded[:] = [model]
                engine.asked.append(body)
                if bad := [f for f in (TEMPLATE, EFFORT, "think") if f in body and f in engine.refuses]:
                    return self.send(400, {"error": {"message": f"Unrecognized request argument supplied: {bad[0]}"}})
                thinks = engine.thinks(body)
                answer, thought = "21", "Let me add them." if thinks else ""
                if engine.cut and thinks:
                    answer, thought = "Well, 17 plus 4 means", ""
                elif engine.as_text and thinks:
                    answer, thought = f"{engine.as_text}Let me add them.\n</think>\n\n21", ""
                if engine.kind == "ollama":
                    line = {"message": {"role": "assistant", "content": answer, "thinking": thought}, "done": True,
                            "done_reason": "stop", "prompt_eval_count": 9, "eval_count": 5, "model": model}
                    return self.send(200, json.dumps(line).encode() + b"\n", "application/x-ndjson")
                message = {"content": answer, "reasoning_content": thought}
                finish = "length" if engine.cut and thinks else "stop"
                if not body.get("stream"):
                    return self.send(200, {"choices": [{"message": message, "finish_reason": finish}]})
                chunk = {"model": model, "choices": [{"delta": message, "finish_reason": finish}]}
                self.send(200, f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def thinks(self, body: dict[str, Any]) -> bool:
        said = asks(body)
        reads = said is not None and (self.kind == "ollama" or any(f in body for f in self.reads))
        if reads and said is False:
            return not self.can_stop
        return self.can_start if reads else self.default

    def config(self, **more: Any) -> dict[str, Any]:
        v1 = "" if self.kind in ("ollama", "llama_cpp") else "/v1"
        return {"provider": self.kind, "base_url": self.url + v1, "model": "m", **more}


def asks(body: dict[str, Any]) -> bool | None:
    """What one request says about thinking, whatever the field."""
    if "think" in body:
        return bool(body["think"])
    if body.get(EFFORT) == "none":
        return False
    return (body.get(TEMPLATE) or {}).get("enable_thinking")


@pytest.fixture(autouse=True)
def fresh() -> Iterator[None]:
    th.forget_everything()
    yield
    tc.stop()
    th.forget_everything()


@pytest.fixture
def start(request: pytest.FixtureRequest) -> Any:
    def one(kind: str, **kw: Any) -> Engine:
        engine = Engine(kind, **kw)

        def close() -> None:
            engine.server.shutdown()
            engine.server.server_close()

        request.addfinalizer(close)
        return engine

    return one


async def ask(provider: Any, **kw: Any) -> ApiMessageCompleteEvent:
    message = [ConversationMessage.from_user_text("Hello.")]
    request = ApiMessageRequest(model="m", messages=message, max_tokens=24, context_window=kw.pop("window", 16384), **kw)
    return [e async for e in provider.stream_message(request)][-1]


CHAT: dict[str, Any] = {}
CODING: dict[str, Any] = {"suppress_thinking": False}
SIDE: dict[str, Any] = {"side_call": True}


# ── what is sent ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", LOCAL)
@pytest.mark.parametrize(("setting", "chat", "coding"), [("on", True, True), ("off", False, False)])
async def test_a_choice_is_honoured_by_chats_and_coding_and_never_by_side_calls(
    start: Any, kind: str, setting: str, chat: bool, coding: bool,
) -> None:
    engine = start(kind)
    provider = ProviderRegistry.create(engine.config(thinking=setting))
    for call in (CHAT, CODING, SIDE, {"suppress_thinking": True}):
        await ask(provider, **call)
    assert [asks(b) for b in engine.asked] == [chat, coding, False, False]


@pytest.mark.parametrize("kind", LOCAL)
async def test_auto_is_what_was_sent_before(start: Any, kind: str) -> None:
    engine = start(kind)
    unset = ProviderRegistry.create(engine.config())
    auto = ProviderRegistry.create(engine.config(thinking="auto"))
    for call in (CHAT, CODING, SIDE):
        await ask(unset, **call)
        await ask(auto, **call)
        assert engine.asked[-1] == engine.asked[-2]
    default = None if kind not in ("llama_cpp", "ollama") else False
    assert [asks(b) for b in engine.asked[::2]] == [default, None, False]


@pytest.mark.parametrize("kind", [k for k in LOCAL if k != "llama_cpp"])
@pytest.mark.parametrize(("old", "chat", "coding"), [(True, False, None), (False, True, True)])
async def test_the_old_line_means_what_it_means_on_llama_cpp(
    start: Any, kind: str, old: bool, chat: bool, coding: bool | None,
) -> None:
    """``suppress_thinking: true`` never turns a coding run's thinking off. Only ``thinking: off`` does."""
    engine = start(kind)
    provider = ProviderRegistry.create(engine.config(suppress_thinking=old))
    for call in (CHAT, CODING, SIDE):
        await ask(provider, **call)
    assert [asks(b) for b in engine.asked] == [chat, coding, False]
    both = ProviderRegistry.create(engine.config(suppress_thinking=old, thinking="off" if old is False else "on"))
    await ask(both)
    assert asks(engine.asked[-1]) is old


async def test_the_old_line_on_llama_cpp_is_left_alone_until_the_new_one_is_there(start: Any) -> None:
    engine = start("llama_cpp")
    old = ProviderRegistry.create(engine.config(suppress_thinking=False))
    for call in (CHAT, CODING, SIDE):
        await ask(old, **call)
    assert [asks(b) for b in engine.asked] == [None, None, None]
    new = ProviderRegistry.create(engine.config(suppress_thinking=False, thinking="auto"))
    await ask(new)
    await ask(new, **SIDE)
    assert [asks(b) for b in engine.asked[3:]] == [False, False]


@pytest.mark.parametrize("name", sorted(_OPENAI_COMPAT_PROVIDERS))
async def test_a_cloud_request_does_not_change(start: Any, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_KEY", "test")
    engine = start("vllm")
    config = {"provider": name, "base_url": f"{engine.url}/v1", "model": "m", "api_key_env": "SOME_KEY"}
    await ask(ProviderRegistry.create(config))
    await ask(ProviderRegistry.create({**config, "thinking": "off"}), **SIDE)
    chat, side = engine.asked
    assert {k: v for k, v in side.items() if k != "max_tokens"} == {k: v for k, v in chat.items() if k != "max_tokens"}
    # The one difference: the chat's reply thought, so the side call gets room to (test_cloud_side_call_room.py).
    assert (chat["max_tokens"], side["max_tokens"]) == (24, 24 + th.ROOM_TO_THINK)


@pytest.mark.parametrize("word", [True, False, "ON", " off ", "sometimes", 3])
def test_the_word_in_the_file(word: Any, caplog: pytest.LogCaptureFixture) -> None:
    """YAML reads a bare ``on`` or ``off`` as true or false. A word that is none of the three doesn't stop the daemon."""
    provider = ProviderRegistry.create({"provider": "vllm", "base_url": "http://127.0.0.1:9/v1", "model": "m", "thinking": word})
    assert provider.configured_thinking == {True: "on", False: "off", "ON": "on", " off ": "off"}.get(word)
    assert bool(caplog.records) is (word in ("sometimes", 3) and word is not True)


# ── an openai_compatible server at a public address is a cloud service ───────

ANY_CALL = [CHAT, SIDE, CODING, {"suppress_thinking": True}]


@pytest.fixture
def far(start: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A plain server whose address counts as public."""
    monkeypatch.setattr("prometheus.providers.locality.is_home_address", lambda _url: False)
    return start("openai_compatible")


@pytest.mark.parametrize("call", ANY_CALL)
@pytest.mark.parametrize("line", [{}, {"thinking": "auto"}, {"suppress_thinking": True}, {"suppress_thinking": False}])
async def test_a_public_address_is_sent_nothing_about_thinking(far: Any, line: dict[str, Any], call: dict[str, Any]) -> None:
    await ask(ProviderRegistry.create(far.config(**line)), **call)
    assert len(far.asked) == 1 and not far.asked[0].keys() & {TEMPLATE, EFFORT}


@pytest.mark.parametrize("call", ANY_CALL)
@pytest.mark.parametrize("word", ["on", "off"])
async def test_until_the_owner_chooses(far: Any, word: str, call: dict[str, Any]) -> None:
    await ask(ProviderRegistry.create(far.config(thinking=word)), **call)
    assert asks(far.asked[0]) is (word == "on" and call in (CHAT, CODING))


@pytest.mark.parametrize(("provider", "address", "own"), [
    ("openai_compatible", "https://models.example.com/v1", False), ("openai_compatible", "http://8.8.8.8:8000/v1", False),
    ("openai_compatible", "http://192.168.1.9:8000/v1", True), ("openai_compatible", "http://box.lan:8000/v1", True),
    ("vllm", "https://models.example.com/v1", True),        # local by name, as everywhere (providers/locality.py)
])
def test_the_address_decides(provider: str, address: str, own: bool) -> None:
    old = {"provider": provider, "base_url": address, "model": "m", "suppress_thinking": True}
    client = ProviderRegistry.create(old)
    assert client._may_be_asked() is own and client.configured_thinking == (th.CHATS_OFF if own else None)


async def test_the_app_can_choose_for_a_public_address_and_undo_it(
    far: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    d = Daemon(tmp_path, yaml.safe_dump({"model": far.config(suppress_thinking=True)}), monkeypatch)
    now = d.call("GET", "/api/model/thinking")
    assert (now["available"], now["thinking"], now["source"], now["reason"]) == (True, "auto", "default", "not_home")
    for word, said in (("off", False), ("auto", None)):
        d.call("PUT", "/api/model/thinking", {"thinking": word})
        await ask(d.main, **SIDE)
        assert asks(far.asked[-1]) is said


# ── a server that refuses a field ────────────────────────────────────────────


@pytest.mark.parametrize("call", [CHAT, SIDE])
@pytest.mark.parametrize(("refuses", "keeps"), [({EFFORT}, {TEMPLATE}), ({TEMPLATE}, {EFFORT}), ({TEMPLATE, EFFORT}, set())])
async def test_only_the_refused_field_is_dropped(start: Any, call: dict[str, Any], refuses: set[str], keeps: set[str]) -> None:
    engine = start("vllm")
    engine.refuses = refuses
    provider = ProviderRegistry.create(engine.config(thinking="off"))
    first = await ask(provider, **call)
    before = len(engine.asked)
    await ask(ProviderRegistry.create(engine.config(thinking="off")), **call)   # a second client of the same server
    assert first.message.text and len(engine.asked) == before + 1
    assert engine.asked[-1].keys() & {TEMPLATE, EFFORT} == keeps
    found = th.switch_of(provider.thinking_server, "m").result
    assert found == (th.REFUSED if not keeps else th.UNKNOWN)


async def test_a_server_that_refuses_on_still_answers(start: Any) -> None:
    engine = start("tensorfold")
    engine.refuses = {TEMPLATE}
    provider = ProviderRegistry.create(engine.config(thinking="on"))
    assert (await ask(provider)).message.text
    assert (await ask(provider)).thinking_asked is None
    assert [TEMPLATE in b for b in engine.asked] == [True, False, False]


async def test_ollama_that_refuses_think_still_answers(start: Any) -> None:
    engine = start("ollama")
    engine.refuses = {"think"}
    provider = ProviderRegistry.create(engine.config(thinking="off"))
    assert (await ask(provider)).message.text
    assert th.switch_of(provider.thinking_server, "m").result == th.REFUSED


@pytest.mark.parametrize("kind", LOCAL)
async def test_side_calls_get_room_where_thinking_cannot_be_turned_off(start: Any, kind: str) -> None:
    engine = start(kind)
    engine.can_stop = False
    provider = ProviderRegistry.create(engine.config(thinking="auto"))
    for call in (SIDE, SIDE, CHAT):
        await ask(provider, **call)
    room = [b["options"]["num_predict"] if kind == "ollama" else b["max_tokens"] for b in engine.asked]
    assert room == [24, 24 + th.ROOM_TO_THINK, 24]
    assert th.switch_of(provider.thinking_server, "m").result == th.ALWAYS_ON


@pytest.mark.parametrize(("reply", "thinks"), [
    ("Let me add them.\n</think>\n\n21", True),
    ("<think>\nLet me add them.\n</think>\n\n21", True),
    ("<think>Let me add them.</think>\n21", True),
    ("<think>\n\n</think>\n\n21", False),
    ("21", False),
    ("The model writes `</think>` when it is done.", False),
    ("<think> and </think> are the two tags.", False),
    ("Put it like this:\n<think>\nyour steps\n</think>\nand then the answer.", False),
])
def test_a_reply_about_the_tag_is_not_taken_for_thinking(reply: str, thinks: bool) -> None:
    th.saw_thinking("vllm http://127.0.0.1:9", "m", ConversationMessage(role="assistant", content=[TextBlock(text=reply)]))
    assert (th.switch_of("vllm http://127.0.0.1:9", "m").result == th.ALWAYS_ON) is thinks


# ── does it work? ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", LOCAL)
@pytest.mark.parametrize(("rules", "result", "default"), [
    ({}, th.WORKS, True),
    ({"default": False}, th.WORKS, False),
    ({"can_stop": False}, th.ALWAYS_ON, True),
    ({"default": False, "can_start": False}, th.ALWAYS_OFF, False),
    ({"as_text": "<think>\n"}, th.WORKS, True),
    ({"as_text": " "}, th.WORKS, True),        # the prompt holds the first tag, so the reply has only the last
    ({"as_text": " ", "can_stop": False}, th.ALWAYS_ON, True),
    ({"cut": True}, th.WORKS, True),
    ({"cut": True, "can_stop": False}, th.UNKNOWN, None),
])
async def test_what_the_check_finds(start: Any, kind: str, rules: dict[str, Any], result: str, default: bool | None) -> None:
    engine = start(kind)
    for name, value in rules.items():
        setattr(engine, name, value)
    if kind == "ollama" and rules.get("cut"):
        pytest.skip("Ollama puts thinking in a field of its own")
    if kind == "lm_studio" and rules == {"default": False}:
        pytest.skip("LM Studio reads no field that turns thinking on")
    provider = ProviderRegistry.create(engine.config())
    found = await tc.check(provider, "m")
    assert (found.result, found.default) == (result, default)
    assert len(engine.asked) <= 3 and all((b.get("max_tokens") or b["options"]["num_predict"]) == 64 for b in engine.asked)


async def test_a_server_that_refuses_every_field_is_refused_and_asked_afresh_each_time(start: Any) -> None:
    engine = start("vllm")
    engine.refuses = {TEMPLATE, EFFORT}
    provider = ProviderRegistry.create(engine.config())
    assert (await tc.check(provider, "m")).result == th.REFUSED
    engine.refuses = set()          # the owner updated the server
    assert (await tc.check(provider, "m")).result == th.WORKS
    await ask(provider, **SIDE)
    assert {TEMPLATE, EFFORT} <= engine.asked[-1].keys()


async def test_a_server_that_does_not_answer_is_unknown_and_changes_nothing_that_was_known() -> None:
    provider = ProviderRegistry.create({"provider": "vllm", "base_url": "http://127.0.0.1:9/v1", "model": "m"})
    provider.stream_message = _fails                                                  # type: ignore[method-assign]
    assert (await tc.check(provider, "m")).reason == "no_answer"
    th.record(provider.thinking_server, "m", th.Switch(th.WORKS, True, reason=""))
    assert (await tc.check(provider, "m")).result == th.WORKS


async def _fails(_request: ApiMessageRequest) -> Any:
    raise ConnectionError("away")
    yield


async def settled() -> None:
    while tasks := [t for t in asyncio.all_tasks() if t.get_name().startswith("thinking-check")]:
        await asyncio.wait(tasks)


@pytest.mark.parametrize("kind", ["vllm", "tensorfold", "llama_cpp"])
async def test_a_server_with_its_one_model_is_asked_at_start(start: Any, kind: str) -> None:
    engine = start(kind)
    provider = ProviderRegistry.create(engine.config())
    assert tc.start(provider, "m") is not None
    await settled()
    assert th.switch_of(provider.thinking_server, "m").result == th.WORKS


@pytest.mark.parametrize("kind", ["vllm", "tensorfold", "llama_cpp"])
async def test_a_main_model_on_a_saved_machine_hears_nothing_until_the_first_reply(start: Any, kind: str) -> None:
    engine = start(kind)
    provider = ProviderRegistry.create(engine.config())
    saved = {th.server_key(kind, engine.config()["base_url"] + "/"), "vllm http://127.0.0.1:9"}
    assert tc.start(provider, "m", saved) is None
    await settled()
    assert not engine.asked and not engine.looked
    await ask(provider)
    tc.after_reply(provider, "m", "m")
    await settled()
    assert th.switch_of(provider.thinking_server, "m").result == th.WORKS


@pytest.mark.parametrize("kind", ["lm_studio", "ollama", "openai_compatible"])
async def test_a_server_that_loads_on_demand_hears_nothing_until_the_first_reply(start: Any, kind: str) -> None:
    engine = start(kind, loaded=("other",), models=("m", "other"))
    provider = ProviderRegistry.create(engine.config())
    assert tc.start(provider, "m") is None
    await settled()
    assert not engine.asked and not engine.looked
    await ask(provider)
    tc.after_reply(provider, "m", "m")
    await settled()
    assert engine.loads == ["m"]            # the owner's message did that, and nothing after it
    assert th.switch_of(provider.thinking_server, "m").result == th.WORKS


@pytest.mark.parametrize("kind", ["lm_studio", "ollama", "openai_compatible"])
async def test_a_model_that_was_pushed_out_meanwhile_is_left_out(start: Any, kind: str) -> None:
    engine = start(kind, models=("m", "other"))
    provider = ProviderRegistry.create(engine.config())
    tc.start(provider, "m")
    await ask(provider)
    engine.loaded[:] = ["other"]
    th.note_use(provider.thinking_server, "other")
    asked = len(engine.asked)
    tc.after_reply(provider, "m", "m")
    await settled()
    assert len(engine.asked) == asked and not engine.loads
    _, why = await tc.check_again(provider, "m")
    assert why == "not_loaded" and len(engine.asked) == asked and not engine.loads


async def test_the_check_stops_when_another_model_is_used_in_the_middle(start: Any) -> None:
    engine = start("lm_studio", models=("m", "other"))
    provider = ProviderRegistry.create(engine.config())
    plain = provider.stream_message

    async def then_another(request: ApiMessageRequest) -> Any:
        async for event in plain(request):
            th.note_use(provider.thinking_server, "other")
            yield event

    provider.stream_message = then_another
    assert (await tc.check(provider, "m")).result == th.UNKNOWN
    assert len(engine.asked) == 1


@pytest.mark.parametrize(("owner", "models", "status"), [
    ("llama-swap", ("m",), None), ("llama-swap", ("m", "n"), None), ("llamacpp", ("m", "n"), "unloaded")])
async def test_a_program_that_loads_models_behind_llama_cpps_name_is_not_asked_at_start(
    start: Any, owner: str, models: tuple[str, ...], status: str | None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tc, "LOOK_S", 0.0)
    monkeypatch.setattr(tc, "LOOKS", 3)
    engine = start("llama_cpp", loaded=(), models=models)
    engine.owner, engine.router_status = owner, status
    tc.start(ProviderRegistry.create(engine.config()), "m")
    await settled()
    assert engine.looked == 3 and not engine.asked


async def test_nothing_is_checked_outside_the_daemon_nor_on_a_server_away_from_home(start: Any) -> None:
    engine = start("vllm")
    provider = ProviderRegistry.create(engine.config())
    tc.after_reply(provider, "m", "m")
    away = ProviderRegistry.create({"provider": "openai_compatible", "base_url": "https://models.example.com/v1", "model": "m"})
    assert tc.start(away, "m") is None
    tc.after_reply(away, "m", "m")
    await settled()
    assert not engine.asked
    assert (await tc.check_again(away, "m"))[1] == "not_home"


async def test_a_model_is_asked_once_and_again_when_another_one_answers_under_its_name(start: Any) -> None:
    engine = start("llama_cpp")
    provider = ProviderRegistry.create(engine.config())
    tc.start(provider, "m")
    await settled()
    for served in ("m", "m"):
        tc.after_reply(provider, "m", served)
        await settled()
    assert len(engine.asked) == 3
    engine.can_stop = False
    for _ in range(3):
        tc.after_reply(provider, "m", "n")
        await settled()
    assert th.switch_of(provider.thinking_server, "m").result == th.ALWAYS_ON
    assert len(engine.asked) < 9


async def test_ollama_keeps_the_window_it_has_loaded(start: Any) -> None:
    """Another window would make Ollama load the model again."""
    engine = start("ollama")
    await tc.check(ProviderRegistry.create(engine.config()), "m")
    assert [b["options"]["num_ctx"] for b in engine.asked] == [32768] * 3


# ── the API ──────────────────────────────────────────────────────────────────


class Daemon:
    def __init__(self, tmp: Path, text: str, monkeypatch: pytest.MonkeyPatch) -> None:
        self.path = tmp / "prometheus.yaml"
        self.path.write_text(text, encoding="utf-8")
        self.config = yaml.safe_load(text)
        self.config["web"] = {"api_token": "tok"}
        self.registry = BackendRegistry.from_config(self.config)
        monkeypatch.setenv("SOME_KEY", "test")
        self.main = ProviderRegistry.create(self.config["model"])
        self.router = ModelRouter(RouterConfig(), primary_provider=self.main, primary_model="m",
                                  primary_adapter=_build_adapter_for(self.config["model"]["provider"]))
        self.app = create_app(self.config, backend_registry=self.registry, model_router=self.router, local_model="m",
                              agent_loop=SimpleNamespace(_provider=self.main, _fallback=None))
        self.app.state.config_path = str(self.path)
        self.http = TestClient(self.app, client=("127.0.0.1", 50123))

    def call(self, method: str, path: str, body: Any = None, status: int = 200) -> dict[str, Any]:
        got = self.http.request(method, path, json=body, headers={"Authorization": "Bearer tok"})
        assert got.status_code == status, got.text
        assert got.headers["cache-control"] == "no-store"
        return got.json()

    @property
    def saved(self) -> dict[str, Any]:
        return yaml.safe_load(self.path.read_text(encoding="utf-8"))


def home(engine: Engine, box: Engine, main: str = "") -> str:
    """A file with a main model and one saved machine, and comments nobody may lose."""
    return (f"# mine\nmodel:\n  provider: {engine.kind}   # at home\n  base_url: {engine.config()['base_url']}\n  model: m\n{main}"
            f"\nbackends:\n  # the big one\n  box:\n    provider: {box.kind}\n    base_url: {box.config()['base_url']}\n    model: m\n")


async def test_the_main_model_is_changed_without_a_restart(start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, box = start("lm_studio"), start("vllm")
    d = Daemon(tmp_path, home(engine, box), monkeypatch)
    assert d.call("GET", "/api/model/thinking") == {
        "available": True, "model": "m", "machine": None, "restart_needed": False, "thinking": "auto", "source": "default",
        "switch": "unknown", "default": None, "chats_think": None, "checked_at": None, "reason": "no_reply_yet",
        "detail": "Not checked yet. That happens after the model's next answer."}
    assert not engine.asked and not engine.looked
    now = d.call("PUT", "/api/model/thinking", {"thinking": "off"})
    assert (now["thinking"], now["source"], now["chats_think"], now["restart_needed"]) == ("off", "config", False, False)
    await ask(d.main)
    assert asks(engine.asked[-1]) is False
    assert d.saved["model"]["thinking"] == "off" and "thinking" not in d.saved["backends"]["box"]
    assert all(c in d.path.read_text() for c in ("# mine", "# at home", "# the big one"))
    checked = d.call("POST", "/api/model/thinking/check")
    assert (checked["checked"], checked["switch"], checked["default"], checked["reason"]) == (True, "works", "on", "")
    assert checked["checked_at"].endswith("Z")
    assert d.call("GET", "/api/model")["pending"] is False


async def test_a_saved_machine_that_is_off_can_be_changed(start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, box = start("llama_cpp"), start("tensorfold")
    d = Daemon(tmp_path, home(engine, box), monkeypatch)
    d.router.set_override("chat-1", d.registry.get("box").provider_config())
    before = d.router.route("hi", {"session_id": "chat-1"}).provider
    assert before.configured_thinking is None
    box.server.shutdown()
    box.server.server_close()
    now = d.call("PUT", "/api/backends/box/thinking", {"thinking": "on"})
    assert (now["thinking"], now["machine"], now["chats_think"]) == ("on", "box", True)
    assert d.saved["backends"]["box"]["thinking"] == "on" and "thinking" not in d.saved["model"]
    assert d.router.route("hi", {"session_id": "chat-1"}).provider.configured_thinking == "on"
    assert d.main.configured_thinking is None
    assert d.call("POST", "/api/backends/box/thinking/check")["reason"] == "not_loaded"


@pytest.mark.parametrize("where", ["/api/model/thinking", "/api/backends/box/thinking"])
async def test_a_main_model_that_is_a_saved_machine_has_one_setting(
    start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str,
) -> None:
    engine = start("vllm")
    d = Daemon(tmp_path, home(engine, engine), monkeypatch)
    now = d.call("PUT", where, {"thinking": "off"})
    assert (now["machine"], now["thinking"]) == ("box", "off")
    assert d.saved["model"]["thinking"] == d.saved["backends"]["box"]["thinking"] == "off"
    assert d.main.configured_thinking == d.registry.get("box").thinking == "off"
    assert [d.call("GET", p)["thinking"] for p in ("/api/model/thinking", "/api/backends/box/thinking")] == ["off", "off"]


async def test_every_machine_carries_the_same_block_in_the_list(start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, box = start("ollama"), start("vllm")
    d = Daemon(tmp_path, home(engine, box), monkeypatch)
    rows = {r["name"]: r["thinking"] for r in d.call("GET", "/api/backends")["backends"]}
    assert rows == {"local": d.call("GET", "/api/model/thinking"), "box": d.call("GET", "/api/backends/box/thinking")}
    assert rows["local"]["chats_think"] is False     # Ollama is asked for none as long as nobody chooses
    d.call("PUT", "/api/backends/box/thinking", {"thinking": "off"})
    edited = d.call("PUT", "/api/backends/box", {"context_limit": 65536})["backend"]
    assert edited["thinking"]["thinking"] == d.saved["backends"]["box"]["thinking"] == "off"   # another edit keeps it


async def test_choosing_a_machine_as_the_main_model_takes_its_setting_along(
    start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, box = start("vllm"), start("tensorfold")
    d = Daemon(tmp_path, home(engine, box, "  thinking: on\n"), monkeypatch)
    d.call("PUT", "/api/backends/box/thinking", {"thinking": "off"})
    d.call("PUT", "/api/model", {"backend": "box"})
    assert d.saved["model"]["thinking"] == "off"
    assert d.saved["backends"]["home"]["thinking"] == "on"       # and the way back keeps its own
    d.call("PUT", "/api/model/thinking", {"thinking": "auto"})   # the one that still runs, not the one that waits
    assert d.saved["model"]["thinking"] == "off" and d.saved["backends"]["home"]["thinking"] == "auto"


@pytest.mark.parametrize(("line", "kind", "shown", "source", "chats"), [
    ("  suppress_thinking: true\n", "vllm", "off", "suppress_thinking", False),
    ("  suppress_thinking: false\n", "vllm", "on", "suppress_thinking", True),
    ("  suppress_thinking: true\n", "llama_cpp", "auto", "suppress_thinking", False),
    ("  suppress_thinking: false\n", "llama_cpp", "on", "suppress_thinking", None),
    ("  suppress_thinking: true\n  thinking: on\n", "vllm", "on", "config", True),
])
async def test_what_an_old_line_shows(start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str, kind: str,
                                      shown: str, source: str, chats: bool | None) -> None:
    engine = start(kind)
    got = Daemon(tmp_path, home(engine, start("vllm"), line), monkeypatch).call("GET", "/api/model/thinking")
    assert (got["thinking"], got["source"], got["chats_think"]) == (shown, source, chats)


async def test_a_cloud_main_model_has_no_switch(start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = start("vllm")
    text = ("model:\n  provider: openai\n  model: gpt-4o\n  api_key_env: SOME_KEY\n"
            f"backends:\n  box:\n    provider: vllm\n    base_url: {box.url}/v1\n")
    d = Daemon(tmp_path, text, monkeypatch)
    got = d.call("GET", "/api/model/thinking")
    assert (got["available"], got["reason"]) == (False, "cloud")
    assert d.call("PUT", "/api/model/thinking", {"thinking": "off"}, 409)["error"] == "no_thinking_switch"
    assert d.call("POST", "/api/model/thinking/check", status=409)["error"] == "no_thinking_switch"
    assert d.path.read_text() == text
    assert d.call("PUT", "/api/backends/box/thinking", {"thinking": "off"})["thinking"] == "off"


@pytest.mark.parametrize("body", [None, {}, {"thinking": "maybe"}, {"thinking": True}, {"thinking": ["off"]}, {"thinking": "off", "x": 1}, ["off"]])
async def test_a_bad_request_changes_nothing(start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: Any) -> None:
    d = Daemon(tmp_path, home(start("vllm"), start("vllm")), monkeypatch)
    before = d.path.read_text()
    assert d.call("PUT", "/api/model/thinking", body, 400)["error"] == "invalid_request"
    assert d.call("PUT", "/api/backends/nobody/thinking", {"thinking": "off"}, 404)["error"] == "unknown_backend"
    d.app.state.config_path = None
    assert d.call("PUT", "/api/model/thinking", {"thinking": "off"}, 409)["error"] == "no_config_file"
    assert d.path.read_text() == before and d.main.configured_thinking is None


async def test_a_switch_to_another_main_model_that_waits_for_a_restart(
    start: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, box = start("vllm"), start("vllm")
    d = Daemon(tmp_path, home(engine, box), monkeypatch)
    d.path.write_text(d.path.read_text().replace(engine.url, "http://127.0.0.1:9"), encoding="utf-8")   # by hand
    before = d.path.read_text()
    assert d.call("PUT", "/api/model/thinking", {"thinking": "off"}, 409)["error"] == "restart_first"
    assert d.path.read_text() == before and d.main.configured_thinking is None


def test_only_the_owner_may_use_it() -> None:
    from prometheus.web.route_access import OPERATOR_ONLY

    for base in ("/api/model/thinking", "/api/backends/{name}/thinking"):
        assert {("GET", base), ("PUT", base), ("POST", f"{base}/check")} <= set(OPERATOR_ONLY)


def test_doctor_says_when_a_line_is_not_read() -> None:
    from prometheus.cli.doctor import check_thinking

    assert check_thinking({"model": {"suppress_thinking": True}}) is None
    assert check_thinking({"model": {"thinking": False}}) is None
    both = check_thinking({"model": {"thinking": False, "suppress_thinking": True}})
    assert both is not None and "delete that line" in both.message and "thinking is off" in both.message
    bad = check_thinking({"model": {"thinking": "sometimes"}})
    assert bad is not None and "'sometimes'" in bad.message and bad.status == "warning"
    away = {"provider": "openai_compatible", "base_url": "https://models.example.com/v1", "suppress_thinking": True}
    unread = check_thinking({"model": away})
    assert unread is not None and "public address" in unread.message and unread.status == "warning"
    assert check_thinking({"model": {**away, "base_url": "http://192.168.1.9:8000/v1"}}) is None
