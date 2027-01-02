"""LM Studio gives a model a small window and says so only once it is loaded (2026-12-31 engine audit, 1 and 11).

With its usual 8,192 tokens, Prometheus's own instructions fill the window: replies came back empty, or every message was
refused with advice that could not help. A chat bigger than the window lost its oldest messages without a word. Now
setup, ``oara doctor`` and the chat say what is wrong and what to set, and a bigger window is used without a restart.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from prometheus.context.compactor import ContextCompactor
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage
from prometheus.engine.stream_events import AssistantTurnComplete
from prometheus.providers.backends import BackendRegistry
from prometheus.providers.loaded_window import NOT_LOADED_TEXT, read_too_little, setup_note, small_window_text, would_fit
from prometheus.providers.registry import ProviderRegistry

SMALL, ENOUGH = 8_192, 32_768
SAYS = ("LM Studio loaded this model with 8,192 tokens of context, and Prometheus needs 24,576. "
        "In LM Studio, set the model's context length to 24,576 or more and load it again.")


class LMStudio:
    """Loads its model at the first message, tells the window only then, and drops what does not fit."""

    def __init__(self) -> None:
        self.setting, self.loaded, self.app, self.model = SMALL, None, "lm_studio", "m"
        self.window: int | None = None  # a plain server: the window it states
        self.reads, self.chats, self.says = None, 0, "Hello."
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: str, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body.encode())))
                self.end_headers()
                self.wfile.write(body.encode())

            def do_GET(self) -> None:
                row: dict[str, Any] = {"id": outer.model, "object": "model"}
                if self.path == "/api/v0/models" and outer.app == "lm_studio":
                    row |= {"type": "llm", "state": "loaded" if outer.loaded else "not-loaded", "max_context_length": 262_144}
                    if outer.loaded:
                        row["loaded_context_length"] = outer.loaded
                elif self.path == "/v1/models":
                    row |= {"context_length": outer.window} if outer.window else {}
                else:
                    self._send(404, "{}")
                    return
                self._send(200, json.dumps({"object": "list", "data": [row]}))

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.chats += 1
                outer.loaded = outer.loaded or outer.setting
                read = outer.reads or len(body) // 4
                events = [{"model": "m", "choices": [{"delta": {"content": outer.says}, "finish_reason": None}]},
                          {"model": "m", "choices": [{"delta": {}, "finish_reason": "stop"}]},
                          {"model": "m", "choices": [], "usage": {"prompt_tokens": read, "completion_tokens": 3}}]
                self._send(200, "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n", "text/event-stream")

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        threading.Thread(target=self._http.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def config(self) -> dict[str, Any]:
        return {"model": {"provider": self.app, "base_url": self.url, "model": self.model},
                "context": {"effective_limit": 24_000}, "compaction": {"enabled": True}}


@pytest.fixture
def studio() -> Iterator[LMStudio]:
    server = LMStudio()
    yield server
    server.close()


class Chat:
    """One conversation in a daemon that started before the model was loaded."""

    def __init__(self, server: LMStudio, *, system: int = 1_000) -> None:
        config = server.config()
        provider = ProviderRegistry.create(config["model"])
        self.registry = BackendRegistry.from_config(config)
        self.compactor = ContextCompactor.from_config(config, provider=provider, model="m", registry=self.registry)
        assert self.compactor is not None
        self.context = LoopContext(provider=provider, model="m", system_prompt="rule " * (system * 4 // 5),
                                   max_tokens=256, compactor=self.compactor)
        self.messages: list[ConversationMessage] = []

    async def say(self, text: str) -> str:
        self.messages.append(ConversationMessage.from_user_text(text))
        done = [e async for e, _ in run_loop(self.context, self.messages, surface="cli", session_id="s")
                if isinstance(e, AssistantTurnComplete)]
        return done[-1].message.text or ""


async def test_the_first_reply_says_it_once(studio: LMStudio) -> None:
    chat = Chat(studio)
    assert await chat.say("Hi") == f"Hello.\n\n⚠ {SAYS}"
    assert chat.compactor.limit_for("m") == SMALL
    assert await chat.say("Hi again") == "Hello."


async def test_a_chat_that_cannot_fit_is_told_what_to_change_and_goes_on_once_it_is(studio: LMStudio) -> None:
    chat = Chat(studio, system=9_000)
    await chat.say("Hi")
    asked = studio.chats
    said = await chat.say("And now?")
    assert said.startswith("This chat is too long") and SAYS in said and said.count("8,192") == 1
    assert studio.chats == asked  # nothing was sent
    studio.loaded = None  # the owner changed it in LM Studio, where only the next message loads the model
    studio.setting = ENOUGH
    assert await chat.say("And now?") == "Hello."
    assert chat.compactor.limit_for("m") == ENOUGH


async def test_a_bigger_window_that_is_loaded_already_is_used_at_once(studio: LMStudio) -> None:
    chat = Chat(studio, system=9_000)
    await chat.say("Hi")
    studio.loaded = ENOUGH
    assert await chat.say("And now?") == "Hello."


async def test_an_empty_reply_says_why(studio: LMStudio) -> None:
    studio.says = ""
    said = await Chat(studio).say("Hi")
    assert "empty response twice" in said and SAYS in said


async def test_text_left_out_is_said(studio: LMStudio) -> None:
    studio.setting, studio.reads = 26_000, 4_000
    said = await Chat(studio, system=30_000).say("Hi")
    assert said.startswith("Hello.\n\n⚠ LM Studio read only about 4,000 of the 30,") and "may have missed things" in said


async def test_a_window_made_smaller_in_the_middle_of_a_chat_is_noticed(studio: LMStudio) -> None:
    """It still reads more than half, which the first reply alone could not tell from counting differently."""
    studio.setting = 48_000
    chat = Chat(studio, system=20_000)
    assert await chat.say("Hi") == "Hello."
    studio.loaded = 26_000
    chat.messages += [ConversationMessage.from_user_text("note " * 8_000), ConversationMessage(role="assistant", content=[])]
    studio.reads = 20_000
    said = await chat.say("And now?")
    assert "LM Studio read only about 20,000 of the" in said
    assert chat.compactor.limit_for("m") == 26_000


async def test_text_that_counts_for_little_is_not_taken_for_missing(studio: LMStudio) -> None:
    studio.loaded, studio.reads = ENOUGH, 4_000
    assert await Chat(studio, system=12_000).say("Hi") == "Hello."  # all of it fits in the window


async def test_nothing_is_said_about_a_window_that_will_do(studio: LMStudio) -> None:
    studio.setting = ENOUGH
    chat = Chat(studio)
    assert await chat.say("Hi") == "Hello."
    assert chat.compactor.limit_for("m") == ENOUGH


async def test_the_rest_of_the_daemon_hears_of_it_and_the_server_is_asked_once(studio: LMStudio) -> None:
    chat, heard, asked = Chat(studio), [], []
    chat.compactor.window_listeners.append(heard.append)
    probe = chat.registry.probe

    async def counted(name: str, *, force: bool = False) -> Any:
        asked.append(name)
        return await probe(name, force=force)

    chat.registry.probe = counted  # type: ignore[method-assign]
    studio.setting = ENOUGH
    for _ in range(3):
        await chat.say("Hi")
    assert (heard, asked) == ([ENOUGH], ["local"])


@pytest.mark.parametrize("window", [None, 48_000])
async def test_a_plain_server_is_believed_when_it_states_a_window(studio: LMStudio, window: int | None) -> None:
    studio.app, studio.window = "openai_compatible", window
    chat = Chat(studio)
    assert await chat.say("Hi") == "Hello."
    assert chat.compactor.limit_for("m") == (window or 24_000)


async def test_a_cloud_model_is_left_alone(studio: LMStudio) -> None:
    chat = Chat(studio)
    assert await chat.compactor.server_after_reply("a-cloud-model") is None
    assert not chat.registry.status("local").probed


# ── setup and doctor ─────────────────────────────────────────────────────────


def test_setup_says_it_before_and_after_the_model_is_loaded(studio: LMStudio) -> None:
    assert setup_note(studio.config()) == NOT_LOADED_TEXT
    studio.loaded = SMALL
    assert setup_note(studio.config()) == SAYS
    studio.loaded = ENOUGH
    assert setup_note(studio.config()) == ""
    assert studio.chats == 0  # looking never loads a model


def test_setup_is_not_stopped_by_a_server_that_is_away(studio: LMStudio) -> None:
    config = studio.config()
    config["model"]["base_url"] = "http://127.0.0.1:9"
    assert setup_note(config) == ""
    assert setup_note({"model": {"provider": "anthropic", "model": "x"}}) == ""


def test_quick_setup_prints_it(studio: LMStudio, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    from prometheus.cli.init import run_init

    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    studio.loaded = SMALL
    assert run_init(noninteractive=True, target_dir=tmp_path, candidates=[
        {"name": "LM Studio", "url": studio.url, "models_path": "/v1/models", "provider": "lm_studio"}])
    out = capsys.readouterr().out
    assert SAYS in out and out.index(SAYS) < out.index("Setup complete")


def test_doctor_has_a_row_for_each_server_that_says(studio: LMStudio) -> None:
    from prometheus.cli.doctor import check_context_windows

    studio.loaded = SMALL
    config = studio.config() | {"backends": {"desk": {"provider": "lm_studio", "base_url": studio.url}}}
    assert [(r.name, r.status, r.message) for r in check_context_windows(config)] == [
        ("Context window", "warning", SAYS), ("Context window (desk)", "warning", SAYS)]
    studio.loaded = ENOUGH
    assert [(r.status, r.message) for r in check_context_windows(studio.config())] == [("ok", "32,768 tokens")]


# ── the words ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("provider", "window", "says"), [
    ("lm_studio", SMALL, SAYS),
    ("lm_studio", 24_576, ""),
    ("lm_studio", None, ""),
    ("ollama", SMALL, ""),  # it loads the window each request asks for
    ("vllm", SMALL, "vLLM loaded this model with 8,192 tokens of context, and Prometheus needs 24,576. "
                    "Start it with a context window of 24,576 or more."),
    ("openai_compatible", SMALL, "The model server loaded this model with 8,192 tokens of context, and Prometheus needs 24,576. "
                                 "Start it with a context window of 24,576 or more."),
])
def test_what_is_said_about_a_window(provider: str, window: int | None, says: str) -> None:
    assert small_window_text(provider, window) == says


@pytest.mark.parametrize(("provider", "read", "sent", "usual", "cut"), [
    ("lm_studio", 5_000, 12_000, 0.0, True),
    ("lm_studio", 9_000, 12_000, 0.0, False),  # counted differently, perhaps
    ("lm_studio", 9_000, 12_000, 1.1, True),  # but not in a chat where it read all of it before
    ("lm_studio", 100, 2_000, 0.0, False),  # too little to tell
    ("lm_studio", 0, 12_000, 0.0, False),  # no count at all
    ("vllm", 4_000, 12_000, 0.0, False),  # refuses instead of dropping
])
def test_when_a_cut_is_suspected(provider: str, read: int, sent: int, usual: float, cut: bool) -> None:
    assert read_too_little(provider, read, sent, usual) is cut


def test_a_cut_is_claimed_only_when_the_chat_does_not_fit() -> None:
    assert would_fit(32_768, 12_000) and not would_fit(12_500, 12_000) and not would_fit(None, 12_000)
