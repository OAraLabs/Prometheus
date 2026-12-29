"""A llama.cpp or Ollama address names the same server with or without a trailing ``/v1``.

Those two are asked at their server's root and Prometheus adds each path (``/props``, ``/api/chat``, ``/v1/…``), so an
OpenAI-style address (``http://gpu-box:8080/v1``) passed ``POST /api/backends/check``, was saved, and then always read
as down: the probe asked for ``/v1/props``. ``providers.registry.provider_base_url`` drops that one ``/v1`` for both,
and the check, a save, the probe, a chat, an entry already in the file and the main model all read the address through
it. vLLM, LM Studio, TensorFold and other OpenAI-compatible servers keep theirs.

The stand-ins answer exact paths only. One that matches by the end of the path answers ``/v1/props`` too, and hides
the bug.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("fastapi")

from prometheus.__main__ import _detect_served_model, _detect_tool_template_or_none  # noqa: E402
from prometheus.bots.manifest import BotManifestError, assert_provider_matches_manifest  # noqa: E402
from prometheus.engine.fallback import build_fallback_target  # noqa: E402
from prometheus.engine.messages import ConversationMessage  # noqa: E402
from prometheus.gym.runner import preflight_endpoint  # noqa: E402
from prometheus.providers.backends import BackendRegistry, BackendSpec, probe_backend  # noqa: E402
from prometheus.providers.base import ApiMessageCompleteEvent, ApiMessageRequest  # noqa: E402
from prometheus.providers.registry import (  # noqa: E402
    LOCAL_PROVIDERS,
    ProviderRegistry,
    provider_base_url,
    resolve_model_base_url,
)
from tests.test_home_machines_api import _isolated_env, _make_world  # noqa: E402, F401

ROOTED = ("llama_cpp", "ollama")
KEEPS_V1 = ("lm_studio", "openai_compatible", "tensorfold", "vllm")
FORMS = pytest.mark.parametrize("tail", ["", "/", "/v1", "/v1/"], ids=["root", "slash", "v1", "v1-slash"])
MODEL = "served-7b"
_WINDOW = 65536


def _answers(provider: str) -> dict[tuple[str, str], Any]:
    """(method, exact path) -> JSON, for one app. Chat routes are written by the handler."""
    listed = {"object": "list", "data": [{"id": MODEL, "object": "model"}]}
    if provider == "llama_cpp":
        return {("GET", "/props"): {"default_generation_settings": {"n_ctx": _WINDOW}, "model_path": f"/m/{MODEL}",
                                    "chat_template": "{{ tools }}"},
                ("GET", "/v1/models"): listed}
    if provider == "ollama":
        return {("GET", "/api/version"): {"version": "0.23.0"},
                ("GET", "/api/tags"): {"models": [{"name": MODEL}]},
                ("GET", "/api/ps"): {"models": [{"name": MODEL, "context_length": _WINDOW}]},
                ("POST", "/api/show"): {"capabilities": ["completion", "tools"], "template": "{{ .Tools }}",
                                        "model_info": {"x.context_length": _WINDOW}},
                ("GET", "/v1/models"): listed}
    if provider == "vllm":
        return {("GET", "/version"): {"version": "0.11.2"},
                ("GET", "/v1/models"): {"data": [{"id": MODEL, "owned_by": "vllm", "max_model_len": _WINDOW}]}}
    if provider == "lm_studio":
        return {("GET", "/api/v0/models"): {"data": [{"id": MODEL, "type": "llm", "state": "loaded",
                                                      "loaded_context_length": _WINDOW,
                                                      "max_context_length": _WINDOW}]},
                ("GET", "/v1/models"): listed}
    if provider == "tensorfold":
        return {("GET", "/health"): {"version": "1.2.0"},
                ("GET", "/v1/models"): {"data": [{"id": MODEL, "owned_by": "tensorfold",
                                                  "context_length": _WINDOW}]}}
    return {("GET", "/v1/models"): listed}


class _Exact:
    """A stand-in for *provider* that answers its real paths, and 404 for every other one."""

    def __init__(self, provider: str) -> None:
        answers, chat = _answers(provider), "/api/chat" if provider == "ollama" else "/v1/chat/completions"
        self.asked: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _json(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _answer(self) -> None:
                outer.asked.append(self.path)
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if (self.command, self.path) == ("POST", chat):
                    self.send_response(200)
                    self.end_headers()
                    if provider == "ollama":
                        self.wfile.write(json.dumps({"model": MODEL, "message": {"role": "assistant", "content": "hi"},
                                                     "done": True, "done_reason": "stop"}).encode() + b"\n")
                        return
                    for delta, why in (({"role": "assistant", "content": "hi"}, None), ({}, "stop")):
                        chunk = {"id": "c", "model": MODEL,
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": why}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                found = answers.get((self.command, self.path))
                self._json(404 if found is None else 200, {"error": "not found"} if found is None else found)

            do_GET = do_POST = _answer  # noqa: N815

            def log_message(self, *_a: Any) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.root = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __enter__(self) -> "_Exact":
        threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def assert_only_real_paths(self) -> None:
        wrong = [p for p in self.asked if p.startswith(("/v1/v1", "/v1/props", "/v1/api", "//"))]
        assert not wrong, wrong


def _saved_form(provider: str, root: str, tail: str) -> str:
    """What each typed form is saved as: the root for llama.cpp and Ollama, what was typed for the rest."""
    return root if provider in ROOTED else f"{root}{tail}".rstrip("/")


def _reply(config: dict[str, Any]) -> str:
    async def go() -> str:
        provider = ProviderRegistry.create(config)
        request = ApiMessageRequest(model=MODEL, messages=[ConversationMessage.from_user_text("hello")],
                                    system_prompt="", max_tokens=16)
        async for event in provider.stream_message(request):
            if isinstance(event, ApiMessageCompleteEvent):
                return event.message.text
        return ""
    return asyncio.run(go())


# ── the rule ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("provider", ROOTED)
@pytest.mark.parametrize("url,want", [
    ("http://gpu-box:8080", "http://gpu-box:8080"),
    ("http://gpu-box:8080/", "http://gpu-box:8080"),
    ("http://gpu-box:8080/v1", "http://gpu-box:8080"),
    ("http://gpu-box:8080/v1/", "http://gpu-box:8080"),
    ("http://[::1]:8080/v1", "http://[::1]:8080"),
    ("https://gpu-box.example.ts.net/v1", "https://gpu-box.example.ts.net"),
    ("https://box.example.com/llama/v1", "https://box.example.com/llama"),   # behind a proxy path
    ("http://v1", "http://v1"),                                             # a machine called v1
    ("http://gpu-box:8080/av1", "http://gpu-box:8080/av1"),
    ("http://gpu-box:8080/v1beta", "http://gpu-box:8080/v1beta"),
    ("http://gpu-box:8080/v1/x", "http://gpu-box:8080/v1/x"),
    ("http://[bad/v1", "http://[bad/v1"),
    ("", ""), (None, ""),
])
def test_one_trailing_v1_is_dropped_for_the_two_that_add_their_own_path(provider, url, want):
    assert provider_base_url(provider, url) == want


@pytest.mark.parametrize("provider", [*KEEPS_V1, "openai", "anthropic", "stub", "", None])
def test_every_other_provider_keeps_its_address(provider):
    assert provider_base_url(provider, "http://gpu-box:8000/v1/") == "http://gpu-box:8000/v1"
    assert provider_base_url(provider, "http://gpu-box:8000") == "http://gpu-box:8000"


def test_every_local_provider_is_on_one_side_of_the_rule():
    assert LOCAL_PROVIDERS == {*ROOTED, *KEEPS_V1}


@pytest.mark.parametrize("provider", ROOTED)
@pytest.mark.parametrize("bad", [None, ["http://gpu-box:8080"], {"host": "gpu-box", "port": 8080}],
                         ids=["blank", "list", "map"])
def test_an_address_that_is_not_text_is_still_refused(provider, bad):
    """Building the provider fails, and a fallback or a router rule that cannot be built is left out."""
    entry = {"provider": provider, "model": MODEL, "base_url": bad}
    with pytest.raises(AttributeError):
        ProviderRegistry.create(entry)
    assert build_fallback_target({"provider": "anthropic", "fallback": entry}) is None


# ── check, save, probe, test and chat, against stand-in servers ──────────────


@FORMS
@pytest.mark.parametrize("provider", sorted(LOCAL_PROVIDERS))
def test_check_save_probe_test_and_chat_agree_on_the_address(tmp_path, monkeypatch, provider, tail):
    with _Exact(provider) as box:
        w = _make_world(tmp_path, monkeypatch, primary_url="http://127.0.0.1:9/v1")
        call = lambda method, path, **kw: w["client"].request(method, path, headers=w["headers"], **kw)  # noqa: E731
        want = _saved_form(provider, box.root, tail)

        check = call("POST", "/api/backends/check", json={"base_url": box.root + tail}).json()
        assert (check["ok"], check["provider"], check["base_url"]) == (True, provider, want), check

        put = call("PUT", "/api/backends/gpu_box", json={"base_url": box.root + tail})
        assert put.status_code == 200, put.text
        saved = yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["backends"]
        assert saved["gpu_box"]["base_url"] == want and saved["gpu_box"]["provider"] == provider

        rows = {r["name"]: r for r in call("GET", "/api/backends?refresh=1").json()["backends"]}
        assert (rows["gpu_box"]["ok"], rows["gpu_box"]["base_url"]) == (True, want), rows["gpu_box"]
        test = call("POST", "/api/backends/gpu_box/test").json()
        assert test["answers"] is True, test
        assert _reply(w["reg"].get("gpu_box").provider_config(MODEL)) == "hi"
        box.assert_only_real_paths()


@FORMS
@pytest.mark.parametrize("provider", sorted(LOCAL_PROVIDERS))
def test_a_machine_already_in_the_file_works_as_it_is_written(provider, tail):
    """Nobody has to edit an entry saved before this: it is read as the address its provider asks."""
    with _Exact(provider) as box:
        entry = {"provider": provider, "base_url": box.root + tail, "model": MODEL}
        reg = BackendRegistry.from_config({"model": {"provider": "anthropic"}, "backends": {"gpu_box": entry}})
        spec = reg.get("gpu_box")
        assert spec is not None and spec.base_url == _saved_form(provider, box.root, tail)
        status = asyncio.run(reg.probe("gpu_box", force=True))
        assert status.ok and status.model == MODEL and status.error is None
        assert _reply(spec.provider_config()) == "hi"
        box.assert_only_real_paths()


@pytest.mark.parametrize("provider", ROOTED)
def test_typing_both_forms_edits_one_machine_and_leaves_one_address(tmp_path, monkeypatch, provider):
    with _Exact(provider) as box:
        w = _make_world(tmp_path, monkeypatch, primary_url="http://127.0.0.1:9/v1")
        texts = []
        for tail in ("/v1", "", "/v1/"):
            put = w["client"].put("/api/backends/gpu_box", headers=w["headers"], json={"base_url": box.root + tail})
            assert put.status_code == 200, put.text
            texts.append(w["cfg_path"].read_text(encoding="utf-8"))
        assert texts[0] == texts[1] == texts[2] and texts[0].count(box.root) == 1


# ── the main model ──────────────────────────────────────────────────────────


@FORMS
@pytest.mark.parametrize("provider", sorted(LOCAL_PROVIDERS))
def test_the_main_model_works_with_either_form(provider, tail):
    with _Exact(provider) as box:
        model = {"provider": provider, "base_url": box.root + tail, "model": MODEL}
        want = _saved_form(provider, box.root, tail)
        assert resolve_model_base_url(model) == want
        reg = BackendRegistry.from_config({"model": model})
        assert reg.get("local").base_url == want
        assert asyncio.run(probe_backend(reg.get("local"), 5.0)).ok
        assert _reply(model) == "hi"
        preflight_endpoint({"model": model})
        if provider in ("llama_cpp", "tensorfold"):
            assert _detect_served_model(model) == MODEL
        if provider in ROOTED:
            assert _detect_tool_template_or_none(model).native is not None
        box.assert_only_real_paths()


@pytest.mark.parametrize("variable,provider", [("PROMETHEUS_LLAMA_CPP_URL", "llama_cpp"),
                                               ("PROMETHEUS_OLLAMA_URL", "ollama")])
def test_an_address_from_the_environment_is_read_the_same_way(monkeypatch, variable, provider):
    from prometheus.config.env_override import apply_env_overrides

    monkeypatch.setenv(variable, "http://gpu-box:9000/v1")
    config = apply_env_overrides({"model": {"provider": provider}})
    assert resolve_model_base_url(config["model"]) == "http://gpu-box:9000"


@pytest.mark.parametrize("provider", ROOTED)
@pytest.mark.parametrize("main_tail,saved_tail", [("/v1", ""), ("", "/v1"), ("/v1", "/v1"), ("", "")])
def test_the_main_model_and_a_saved_machine_are_one_machine(tmp_path, monkeypatch, provider, main_tail, saved_tail):
    """Switching away from own hardware saves it first, so there is a way back: not when it is saved already."""
    with _Exact(provider) as box, _Exact("vllm") as other:
        w = _make_world(tmp_path, monkeypatch, yaml_text=yaml.safe_dump({
            "model": {"provider": provider, "base_url": box.root + main_tail, "model": MODEL},
            "backends": {
                "gpu_box": {"provider": provider, "base_url": box.root + saved_tail, "model": MODEL},
                "other": {"provider": "vllm", "base_url": f"{other.root}/v1", "model": MODEL},
            },
        }))
        got = w["client"].get("/api/model", headers=w["headers"]).json()
        assert (got["running_backend"], got["saved_backend"]) == ("gpu_box", "gpu_box"), got

        put = w["client"].put("/api/model", headers=w["headers"], json={"backend": "other"})
        assert put.status_code == 200, put.text
        assert set(yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["backends"]) == {"gpu_box", "other"}


@pytest.mark.parametrize("provider", ROOTED)
def test_choosing_the_machine_already_running_changes_nothing_to_restart_for(tmp_path, monkeypatch, provider):
    with _Exact(provider) as box:
        w = _make_world(tmp_path, monkeypatch, yaml_text=yaml.safe_dump({
            "model": {"provider": provider, "base_url": f"{box.root}/v1", "model": MODEL},
            "backends": {"gpu_box": {"provider": provider, "base_url": box.root, "model": MODEL}},
        }))
        put = w["client"].put("/api/model", headers=w["headers"], json={"backend": "gpu_box"})
        assert put.status_code == 200, put.text
        assert w["client"].get("/api/model", headers=w["headers"]).json()["pending"] is False


@pytest.mark.parametrize("provider", ROOTED)
def test_choosing_the_running_machines_other_entry_keeps_the_context_budget(tmp_path, monkeypatch, provider):
    """A file from before this may hold one machine twice. Choosing either is no switch to another machine."""
    with _Exact(provider) as box:
        w = _make_world(tmp_path, monkeypatch, yaml_text=yaml.safe_dump({
            "model": {"provider": provider, "base_url": f"{box.root}/v1", "model": MODEL},
            "context": {"effective_limit": 32768},
            "backends": {"home": {"provider": provider, "base_url": f"{box.root}/v1", "context_limit": 32768},
                         "gpu_box": {"provider": provider, "base_url": box.root, "model": MODEL}},
        }))
        put = w["client"].put("/api/model", headers=w["headers"], json={"backend": "gpu_box"})
        assert put.status_code == 200, put.text
        assert yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["context"]["effective_limit"] == 32768


@pytest.mark.parametrize("provider", ROOTED)
def test_setup_starts_from_the_address_the_server_is_asked_at(provider):
    from prometheus.setup_wizard import SetupWizard

    wizard = SetupWizard()
    wizard._prefill_from({"model": {"provider": provider, "base_url": "http://gpu-box:8080/v1"}})
    assert wizard._base_url == "http://gpu-box:8080"


@pytest.mark.parametrize("provider,choice", [("llama_cpp", 1), ("ollama", 2)])
@pytest.mark.parametrize("menu", ["first question", "no server yet"])
def test_an_address_typed_at_setup_connects_in_either_form(monkeypatch, provider, choice, menu):
    from prometheus import setup_wizard

    with _Exact(provider) as box:
        wizard = setup_wizard.SetupWizard()
        wizard._provider = provider
        monkeypatch.setattr(setup_wizard, "_input", lambda *_a, **_k: f"{box.root}/v1")
        # One answer: a menu that asks again did not connect, and StopIteration ends the test.
        answers = iter([choice if menu == "first question" else 1])
        monkeypatch.setattr(setup_wizard, "_ask_choice", lambda *_a, **_k: next(answers))
        wizard._step_provider() if menu == "first question" else wizard._no_server_menu()
        assert (wizard._provider, wizard._base_url, wizard._model_name) == (provider, box.root, MODEL)
        box.assert_only_real_paths()


@pytest.mark.parametrize("provider", ROOTED)
def test_an_unsaved_main_model_is_saved_without_the_v1(tmp_path, monkeypatch, provider):
    with _Exact(provider) as box, _Exact("vllm") as other:
        w = _make_world(tmp_path, monkeypatch, yaml_text=yaml.safe_dump({
            "model": {"provider": provider, "base_url": f"{box.root}/v1", "model": MODEL},
            "backends": {"other": {"provider": "vllm", "base_url": f"{other.root}/v1", "model": MODEL}},
        }))
        assert w["client"].put("/api/model", headers=w["headers"], json={"backend": "other"}).status_code == 200
        backends = yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["backends"]
        assert backends["home"]["base_url"] == box.root


# ── a bot that names its server's address ───────────────────────────────────


def _bot(tmp_path: Path, backend: str, base_url: str) -> Any:
    from prometheus.bots.manifest import BotModelSpec
    from types import SimpleNamespace

    return SimpleNamespace(id="helper", model=BotModelSpec(backend=backend, plan=None, model=None, base_url=base_url))


@pytest.mark.parametrize("backend,provider", [("llama_cpp", "llama_cpp"), ("local", "llama_cpp"), ("ollama", "ollama")])
@pytest.mark.parametrize("declared", ["http://gpu-box:8080", "http://gpu-box:8080/v1"])
@pytest.mark.parametrize("live", ["http://gpu-box:8080", "http://gpu-box:8080/v1"])
def test_a_bot_runs_on_its_server_whichever_form_it_names(tmp_path, backend, provider, declared, live):
    running = ProviderRegistry.create({"provider": provider, "base_url": live})
    assert_provider_matches_manifest(_bot(tmp_path, backend, declared), running)
    with pytest.raises(BotManifestError, match="mismatched endpoint"):
        assert_provider_matches_manifest(_bot(tmp_path, backend, "http://other-box:8080/v1"), running)


def test_a_bot_on_an_openai_compatible_server_still_needs_the_exact_address(tmp_path):
    running = ProviderRegistry.create({"provider": "vllm", "base_url": "http://gpu-box:8000/v1"})
    assert_provider_matches_manifest(_bot(tmp_path, "vllm", "http://gpu-box:8000/v1"), running)
    with pytest.raises(BotManifestError, match="mismatched endpoint"):
        assert_provider_matches_manifest(_bot(tmp_path, "vllm", "http://gpu-box:8000"), running)


def test_a_spec_built_anywhere_holds_the_address_its_provider_asks():
    assert BackendSpec("a", "llama_cpp", "http://gpu-box:8080/v1").base_url == "http://gpu-box:8080"
    assert BackendSpec("b", "vllm", "http://gpu-box:8000/v1").base_url == "http://gpu-box:8000/v1"
