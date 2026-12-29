"""Home machines PR 3 — use a saved home machine as the main model + vLLM ``reasoning`` stream support.

Covers CONTRACT.md (Prometheus PR 3) & vLLM streaming ``reasoning`` deltas:
1. ``PUT /api/model`` accepts ``{"backend": "<name>", "model"?}``: ``provider``, ``base_url``,
   ``api_key_env``, and ``model`` come from the saved ``backends:`` entry (taking effect on restart).
2. Switching away from an own-hardware ``model:`` that is not already in ``backends:`` first saves
   the current one under ``backends:`` as ``home`` (or ``home_2``, ``home_3``, …) before overwriting
   ``model.base_url``, so there is always a way back — without duplicating when already saved or
   writing anything if a cloud key check fails.
3. ``GET /api/model`` lists saved ``backends`` and reports ``running_backend`` and ``saved_backend``.
4. Deleting or clearing the key on a ``backends:`` entry whose daemon-managed key variable is still
   referenced by ``model.api_key_env`` leaves that key intact in the 0600 env file.
5. ``OpenAICompatProvider`` (and ``_parse_assistant_message``) reads both ``"reasoning_content"`` and
   newer vLLM's ``"reasoning"`` delta field into ``ThinkingBlock`` without emitting thinking as reply
   text or duplicating when both keys appear on the same chunk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import shutil
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.cli.init import _CLOUD_FAST_PROVIDERS  # noqa: E402
from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.config.env_file import parse_env_file, set_env_values  # noqa: E402
from prometheus.context.budget import LEGACY_FALLBACK_LIMIT  # noqa: E402
from prometheus.engine.agent_loop import AgentLoop  # noqa: E402
from prometheus.engine.messages import ConversationMessage, TextBlock, ThinkingBlock  # noqa: E402
from prometheus.memory.lcm_conversation_store import LCMConversationStore  # noqa: E402
from prometheus.providers import backend_settings as bs  # noqa: E402
from prometheus.providers import backends as backends_mod  # noqa: E402
from prometheus.providers import key_check  # noqa: E402
from prometheus.providers.backends import BackendRegistry  # noqa: E402
from prometheus.providers.base import (  # noqa: E402
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
)
from prometheus.providers.openai_compat import OpenAICompatProvider  # noqa: E402
from prometheus.providers.registry import ProviderRegistry  # noqa: E402
from prometheus.providers.stub import _parse_assistant_message  # noqa: E402
from prometheus.router.model_router import (  # noqa: E402
    ModelRouter,
    RouterConfig,
    _build_adapter_for,
    store_backed_persister,
)
from prometheus.web.server import create_app  # noqa: E402
from tests.test_setup_check_key import ANTH, OK_CHAT, OK_KEY, OR_CHAT, OR_KEY, Upstream, reply  # noqa: E402


class _MiniVllmServer:
    """Local HTTP stand-in speaking vLLM ``/version``, ``/v1/models``, and SSE ``/v1/chat/completions``."""

    def __init__(
        self,
        *,
        require_bearer: str | None = None,
        models: list[dict[str, Any]] | None = None,
        reasoning_field: str = "reasoning",
        reasoning_text: str = "thinking through the prompt... ",
        reply_tag: str = "gpu-box",
    ) -> None:
        self.require_bearer = require_bearer
        self.models = models or [
            {"id": "served-7b", "object": "model", "owned_by": "vllm", "max_model_len": 65536},
            {"id": "served-14b", "object": "model", "owned_by": "vllm", "max_model_len": 131072},
        ]
        self.reasoning_field = reasoning_field
        self.reasoning_text = reasoning_text
        self.reply_tag = reply_tag
        self.chat_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _json(self, code: int, body: Any) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _authed(self) -> bool:
                if outer.require_bearer is None:
                    return True
                if self.headers.get("Authorization") == f"Bearer {outer.require_bearer}":
                    return True
                self._json(401, {"error": {"message": "unauthorized"}})
                return False

            def do_GET(self) -> None:  # noqa: N802
                if not self._authed():
                    return
                path = self.path.split("?", 1)[0]
                if path.endswith("/version"):
                    self._json(200, {"version": "0.11.2"})
                elif path.endswith("/v1/models"):
                    self._json(200, {"object": "list", "data": outer.models})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authed():
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads((self.rfile.read(length) or b"{}").decode("utf-8"))
                with outer._lock:
                    outer.chat_calls.append(
                        {"auth": self.headers.get("Authorization"), "body": body}
                    )
                model_used = body.get("model") or outer.models[0]["id"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                delta_think: dict[str, Any] = {"role": "assistant"}
                if outer.reasoning_field == "both":
                    delta_think["reasoning_content"] = outer.reasoning_text
                    delta_think["reasoning"] = outer.reasoning_text
                elif outer.reasoning_field == "non_string":
                    delta_think["reasoning"] = {"effort": "high"}
                else:
                    delta_think[outer.reasoning_field] = outer.reasoning_text

                chunks = [
                    {
                        "id": "chatcmpl-pr3",
                        "object": "chat.completion.chunk",
                        "model": model_used,
                        "choices": [{"index": 0, "delta": delta_think, "finish_reason": None}],
                    },
                    {
                        "id": "chatcmpl-pr3",
                        "object": "chat.completion.chunk",
                        "model": model_used,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"reply from {outer.reply_tag} ({model_used})"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-pr3",
                        "object": "chat.completion.chunk",
                        "model": model_used,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 14, "completion_tokens": 10, "total_tokens": 24},
                    },
                ]
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{int(self._httpd.server_address[1])}/v1"

    def start(self) -> "_MiniVllmServer":
        self._thread.start()
        return self

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@contextmanager
def _vllm_server(**kwargs: Any):
    srv = _MiniVllmServer(**kwargs).start()
    try:
        yield srv
    finally:
        srv.close()


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(tmp_path / "config" / "prometheus" / "env"))
    monkeypatch.setattr(backends_mod, "_REGISTRY", None)
    for env, _model, _limit in _CLOUD_FAST_PROVIDERS.values():
        monkeypatch.delenv(env, raising=False)
    for var in ("PROMETHEUS_MODEL", "PROMETHEUS_PROVIDER", "PROMETHEUS_LLAMA_CPP_URL", "PROMETHEUS_OLLAMA_URL"):
        monkeypatch.delenv(var, raising=False)
    before_keys = {k for k in os.environ if k.startswith("PROMETHEUS_BACKEND_KEY_")}
    yield
    for env, _model, _limit in _CLOUD_FAST_PROVIDERS.values():
        os.environ.pop(env, None)
    for k in list(os.environ):
        if k.startswith("PROMETHEUS_BACKEND_KEY_") and k not in before_keys:
            os.environ.pop(k, None)


class _FakeLcm:
    def __init__(self, store: LCMConversationStore) -> None:
        self.conversation_store = store


def _boot_daemon(cfg_path: Path, token: str, devices: DeviceStore):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("web", {})["api_token"] = token
    reg = BackendRegistry.from_config(cfg)
    model_sec = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    prov_name = str(model_sec.get("provider") or "llama_cpp")
    try:
        primary_prov = ProviderRegistry.create(model_sec)
    except ValueError:
        primary_prov = OpenAICompatProvider(
            base_url="http://127.0.0.1:18080/v1",
            api_key="local",
            model=str(model_sec.get("model") or ""),
            provider_name="vllm",
        )
    store = LCMConversationStore(cfg_path.parent / "lcm.db")
    router = ModelRouter(
        RouterConfig(),
        primary_provider=primary_prov,
        primary_adapter=_build_adapter_for(prov_name),
        primary_model=str(model_sec.get("model") or "primary"),
        persist_override=store_backed_persister(store),
    )
    app = create_app(
        cfg,
        lcm_engine=_FakeLcm(store),
        model_router=router,
        device_store=devices,
        backend_registry=reg,
    )
    app.state.config_path = str(cfg_path)
    return TestClient(app, client=("127.0.0.1", 51234)), reg, cfg


# ---------------------------------------------------------------------------
# 1. End-to-end round-trip: own hardware -> cloud (auto-saves `home`) ->
#    add `gpu_box` -> switch main model to `gpu_box` -> restart & chat ->
#    delete `gpu_box` keeps main model key -> switch back to `home`
# ---------------------------------------------------------------------------


def test_full_lifecycle_own_hardware_to_cloud_to_saved_machine_and_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    token = "owner-tok-" + secrets.token_hex(8)
    headers = {"Authorization": f"Bearer {token}"}
    anth_key = "sk-ant-api03-" + "Ab3x" * 12
    or_key = "sk-or-v1-" + "5c4d3e2f" * 8
    box_key = "box-secret-" + secrets.token_hex(12)

    upstream = Upstream({OR_KEY: OK_KEY, OR_CHAT: OK_CHAT, ANTH: httpx.Response(200, json={"data": []})})
    monkeypatch.setattr(key_check, "_make_client", lambda: upstream.client())

    with _vllm_server(reply_tag="boot-box") as boot_srv, _vllm_server(
        require_bearer=box_key, reply_tag="gpu-box"
    ) as gpu_srv:
        cfg_path = tmp_path / "prometheus.yaml"
        initial_yaml = (
            "# Header comment kept across switches\n"
            "model:\n"
            '  provider: "llama_cpp"  # started on local llama.cpp\n'
            f'  base_url: "{boot_srv.base_url}"\n'
            '  model: ""\n'
            "\n"
            "context:\n"
            "  effective_limit: 24000\n"
            "\n"
            "# Saved home machines\n"
            "backends: {}\n"
        )
        cfg_path.write_text(initial_yaml, encoding="utf-8")
        devices = DeviceStore(tmp_path / "devices.db")
        client, reg, _ = _boot_daemon(cfg_path, token, devices)

        # Initially running local llama_cpp, `backends` is empty
        m0 = client.get("/api/model", headers=headers).json()
        assert m0["running"]["kind"] == "local"
        assert m0["backends"] == []
        assert m0["running_backend"] is None and m0["saved_backend"] is None

        # Step 1: Switch main model to Anthropic -> auto-saves current own hardware as `home`!
        r_cloud = client.put(
            "/api/model",
            headers=headers,
            json={"provider": "anthropic", "api_key": anth_key},
        )
        assert r_cloud.status_code == 200, r_cloud.text
        b_cloud = r_cloud.json()
        assert b_cloud["saved_as_backend"] == "home"
        assert b_cloud["pending"] is True and b_cloud["applied"] == "on_restart"
        assert b_cloud["saved"]["provider"] == "anthropic" and b_cloud["saved"]["kind"] == "cloud"
        assert b_cloud["saved_backend"] is None
        assert [b["name"] for b in b_cloud["backends"]] == ["home"]
        assert b_cloud["backends"][0]["provider"] == "llama_cpp"
        assert b_cloud["backends"][0]["engine"] == "llama.cpp"
        assert b_cloud["backends"][0]["model"] == ""  # single-model rule: never saves a model name for llama_cpp

        # Live BackendRegistry was updated in place too (visible immediately before restart!)
        # Without the /v1 the file had: a llama.cpp server is asked at its root.
        boot_root = boot_srv.base_url.removesuffix("/v1")
        assert reg.get("home") is not None and reg.get("home").base_url == boot_root
        on_disk_1 = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert not on_disk_1["model"].get("base_url")
        assert on_disk_1["backends"]["home"] == {
            "provider": "llama_cpp",
            "base_url": boot_root,
            "context_limit": 24000,  # what `context.effective_limit` was: the cloud model's number is there now
        }

        # Step 2: Add keyed vLLM `gpu_box` via PUT /api/backends/gpu_box
        r_add = client.put(
            "/api/backends/gpu_box",
            headers=headers,
            json={
                "base_url": gpu_srv.base_url,
                "api_key": box_key,
                "model": "served-14b",
                "context_limit": 65536,
            },
        )
        assert r_add.status_code == 200, r_add.text

        # GET /api/model now lists both `home` and `gpu_box` without leaking any key or env-var name
        m1 = client.get("/api/model", headers=headers)
        assert box_key not in m1.text and "PROMETHEUS_BACKEND_KEY_GPU_BOX" not in json.dumps(m1.json()["backends"])
        by_name = {b["name"]: b for b in m1.json()["backends"]}
        assert set(by_name) == {"home", "gpu_box"}
        assert by_name["gpu_box"]["key_present"] is True
        assert by_name["gpu_box"]["model"] == "served-14b"

        # Step 3: Select `gpu_box` as the main model via `PUT /api/model {"backend": "gpu_box"}`
        r_to_gpu = client.put("/api/model", headers=headers, json={"backend": "gpu_box"})
        assert r_to_gpu.status_code == 200, r_to_gpu.text
        b_gpu = r_to_gpu.json()
        assert b_gpu["changed"] is True
        assert b_gpu["saved_backend"] == "gpu_box"
        assert b_gpu["saved"] == {
            "provider": "vllm",
            "model": "served-14b",
            "api_key_env": "PROMETHEUS_BACKEND_KEY_GPU_BOX",
            "kind": "local",
        }
        on_disk_2 = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert on_disk_2["model"]["provider"] == "vllm"
        assert on_disk_2["model"]["base_url"] == gpu_srv.base_url
        assert on_disk_2["model"]["api_key_env"] == "PROMETHEUS_BACKEND_KEY_GPU_BOX"
        assert on_disk_2["model"]["model"] == "served-14b"
        assert on_disk_2["context"]["effective_limit"] == 65536

        # Step 4: Simulate daemon restart onto the newly saved config and run a real AgentLoop turn!
        client, reg, booted_cfg = _boot_daemon(cfg_path, token, devices)
        m_booted = client.get("/api/model", headers=headers).json()
        assert m_booted["pending"] is False and m_booted["applied"] == "live"
        assert m_booted["running_backend"] == "gpu_box"
        assert m_booted["saved_backend"] == "gpu_box"

        built_provider = ProviderRegistry.create(booted_cfg["model"])
        loop = AgentLoop(
            provider=built_provider,
            model=booted_cfg["model"]["model"],
            adapter=_build_adapter_for(booted_cfg["model"]["provider"]),
        )
        run_res = asyncio.run(
            loop.run_async(
                system_prompt="You are Prometheus.",
                user_message="hello",
                session_id="web:pr3",
            )
        )
        assert "reply from gpu-box (served-14b)" in run_res.text
        assert "thinking through" not in run_res.text
        assert gpu_srv.chat_calls[-1]["auth"] == f"Bearer {box_key}"

        # Step 5: Deleting `gpu_box` from `backends:` while `model:` still uses its key preserves the env key!
        r_del_gpu = client.delete("/api/backends/gpu_box", headers=headers)
        assert r_del_gpu.status_code == 200
        assert parse_env_file().get("PROMETHEUS_BACKEND_KEY_GPU_BOX") == box_key

        # Step 6: Switching from `gpu_box` (now unregistered in `backends:`) to OpenRouter auto-saves it as `home_2`!
        r_or = client.put(
            "/api/model",
            headers=headers,
            json={"provider": "openrouter", "api_key": or_key},
        )
        assert r_or.status_code == 200, r_or.text
        assert r_or.json()["saved_as_backend"] == "home_2"
        on_disk_3 = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert on_disk_3["backends"]["home_2"] == {
            "provider": "vllm",
            "base_url": gpu_srv.base_url,
            "model": "served-14b",
            "context_limit": 65536,
            "api_key_env": "PROMETHEUS_BACKEND_KEY_GPU_BOX",
        }

        # Step 7: Switching back to `{"backend": "home"}` clears `model.api_key_env` (never leaks cloud key to local!)
        # and resets `context.effective_limit` from OpenRouter's 100k default back to 24000!
        r_back_home = client.put("/api/model", headers=headers, json={"backend": "home"})
        assert r_back_home.status_code == 200, r_back_home.text
        on_disk_4 = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert on_disk_4["model"]["provider"] == "llama_cpp"
        assert on_disk_4["model"]["base_url"] == boot_root
        assert not on_disk_4["model"].get("api_key_env")
        assert on_disk_4["model"]["model"] == ""
        assert on_disk_4["context"]["effective_limit"] == LEGACY_FALLBACK_LIMIT

        # Repeat save of what is already saved is a no-op (`changed: False`)
        text_before_noop = cfg_path.read_text(encoding="utf-8")
        r_noop = client.put("/api/model", headers=headers, json={"backend": "home"})
        assert r_noop.status_code == 200 and r_noop.json()["changed"] is False
        assert cfg_path.read_text(encoding="utf-8") == text_before_noop

        # Zero secret values in YAML, responses, or logs
        final_yaml = cfg_path.read_text(encoding="utf-8")
        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        for secret in (anth_key, or_key, box_key):
            assert secret not in final_yaml
            assert secret not in r_to_gpu.text
            assert secret not in r_back_home.text
            assert secret not in all_logs


# ---------------------------------------------------------------------------
# 2. Shipped `config/prometheus.yaml.default` round-trip, no duplicate `home_2`
#    when toggling back and forth, bare-number backend, and `models:` fallback
# ---------------------------------------------------------------------------


def test_shipped_template_round_trip_no_duplicate_home_and_models_list_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    template_src = repo_root / "config" / "prometheus.yaml.default"
    template_text = template_src.read_text(encoding="utf-8")
    orig_comments = sum(1 for ln in template_text.splitlines() if ln.lstrip().startswith("#"))

    token = "owner-tok-" + secrets.token_hex(8)
    headers = {"Authorization": f"Bearer {token}"}
    anth_key = "sk-ant-api03-" + "Zz9y" * 12

    cfg_path = tmp_path / "prometheus.yaml"
    shutil.copyfile(template_src, cfg_path)
    devices = DeviceStore(tmp_path / "devices.db")
    client, _, _ = _boot_daemon(cfg_path, token, devices)

    # 1) Template starts on local `llama_cpp` with `backends: {}`. Switch to Anthropic (check=False):
    r1 = client.put("/api/model", headers=headers, json={"provider": "anthropic", "api_key": anth_key, "check": False})
    assert r1.status_code == 200, r1.text
    assert r1.json()["saved_as_backend"] == "home"

    # 2) Switch back to `home`:
    r2 = client.put("/api/model", headers=headers, json={"backend": "home"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["saved_backend"] == "home"

    # 3) Switch to Anthropic a SECOND time -> `home` already matches, so NO `home_2` is created!
    r3 = client.put("/api/model", headers=headers, json={"provider": "anthropic", "check": False})
    assert r3.status_code == 200, r3.text
    assert "saved_as_backend" not in r3.json()
    doc_after = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert list(doc_after["backends"].keys()) == ["home"]

    # Every single comment line in the 700+ line shipped template survived intact!
    after_comments = sum(1 for ln in cfg_path.read_text(encoding="utf-8").splitlines() if ln.lstrip().startswith("#"))
    assert after_comments == orig_comments

    # 4) Bare-number backend `2000:` with `models: ["m-primary", "m-secondary"]` (no `model:` key)
    #    and optional `{"backend": "2000", "model": "m-secondary"}` override:
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    bare_cfg = bare_dir / "prometheus.yaml"
    bare_cfg.write_text(
        "# Top comment\n"
        "model:\n"
        '  provider: "anthropic"\n'
        '  model: "claude-sonnet-4-6"\n'
        '  api_key_env: "ANTHROPIC_API_KEY"\n'
        '  api_key: "stale-inline-secret"\n'
        '  base_url_env: "ANTHROPIC_BASE_URL"\n'
        "backends:\n"
        "  2000:\n"
        '    provider: "vllm"\n'
        '    base_url: "http://gpu-box:8000/v1"\n'
        "    models:\n"
        '      - "m-primary"\n'
        '      - "m-secondary"\n',
        encoding="utf-8",
    )
    set_env_values({"ANTHROPIC_API_KEY": anth_key})
    b_client, _, _ = _boot_daemon(bare_cfg, token, DeviceStore(bare_dir / "devices.db"))

    # Default model comes from `models[0]` when `model` was omitted
    r_bare = b_client.put("/api/model", headers=headers, json={"backend": "2000"})
    assert r_bare.status_code == 200, r_bare.text
    doc_bare = yaml.safe_load(bare_cfg.read_text(encoding="utf-8"))
    assert doc_bare["model"]["provider"] == "vllm"
    assert doc_bare["model"]["base_url"] == "http://gpu-box:8000/v1"
    assert doc_bare["model"]["model"] == "m-primary"
    assert not doc_bare["model"].get("api_key")
    assert not doc_bare["model"].get("api_key_env")
    assert not doc_bare["model"].get("base_url_env")
    assert "stale-inline-secret" not in bare_cfg.read_text(encoding="utf-8")

    # Explicit model choice on that saved machine
    r_override = b_client.put("/api/model", headers=headers, json={"backend": "2000", "model": "m-secondary"})
    assert r_override.status_code == 200, r_override.text
    assert yaml.safe_load(bare_cfg.read_text(encoding="utf-8"))["model"]["model"] == "m-secondary"


# ---------------------------------------------------------------------------
# 3. Refusals, failed key-check atomicity, and environment-variable pins
# ---------------------------------------------------------------------------


def test_backend_switch_refusals_failed_key_check_atomicity_and_env_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "owner-tok-" + secrets.token_hex(8)
    headers = {"Authorization": f"Bearer {token}"}
    bad_or_key = "sk-or-v1-" + "11223344" * 8

    upstream = Upstream({OR_KEY: reply("openrouter_key_unknown")})
    monkeypatch.setattr(key_check, "_make_client", lambda: upstream.client())

    cfg_path = tmp_path / "prometheus.yaml"
    original_yaml = (
        "model:\n"
        '  provider: "ollama"\n'
        '  base_url: "http://localhost:11434"\n'
        '  model: "qwen2.5:14b"\n'
        "backends:\n"
        "  gpu_box:\n"
        '    provider: "llama_cpp"\n'
        '    base_url: "http://gpu-box:8080"\n'
    )
    cfg_path.write_text(original_yaml, encoding="utf-8")
    devices = DeviceStore(tmp_path / "devices.db")
    client, reg, _ = _boot_daemon(cfg_path, token, devices)

    # 1) Refused cloud key MUST NOT half-save `backends.home` either on disk or in live registry!
    r_bad_key = client.put("/api/model", headers=headers, json={"provider": "openrouter", "api_key": bad_or_key})
    assert r_bad_key.status_code == 400 and r_bad_key.json()["error"] == "key_rejected"
    assert cfg_path.read_text(encoding="utf-8") == original_yaml
    assert reg.get("home") is None

    # 2) Coded 400 refusals for invalid backend requests
    bad_cases = [
        ({"backend": "no_such_box"}, "unknown_backend"),
        ({"backend": "local"}, "unknown_backend"),
        ({"backend": ""}, "invalid_request"),
        ({"backend": "   "}, "invalid_request"),
        ({"backend": 42}, "invalid_request"),
        ({"backend": "gpu_box", "provider": "anthropic"}, "invalid_request"),
        ({"backend": "gpu_box", "api_key": "secret"}, "invalid_request"),
        ({"backend": "gpu_box", "check": True}, "invalid_request"),
        ({"backend": "gpu_box", "base_url": "http://gpu-box:8080"}, "unexpected_base_url"),
        ({"backend": "gpu_box", "model": 123}, "invalid_request"),
        ({"backend": "gpu_box", "model": "bad space"}, "bad_model"),
    ]
    for payload, expected_err in bad_cases:
        resp = client.put("/api/model", headers=headers, json=payload)
        assert resp.status_code == 400 and resp.json()["error"] == expected_err, (payload, resp.text)
    assert cfg_path.read_text(encoding="utf-8") == original_yaml

    # 3) Scoped device gets 403 operator_only
    scoped_tok = devices.mint("tablet", "ios")["token"]
    r_scoped = client.put(
        "/api/model",
        headers={"Authorization": f"Bearer {scoped_tok}"},
        json={"backend": "gpu_box"},
    )
    assert r_scoped.status_code == 403 and r_scoped.json()["error"] == "operator_only"

    # 4) Environment variable pins (`PROMETHEUS_PROVIDER`, `PROMETHEUS_MODEL`, `PROMETHEUS_LLAMA_CPP_URL`) -> 409
    monkeypatch.setenv("PROMETHEUS_PROVIDER", "ollama")
    r_pin_prov = client.put("/api/model", headers=headers, json={"backend": "gpu_box"})
    assert r_pin_prov.status_code == 409 and r_pin_prov.json()["error"] == "model_overridden"
    assert r_pin_prov.json()["source"] == "PROMETHEUS_PROVIDER"
    monkeypatch.delenv("PROMETHEUS_PROVIDER")

    monkeypatch.setenv("PROMETHEUS_LLAMA_CPP_URL", "http://other-host:8080")
    r_pin_url = client.put("/api/model", headers=headers, json={"backend": "gpu_box"})
    assert r_pin_url.status_code == 409 and r_pin_url.json()["error"] == "model_overridden"
    assert r_pin_url.json()["source"] == "PROMETHEUS_LLAMA_CPP_URL"
    monkeypatch.delenv("PROMETHEUS_LLAMA_CPP_URL")

    assert cfg_path.read_text(encoding="utf-8") == original_yaml


# ---------------------------------------------------------------------------
# 4. Newer vLLM `"reasoning"` + `"reasoning_content"` streaming & normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field_mode", "expected_thinking"),
    [
        ("reasoning", "step 1 -> step 2"),
        ("reasoning_content", "step 1 -> step 2"),
        ("both", "step 1 -> step 2"),
        ("non_string", None),
    ],
)
def test_openai_compat_reads_both_vllm_reasoning_and_reasoning_content(
    field_mode: str, expected_thinking: str | None
) -> None:
    async def _collect(base_url: str) -> tuple[list[str], ApiMessageCompleteEvent]:
        provider = OpenAICompatProvider(base_url=base_url, api_key="local", model="served-7b", provider_name="vllm")
        req = ApiMessageRequest(
            model="served-7b",
            max_tokens=128,
            messages=[ConversationMessage.from_user_text("solve it")],
        )
        text_deltas: list[str] = []
        complete: ApiMessageCompleteEvent | None = None
        async for ev in provider.stream_message(req):
            if isinstance(ev, ApiTextDeltaEvent):
                text_deltas.append(ev.text)
            elif isinstance(ev, ApiMessageCompleteEvent):
                complete = ev
        assert complete is not None
        return text_deltas, complete

    with _vllm_server(reasoning_field=field_mode, reasoning_text="step 1 -> step 2", reply_tag="vllm") as srv:
        deltas, done = asyncio.run(_collect(srv.base_url))
        assert "".join(deltas) == "reply from vllm (served-7b)"
        thinking_blocks = [b for b in done.message.content if isinstance(b, ThinkingBlock)]
        text_blocks = [b for b in done.message.content if isinstance(b, TextBlock)]
        assert len(text_blocks) == 1 and text_blocks[0].text == "reply from vllm (served-7b)"
        if expected_thinking is None:
            assert thinking_blocks == []
        else:
            assert len(thinking_blocks) == 1
            assert thinking_blocks[0].thinking == expected_thinking


def test_parse_assistant_message_normalizes_reasoning_field_too() -> None:
    msg, dropped = _parse_assistant_message(
        {"message": {"content": "done", "reasoning": "vllm chain of thought", "tool_calls": None}}
    )
    assert dropped == 0
    assert [type(b).__name__ for b in msg.content] == ["ThinkingBlock", "TextBlock"]
    assert msg.content[0].thinking == "vllm chain of thought"
    assert msg.content[1].text == "done"

    # LOW-2: whitespace-only `reasoning_content` does not shadow a non-empty `reasoning`
    msg2, _ = _parse_assistant_message(
        {"message": {"content": "ok", "reasoning_content": "   ", "reasoning": "real thought", "tool_calls": None}}
    )
    assert [type(b).__name__ for b in msg2.content] == ["ThinkingBlock", "TextBlock"]
    assert msg2.content[0].thinking == "real thought"


# ---------------------------------------------------------------------------
# 5. Review #1 regression tests (HIGH-1..3, MEDIUM-1..3, LOW-1..3)
# ---------------------------------------------------------------------------


def test_review1_shared_key_cross_host_guard_env_url_isolation_and_unset_key_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from prometheus.engine.usage import UsageSnapshot

    token = "owner-tok-" + secrets.token_hex(8)
    headers = {"Authorization": f"Bearer {token}"}
    key_a = "key-host-a-" + secrets.token_hex(8)
    key_a2 = "key-host-a-rot-" + secrets.token_hex(8)
    key_b = "key-host-b-" + secrets.token_hex(8)
    anth_key = "sk-ant-api03-" + "Qw8r" * 12

    with _vllm_server(require_bearer=key_a, reply_tag="host-a") as srv_a, _vllm_server(
        require_bearer=key_b, reply_tag="host-b"
    ) as srv_b:
        # --- HIGH-3: env-held `base_url_env` / `VLLM_BASE_URL` and credential URLs NEVER leak into YAML `backends:` ---
        env_dir = tmp_path / "env_url"
        env_dir.mkdir()
        env_cfg = env_dir / "prometheus.yaml"
        secret_tenant_url = "https://tenant-secret.example/compatible-mode/v1"
        monkeypatch.setenv("CUSTOM_SECRET_VLLM_URL", secret_tenant_url)
        env_cfg.write_text(
            "model:\n"
            '  provider: "vllm"\n'
            '  base_url: ""\n'
            '  base_url_env: "CUSTOM_SECRET_VLLM_URL"\n'
            '  model: "served-7b"\n'
            "backends: {}\n",
            encoding="utf-8",
        )
        c_env, reg_env, _ = _boot_daemon(env_cfg, token, DeviceStore(env_dir / "devices.db"))
        r_switch_env = c_env.put(
            "/api/model",
            headers=headers,
            json={"provider": "anthropic", "api_key": anth_key, "check": False},
        )
        assert r_switch_env.status_code == 200, r_switch_env.text
        assert "saved_as_backend" not in r_switch_env.json()
        assert secret_tenant_url not in env_cfg.read_text(encoding="utf-8")
        assert reg_env.get("home") is None
        monkeypatch.delenv("CUSTOM_SECRET_VLLM_URL")

        # Unvalidated credential URL in hand-edited `model.base_url` is also not copied into `backends:`
        cred_dir = tmp_path / "cred_url"
        cred_dir.mkdir()
        cred_cfg = cred_dir / "prometheus.yaml"
        cred_cfg.write_text(
            "model:\n"
            '  provider: "vllm"\n'
            '  base_url: "https://user:supersecret@gpu-box:8000/v1?tok=1"\n'
            "backends: {}\n",
            encoding="utf-8",
        )
        c_cred, _, _ = _boot_daemon(cred_cfg, token, DeviceStore(cred_dir / "devices.db"))
        r_cred = c_cred.put(
            "/api/model",
            headers=headers,
            json={"provider": "anthropic", "api_key": anth_key, "check": False},
        )
        assert r_cred.status_code == 200
        assert "supersecret" not in cred_cfg.read_text(encoding="utf-8")
        assert yaml.safe_load(cred_cfg.read_text(encoding="utf-8"))["backends"] == {}

        # --- HIGH-2 + MEDIUM-1 + MEDIUM-2 + MEDIUM-3 + LOW-1 + LOW-3 ---
        main_dir = tmp_path / "main"
        main_dir.mkdir()
        cfg_path = main_dir / "prometheus.yaml"
        cfg_path.write_text(
            "model:\n"
            '  provider: "anthropic"\n'
            '  model: "claude-sonnet-4-6"\n'
            '  api_key_env: "ANTHROPIC_API_KEY"\n'
            "context:\n"
            "  effective_limit: 100000\n"
            "backends:\n"
            "  unset_key_box:\n"
            '    provider: "vllm"\n'
            f'    base_url: "{srv_a.base_url}"\n'
            '    api_key_env: "MISSING_VLLM_KEY"\n',
            encoding="utf-8",
        )
        set_env_values({"ANTHROPIC_API_KEY": anth_key})
        monkeypatch.delenv("MISSING_VLLM_KEY", raising=False)
        client, reg, _ = _boot_daemon(cfg_path, token, DeviceStore(main_dir / "devices.db"))

        # MEDIUM-3: shared mutation lock attached on `app.state.config_mutation_lock`
        assert isinstance(getattr(client.app.state, "config_mutation_lock", None), asyncio.Lock)

        # MEDIUM-1: selecting a saved machine whose `api_key_env` is unset is refused (400 cloud_key_missing)
        r_unset = client.put("/api/model", headers=headers, json={"backend": "unset_key_box"})
        assert r_unset.status_code == 400 and r_unset.json()["error"] == "cloud_key_missing"

        # Save `gpu_box` at `srv_a` with `key_a` and single saved model `"served-7b"` + `context_limit: 65536`
        assert (
            client.put(
                "/api/backends/gpu_box",
                headers=headers,
                json={"base_url": srv_a.base_url, "api_key": key_a, "model": "served-7b", "context_limit": 65536},
            ).status_code
            == 200
        )

        # MEDIUM-2 + LOW-1: select `gpu_box` with a custom leading-slash model override `"/models/Qwen2.5-14B"`
        # (while `".."` traversal is refused with `400 bad_model`)!
        r_traversal = client.put("/api/model", headers=headers, json={"backend": "gpu_box", "model": "/models/../etc"})
        assert r_traversal.status_code == 400 and r_traversal.json()["error"] == "bad_model"

        r_slash = client.put("/api/model", headers=headers, json={"backend": "gpu_box", "model": "/models/Qwen2.5-14B"})
        assert r_slash.status_code == 200, r_slash.text
        assert r_slash.json()["saved_backend"] == "gpu_box"
        assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["context"]["effective_limit"] == 65536

        # Reboot onto `gpu_box`: `running_backend` matches `gpu_box` via Pass 3 despite custom model override!
        client, reg, _ = _boot_daemon(cfg_path, token, DeviceStore(main_dir / "devices.db"))
        assert client.get("/api/model", headers=headers).json()["running_backend"] == "gpu_box"

        # HIGH-2(1): Moving `gpu_box` to `srv_b` (different port/origin) with `key_b` while `model:` still uses
        # `PROMETHEUS_BACKEND_KEY_GPU_BOX` at `srv_a` is refused with `409 key_in_use`!
        r_cross = client.put(
            "/api/backends/gpu_box",
            headers=headers,
            json={"base_url": srv_b.base_url, "api_key": key_b},
        )
        assert r_cross.status_code == 409 and r_cross.json()["error"] == "key_in_use"
        assert parse_env_file().get("PROMETHEUS_BACKEND_KEY_GPU_BOX") == key_a

        # Rotating the key on `gpu_box` at the SAME origin while it is the main model succeeds!
        srv_a.require_bearer = key_a2
        r_rot = client.put("/api/backends/gpu_box", headers=headers, json={"api_key": key_a2})
        assert r_rot.status_code == 200, r_rot.text
        assert parse_env_file().get("PROMETHEUS_BACKEND_KEY_GPU_BOX") == key_a2

        # HIGH-2(2): While running on `gpu_box` (`live_config`), switch disk config to Anthropic (pending restart),
        # then clear `gpu_box` key (`api_key: ""`) -> `live_config` still uses `PROMETHEUS_BACKEND_KEY_GPU_BOX`,
        # so the env file key is preserved for the running daemon!
        assert client.put("/api/model", headers=headers, json={"provider": "anthropic", "check": False}).status_code == 200
        srv_a.require_bearer = None
        r_clear = client.put("/api/backends/gpu_box", headers=headers, json={"api_key": ""})
        assert r_clear.status_code == 200, r_clear.text
        assert parse_env_file().get("PROMETHEUS_BACKEND_KEY_GPU_BOX") == key_a2

        # MEDIUM-2 context_limit reset: add unkeyed `other_box` (no `context_limit`), switch `gpu_box` -> `other_box`:
        assert client.put("/api/backends/other_box", headers=headers, json={"base_url": srv_a.base_url}).status_code == 200
        assert client.put("/api/backends/gpu_box", headers=headers, json={"api_key": key_a, "base_url": srv_b.base_url}).status_code == 409
        srv_a.require_bearer = key_a
        assert client.put("/api/backends/gpu_box", headers=headers, json={"api_key": key_a}).status_code == 200
        srv_a.require_bearer = None
        assert client.put("/api/model", headers=headers, json={"backend": "gpu_box", "model": "/models/Qwen2.5-14B"}).status_code == 200
        assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["context"]["effective_limit"] == 65536
        assert client.put("/api/model", headers=headers, json={"backend": "other_box"}).status_code == 200
        assert yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["context"]["effective_limit"] == LEGACY_FALLBACK_LIMIT

        # LOW-3: `PROMETHEUS_LLAMA_CPP_URL` produces `model_overridden` warning on `GET /api/model` when saved is `llama_cpp`
        cfg_path.write_text(
            'model:\n  provider: "llama_cpp"\n  base_url: "http://localhost:8080"\n  model: ""\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("PROMETHEUS_LLAMA_CPP_URL", "http://gpu-box:8080")
        m_warn = client.get("/api/model", headers=headers).json()
        assert any(w["code"] == "model_overridden" and "PROMETHEUS_LLAMA_CPP_URL" in w["message"] for w in m_warn["warnings"])
        monkeypatch.delenv("PROMETHEUS_LLAMA_CPP_URL")

    # LOW-2: `_consume_single_turn` counts a non-empty `ThinkingBlock` even when `output_tokens == 0`
    async def _thinking_only_zero_usage(_req: Any):
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=[ThinkingBlock(thinking="deep thought")]),
            usage=UsageSnapshot(input_tokens=4, output_tokens=0),
            stop_reason="length",
        )

    assert asyncio.run(bs._consume_single_turn(SimpleNamespace(_call_once=_thinking_only_zero_usage), SimpleNamespace())) == (
        True,
        False,
    )


# ---------------------------------------------------------------------------
# Review #2: the way back is the same as before, with the owner's own window and key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "backends", "saved_as"),
    [
        ({"provider": "ollama", "base_url": "http://localhost:11434", "model": "chat:14b"}, {}, "home"),
        ({"provider": "llama_cpp", "base_url": "http://gpu-box:8080", "model": ""}, {}, "home"),
        # Already saved by hand, without a window: it gets the one that was in force.
        ({"provider": "llama_cpp", "base_url": "http://gpu-box:8080", "model": ""},
         {"gpu_box": {"provider": "llama_cpp", "base_url": "http://gpu-box:8080"}}, "gpu_box"),
    ],
)
def test_switching_to_a_cloud_model_and_back_keeps_the_window_the_owner_set(
    model: dict[str, Any], backends: dict[str, Any], saved_as: str, tmp_path: Path
) -> None:
    from prometheus.web import model_settings as ms

    path = tmp_path / "prometheus.yaml"
    path.write_text(yaml.safe_dump({"model": model, "context": {"effective_limit": 65536}, "backends": backends}),
                    encoding="utf-8")
    out = ms.plan_change(path, ms.parse_change({"provider": "anthropic"}), running_section=model)
    path.write_text(out.updated, encoding="utf-8")
    away = yaml.safe_load(out.updated)
    assert away["context"]["effective_limit"] != 65536 and away["backends"][saved_as]["context_limit"] == 65536
    assert out.auto_saved_backend.name == saved_as and out.auto_saved_backend.context_limit == 65536

    back = yaml.safe_load(ms.plan_change(path, ms.parse_change({"backend": saved_as})).updated)
    assert back["context"]["effective_limit"] == 65536
    assert {k: v for k, v in back["model"].items() if v} == {k: v for k, v in model.items() if v}


def test_a_saved_machine_shared_through_a_yaml_anchor_never_stops_the_switch(tmp_path: Path) -> None:
    from prometheus.web import model_settings as ms

    path = tmp_path / "prometheus.yaml"
    path.write_text(
        "model:\n  provider: llama_cpp\n  base_url: http://gpu-box:8080\ncontext:\n  effective_limit: 65536\n"
        "backends:\n  one: &box\n    provider: llama_cpp\n    base_url: http://gpu-box:8080\n  two: *box\n",
        encoding="utf-8")
    out = ms.plan_change(path, ms.parse_change({"provider": "anthropic"}))
    after = yaml.safe_load(out.updated)
    assert after["model"]["provider"] == "anthropic"
    assert after["backends"]["one"] == after["backends"]["two"] and out.auto_saved_backend is None


def test_a_key_written_in_the_file_moves_to_the_env_file_with_its_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from prometheus.config.env_file import parse_env_file

    token = "owner-tok-" + secrets.token_hex(8)
    box_key = "box-secret-" + secrets.token_hex(12)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "Ab3x" * 12)
    cfg_path = tmp_path / "prometheus.yaml"
    cfg_path.write_text(yaml.safe_dump({"model": {
        "provider": "vllm", "base_url": "http://gpu-box:8000/v1", "model": "served-7b", "api_key": box_key}}),
        encoding="utf-8")
    client, _reg, _ = _boot_daemon(cfg_path, token, DeviceStore(tmp_path / "devices.db"))
    answer = client.put("/api/model", headers={"Authorization": f"Bearer {token}"},
                        json={"provider": "anthropic", "check": False})
    assert answer.status_code == 200 and answer.json()["saved_as_backend"] == "home", answer.text
    text = cfg_path.read_text(encoding="utf-8")
    assert box_key not in text and box_key not in answer.text
    assert yaml.safe_load(text)["backends"]["home"]["api_key_env"] == "PROMETHEUS_BACKEND_KEY_HOME"
    assert parse_env_file()["PROMETHEUS_BACKEND_KEY_HOME"] == box_key


BOX = {"provider": "vllm", "base_url": "http://gpu-box:8000/v1", "model": "served-7b"}


def _planned(tmp_path: Path, model: dict[str, Any], backends: dict[str, Any], ask: dict[str, Any],
             running: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    from prometheus.web import model_settings as ms

    path = tmp_path / "prometheus.yaml"
    path.write_text(yaml.safe_dump({"model": model, "backends": backends}), encoding="utf-8")
    out = ms.plan_change(path, ms.parse_change(ask), running_section=running or model)
    return out, yaml.safe_load(out.updated)


def test_a_moved_key_never_overwrites_the_key_of_another_machine(tmp_path: Path) -> None:
    other = {"provider": "vllm", "base_url": "http://other-box:8000/v1", "model": "m",
             "api_key_env": "PROMETHEUS_BACKEND_KEY_HOME"}
    out, after = _planned(tmp_path, {**BOX, "api_key": "box-key-1"}, {"spare": other}, {"provider": "anthropic"})
    assert out.carried_key == ("PROMETHEUS_BACKEND_KEY_HOME_2", "box-key-1")
    assert after["backends"]["spare"] == other
    assert after["backends"]["home_2"]["api_key_env"] == "PROMETHEUS_BACKEND_KEY_HOME_2"


def test_a_second_switch_before_the_restart_saves_the_machine_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    booted = {**BOX, "api_key": "box-key-1"}
    first, after = _planned(tmp_path, booted, {}, {"provider": "anthropic"})
    monkeypatch.setenv(*first.carried_key)
    again, after = _planned(tmp_path, after["model"], after["backends"],
                            {"provider": "anthropic", "model": "claude-other"}, running=booted)
    assert list(after["backends"]) == ["home"] and again.carried_key is None and again.auto_saved_backend is None


def test_a_machine_already_saved_with_the_same_key_is_not_saved_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOX_KEY", "box-key-1")
    saved = {"gpu_box": {**BOX, "api_key_env": "BOX_KEY"}}
    out, after = _planned(tmp_path, {**BOX, "api_key": "box-key-1"}, saved, {"provider": "anthropic"})
    assert after["backends"] == saved and out.carried_key is None
    # Another key at the same address is another way in, so it is kept.
    out, after = _planned(tmp_path, {**BOX, "api_key": "box-key-2"}, saved, {"provider": "anthropic"})
    assert set(after["backends"]) == {"gpu_box", "home"} and out.carried_key[1] == "box-key-2"


@pytest.mark.parametrize("bad", ["ends-in\\", "'quoted", "x" * 5000])
def test_a_key_the_env_file_cannot_hold_names_no_variable(bad: str, tmp_path: Path) -> None:
    out, after = _planned(tmp_path, {**BOX, "api_key": bad}, {}, {"provider": "anthropic"})
    assert out.carried_key is None and after["backends"]["home"] == BOX
    back, _ = _planned(tmp_path, after["model"], after["backends"], {"backend": "home"})
    assert back.selected_backend == "home"
