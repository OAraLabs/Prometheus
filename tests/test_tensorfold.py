"""Additive TensorFold local inference engine support.

Verifies that TensorFold (ashhart/TensorFold, default http://127.0.0.1:8080/v1)
works cleanly alongside llama.cpp, Ollama, LM Studio, and vLLM without changing
defaults or breaking detection for any existing local engine.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import httpx
import pytest

from prometheus.cli import init as init_mod
from prometheus.providers import backends as backends_mod
from prometheus.providers import local_probe
from prometheus.providers.backends import BackendRegistry, BackendSpec, ENGINE_NAMES, probe_backend
from prometheus.providers.registry import (
    CLOUD_DEFAULTS,
    PROVIDER_CONFIG_KEYS,
    ProviderRegistry,
    local_server_headers,
    resolve_model_base_url,
)


TENSORFOLD_MODELS = {
    "object": "list",
    "data": [
        {
            "id": "mlx-community/Qwen3.5-2B-MLX-4bit",
            "object": "model",
            "created": 1764000000,
            "owned_by": "tensorfold",
            "capabilities": {
                "text_generation": True,
                "vision": True,
                "reasoning": True,
                "call_gates": True,
            },
            "context_length": 65536,
            "max_model_len": 65536,
            "input_types": ["text", "image"],
        }
    ],
}

TENSORFOLD_HEALTH = {
    "status": "ok",
    "model": "mlx-community/Qwen3.5-2B-MLX-4bit",
    "version": "1.3.8",
    "backend": "metal",
}

TENSORFOLD_RERANKER_MODELS = {
    "object": "list",
    "data": [
        {
            "id": "Qwen/Qwen3-Reranker-8B",
            "object": "model",
            "created": 1764000000,
            "owned_by": "tensorfold",
            "capabilities": {
                "text_generation": False,
                "rerank": True,
                "vision": False,
            },
            "context_length": 32768,
            "max_model_len": 32768,
            "input_types": ["text"],
        }
    ],
}

TENSORFOLD_SHORT_CTX_MODELS = {
    "object": "list",
    "data": [
        {
            "id": "mlx-community/small-ctx-model",
            "object": "model",
            "owned_by": "tensorfold",
            "capabilities": {"text_generation": True},
            "context_length": 4096,
            "max_model_len": 4096,
        }
    ],
}

LLAMA_CPP_ROUTES = {
    "/props": {
        "default_generation_settings": {"n_ctx": 32768},
        "model_path": "/models/Qwen3.5-27B.gguf",
    },
    "/v1/models": {
        "object": "list",
        "data": [{"id": "Qwen3.5-27B.gguf", "owned_by": "llamacpp"}],
    },
}


@contextmanager
def _serve_json(routes: dict[str, Any], *, status_by_path: dict[str, int] | None = None):
    statuses = status_by_path or {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in statuses:
                code = statuses[path]
                body = json.dumps(routes.get(path, {"error": "status"})).encode("utf-8")
            elif path in routes:
                code = 200
                body = json.dumps(routes[path]).encode("utf-8")
            else:
                code = 404
                body = b'{"error":"not found"}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


class TestRegistry:
    def test_tensorfold_is_registered_local_not_cloud(self):
        assert "tensorfold" in ProviderRegistry.list_providers()
        assert "tensorfold" in PROVIDER_CONFIG_KEYS
        assert not ProviderRegistry.is_cloud("tensorfold")
        assert "tensorfold" not in CLOUD_DEFAULTS

    def test_tensorfold_creates_without_api_key(self, monkeypatch):
        monkeypatch.delenv("TENSORFOLD_API_KEY", raising=False)
        monkeypatch.delenv("TENSORFOLD_BASE_URL", raising=False)
        p = ProviderRegistry.create({"provider": "tensorfold"})
        assert p.provider_name == "tensorfold"
        assert p._base_url == "http://localhost:8080/v1"
        assert p._resolve_bearer()

    def test_tensorfold_base_url_env_override(self, monkeypatch):
        monkeypatch.setenv("TENSORFOLD_BASE_URL", "http://studio.local:8080/v1")
        p = ProviderRegistry.create({"provider": "tensorfold"})
        assert p._base_url == "http://studio.local:8080/v1"
        assert resolve_model_base_url({"provider": "tensorfold"}) == "http://studio.local:8080/v1"

    def test_tensorfold_optional_api_key_env(self, monkeypatch):
        monkeypatch.setenv("TENSORFOLD_API_KEY", "tf-secret-token")
        cfg = {"provider": "tensorfold", "api_key_env": "TENSORFOLD_API_KEY"}
        p = ProviderRegistry.create(cfg)
        assert p._resolve_bearer() == "tf-secret-token"
        assert local_server_headers(cfg) == {"Authorization": "Bearer tf-secret-token"}

    def test_tensorfold_unset_configured_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("TENSORFOLD_API_KEY", raising=False)
        with pytest.raises(ValueError, match="TENSORFOLD_API_KEY"):
            ProviderRegistry.create({"provider": "tensorfold", "api_key_env": "TENSORFOLD_API_KEY"})

    def test_telemetry_and_worker_route_classify_tensorfold_as_local(self):
        from prometheus.tasks.worker_route import _LOCAL_PROVIDERS as WORKER_LOCAL
        from prometheus.telemetry.tracker import _CLOUD_PROVIDERS, _LOCAL_PROVIDERS as TRACKER_LOCAL

        assert "tensorfold" in TRACKER_LOCAL
        assert "tensorfold" not in _CLOUD_PROVIDERS
        assert "tensorfold" in WORKER_LOCAL


class TestLocalProbe:
    def test_identifies_tensorfold_with_window_and_version(self):
        routes = {"/v1/models": TENSORFOLD_MODELS, "/health": TENSORFOLD_HEALTH}
        with _serve_json(routes) as port:
            ans = local_probe.probe_target(f"127.0.0.1:{port}")
        assert ans.reason is None
        assert len(ans.found) == 1
        found = ans.found[0]
        assert found.app == "tensorfold"
        assert found.provider == "tensorfold"
        assert found.version == "1.3.8"
        assert len(found.models) == 1
        m = found.models[0]
        assert m.id == "mlx-community/Qwen3.5-2B-MLX-4bit"
        assert m.loaded is True
        assert m.chat is True
        assert m.window == 65536
        assert m.window_source == "served"
        assert m.usable is True

    def test_non_chat_tensorfold_model_marked_no_chat(self):
        routes = {"/v1/models": TENSORFOLD_RERANKER_MODELS, "/health": {"status": "ok"}}
        with _serve_json(routes) as port:
            ans = local_probe.probe_target(f"127.0.0.1:{port}")
        assert ans.reason == "no_chat"
        assert ans.found[0].app == "tensorfold"
        assert ans.found[0].models[0].chat is False
        assert ans.found[0].models[0].usable is False

    def test_short_context_tensorfold_model_marked_short_context(self):
        routes = {"/v1/models": TENSORFOLD_SHORT_CTX_MODELS, "/health": {"status": "ok"}}
        with _serve_json(routes) as port:
            ans = local_probe.probe_target(f"127.0.0.1:{port}")
        assert ans.reason == "short_context"
        assert ans.found[0].app == "tensorfold"
        assert ans.found[0].models[0].problem == "short_context"

    def test_keyed_tensorfold_reports_needs_key(self):
        routes = {"/health": {"status": "ok"}}
        statuses = {"/v1/models": 401}
        with _serve_json(routes, status_by_path=statuses) as port:
            ans = local_probe.probe_target(f"127.0.0.1:{port}")
        assert ans.found == []
        assert ans.reason == "needs_key"

    def test_disambiguates_llama_cpp_and_generic_openai_compat(self):
        generic_routes = {
            "/v1/models": {
                "object": "list",
                "data": [{"id": "custom-model", "owned_by": "custom-engine"}],
            }
        }
        with _serve_json(LLAMA_CPP_ROUTES) as llama_port, _serve_json(generic_routes) as generic_port:
            llama_ans = local_probe.probe_target(f"127.0.0.1:{llama_port}")
            generic_ans = local_probe.probe_target(f"127.0.0.1:{generic_port}")
        assert [f.app for f in llama_ans.found] == ["llama_cpp"]
        assert [f.app for f in generic_ans.found] == ["openai_compatible"]

    def test_probe_choice_accepts_tensorfold(self):
        routes = {"/v1/models": TENSORFOLD_MODELS, "/health": TENSORFOLD_HEALTH}
        with _serve_json(routes) as port:
            ok, reason, found = local_probe.probe_choice(
                "tensorfold",
                f"http://127.0.0.1:{port}",
                "mlx-community/Qwen3.5-2B-MLX-4bit",
            )
        assert ok is True
        assert reason is None
        assert found is not None and found.app == "tensorfold"


class TestCliInitDisambiguation:
    def test_detect_local_servers_distinguishes_tensorfold_from_llama_cpp_on_8080(self):
        with _serve_json({"/v1/models": TENSORFOLD_MODELS}) as tf_port, _serve_json(LLAMA_CPP_ROUTES) as lc_port:
            tf_found = init_mod.detect_local_servers(
                timeout=2.0,
                candidates=[{
                    "name": "llama.cpp",
                    "url": f"http://127.0.0.1:{tf_port}",
                    "models_path": "/v1/models",
                    "provider": "llama_cpp",
                }],
            )
            lc_found = init_mod.detect_local_servers(
                timeout=2.0,
                candidates=[{
                    "name": "llama.cpp",
                    "url": f"http://127.0.0.1:{lc_port}",
                    "models_path": "/v1/models",
                    "provider": "llama_cpp",
                }],
            )
        assert len(tf_found) == 1
        assert tf_found[0].provider == "tensorfold"
        assert tf_found[0].name == "TensorFold"
        assert tf_found[0].models == ["mlx-community/Qwen3.5-2B-MLX-4bit"]

        # llama.cpp remains completely unchanged.
        assert len(lc_found) == 1
        assert lc_found[0].provider == "llama_cpp"
        assert lc_found[0].name == "llama.cpp"

    def test_written_config_for_tensorfold_constructs_provider(self):
        server = init_mod.DetectedServer(
            name="TensorFold",
            url="http://localhost:8080",
            provider="tensorfold",
            models=["mlx-community/Qwen3.5-2B-MLX-4bit"],
        )
        cfg = init_mod._default_config(server, None)["model"]
        provider = ProviderRegistry.create(cfg)
        assert provider.provider_name == "tensorfold"


class TestBackendRegistry:
    def test_tensorfold_registered_in_engine_names_and_from_config(self):
        assert ENGINE_NAMES["tensorfold"] == "TensorFold"
        reg = BackendRegistry.from_config({
            "model": {"provider": "tensorfold"},
            "backends": {
                "mac": {
                    "provider": "tensorfold",
                    "base_url": "http://studio.local:8080/v1",
                    "api_key_env": "TENSORFOLD_API_KEY",
                },
                "gpu": {
                    "provider": "llama_cpp",
                    "base_url": "http://gpu-box:8080",
                },
            },
        })
        assert reg.config_errors == []
        assert reg.names() == ("local", "mac", "gpu")
        assert reg.get("local").base_url == "http://localhost:8080/v1"
        assert reg.get("mac").api_key_env == "TENSORFOLD_API_KEY"

    def test_probe_tensorfold_parses_models_context_and_vision(self, monkeypatch):
        seen_auth: list[str | None] = []
        seen_paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            seen_auth.append(request.headers.get("authorization"))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=TENSORFOLD_MODELS)
            return httpx.Response(404)

        real = httpx.AsyncClient

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)
        monkeypatch.setenv("TENSORFOLD_API_KEY", "tf-key")

        # Works with /v1 suffix and optional bearer auth
        spec_v1 = BackendSpec(
            name="mac",
            provider="tensorfold",
            base_url="http://studio.local:8080/v1",
            api_key_env="TENSORFOLD_API_KEY",
        )
        st = asyncio.run(probe_backend(spec_v1, 2.0))
        assert st.ok is True
        assert st.model == "mlx-community/Qwen3.5-2B-MLX-4bit"
        assert st.n_ctx == 65536
        assert st.vision is True
        assert st.loaded_models == ("mlx-community/Qwen3.5-2B-MLX-4bit",)
        assert st.error is None
        assert seen_paths[-1] == "/v1/models"
        assert seen_auth[-1] == "Bearer tf-key"

        # Also works with bare origin (no /v1) and no auth
        spec_bare = BackendSpec(
            name="local",
            provider="tensorfold",
            base_url="http://127.0.0.1:8080",
        )
        st2 = asyncio.run(probe_backend(spec_bare, 2.0))
        assert st2.ok is True
        assert st2.n_ctx == 65536
        assert seen_paths[-1] == "/v1/models"
        assert seen_auth[-1] is None

    def test_probe_tensorfold_reports_missing_configured_model(self, monkeypatch):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=TENSORFOLD_MODELS)
            return httpx.Response(404)

        real = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda *a, **kw: real(*a, transport=httpx.MockTransport(handler), **kw),
        )
        spec = BackendSpec(
            name="mac",
            provider="tensorfold",
            base_url="http://127.0.0.1:8080/v1",
            model="some/other-model",
        )
        st = asyncio.run(probe_backend(spec, 2.0))
        assert st.ok is True
        assert st.model == "some/other-model"
        assert st.error and "not served" in st.error


class TestSetupConfigureAcceptsTensorfold:
    def test_setup_configure_writes_tensorfold_config(self, tmp_path, monkeypatch):
        import os

        import yaml
        from fastapi.testclient import TestClient

        from prometheus.config.api_token import TOKEN_ENV_VAR
        from prometheus.web.setup_server import PairingState, SetupModeState, create_setup_app

        env_path = tmp_path / "env"
        config_dir = tmp_path / "cfg"
        monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(env_path))
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(config_dir))
        monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
        monkeypatch.chdir(tmp_path)
        code = "TENSOR-42"
        routes = {"/v1/models": TENSORFOLD_MODELS, "/health": TENSORFOLD_HEALTH}
        try:
            with _serve_json(routes) as port:
                app = create_setup_app(
                    PairingState(code=code),
                    api_port=8123,
                    ws_port=8124,
                    state=SetupModeState(),
                )
                client = TestClient(app)
                token = client.post("/api/setup/pair", json={"code": code}).json()["token"]
                resp = client.post(
                    "/api/setup/configure",
                    json={
                        "provider": "tensorfold",
                        "base_url": f"http://127.0.0.1:{port}",
                        "model": "mlx-community/Qwen3.5-2B-MLX-4bit",
                    },
                    headers={"Authorization": f"Bearer {token}"},
                )
        finally:
            os.environ.pop(TOKEN_ENV_VAR, None)
        assert resp.status_code == 200, resp.text
        cfg = yaml.safe_load((config_dir / "prometheus.yaml").read_text(encoding="utf-8"))
        assert cfg["model"]["provider"] == "tensorfold"
        assert cfg["model"]["model"] == "mlx-community/Qwen3.5-2B-MLX-4bit"


class TestStartupAutoDetection:
    def test_provider_is_tensorfold_subclass_with_local_adapter_posture(self):
        from prometheus.providers.openai_compat import OpenAICompatProvider
        from prometheus.providers.tensorfold import TensorFoldProvider

        p = ProviderRegistry.create({"provider": "tensorfold"})
        assert isinstance(p, TensorFoldProvider)
        assert isinstance(p, OpenAICompatProvider)
        assert p.api_enforced_structure is False

    def test_detect_loaded_model_context_and_vision_and_swap(self):
        state = {"models": TENSORFOLD_MODELS}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path.split("?", 1)[0] == "/v1/models":
                    body = json.dumps(state["models"]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):  # noqa: A002
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            p = ProviderRegistry.create({
                "provider": "tensorfold",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "model": "auto",
            })
            detected = asyncio.run(p.detect_loaded_model())
            assert detected == "mlx-community/Qwen3.5-2B-MLX-4bit"
            assert p.detected_model == "mlx-community/Qwen3.5-2B-MLX-4bit"
            assert p._model == "mlx-community/Qwen3.5-2B-MLX-4bit"
            assert asyncio.run(p.detect_context_size()) == 65536
            assert asyncio.run(p.detect_vision()) is True
            assert p.supports_vision is True

            # Swap served model on the TensorFold server; next probe tracks it.
            state["models"] = {
                "object": "list",
                "data": [{
                    "id": "mlx-community/Qwen3.5-9B-MLX-4bit",
                    "owned_by": "tensorfold",
                    "capabilities": {"text_generation": True, "vision": False},
                    "context_length": 32768,
                    "max_model_len": 32768,
                }],
            }
            assert asyncio.run(p.detect_loaded_model()) == "mlx-community/Qwen3.5-9B-MLX-4bit"
            assert p._model == "mlx-community/Qwen3.5-9B-MLX-4bit"
            assert asyncio.run(p.detect_context_size()) == 32768
            assert asyncio.run(p.detect_vision()) is False
            assert p.supports_vision is False
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_detect_served_model_handles_v1_and_bare_urls(self):
        from prometheus.__main__ import _detect_served_model

        with _serve_json({"/v1/models": TENSORFOLD_MODELS}) as port:
            assert _detect_served_model({
                "provider": "tensorfold",
                "base_url": f"http://127.0.0.1:{port}/v1",
            }) == "mlx-community/Qwen3.5-2B-MLX-4bit"
            assert _detect_served_model({
                "provider": "tensorfold",
                "base_url": f"http://127.0.0.1:{port}",
            }) == "mlx-community/Qwen3.5-2B-MLX-4bit"
