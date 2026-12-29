"""Home machines PR 1 — every local home server works in `backends:`.

Covers:
1. `backends:` accepts `vllm`, `lm_studio`, and `openai_compatible` (alongside
   `llama_cpp`, `ollama`, and `tensorfold`), with an optional `api_key_env`.
2. Probing delegates to `local_probe`'s single identification state machine:
   - vLLM LoRA adapters without `max_model_len` inherit their `parent` model's window;
   - every served model id goes into `available_models` (uncapped above 20);
   - `/v1`-suffixed and bare `base_url` forms both resolve app-root and `/v1/models` paths;
   - `api_key_env` reads the environment, sends Bearer auth,
     and enforces `local_probe`'s redirect and size limits.
3. One shared `LOCAL_PROVIDERS` set drives `backends`, `bots` (`is_local_bot_backend`
   and `$0` local spend accounting for `lm_studio`, `tensorfold`, `openai_compatible`,
   `vllm`), `worker_route`, `fallback.is_local_backend`, `prompt_assembler`, and `telemetry`.
   `openai_compatible` is local only at a home address (test_local_by_address.py).
4. `GET /api/model` treats a blank saved `model.model` on a local provider as
   "ask the server": nothing is pending when provider, key variable, and address
   match what is running, while changing `base_url`, `provider` or `api_key_env`
   marks `pending: True`. So does a non-blank `model`, except for llama.cpp and
   TensorFold, where the saved name is only a hint.
5. `config/prometheus.yaml.default` documents all supported local backend providers.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.bots.local_queue import is_local_bot_backend  # noqa: E402
from prometheus.bots.manifest import normalize_backend_name  # noqa: E402
from prometheus.bots.runtime import _LOCAL_BACKENDS, BotSpendLedger  # noqa: E402
from prometheus.config.env_override import apply_env_overrides  # noqa: E402
from prometheus.context.budget import resolve_effective_limit  # noqa: E402
from prometheus.context.prompt_assembler import is_hosted_provider  # noqa: E402
from prometheus.engine.fallback import build_fallback_target  # noqa: E402
from prometheus.providers import backends as backends_mod  # noqa: E402
from prometheus.providers import local_probe  # noqa: E402
from prometheus.providers.backends import (  # noqa: E402
    ENGINE_NAMES,
    KEYED_PROVIDERS,
    BackendRegistry,
    BackendSpec,
    probe_backend,
)
from prometheus.providers.registry import LOCAL_PROVIDERS, ProviderRegistry  # noqa: E402
from prometheus.router.model_router import resolve_slash_command_target  # noqa: E402
from prometheus.tasks.worker_route import _LOCAL_PROVIDERS as WORKER_LOCAL  # noqa: E402
from prometheus.telemetry.cost import billing_stamp_full  # noqa: E402
from prometheus.telemetry.tracker import _LOCAL_PROVIDERS as TRACKER_LOCAL  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402


@contextmanager
def _serve_http(
    routes: dict[str, Any],
    *,
    require_bearer: str | None = None,
    redirect_to: str | None = None,
    seen: list[tuple[str, str | None]] | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            auth = self.headers.get("Authorization")
            if seen is not None:
                seen.append((path, auth))
            if redirect_to is not None:
                self.send_response(302)
                self.send_header("Location", f"{redirect_to}{path}")
                self.end_headers()
                return
            if require_bearer is not None and auth != f"Bearer {require_bearer}":
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path not in routes:
                body = b'{"error":"not found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            payload = routes[path]
            if isinstance(payload, bytes):
                data = payload
                ctype = "text/plain"
            else:
                data = json.dumps(payload).encode("utf-8")
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 1. Shared LOCAL_PROVIDERS + bots queue & billing (Item 6)
# ---------------------------------------------------------------------------


def test_single_shared_local_providers_list_across_subsystems() -> None:
    expected = frozenset({"llama_cpp", "ollama", "lm_studio", "vllm", "tensorfold", "openai_compatible"})
    assert LOCAL_PROVIDERS == expected
    assert backends_mod.LOCAL_PROVIDERS == expected
    assert KEYED_PROVIDERS == expected - {"ollama"}
    assert WORKER_LOCAL == expected
    assert TRACKER_LOCAL == expected | {"stub"}
    assert expected <= _LOCAL_BACKENDS
    assert set(ENGINE_NAMES) == expected

    for prov in expected:
        assert not ProviderRegistry.is_cloud(prov)
        assert not is_hosted_provider(prov, "http://gpu-box:8000/v1")
        assert is_local_bot_backend(prov, address="http://gpu-box:8000/v1")

    # Legacy bot manifest spelling ("lmstudio") still normalizes and queues locally.
    assert is_local_bot_backend("lmstudio")
    assert normalize_backend_name("lmstudio") == "lm_studio"


@pytest.mark.parametrize("provider_name", ["lm_studio", "vllm", "tensorfold", "openai_compatible"])
def test_bots_and_fallback_treat_all_local_openai_compat_engines_as_local(
    provider_name: str, tmp_path: Path
) -> None:
    provider = ProviderRegistry.create(
        {
            "provider": provider_name,
            "base_url": "http://gpu-box:8000/v1",
            "model": "org/local-served-model",
        }
    )
    mode, marker = billing_stamp_full("org/local-served-model", provider)
    assert mode == "local" and marker is None

    # BotSpendLedger must charge $0.00 (not the unknown-cloud $15/$75 per 1M fallback)
    # even when the served model id contains a slash ("org/local-served-model").
    ledger = BotSpendLedger(tmp_path / f"spend-{provider_name}.db")
    try:
        cost = ledger.record_usage_row(
            "helper-bot",
            model="org/local-served-model",
            provider_obj=provider,
            input_tokens=50_000,
            output_tokens=10_000,
        )
        assert cost == 0.0
        entries = ledger.recent_entries("helper-bot", limit=1)
        assert entries[0]["billing_mode"] == "local"
        assert entries[0]["usd"] == 0.0

        # Also when provider_obj is None and the served model id has no '/' or '.gguf'
        # (e.g. "chat-14b" or "adapter-01"), local providers still bill $0.00 ("local"). An
        # `openai_compatible` server can be a paid one, so without its address it stays metered.
        cost_no_obj = ledger.record_usage_row(
            "helper-bot",
            model="chat-14b",
            provider=provider_name,
            provider_obj=None,
            input_tokens=50_000,
            output_tokens=10_000,
        )
        entries2 = ledger.recent_entries("helper-bot", limit=1)
        if provider_name == "openai_compatible":
            assert cost_no_obj > 0.0 and entries2[0]["billing_mode"] != "local"
        else:
            assert cost_no_obj == 0.0
            assert entries2[0]["billing_mode"] == "local"
            assert entries2[0]["usd"] == 0.0
    finally:
        ledger.close()

    # FallbackTarget marks every local provider as is_local_backend=True.
    fb = build_fallback_target(
        {
            "fallback": {
                "enabled": True,
                "provider": provider_name,
                "base_url": "http://gpu-box:8000/v1",
                "model": "org/local-served-model",
            }
        }
    )
    assert fb is not None and fb.is_local_backend is True


# ---------------------------------------------------------------------------
# 2. `backends:` validation & probing with `local_probe` + vLLM LoRA windows
# ---------------------------------------------------------------------------


def test_backends_accepts_vllm_lm_studio_and_openai_compatible_with_optional_key_env() -> None:
    reg = BackendRegistry.from_config(
        {
            "model": {"provider": "vllm", "base_url": "http://gpu-box:8000/v1"},
            "backends": {
                "gpu_box": {
                    "provider": "vllm",
                    "base_url": "http://gpu-box:8000/v1",
                    "api_key_env": "GPU_BOX_API_KEY",
                },
                "desk_box": {
                    "provider": "lm_studio",
                    "base_url": "http://desk-box:1234/v1",
                },
                "compat_box": {
                    "provider": "openai_compatible",
                    "base_url": "http://compat-box:9000/v1",
                    "api_key_env": "COMPAT_BOX_KEY",
                },
                "bad_ollama_key": {
                    "provider": "ollama",
                    "base_url": "http://localhost:11434",
                    "api_key_env": "NO_OLLAMA_KEY",
                },
            },
        }
    )
    assert reg.names() == ("local", "gpu_box", "desk_box", "compat_box")
    assert len(reg.config_errors) == 1 and "bad_ollama_key" in reg.config_errors[0]
    assert reg.get("gpu_box").provider_config()["api_key_env"] == "GPU_BOX_API_KEY"
    assert "api_key_env" not in reg.get("desk_box").provider_config()

    # An unconfigured openai_compatible primary (empty base_url) skips registering a blank `local`.
    reg_empty_oa = BackendRegistry.from_config({"model": {"provider": "openai_compatible"}})
    assert reg_empty_oa.names() == ()


def test_vllm_lora_inherits_parent_window_and_lists_all_served_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1 base model + 24 LoRA adapters (25 total > local_probe.MAX_MODELS == 20).
    loras = [
        {
            "id": f"adapter-{i:02d}",
            "object": "model",
            "owned_by": "vllm",
            "parent": "org/base-model",
            "max_model_len": None,
        }
        for i in range(1, 25)
    ]
    # Test omitted max_model_len key as well as explicit null.
    del loras[0]["max_model_len"]
    routes = {
        "/version": {"version": "0.11.2"},
        "/v1/models": {
            "object": "list",
            "data": [
                {
                    "id": "org/base-model",
                    "object": "model",
                    "owned_by": "vllm",
                    "parent": None,
                    "max_model_len": 65536,
                },
                *loras,
            ],
        },
    }

    with _serve_http(routes) as port:
        # 1) Direct local_probe identification resolves LoRA parent window too.
        ans = local_probe.probe_target(f"127.0.0.1:{port}")
        assert ans.reason is None and len(ans.found) == 1
        by_id = {m.id: m for m in ans.found[0].models}
        assert by_id["org/base-model"].window == 65536
        assert by_id["adapter-01"].window == 65536
        assert by_id["adapter-02"].window == 65536

        # 2) BackendRegistry probe works with `/v1` base_url, keeps ALL 25 served ids in
        #    available_models, and sizes a LoRA-targeted backend from its parent's window.
        cfg = {
            "model": {"provider": "anthropic"},
            "backends": {
                "gpu_box": {
                    "provider": "vllm",
                    "base_url": f"http://127.0.0.1:{port}/v1",
                    "model": "adapter-24",
                }
            },
        }
        reg = BackendRegistry.from_config(cfg)
        st = asyncio.run(reg.probe("gpu_box"))
        assert st.ok is True, st.error
        assert st.model == "adapter-24"
        assert st.n_ctx == 65536
        assert len(st.available_models) == 25
        assert st.available_models[0] == "org/base-model"
        assert st.available_models[-1] == "adapter-24"
        assert st.extra["detected_app"] == "vllm"
        assert st.extra["version"] == "0.11.2"

        # Context budget resolver picks up the LoRA's inherited window from detected_windows().
        limit, source = resolve_effective_limit(
            {"effective_limit": 24000},
            model="adapter-24",
            backend="gpu_box",
            detected=reg.detected_windows(),
        )
        assert (limit, source) == (65536, "detected:gpu_box")

        # Router + ProviderRegistry build a working OpenAICompatProvider from the probed backend.
        monkeypatch.setattr(backends_mod, "_REGISTRY", reg)
        target = resolve_slash_command_target("gpu_box", cfg)
        assert target is not None and target["model"] == "adapter-24"
        built = ProviderRegistry.create(target)
        assert built.provider_name == "vllm"


def test_lm_studio_and_openai_compatible_probes_and_key_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_key = "home-key-" + secrets.token_hex(8)
    monkeypatch.setenv("GPU_BOX_KEY", secret_key)

    lms_routes = {
        "/api/v0/models": {
            "object": "list",
            "data": [
                {"id": "embed-v1", "type": "embeddings", "state": "loaded", "loaded_context_length": 8192},
                {"id": "chat-14b", "type": "llm", "state": "loaded", "loaded_context_length": 32768},
                {"id": "chat-32b", "type": "llm", "state": "not-loaded", "max_context_length": 131072},
            ],
        },
        "/v1/models": {
            "object": "list",
            "data": [{"id": "embed-v1"}, {"id": "chat-14b"}, {"id": "chat-32b"}],
        },
    }
    compat_routes = {
        "/v1/models": {
            "object": "list",
            "data": [{"id": "custom-model-a"}, {"id": "custom-model-b"}],
        }
    }

    seen_compat: list[tuple[str, str | None]] = []
    with (
        _serve_http(lms_routes) as lms_port,
        _serve_http(compat_routes, require_bearer=secret_key, seen=seen_compat) as compat_port,
    ):
        lms_spec = BackendSpec(
            name="desk_box",
            provider="lm_studio",
            base_url=f"http://127.0.0.1:{lms_port}/v1",
        )
        lms_st = asyncio.run(probe_backend(lms_spec, 3.0))
        assert lms_st.ok is True
        assert lms_st.available_models == ("embed-v1", "chat-14b", "chat-32b")
        assert lms_st.loaded_models == ("embed-v1", "chat-14b")
        assert lms_st.model == "chat-14b"  # skips embedding model, picks usable loaded chat LLM
        assert lms_st.n_ctx == 32768

        # Keyed openai_compatible backend reads key from os.environ and sends Bearer header.
        compat_spec = BackendSpec(
            name="compat_box",
            provider="openai_compatible",
            base_url=f"http://127.0.0.1:{compat_port}/v1",
            api_key_env="GPU_BOX_KEY",
        )
        compat_st = asyncio.run(probe_backend(compat_spec, 3.0))
        assert compat_st.ok is True
        assert compat_st.available_models == ("custom-model-a", "custom-model-b")
        assert compat_st.model == "custom-model-a"
        assert seen_compat and all(auth == f"Bearer {secret_key}" for _, auth in seen_compat)
        # ProviderRegistry.create and probe_backend agree on the key source.
        built_compat = ProviderRegistry.create(compat_spec.provider_config(compat_st.model))
        assert built_compat.provider_name == "openai_compatible"

        # Without api_key_env against a 401 server -> ok=False with explicit key message.
        unkeyed = BackendSpec(
            name="compat_locked",
            provider="openai_compatible",
            base_url=f"http://127.0.0.1:{compat_port}/v1",
        )
        locked_st = asyncio.run(probe_backend(unkeyed, 3.0))
        assert locked_st.ok is False
        assert "key" in (locked_st.error or "").lower()

        # Redirects are never followed.
        seen_after = len(seen_compat)
        with _serve_http({}, redirect_to=f"http://127.0.0.1:{compat_port}") as redir_port:
            redir_st = asyncio.run(
                probe_backend(
                    BackendSpec(name="redir", provider="vllm", base_url=f"http://127.0.0.1:{redir_port}/v1"),
                    3.0,
                )
            )
        assert redir_st.ok is False
        assert len(seen_compat) == seen_after


def test_bare_v_digit_hostname_never_strips_host_or_leaks_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from prometheus.providers.openai_compat import _chat_completions_url, models_url, server_root_url

    assert server_root_url("https://v100") == "https://v100"
    assert models_url("https://v100") == "https://v100/v1/models"
    assert _chat_completions_url("https://v100") == "https://v100/v1/chat/completions"

    assert server_root_url("http://v1") == "http://v1"
    assert models_url("http://v1") == "http://v1/v1/models"

    assert server_root_url("https://v100/v1") == "https://v100"
    assert models_url("https://v100/v1") == "https://v100/v1/models"
    assert server_root_url("https://proxy.example/api/v4") == "https://proxy.example/api"
    assert models_url("https://proxy.example/api/v4") == "https://proxy.example/api/v4/models"

    secret_key = "v100-key-" + secrets.token_hex(8)
    monkeypatch.setenv("V100_BOX_KEY", secret_key)
    seen_hosts_and_paths: list[tuple[str, str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts_and_paths.append((request.url.host, request.url.path, request.headers.get("authorization")))
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.11.0"})
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "served-v100-model", "max_model_len": 32768}]},
            )
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: real(*a, transport=httpx.MockTransport(handler), **kw),
    )

    spec = BackendSpec(
        name="gpu_box",
        provider="vllm",
        base_url="https://v100",
        api_key_env="V100_BOX_KEY",
    )
    st = asyncio.run(probe_backend(spec, 3.0))
    assert st.ok is True
    assert st.model == "served-v100-model"
    assert st.n_ctx == 32768
    assert seen_hosts_and_paths
    assert all(host == "v100" for host, _, _ in seen_hosts_and_paths)
    assert all(auth == f"Bearer {secret_key}" for _, _, auth in seen_hosts_and_paths)


def test_path_scoped_proxy_returning_403_outside_v1_still_probes_v1_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/llm/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "proxied-model"}]},
            )
        # Path-scoped proxy returns 403 Forbidden on everything outside /llm/v1/*
        return httpx.Response(403, json={"error": "forbidden outside /llm/v1"})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: real(*a, transport=httpx.MockTransport(handler), **kw),
    )

    spec = BackendSpec(
        name="compat_box",
        provider="openai_compatible",
        base_url="https://gateway.example/llm/v1",
    )
    st = asyncio.run(probe_backend(spec, 3.0))
    assert st.ok is True
    assert st.model == "proxied-model"
    assert st.available_models == ("proxied-model",)


def test_cli_detect_served_model_supports_vllm_lm_studio_and_openai_compatible() -> None:
    from prometheus.__main__ import _detect_served_model

    routes = {"/v1/models": {"object": "list", "data": [{"id": "served-worker-model"}]}}
    with _serve_http(routes) as port:
        for prov in ("vllm", "lm_studio", "openai_compatible"):
            assert (
                _detect_served_model({"provider": prov, "base_url": f"http://127.0.0.1:{port}/v1"})
                == "served-worker-model"
            )


# ---------------------------------------------------------------------------
# 3. Fix 4: GET /api/model with blank saved model (`model.model: ""`)
# ---------------------------------------------------------------------------


def test_get_api_model_blank_saved_local_model_is_not_pending_until_provider_or_address_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "test-tok-" + secrets.token_hex(8)
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(tmp_path / "env"))
    for var in ("PROMETHEUS_MODEL", "PROMETHEUS_PROVIDER", "PROMETHEUS_LLAMA_CPP_URL", "PROMETHEUS_OLLAMA_URL"):
        monkeypatch.delenv(var, raising=False)

    cfg_path = tmp_path / "prometheus.yaml"
    cfg_path.write_text(
        'model:\n  provider: "llama_cpp"\n  base_url: "http://localhost:8080"\n  model: ""\nweb:\n  enabled: true\n',
        encoding="utf-8",
    )

    # Simulate real daemon boot: config loaded from disk, then boot detection sets model_config["model"].
    boot_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    boot_cfg["web"]["api_token"] = token
    boot_cfg["model"]["model"] = "detected-server-model.gguf"

    app = create_app(boot_cfg)
    app.state.config_path = str(cfg_path)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"}

    # 1) Blank saved model means "ask the server" -> NOT pending when provider & address match!
    body = client.get("/api/model", headers=headers).json()
    assert body["running"]["model"] == "detected-server-model.gguf"
    assert body["saved"]["model"] == ""
    assert body["pending"] is False
    assert body["applied"] == "live"
    assert body["warnings"] == []

    # 2) Editing `base_url` on disk (same provider, still blank `model: ""`) IS pending!
    cfg_path.write_text(
        'model:\n  provider: "llama_cpp"\n  base_url: "http://gpu-box:8080"\n  model: ""\nweb:\n  enabled: true\n',
        encoding="utf-8",
    )
    body_addr = client.get("/api/model", headers=headers).json()
    assert body_addr["pending"] is True
    assert body_addr["applied"] == "on_restart"
    assert [w["code"] for w in body_addr["warnings"]] == ["restart_required"]
    assert "new key" not in body_addr["warnings"][0]["message"]

    # 3) A different name saved for llama.cpp is only a hint (the server's answer wins at start): NOT pending.
    cfg_path.write_text(
        'model:\n  provider: "llama_cpp"\n  base_url: "http://localhost:8080"\n  model: "pinned-other.gguf"\nweb:\n  enabled: true\n',
        encoding="utf-8",
    )
    body_model = client.get("/api/model", headers=headers).json()
    assert body_model["pending"] is False
    assert body_model["applied"] == "live"


def test_get_api_model_with_env_url_override_applied_at_boot_is_not_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "test-tok-" + secrets.token_hex(8)
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(tmp_path / "env"))
    monkeypatch.delenv("PROMETHEUS_MODEL", raising=False)
    monkeypatch.delenv("PROMETHEUS_PROVIDER", raising=False)
    monkeypatch.setenv("PROMETHEUS_LLAMA_CPP_URL", "http://gpu-box:8080")

    cfg_path = tmp_path / "prometheus.yaml"
    cfg_path.write_text(
        'model:\n  provider: "llama_cpp"\n  base_url: "http://localhost:8080"\n  model: ""\nweb:\n  enabled: true\n',
        encoding="utf-8",
    )
    boot_cfg = apply_env_overrides(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    boot_cfg["web"]["api_token"] = token
    boot_cfg["model"]["model"] = "detected-server-model.gguf"

    app = create_app(boot_cfg)
    app.state.config_path = str(cfg_path)
    client = TestClient(app)
    body = client.get("/api/model", headers={"Authorization": f"Bearer {token}"}).json()
    assert body["pending"] is False
    assert body["applied"] == "live"


# ---------------------------------------------------------------------------
# 4. Shipped template comment updated
# ---------------------------------------------------------------------------


def test_default_config_template_documents_all_local_backend_providers() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    template = (repo_root / "config" / "prometheus.yaml.default").read_text(encoding="utf-8")
    assert "llama_cpp | ollama only" not in template
    for provider_name in LOCAL_PROVIDERS:
        assert provider_name in template


# ---------------------------------------------------------------------------
# 5. A paid service behind `openai_compatible`, an Ollama behind it, and a saved model name that is only a hint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("address", "home"),
    [
        ("http://localhost:8000/v1", True),
        ("http://gpu-box:8000/v1", True),
        ("http://gpu-box.local:8000/v1", True),
        ("https://gpu-box.example-net.ts.net/v1", True),
        ("http://10.0.0.5:8000/v1", True),
        ("http://[fd7a:115c:a1e0::5]:8000/v1", True),
        ("https://api.example.com/v1", False),
        ("https://localhost.example.com/v1", False),
        ("https://8.8.8.8/v1", False),
        ("https://[2606:4700:4700::1111]/v1", False),
        ("", False),
    ],
)
def test_a_bot_on_a_paid_compatible_service_still_counts_toward_its_limit(
    address: str, home: bool, tmp_path: Path
) -> None:
    assert is_local_bot_backend("openai_compatible", None, address) is home
    assert is_local_bot_backend("vllm", None, address), "only the generic name depends on the address"
    if not address:
        return
    provider = ProviderRegistry.create({"provider": "openai_compatible", "base_url": address, "model": "chat-14b"})
    ledger = BotSpendLedger(tmp_path / "spend.db")
    try:
        for model in ("chat-14b", "org/chat-14b"):
            cost = ledger.record_usage_row(
                "helper-bot", model=model, provider="openai_compatible", provider_obj=provider,
                input_tokens=50_000, output_tokens=10_000,
            )
            assert (cost == 0.0) is home, (address, model)
    finally:
        ledger.close()


def test_an_ollama_behind_openai_compatible_reports_no_trained_window_and_is_not_asked_per_model() -> None:
    asked: list[str] = []

    async def ask(path: str, body: dict[str, Any] | None = None) -> local_probe.ProbeReply | None:
        asked.append(path)
        answers = {
            "/api/version": {"version": "0.9.0"},
            "/api/tags": {"models": [{"name": f"model-{i}:7b"} for i in range(40)]},
            "/api/ps": {"models": [{"name": "model-0:7b"}]},
            "/api/show": {"capabilities": ["completion"], "model_info": {"x.context_length": 131072}},
        }
        return local_probe.ProbeReply(status=200, json=answers.get(path))

    found = asyncio.run(local_probe.async_identify(ask, base_url="http://gpu-box:11434/v1"))
    assert found is not None and found.app == "ollama" and len(found.models) == 40
    assert "/api/show" not in asked
    assert found.models[0].window is None, "the trained length is not the window Ollama serves"


def test_a_saved_model_name_is_a_hint_for_servers_that_name_their_own_model() -> None:
    from prometheus.web.model_settings import is_pending

    def section(provider: str, model: str, url: str = "http://gpu-box:8080") -> dict[str, str]:
        return {"provider": provider, "base_url": url, "model": model}

    assert not is_pending(section("llama_cpp", "served"), section("llama_cpp", "older-name"))
    assert is_pending(section("llama_cpp", "served"), section("llama_cpp", "older-name", "http://gpu-box:9090"))
    assert is_pending(section("ollama", "a:7b"), section("ollama", "b:7b"))
    assert is_pending(section("vllm", "base"), section("vllm", "adapter"))
