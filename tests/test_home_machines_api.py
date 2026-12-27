"""Home machines PR 2 — owner-only ``/api/backends*`` CRUD, live updates, and key/address guards.

Covers CONTRACT.md (Version 2):
1. Capability ``backend_settings`` on ``WebSocketBridge._server_capabilities()``, owner-only access
   (``403 operator_only`` for scoped devices on every ``/api/backends*`` route).
2. ``GET /api/backends`` enriched rows: ``editable``, ``engine``, ``key_set``, ``is_fallback``,
   ``chats``, and ``saved: {model, models, context_limit}`` (exact YAML values, ``null`` where omitted).
3. ``POST /api/backends/check``: ``place`` classification (``this_computer``, ``home_network``,
   ``tailnet``, ``internet``), ``setup-probe.md`` failure reasons, saved-key reuse via ``name`` ONLY
   when ``(scheme, host, port)`` matches, ``bad_url`` (credentials, query, fragment, disguised IP),
   ``blocked_address`` (link-local & cloud metadata, literal and DNS-resolved), and ``plaintext_key``.
4. ``PUT /api/backends/{name}``: live check decides ``provider``; ``llama_cpp`` and ``tensorfold``
   never save ``model`` or ``models``; other engines save only what the person picked; partial edits
   preserve omitted fields and ``null`` clears ``model``/``models``/``context_limit``;
   ``409 key_for_other_host`` on origin change with a saved key; ``api_key: ""`` removes only a
   daemon-named key variable; ``confirm_internet: true`` required for internet addresses.
5. Comment-preserving YAML edits: shipped ``config/prometheus.yaml.default`` (``backends: {}``),
   missing ``backends:`` key, bare-number machine names (``2000:``), interior/inline comments,
   removing an entry with comments inside it, and ``409 config_changed`` with env-file rollback.
6. ``POST /api/backends/{name}/test``: re-probes first so the row is fresh, runs one synthetic tool
   request (``{answers, tools, ms, reason?}``), and gives up with ``reason: "slow"`` on timeout.
7. Real daemon wiring with stand-in vLLM servers: add -> chat on it -> edit mid-reply (in-flight
   reply finishes on old server, next message uses new server) -> fallback ``409 in_use`` & live
   fallback rebuild -> remove (``chats_moved``) -> restart persistence.
8. Zero key leakage across HTTP responses, logs (at ``DEBUG``), and ``prometheus.yaml``.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import secrets
import shutil
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.config.env_file import parse_env_file, set_env_values  # noqa: E402
from prometheus.engine.agent_loop import AgentLoop, LoopContext  # noqa: E402
from prometheus.engine.fallback import build_fallback_target  # noqa: E402
from prometheus.memory.lcm_conversation_store import LCMConversationStore  # noqa: E402
from prometheus.providers import backend_settings as bs  # noqa: E402
from prometheus.providers import backends as backends_mod  # noqa: E402
from prometheus.providers import local_probe  # noqa: E402
from prometheus.providers.backends import BackendRegistry  # noqa: E402
from prometheus.providers.registry import ProviderRegistry  # noqa: E402
from prometheus.router.model_router import (  # noqa: E402
    ModelRouter,
    RouterConfig,
    _build_adapter_for,
    restore_backend_overrides,
    store_backed_persister,
)
from prometheus.web.server import create_app  # noqa: E402
from prometheus.web.ws_server import WebSocketBridge  # noqa: E402


# ---------------------------------------------------------------------------
# Stand-in local model server (vLLM / llama.cpp / Ollama / non-AI / slow / auth)
# ---------------------------------------------------------------------------


class _StandInServer:
    """Thread-backed local HTTP server simulating vLLM, llama.cpp, Ollama, or custom test behavior."""

    def __init__(
        self,
        *,
        mode: str = "vllm",
        models: list[dict[str, Any]] | None = None,
        require_bearer: str | None = None,
        echo_auth_on_error: bool = False,
        tool_behavior: str = "call_tool",  # "call_tool" | "plain_text" | "reject_tools_400" | "slow" | "error_500"
        reply_tag: str = "box-a",
        pause_chat_event: threading.Event | None = None,
        chat_started_event: threading.Event | None = None,
    ) -> None:
        self.mode = mode
        self.models = models if models is not None else [
            {"id": "served-7b", "object": "model", "owned_by": "vllm", "max_model_len": 65536},
            {"id": "served-14b", "object": "model", "owned_by": "vllm", "max_model_len": 131072},
        ]
        self.require_bearer = require_bearer
        self.echo_auth_on_error = echo_auth_on_error
        self.tool_behavior = tool_behavior
        self.reply_tag = reply_tag
        self.pause_chat_event = pause_chat_event
        self.chat_started_event = chat_started_event
        self.seen_requests: list[tuple[str, str, str | None]] = []
        self.chat_requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _record(self, method: str) -> tuple[str, str | None]:
                path = self.path.split("?", 1)[0]
                auth = self.headers.get("Authorization")
                with outer._lock:
                    outer.seen_requests.append((method, path, auth))
                return path, auth

            def _send_json(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self, auth: str | None) -> bool:
                if outer.require_bearer is None:
                    return True
                if auth == f"Bearer {outer.require_bearer}":
                    return True
                msg = f"invalid api key: {auth}" if outer.echo_auth_on_error else "unauthorized"
                self._send_json(401, {"error": {"message": msg}})
                return False

            def do_GET(self) -> None:  # noqa: N802
                path, auth = self._record("GET")
                if not self._check_auth(auth):
                    return

                if outer.mode == "not_ai":
                    raw = b"<html><body>welcome to router admin</body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if outer.mode == "vllm":
                    if path.endswith("/version"):
                        self._send_json(200, {"version": "0.11.2"})
                        return
                    if path.endswith("/v1/models"):
                        self._send_json(200, {"object": "list", "data": outer.models})
                        return
                    self._send_json(404, {"error": "not found"})
                    return

                if outer.mode == "llama_cpp":
                    if path.endswith("/props"):
                        n_ctx = outer.models[0].get("n_ctx", 65536) if outer.models else 65536
                        m_id = outer.models[0]["id"] if outer.models else "served.gguf"
                        self._send_json(
                            200,
                            {
                                "default_generation_settings": {"n_ctx": n_ctx},
                                "model_path": f"/models/{m_id}",
                                "modalities": {"vision": False},
                            },
                        )
                        return
                    if path.endswith("/v1/models"):
                        self._send_json(200, {"object": "list", "data": outer.models})
                        return
                    self._send_json(404, {"error": "not found"})
                    return

                if outer.mode == "tensorfold":
                    if path.endswith("/v1/models"):
                        self._send_json(200, {"object": "list", "data": outer.models})
                        return
                    if path.endswith("/health"):
                        self._send_json(200, {"version": "1.2.0"})
                        return
                    self._send_json(404, {"error": "not found"})
                    return

                if outer.mode == "ollama":
                    if path.endswith("/api/version"):
                        self._send_json(200, {"version": "0.9.0"})
                        return
                    if path.endswith("/api/tags"):
                        self._send_json(
                            200,
                            {"models": [{"name": m["id"]} for m in outer.models]},
                        )
                        return
                    if path.endswith("/api/ps"):
                        self._send_json(
                            200,
                            {
                                "models": [
                                    {"name": m["id"], "context_length": m.get("window", 65536)}
                                    for m in outer.models
                                    if m.get("loaded", True)
                                ]
                            },
                        )
                        return
                    self._send_json(404, {"error": "not found"})
                    return

                if outer.mode == "lm_studio":
                    if path.endswith("/api/v0/models"):
                        self._send_json(200, {"object": "list", "data": outer.models})
                        return
                    if path.endswith("/v1/models"):
                        self._send_json(200, {"object": "list", "data": outer.models})
                        return
                    self._send_json(404, {"error": "not found"})
                    return

                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                path, auth = self._record("POST")
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except ValueError:
                    body = {}

                if not self._check_auth(auth):
                    return

                if outer.mode == "ollama" and path.endswith("/api/show"):
                    mname = body.get("model") or ""
                    match = next((m for m in outer.models if m["id"] == mname), outer.models[0] if outer.models else {})
                    caps = match.get("capabilities", ["completion", "tools"])
                    win = match.get("window", 65536)
                    self._send_json(
                        200,
                        {"capabilities": caps, "model_info": {"general.context_length": win}},
                    )
                    return

                if path.endswith("/chat/completions"):
                    with outer._lock:
                        outer.chat_requests.append({"body": body, "auth": auth})

                    if outer.chat_started_event is not None:
                        outer.chat_started_event.set()
                    if outer.pause_chat_event is not None:
                        outer.pause_chat_event.wait(timeout=10.0)

                    if outer.tool_behavior == "slow":
                        time.sleep(1.5)
                        return

                    if outer.tool_behavior == "error_500":
                        msg = f"upstream failure (auth={auth})" if outer.echo_auth_on_error else "upstream failure"
                        self._send_json(500, {"error": {"message": msg}})
                        return

                    has_tools = bool(body.get("tools"))
                    if has_tools and outer.tool_behavior == "reject_tools_400":
                        self._send_json(400, {"error": {"message": "this model template does not support tools"}})
                        return

                    model_used = body.get("model") or (outer.models[0]["id"] if outer.models else "served-7b")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    if has_tools and outer.tool_behavior == "call_tool":
                        # Check if this is the synthetic `echo_check` tool test vs a normal chat turn
                        tool_names = [
                            t.get("function", {}).get("name")
                            for t in (body.get("tools") or [])
                            if isinstance(t, dict)
                        ]
                        if "echo_check" in tool_names:
                            chunks = [
                                {
                                    "id": "chatcmpl-test",
                                    "object": "chat.completion.chunk",
                                    "model": model_used,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "role": "assistant",
                                                "tool_calls": [
                                                    {
                                                        "index": 0,
                                                        "id": "call_echo_1",
                                                        "type": "function",
                                                        "function": {
                                                            "name": "echo_check",
                                                            "arguments": '{"word":"ok"}',
                                                        },
                                                    }
                                                ],
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                },
                                {
                                    "id": "chatcmpl-test",
                                    "object": "chat.completion.chunk",
                                    "model": model_used,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                                },
                            ]
                            for c in chunks:
                                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                            return

                    reply_text = f"hello from {outer.reply_tag} ({model_used})"
                    chunks = [
                        {
                            "id": "chatcmpl-1",
                            "object": "chat.completion.chunk",
                            "model": model_used,
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant", "content": reply_text}, "finish_reason": None}
                            ],
                        },
                        {
                            "id": "chatcmpl-1",
                            "object": "chat.completion.chunk",
                            "model": model_used,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                        },
                    ]
                    for c in chunks:
                        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(404, {"error": "not found"})

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> "_StandInServer":
        self._thread.start()
        return self

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@contextmanager
def _standin(**kwargs: Any):
    srv = _StandInServer(**kwargs).start()
    try:
        yield srv
    finally:
        srv.close()


class _FakeLCMEngine:
    def __init__(self, store: LCMConversationStore) -> None:
        self.conversation_store = store


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(tmp_path / "config" / "prometheus" / "env"))
    monkeypatch.setattr(backends_mod, "_REGISTRY", None)
    # Clean up any PROMETHEUS_BACKEND_KEY_* env vars added during a test.
    before_keys = {k for k in os.environ if k.startswith(bs.KEY_PREFIX)}
    yield
    for k in list(os.environ):
        if k.startswith(bs.KEY_PREFIX) and k not in before_keys:
            os.environ.pop(k, None)


def _make_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    yaml_text: str | None = None,
    primary_url: str = "http://127.0.0.1:18080/v1",
):
    token = "owner-tok-" + secrets.token_hex(8)
    cfg_path = tmp_path / "prometheus.yaml"
    if yaml_text is None:
        yaml_text = (
            "# Main config comment\n"
            "model:\n"
            f'  provider: "vllm"\n'
            f'  base_url: "{primary_url}"\n'
            '  model: "primary-7b"\n'
            "\n"
            "# Saved home machines\n"
            "backends: {}\n"
        )
    cfg_path.write_text(yaml_text, encoding="utf-8")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("web", {})["api_token"] = token

    reg = BackendRegistry.from_config(cfg)
    monkeypatch.setattr(backends_mod, "_REGISTRY", reg)

    store = LCMConversationStore(tmp_path / "lcm.db")
    primary_provider = ProviderRegistry.create(cfg.get("model") or {"provider": "vllm", "base_url": primary_url, "model": "primary-7b"})
    primary_adapter = _build_adapter_for(str((cfg.get("model") or {}).get("provider") or "vllm"))
    router = ModelRouter(
        RouterConfig(),
        primary_provider=primary_provider,
        primary_adapter=primary_adapter,
        primary_model=str((cfg.get("model") or {}).get("model") or "primary-7b"),
        persist_override=store_backed_persister(store),
    )

    fb = build_fallback_target(cfg.get("model"), detected_model="primary-7b", registry=reg)
    agent_loop = AgentLoop(
        provider=primary_provider,
        model="primary-7b",
        adapter=primary_adapter,
        model_router=router,
        fallback=fb,
    )
    loop_ctx = LoopContext(
        provider=primary_provider,
        model="primary-7b",
        system_prompt="You are Prometheus.",
        max_tokens=256,
        adapter=primary_adapter,
        model_router=router,
        fallback=fb,
    ).seal()
    devices = DeviceStore(tmp_path / "devices.db")
    bridge = WebSocketBridge(
        loop_context=loop_ctx,
        api_token=token,
        config=cfg,
        device_store=devices,
    )

    app = create_app(
        cfg,
        lcm_engine=_FakeLCMEngine(store),
        agent_loop=agent_loop,
        model_router=router,
        device_store=devices,
        local_model="primary-7b",
        backend_registry=reg,
    )
    app.state.config_path = str(cfg_path)
    app.state.ws_bridge = bridge
    client = TestClient(app, client=("127.0.0.1", 50123))
    headers = {"Authorization": f"Bearer {token}"}
    return {
        "app": app,
        "client": client,
        "headers": headers,
        "token": token,
        "cfg": cfg,
        "cfg_path": cfg_path,
        "reg": reg,
        "router": router,
        "store": store,
        "devices": devices,
        "agent_loop": agent_loop,
        "loop_ctx": loop_ctx,
        "bridge": bridge,
    }


# ---------------------------------------------------------------------------
# 1. Capability advertisement & scoped-device / precondition refusals
# ---------------------------------------------------------------------------


def test_capability_advertised_and_scoped_device_refused_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _standin() as primary:
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)
        assert "backend_settings" in w["bridge"]._server_capabilities()

        scoped = w["devices"].mint("scoped-phone", "ios")
        scoped_hdrs = {"Authorization": f"Bearer {scoped['token']}"}

        for method, path, body in [
            ("GET", "/api/backends", None),
            ("POST", "/api/backends/check", {"base_url": primary.base_url}),
            ("PUT", "/api/backends/gpu_box", {"base_url": primary.base_url}),
            ("DELETE", "/api/backends/gpu_box", None),
            ("POST", "/api/backends/gpu_box/probe", None),
            ("POST", "/api/backends/gpu_box/test", None),
        ]:
            resp = w["client"].request(method, path, headers=scoped_hdrs, json=body)
            assert resp.status_code == 403, (method, path, resp.text)
            assert resp.json()["error"] == "operator_only"

        # Owner device (`mint_owner`) is permitted.
        owner_dev = w["devices"].mint_owner("owner-laptop", "macos", by="test")
        owner_hdrs = {"Authorization": f"Bearer {owner_dev['token']}"}
        ok_resp = w["client"].get("/api/backends", headers=owner_hdrs)
        assert ok_resp.status_code == 200
        rows = {r["name"]: r for r in ok_resp.json()["backends"]}
        assert rows["local"]["editable"] is False
        assert rows["local"]["engine"] == "vLLM"
        assert rows["local"]["saved"] == {"model": None, "models": None, "context_limit": None}


def test_preconditions_and_input_validation_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _standin() as srv:
        # 1) No registry -> 503 registry_unavailable
        app_no_reg = create_app({"web": {"api_token": "tok"}}, backend_registry=None)
        c_no_reg = TestClient(app_no_reg)
        hdr = {"Authorization": "Bearer tok"}
        for method, path, body in [
            ("GET", "/api/backends", None),
            ("PUT", "/api/backends/gpu_box", {"base_url": srv.base_url}),
            ("DELETE", "/api/backends/gpu_box", None),
            ("POST", "/api/backends/gpu_box/test", None),
        ]:
            r = c_no_reg.request(method, path, headers=hdr, json=body)
            assert r.status_code == 503 and r.json()["error"] == "registry_unavailable"

        # 2) No config file -> 409 no_config_file
        w = _make_world(tmp_path, monkeypatch, primary_url=srv.base_url)
        w["app"].state.config_path = None
        r_nocfg = w["client"].put("/api/backends/gpu_box", headers=w["headers"], json={"base_url": srv.base_url})
        assert r_nocfg.status_code == 409 and r_nocfg.json()["error"] == "no_config_file"
        w["app"].state.config_path = str(w["cfg_path"])

        # 3) local is not_editable on PUT and DELETE
        assert w["client"].put("/api/backends/local", headers=w["headers"], json={"base_url": srv.base_url}).json()["error"] == "not_editable"
        assert w["client"].delete("/api/backends/local", headers=w["headers"]).json()["error"] == "not_editable"

        # 4) bad_name and reserved_name
        for bad in ("BadUpper", "with-hyphen", "a" * 33):
            r_bad = w["client"].put(f"/api/backends/{bad}", headers=w["headers"], json={"base_url": srv.base_url})
            assert r_bad.status_code == 400 and r_bad.json()["error"] == "bad_name", bad
        for reserved in ("claude", "gpt", "help", "check", "probe", "test"):
            r_res = w["client"].put(f"/api/backends/{reserved}", headers=w["headers"], json={"base_url": srv.base_url})
            assert r_res.status_code == 400 and r_res.json()["error"] == "reserved_name", reserved

        # 5) invalid_body, bad_model, bad_context_limit, bad_key, unknown_backend
        r_unk_field = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": srv.base_url, "provider": "vllm"},
        )
        assert r_unk_field.status_code == 400 and r_unk_field.json()["error"] == "invalid_body"

        r_bad_mdl = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": srv.base_url, "model": "bad model with spaces"},
        )
        assert r_bad_mdl.status_code == 400 and r_bad_mdl.json()["error"] == "bad_model"

        r_bad_ctx = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": srv.base_url, "context_limit": 0},
        )
        assert r_bad_ctx.status_code == 400 and r_bad_ctx.json()["error"] == "bad_context_limit"

        r_bad_ctx_bool = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": srv.base_url, "context_limit": True},
        )
        assert r_bad_ctx_bool.status_code == 400 and r_bad_ctx_bool.json()["error"] == "bad_context_limit"

        r_bad_key = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": srv.base_url, "api_key": "bad key with spaces"},
        )
        assert r_bad_key.status_code == 400 and r_bad_key.json()["error"] == "bad_key"

        r_missing_del = w["client"].delete("/api/backends/missing_box", headers=w["headers"])
        assert r_missing_del.status_code == 404 and r_missing_del.json()["error"] == "unknown_backend"

        r_missing_test = w["client"].post("/api/backends/missing_box/test", headers=w["headers"])
        assert r_missing_test.status_code == 404 and r_missing_test.json()["error"] == "unknown_backend"


# ---------------------------------------------------------------------------
# 2. Address classification, SSRF/metadata guard, confirm_internet, plaintext_key
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_url", "expected_place"),
    [
        ("http://localhost:8000/v1/", "this_computer"),
        ("http://127.0.0.1:8000/v1", "this_computer"),
        ("http://[::1]:8000/v1", "this_computer"),
        ("http://[::ffff:127.0.0.1]:8000/v1", "this_computer"),
        ("http://gpu-box:8000/v1", "home_network"),
        ("http://gpu-box.local:8000", "home_network"),
        ("http://gpu-box.lan:8000", "home_network"),
        ("http://gpu-box.home:8000", "home_network"),
        ("http://10.0.0.12:8000/v1", "home_network"),
        ("http://172.16.4.2:8000/v1", "home_network"),
        ("http://192.168.1.25:8000/v1", "home_network"),
        ("http://[fd12:3456:789a::1]:8000/v1", "home_network"),
        ("https://gpu-box.example-net.ts.net/v1", "tailnet"),
        (f"http://{ipaddress.IPv4Address((100 << 24) | (64 << 16) | (10 << 8) | 5)}:8000/v1", "tailnet"),
        ("http://[fd7a:115c:a1e0::9]:8000/v1", "tailnet"),
        ("https://inference.example.com/v1", "internet"),
        ("https://8.8.8.8/v1", "internet"),
        ("https://[2606:4700:4700::1111]/v1", "internet"),
    ],
)
def test_address_place_classification(raw_url: str, expected_place: str) -> None:
    norm = bs.normalize_backend_url(raw_url)
    assert bs.classify_place(norm) == expected_place


@pytest.mark.parametrize(
    ("bad_url", "expected_code"),
    [
        ("ftp://gpu-box:8000", "bad_url"),
        ("gpu-box:8000", "bad_url"),
        ("http://user:secret@gpu-box:8000/v1", "bad_url"),
        ("http://gpu-box:8000/v1?token=abc", "bad_url"),
        ("http://gpu-box:8000/v1#section", "bad_url"),
        ("http://gpu-box:8000/../admin", "bad_url"),
        ("http://[fe80::1%25en0]:8000", "bad_url"),
        ("http://2130706433:8000", "bad_url"),
        ("http://0x7f000001:8000", "bad_url"),
        ("http://2852039166:80", "blocked_address"),
        ("http://169.254.169.254/latest/meta-data", "blocked_address"),
        ("http://169.254.10.20:8000/v1", "blocked_address"),
        ("http://[fe80::1]:8000/v1", "blocked_address"),
        ("http://[::ffff:169.254.169.254]:8000/v1", "blocked_address"),
        ("http://[::169.254.169.254]:8000/v1", "blocked_address"),
        ("http://[::a9fe:a9fe]:8000/v1", "blocked_address"),
        ("http://[::ffff:0:169.254.169.254]:8000/v1", "blocked_address"),
        ("http://[64:ff9b::169.254.169.254]:8000/v1", "blocked_address"),
        ("http://[fd00:ec2::254]/latest", "blocked_address"),
        (f"http://{ipaddress.IPv4Address((100 << 24) | (100 << 16) | (100 << 8) | 200)}/latest", "blocked_address"),
        ("http://192.0.0.192/latest", "blocked_address"),
        ("http://[::]:8000/v1", "blocked_address"),
        ("http://metadata.google.internal/computeMetadata/v1", "blocked_address"),
        ("http://metadata.goog/v1", "blocked_address"),
    ],
)
def test_bad_and_blocked_urls_refused_before_network(
    bad_url: str,
    expected_code: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _never_resolve(host: str):  # pragma: no cover - must never reach DNS
        raise AssertionError(f"DNS resolution must not run for {bad_url!r} ({host!r})")

    monkeypatch.setattr(local_probe, "_resolve", _never_resolve)
    w = _make_world(tmp_path, monkeypatch)
    r_chk = w["client"].post("/api/backends/check", headers=w["headers"], json={"base_url": bad_url})
    assert r_chk.status_code == 400 and r_chk.json()["error"] == expected_code, (bad_url, r_chk.json())
    r_put = w["client"].put(
        "/api/backends/gpu_box",
        headers=w["headers"],
        json={"base_url": bad_url, "confirm_internet": True},
    )
    assert r_put.status_code == 400 and r_put.json()["error"] == expected_code, (bad_url, r_put.json())


def test_dns_rebinding_to_metadata_and_internet_opt_in_and_plaintext_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _standin() as srv:
        w = _make_world(tmp_path, monkeypatch, primary_url=srv.base_url)

        # 1) Hostname resolving to 169.254.169.254 -> 400 blocked_address (zero sockets opened)
        monkeypatch.setattr(
            local_probe,
            "_resolve",
            lambda host: [(2, "169.254.169.254")] if host == "rebind.example.com" else [(2, "127.0.0.1")],
        )
        r_rebind = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": "https://rebind.example.com/v1"},
        )
        assert r_rebind.status_code == 400 and r_rebind.json()["error"] == "blocked_address"

        # 2) Plain HTTP + key to internet address -> 400 plaintext_key on both check and PUT
        monkeypatch.setattr(local_probe, "_resolve", lambda host: [(2, "203.0.113.10")])
        r_plain_chk = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": f"http://inference.example.com:{srv.port}/v1", "api_key": "sk-test-12345678"},
        )
        assert r_plain_chk.status_code == 400 and r_plain_chk.json()["error"] == "plaintext_key"

        r_plain_put = w["client"].put(
            "/api/backends/cloud_box",
            headers=w["headers"],
            json={
                "base_url": f"http://inference.example.com:{srv.port}/v1",
                "api_key": "sk-test-12345678",
                "confirm_internet": True,
            },
        )
        assert r_plain_put.status_code == 400 and r_plain_put.json()["error"] == "plaintext_key"

        # 3) Internet address without confirm_internet -> 400 confirm_internet; with confirm_internet: true -> 200
        # (the stand-in's loopback address plays a public one here)
        monkeypatch.setattr(local_probe, "_resolve", lambda host: [(2, "127.0.0.1")])
        monkeypatch.setattr(bs, "classify_ip_place", lambda ip: "internet")
        r_no_confirm = w["client"].put(
            "/api/backends/ext_box",
            headers=w["headers"],
            json={"base_url": f"http://inference.example.com:{srv.port}/v1"},
        )
        assert r_no_confirm.status_code == 400 and r_no_confirm.json()["error"] == "confirm_internet"

        # Check succeeds without confirm_internet and marks place="internet"
        r_ext_chk = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": f"http://inference.example.com:{srv.port}/v1"},
        )
        assert r_ext_chk.status_code == 200
        assert r_ext_chk.json()["ok"] is True and r_ext_chk.json()["place"] == "internet"

        r_confirmed = w["client"].put(
            "/api/backends/ext_box",
            headers=w["headers"],
            json={"base_url": f"http://inference.example.com:{srv.port}/v1", "confirm_internet": True},
        )
        assert r_confirmed.status_code == 200
        assert r_confirmed.json()["backend"]["provider"] == "vllm"


# ---------------------------------------------------------------------------
# 3. Check failure codes, (v2) models rules, (v2) saved-key host binding, and zero key leaks
# ---------------------------------------------------------------------------


def test_check_reasons_and_put_400_mirrors_check_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _standin() as primary,
        _standin(mode="not_ai") as not_ai_srv,
        _standin(
            mode="vllm",
            models=[{"id": "tiny-4k", "object": "model", "owned_by": "vllm", "max_model_len": 4096}],
        ) as short_srv,
        _standin(
            mode="lm_studio",
            models=[{"id": "unloaded-7b", "type": "llm", "state": "not-loaded"}],
        ) as unloaded_srv,
        _standin(
            mode="lm_studio",
            models=[{"id": "embed-only", "type": "embeddings", "state": "loaded", "loaded_context_length": 32768}],
        ) as nochat_srv,
        _standin(mode="vllm", models=[]) as empty_srv,
    ):
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)

        cases = [
            (not_ai_srv.base_url, "not_ai"),
            (short_srv.base_url, "short_context"),
            (unloaded_srv.base_url, "none_loaded"),
            (nochat_srv.base_url, "no_chat"),
            (empty_srv.base_url, "no_models"),
        ]
        for url, expected_reason in cases:
            chk = w["client"].post("/api/backends/check", headers=w["headers"], json={"base_url": url}).json()
            assert chk["ok"] is False and chk["reason"] == expected_reason, (url, chk)
            put = w["client"].put("/api/backends/test_box", headers=w["headers"], json={"base_url": url})
            assert put.status_code == 400 and put.json()["error"] == expected_reason, (url, put.json())

        # Unresolvable hostname -> name_not_found
        orig_resolve = local_probe._resolve
        monkeypatch.setattr(
            local_probe,
            "_resolve",
            lambda host: None if host == "ghost-box.local" else orig_resolve(host),
        )
        chk_dns = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": "http://ghost-box.local:8000/v1"},
        ).json()
        assert chk_dns["ok"] is False and chk_dns["reason"] == "name_not_found"
        put_dns = w["client"].put(
            "/api/backends/ghost_box",
            headers=w["headers"],
            json={"base_url": "http://ghost-box.local:8000/v1"},
        )
        assert put_dns.status_code == 400 and put_dns.json()["error"] == "name_not_found"


def test_v2_models_rule_and_partial_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _standin() as primary,
        _standin(
            mode="llama_cpp",
            models=[{"id": "single-served.gguf", "n_ctx": 65536}],
        ) as llama_srv,
        _standin(
            mode="tensorfold",
            models=[
                {
                    "id": "tf-model",
                    "owned_by": "tensorfold",
                    "context_length": 65536,
                    "capabilities": {"text_generation": True},
                }
            ],
        ) as tf_srv,
        _standin(
            mode="vllm",
            models=[
                {"id": "model-a", "max_model_len": 65536},
                {"id": "model-b", "max_model_len": 131072},
                {"id": "model-c", "max_model_len": 131072},
            ],
        ) as vllm_srv,
    ):
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)

        # 1) llama.cpp and TensorFold NEVER save `model` or `models`, even when sent in PUT.
        for bname, url in [("llama_box", llama_srv.base_url.removesuffix("/v1")), ("tf_box", tf_srv.base_url)]:
            res = w["client"].put(
                f"/api/backends/{bname}",
                headers=w["headers"],
                json={"base_url": url, "model": "should-not-save", "models": ["a", "b"], "context_limit": 32768},
            )
            assert res.status_code == 200, res.text
            row = res.json()["backend"]
            assert row["saved"] == {"model": None, "models": None, "context_limit": 32768}
            on_disk = yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["backends"][bname]
            assert "model" not in on_disk and "models" not in on_disk
            assert on_disk["context_limit"] == 32768

        # 2) Multi-model vLLM: only the one picked model is saved, never the server's whole list.
        r_add = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": vllm_srv.base_url, "model": "model-b"},
        )
        assert r_add.status_code == 200
        row_add = r_add.json()["backend"]
        assert row_add["available_models"] == ["model-a", "model-b", "model-c"]
        assert row_add["saved"] == {"model": "model-b", "models": None, "context_limit": None}
        disk_add = yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["backends"]["gpu_box"]
        assert disk_add == {"provider": "vllm", "base_url": vllm_srv.base_url, "model": "model-b"}

        # 3) Partial update: omitting `model` and `base_url` keeps both; setting `context_limit` adds only that.
        r_edit1 = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"context_limit": 65536},
        )
        assert r_edit1.status_code == 200
        assert r_edit1.json()["backend"]["saved"] == {
            "model": "model-b",
            "models": None,
            "context_limit": 65536,
        }

        # 4) Explicit `null` clears `model` and `context_limit`.
        r_clear = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"model": None, "context_limit": None},
        )
        assert r_clear.status_code == 200
        assert r_clear.json()["backend"]["saved"] == {
            "model": None,
            "models": None,
            "context_limit": None,
        }
        disk_clear = yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))["backends"]["gpu_box"]
        assert disk_clear == {"provider": "vllm", "base_url": vllm_srv.base_url}


def test_v2_saved_key_host_binding_handwritten_env_and_zero_key_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret_a = "keyA-" + secrets.token_hex(12)
    secret_b = "keyB-" + secrets.token_hex(12)
    hand_secret = "handKey-" + secrets.token_hex(12)

    caplog.set_level(logging.DEBUG)

    with (
        _standin() as primary,
        _standin(require_bearer=secret_a, echo_auth_on_error=True) as box_a,
        _standin(require_bearer=secret_b, echo_auth_on_error=True) as box_b,
        _standin(require_bearer=hand_secret, echo_auth_on_error=True) as hand_box,
    ):
        set_env_values({"CUSTOM_HAND_KEY": hand_secret})
        monkeypatch.setenv("CUSTOM_HAND_KEY", hand_secret)

        initial_yaml = (
            "model:\n"
            f'  provider: "vllm"\n'
            f'  base_url: "{primary.base_url}"\n'
            '  model: "primary-7b"\n'
            "backends:\n"
            "  hand_box:\n"
            '    provider: "vllm"\n'
            f'    base_url: "{hand_box.base_url}"\n'
            '    api_key_env: "CUSTOM_HAND_KEY"\n'
        )
        w = _make_world(tmp_path, monkeypatch, yaml_text=initial_yaml, primary_url=primary.base_url)

        # 1) Check without key gets needs_key; PUT with secret_a saves key in 0600 env file, not YAML.
        r_nokey = w["client"].post("/api/backends/check", headers=w["headers"], json={"base_url": box_a.base_url})
        assert r_nokey.status_code == 200 and r_nokey.json()["ok"] is False and r_nokey.json()["reason"] == "needs_key"

        r_save = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": box_a.base_url, "api_key": secret_a, "model": "served-7b"},
        )
        assert r_save.status_code == 200
        assert r_save.json()["backend"]["key_set"] is True
        assert "api_key" not in r_save.json()["backend"]
        assert "api_key_env" not in r_save.json()["backend"]

        # 2) `check` with `name: "gpu_box"` uses saved key for the SAME (scheme, host, port)...
        r_recheck_same = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": box_a.base_url, "name": "gpu_box"},
        )
        assert r_recheck_same.status_code == 200 and r_recheck_same.json()["ok"] is True

        # ...and NEVER sends gpu_box's saved key when port/host/scheme differs!
        box_b.seen_requests.clear()
        r_recheck_other = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": box_b.base_url, "name": "gpu_box"},
        )
        assert r_recheck_other.status_code == 200
        assert r_recheck_other.json()["ok"] is False and r_recheck_other.json()["reason"] == "needs_key"
        assert all(auth is None for _, _, auth in box_b.seen_requests), "saved key leaked to another port!"

        # 3) Changing address on `PUT` without api_key -> 409 key_for_other_host!
        r_move_no_key = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": box_b.base_url},
        )
        assert r_move_no_key.status_code == 409 and r_move_no_key.json()["error"] == "key_for_other_host"

        # 4) Moving with the new key succeeds; clearing with `api_key: ""` removes daemon key from env file.
        r_move_with_key = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": box_b.base_url, "api_key": secret_b},
        )
        assert r_move_with_key.status_code == 200 and r_move_with_key.json()["backend"]["key_set"] is True
        assert parse_env_file().get("PROMETHEUS_BACKEND_KEY_GPU_BOX") == secret_b

        # Force an echoing 500 error during `/test` to verify even hostile upstream bodies don't leak the key into logs!
        box_b.tool_behavior = "error_500"
        r_err_test = w["client"].post("/api/backends/gpu_box/test", headers=w["headers"])
        assert r_err_test.status_code == 200 and r_err_test.json()["answers"] is False

        # Delete `gpu_box` -> removes daemon-managed `PROMETHEUS_BACKEND_KEY_GPU_BOX`
        r_del_gpu = w["client"].delete("/api/backends/gpu_box", headers=w["headers"])
        assert r_del_gpu.status_code == 200
        assert "PROMETHEUS_BACKEND_KEY_GPU_BOX" not in parse_env_file()
        assert "PROMETHEUS_BACKEND_KEY_GPU_BOX" not in os.environ

        # 5) Delete `hand_box` -> leaves hand-written `CUSTOM_HAND_KEY` untouched in env file and os.environ!
        r_del_hand = w["client"].delete("/api/backends/hand_box", headers=w["headers"])
        assert r_del_hand.status_code == 200
        assert parse_env_file().get("CUSTOM_HAND_KEY") == hand_secret
        assert os.environ.get("CUSTOM_HAND_KEY") == hand_secret

        # 6) Assert ZERO key occurrences in responses, YAML, and logs!
        yaml_after = w["cfg_path"].read_text(encoding="utf-8")
        list_body = w["client"].get("/api/backends", headers=w["headers"]).text
        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        for secret_val in (secret_a, secret_b, hand_secret):
            assert secret_val not in yaml_after
            assert secret_val not in list_body
            assert secret_val not in r_save.text
            assert secret_val not in r_err_test.text
            assert secret_val not in all_logs


# ---------------------------------------------------------------------------
# 4. Comment-preserving YAML edits: shipped template, no `backends:`, bare-number `2000:`,
#    removing an entry with interior comments, and `409 config_changed` rollback
# ---------------------------------------------------------------------------


def test_shipped_default_template_and_comment_rich_yaml_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    template_src = repo_root / "config" / "prometheus.yaml.default"
    template_text = template_src.read_text(encoding="utf-8")
    orig_comment_count = sum(1 for ln in template_text.splitlines() if ln.lstrip().startswith("#"))
    assert orig_comment_count > 500

    with _standin() as srv_a, _standin() as srv_b:
        # A) Shipped template (`backends: {}`) round-trip: add 2, edit 1, remove both -> back to `backends: {}`
        tpl_copy = tmp_path / "template_prometheus.yaml"
        shutil.copyfile(template_src, tpl_copy)
        w_tpl = _make_world(tmp_path, monkeypatch, yaml_text=tpl_copy.read_text(encoding="utf-8"), primary_url=srv_a.base_url)

        assert w_tpl["client"].put(
            "/api/backends/gpu_box",
            headers=w_tpl["headers"],
            json={"base_url": srv_a.base_url, "model": "served-7b"},
        ).status_code == 200
        assert w_tpl["client"].put(
            "/api/backends/desk_box",
            headers=w_tpl["headers"],
            json={"base_url": srv_b.base_url, "model": "served-14b", "context_limit": 65536},
        ).status_code == 200
        assert w_tpl["client"].put(
            "/api/backends/gpu_box",
            headers=w_tpl["headers"],
            json={"context_limit": 32768},
        ).status_code == 200
        assert w_tpl["client"].delete("/api/backends/gpu_box", headers=w_tpl["headers"]).status_code == 200
        assert w_tpl["client"].delete("/api/backends/desk_box", headers=w_tpl["headers"]).status_code == 200

        after_tpl = w_tpl["cfg_path"].read_text(encoding="utf-8")
        after_comments = sum(1 for ln in after_tpl.splitlines() if ln.lstrip().startswith("#"))
        assert after_comments == orig_comment_count
        assert yaml.safe_load(after_tpl)["backends"] == {}

        # B) File with NO `backends:` key at all
        no_backends_yaml = (
            "# Top header comment\n"
            "model:\n"
            f'  provider: "vllm"\n'
            f'  base_url: "{srv_a.base_url}"\n'
            "# Tail comment\n"
        )
        target_nb = tmp_path / "no_backends.yaml"
        target_nb.write_text(no_backends_yaml, encoding="utf-8")
        upd_nb, norm_nb = bs.edit_backends_yaml(
            no_backends_yaml,
            yaml.safe_load(no_backends_yaml),
            "gpu_box",
            {"provider": "vllm", "base_url": srv_a.base_url},
            target_nb,
        )
        assert "# Top header comment" in upd_nb and "# Tail comment" in upd_nb
        assert norm_nb == {"gpu_box": {"provider": "vllm", "base_url": srv_a.base_url}}
        assert yaml.safe_load(upd_nb)["backends"]["gpu_box"]["base_url"] == srv_a.base_url

        # C) Bare-number `2000:` AND removing an entry that has comments inside it
        commented_yaml = (
            "# Global header\n"
            "model:\n"
            f'  provider: "vllm"\n'
            f'  base_url: "{srv_a.base_url}"\n'
            "\n"
            "# Section comment before backends\n"
            "backends:  # inline on backends\n"
            "  # Comment above 2000\n"
            "  2000:\n"
            "    # Interior comment inside 2000\n"
            '    provider: "vllm"  # inline provider note\n'
            f'    base_url: "{srv_a.base_url}"\n'
            "\n"
            "  # Comment above second_box\n"
            "  second_box:\n"
            "    # Interior comment A inside second_box\n"
            '    provider: "vllm"\n'
            "    # Interior comment B inside second_box\n"
            f'    base_url: "{srv_b.base_url}"\n'
            "\n"
            "# Section comment before backend_probe\n"
            "backend_probe:\n"
            "  ttl_s: 60\n"
        )
        c_dir = tmp_path / "commented"
        c_dir.mkdir()
        w_c = _make_world(c_dir, monkeypatch, yaml_text=commented_yaml, primary_url=srv_a.base_url)

        # Bare-number `2000` loaded as string `"2000"`, can be edited in place preserving its interior comment
        r_edit_num = w_c["client"].put(
            "/api/backends/2000",
            headers=w_c["headers"],
            json={"model": "served-14b"},
        )
        assert r_edit_num.status_code == 200
        text_after_edit = w_c["cfg_path"].read_text(encoding="utf-8")
        assert "# Interior comment inside 2000" in text_after_edit
        assert "# inline provider note" in text_after_edit

        # Remove `second_box` (which has interior comments inside it) -> interior comments removed,
        # surrounding section comments & `2000` comments preserved!
        r_del_second = w_c["client"].delete("/api/backends/second_box", headers=w_c["headers"])
        assert r_del_second.status_code == 200
        text_after_del = w_c["cfg_path"].read_text(encoding="utf-8")
        assert "# Interior comment A inside second_box" not in text_after_del
        assert "# Interior comment B inside second_box" not in text_after_del
        assert "# Global header" in text_after_del
        assert "# Section comment before backends" in text_after_del
        assert "# inline on backends" in text_after_del
        assert "# Comment above 2000" in text_after_del
        assert "# Interior comment inside 2000" in text_after_del
        assert "# Section comment before backend_probe" in text_after_del
        assert list(yaml.safe_load(text_after_del)["backends"].keys()) == ["2000"]

        # D) Concurrent config edit between plan and apply -> 409 config_changed + env-file rollback
        rollback_key = "rk-" + secrets.token_hex(8)
        plan = bs.plan_put(
            name_raw="race_box",
            body={"base_url": srv_a.base_url, "api_key": rollback_key},
            config_path=w_c["cfg_path"],
            registry=w_c["reg"],
        )
        w_c["cfg_path"].write_text(text_after_del + "# concurrent hand edit\n", encoding="utf-8")
        with pytest.raises(bs.BackendSettingsRefused) as exc_info:
            bs.apply_plan(plan)
        assert exc_info.value.status == 409 and exc_info.value.code == "config_changed"
        assert "PROMETHEUS_BACKEND_KEY_RACE_BOX" not in parse_env_file()
        assert "PROMETHEUS_BACKEND_KEY_RACE_BOX" not in os.environ


# ---------------------------------------------------------------------------
# 5. Real daemon + stand-in vLLM servers: add, chat, edit mid-reply, test tool,
#    fallback 409 in_use & live rebuild, remove (`chats_moved`), and restart
# ---------------------------------------------------------------------------


def test_real_daemon_lifecycle_chat_edit_mid_reply_tool_test_remove_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started_evt = threading.Event()
    release_evt = threading.Event()
    key_b = "liveKeyB-" + secrets.token_hex(10)

    with (
        _standin(reply_tag="primary-box", models=[{"id": "primary-7b", "max_model_len": 65536}]) as primary,
        _standin(
            reply_tag="vllm-box-a",
            models=[{"id": "alpha-7b", "max_model_len": 65536}],
            pause_chat_event=release_evt,
            chat_started_event=started_evt,
        ) as vllm_a,
        _standin(
            reply_tag="vllm-box-b",
            models=[{"id": "beta-14b", "max_model_len": 131072}],
            require_bearer=key_b,
        ) as vllm_b,
    ):
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)
        reg_id_before = id(w["reg"])

        # 1) Add `gpu_box` pointing at `vllm_a`
        r_add = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": vllm_a.base_url, "model": "alpha-7b"},
        )
        assert r_add.status_code == 200
        assert r_add.json()["chat_commands"] == "after_restart"
        assert id(w["reg"]) == reg_id_before  # mutated in place!
        assert w["reg"].get("gpu_box") is not None

        # Switch chat session `web:chat1` onto `gpu_box` over REST
        r_sw = w["client"].post(
            "/api/sessions/web:chat1/model",
            headers=w["headers"],
            json={"key": "gpu_box"},
        )
        assert r_sw.status_code == 200 and r_sw.json()["backend"] == "gpu_box"

        # GET /api/backends shows `chats: 1`
        rows_1 = {r["name"]: r for r in w["client"].get("/api/backends", headers=w["headers"]).json()["backends"]}
        assert rows_1["gpu_box"]["chats"] == 1

        # 2) Start a chat reply on `web:chat1` (pauses inside `vllm_a`), and EDIT `gpu_box` mid-reply to `vllm_b`!
        turn1_result: dict[str, Any] = {}

        def _run_turn(msg_text: str, out: dict[str, Any]) -> None:
            res = asyncio.run(
                w["agent_loop"].run_async(
                    system_prompt="You are Prometheus.",
                    user_message=msg_text,
                    session_id="web:chat1",
                )
            )
            out["text"] = res.text

        t1 = threading.Thread(target=_run_turn, args=("first question", turn1_result))
        t1.start()
        assert started_evt.wait(timeout=5.0), "vllm_a never received the first chat turn"

        # Edit `gpu_box` while turn 1 is mid-stream on `vllm_a`!
        r_mid_edit = w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": vllm_b.base_url, "model": "beta-14b", "api_key": key_b},
        )
        assert r_mid_edit.status_code == 200
        assert r_mid_edit.json()["backend"]["base_url"] == vllm_b.base_url
        assert r_mid_edit.json()["backend"]["key_set"] is True

        # Release `vllm_a` so turn 1 finishes where it started.
        release_evt.set()
        t1.join(timeout=5.0)
        assert not t1.is_alive()
        assert "hello from vllm-box-a (alpha-7b)" in turn1_result["text"]

        # Turn 2 on the SAME session `web:chat1` now uses `vllm_b` with the new model & key!
        turn2_result: dict[str, Any] = {}
        _run_turn("second question", turn2_result)
        assert "hello from vllm-box-b (beta-14b)" in turn2_result["text"]
        assert vllm_b.chat_requests and vllm_b.chat_requests[-1]["auth"] == f"Bearer {key_b}"

        # 3) `POST /api/backends/gpu_box/test` re-probes first and verifies tool calling!
        # Simulate model change on vllm_b before test to prove `/test` refreshes the registry row first.
        vllm_b.models = [{"id": "beta-14b", "max_model_len": 262144}]
        r_test_ok = w["client"].post("/api/backends/gpu_box/test", headers=w["headers"])
        assert r_test_ok.status_code == 200
        assert r_test_ok.json()["answers"] is True and r_test_ok.json()["tools"] is True
        assert isinstance(r_test_ok.json()["ms"], int)
        assert w["reg"].status("gpu_box").n_ctx == 262144  # refreshed by `/test`!

        # Non-tool plain-text behavior -> answers: True, tools: False
        vllm_b.tool_behavior = "reject_tools_400"
        r_test_notools = w["client"].post("/api/backends/gpu_box/test", headers=w["headers"])
        assert r_test_notools.status_code == 200
        assert r_test_notools.json()["answers"] is True and r_test_notools.json()["tools"] is False

        # Slow server exceeding TEST_TIMEOUT_S -> answers: False, reason: "slow"
        vllm_b.tool_behavior = "slow"
        monkeypatch.setattr(bs, "TEST_TIMEOUT_S", 0.25)
        r_test_slow = w["client"].post("/api/backends/gpu_box/test", headers=w["headers"])
        assert r_test_slow.status_code == 200
        assert r_test_slow.json()["answers"] is False and r_test_slow.json()["reason"] == "slow"
        vllm_b.tool_behavior = "call_tool"
        monkeypatch.setattr(bs, "TEST_TIMEOUT_S", 25.0)

        # 4) Fallback `409 in_use` protection + live fallback rebuild on edit
        w["cfg"]["model"]["fallback"] = {"enabled": True, "backend": "gpu_box"}
        rows_fb = {r["name"]: r for r in w["client"].get("/api/backends", headers=w["headers"]).json()["backends"]}
        assert rows_fb["gpu_box"]["is_fallback"] is True

        r_del_in_use = w["client"].delete("/api/backends/gpu_box", headers=w["headers"])
        assert r_del_in_use.status_code == 409 and r_del_in_use.json()["error"] == "in_use"

        # Editing `gpu_box` while it is the fallback rebuilds both `agent_loop._fallback` and `loop_ctx.fallback`!
        assert w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"context_limit": 131072},
        ).status_code == 200
        assert w["agent_loop"]._fallback is not None and w["agent_loop"]._fallback.backend == "gpu_box"
        assert w["loop_ctx"].fallback is not None and w["loop_ctx"].fallback.backend == "gpu_box"

        # 5) Clear fallback and remove `gpu_box` -> moves `web:chat1` back to primary (`chats_moved == 1`)!
        w["cfg"]["model"].pop("fallback", None)
        r_del = w["client"].delete("/api/backends/gpu_box", headers=w["headers"])
        assert r_del.status_code == 200
        assert r_del.json() == {"removed": "gpu_box", "chats_moved": 1}
        assert id(w["reg"]) == reg_id_before and w["reg"].get("gpu_box") is None
        assert w["store"].all_session_backends() == {}

        turn3_result: dict[str, Any] = {}
        _run_turn("third question after delete", turn3_result)
        assert "hello from primary-box (primary-7b)" in turn3_result["text"]

        # 6) Re-add `gpu_box`, bind `web:chat2`, and simulate a daemon restart from disk!
        assert w["client"].put(
            "/api/backends/gpu_box",
            headers=w["headers"],
            json={"base_url": vllm_b.base_url, "model": "beta-14b", "api_key": key_b},
        ).status_code == 200
        assert w["client"].post(
            "/api/sessions/web:chat2/model",
            headers=w["headers"],
            json={"key": "gpu_box"},
        ).status_code == 200

        reloaded_cfg = yaml.safe_load(w["cfg_path"].read_text(encoding="utf-8"))
        reloaded_reg = BackendRegistry.from_config(reloaded_cfg)
        monkeypatch.setattr(backends_mod, "_REGISTRY", reloaded_reg)
        asyncio.run(reloaded_reg.probe_all(force=True))
        assert reloaded_reg.status("gpu_box").ok is True

        reloaded_router = ModelRouter(
            RouterConfig(),
            primary_provider=w["loop_ctx"].provider,
            primary_adapter=w["loop_ctx"].adapter,
            primary_model="primary-7b",
            persist_override=store_backed_persister(w["store"]),
        )
        restored_count, skipped = restore_backend_overrides(
            reloaded_router,
            reloaded_reg,
            w["store"].all_session_backends(),
            reloaded_cfg,
        )
        assert restored_count == 1 and skipped == []
        decision = reloaded_router.route("hello after restart", context={"session_id": "web:chat2"})
        assert decision.backend == "gpu_box" and decision.model_name == "beta-14b"


# ---------------------------------------------------------------------------
# 6. Review #1 regression suite (H1, H2, H3, M1, M2, M3, L1, L2)
# ---------------------------------------------------------------------------


def test_review1_h1_h2_h3_resolved_ip_place_upgrade_dns_pinning_and_saved_internet_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.context.compactor import ContextCompactor

    with _standin() as srv, _standin() as srv2:
        w = _make_world(tmp_path, monkeypatch, primary_url=srv.base_url)
        compactor = ContextCompactor.from_config(
            {**w["cfg"], "compaction": {"enabled": True}},
            provider=w["loop_ctx"].provider,
            model="primary-7b",
            registry=w["reg"],
        )
        assert compactor is not None
        w["app"].state.compactor = compactor

        # H1: A single-label or `.local` hostname that resolves via search domain to a public IP
        # MUST upgrade `place` to `"internet"`, refusing `plaintext_key` and requiring `confirm_internet`
        # BEFORE opening any socket!
        srv.seen_requests.clear()
        monkeypatch.setattr(
            local_probe,
            "_resolve",
            lambda host: [(2, "203.0.113.10")] if host in ("searchbox", "searchbox.local") else [(2, "127.0.0.1")],
        )
        r_h1_key = w["client"].post(
            "/api/backends/check",
            headers=w["headers"],
            json={"base_url": f"http://searchbox:{srv.port}/v1", "api_key": "sk-secret-key"},
        )
        assert r_h1_key.status_code == 400 and r_h1_key.json()["error"] == "plaintext_key"
        assert srv.seen_requests == []

        r_h1_confirm = w["client"].put(
            "/api/backends/search_box",
            headers=w["headers"],
            json={"base_url": f"http://searchbox.local:{srv.port}/v1"},
        )
        assert r_h1_confirm.status_code == 400 and r_h1_confirm.json()["error"] == "confirm_internet"
        assert srv.seen_requests == []

        # H2: TTL=0 DNS-rebinding host returning `127.0.0.1` on lookup #1 and `169.254.169.254` on lookup #2:
        # `PUT` pins the vetted IP from lookup #1 and never re-resolves on its follow-up calls, and a later `/test`
        # judges the new answer.
        lookup_counter = {"n": 0}

        def _rebinding_resolve(host: str):
            if host == "rebind-box.local":
                lookup_counter["n"] += 1
                if lookup_counter["n"] == 1:
                    return [(2, "127.0.0.1")]
                return [(2, "169.254.169.254")]
            return [(2, "127.0.0.1")]

        monkeypatch.setattr(local_probe, "_resolve", _rebinding_resolve)
        r_put_pinned = w["client"].put(
            "/api/backends/rebind_box",
            headers=w["headers"],
            json={"base_url": f"http://rebind-box.local:{srv.port}/v1"},
        )
        assert r_put_pinned.status_code == 200
        assert lookup_counter["n"] == 1  # `reg.probe` reused the pinned IP without a 2nd DNS lookup!

        r_test_blocked = w["client"].post("/api/backends/rebind_box/test", headers=w["headers"])
        assert r_test_blocked.status_code == 400 and r_test_blocked.json()["error"] == "blocked_address"

        # H3 + M3: Saving an internet machine with `confirm_internet: true`, then partial-editing it
        # without resending `confirm_internet` succeeds (same origin) AND updates `ContextCompactor` live!
        monkeypatch.setattr(local_probe, "_resolve", lambda host: [(2, "127.0.0.1")])
        monkeypatch.setattr(bs, "classify_ip_place", lambda ip: "internet")  # the stand-in plays a public address
        ext_url_1 = f"http://ext.example.com:{srv.port}/v1"
        ext_url_2 = f"http://ext.example.com:{srv2.port}/v1"

        # Use an openai_compatible stand-in (no reported window) to verify ContextCompactor live hints!
        r_ext_save = w["client"].put(
            "/api/backends/ext_box",
            headers=w["headers"],
            json={"base_url": ext_url_1, "confirm_internet": True, "context_limit": 49152},
        )
        assert r_ext_save.status_code == 200
        # Edit without `confirm_internet` (and omitting `base_url`) on same origin -> 200!
        r_ext_partial = w["client"].put(
            "/api/backends/ext_box",
            headers=w["headers"],
            json={"context_limit": 98304},
        )
        assert r_ext_partial.status_code == 200
        assert compactor._backend_hints()["ext_box"] == 98304

        # Changing origin (port changed) to another internet origin WITHOUT `confirm_internet: true` -> 400 confirm_internet!
        r_ext_moved = w["client"].put(
            "/api/backends/ext_box",
            headers=w["headers"],
            json={"base_url": ext_url_2},
        )
        assert r_ext_moved.status_code == 400 and r_ext_moved.json()["error"] == "confirm_internet"


def test_review1_m1_m2_l1_l2_yaml_edge_cases_env_var_scrub_boundary_redaction_and_single_shot_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    # M1: Compact indentless YAML lists, multi-comment lists, repeated `# ---` divider comments on DELETE,
    # and unquoted YAML 1.1 boolean/octal/underscore-number keys (`on:`, `010:`, `4090_2:`).
    tricky_yaml = (
        "# ---\n"
        "model:\n"
        '  provider: "vllm"\n'
        '  base_url: "http://127.0.0.1:8000/v1"\n'
        "# middle comment\n"
        "backends:\n"
        "  on:\n"
        '    provider: "vllm"\n'
        '    base_url: "http://127.0.0.1:8000/v1"\n'
        "    models:\n"
        "    - m1\n"
        "    - m2\n"
        "  010:\n"
        "    # ---\n"
        '    provider: "vllm"\n'
        '    base_url: "http://127.0.0.1:8000/v1"\n'
        "    models:\n"
        "      # c1\n"
        "      # c2\n"
        "      - m3\n"
        "# tail comment\n"
    )
    target = tmp_path / "tricky.yaml"
    doc = yaml.safe_load(tricky_yaml)

    # Update `on` (replacing compact `- m1` list cleanly)
    upd1, _ = bs.edit_backends_yaml(
        tricky_yaml,
        doc,
        "on",
        {"provider": "vllm", "base_url": "http://127.0.0.1:8000/v1", "models": ["m9"]},
        target,
    )
    doc1 = yaml.safe_load(upd1)
    assert "on" in doc1["backends"] and True not in doc1["backends"]
    assert doc1["backends"]["on"]["models"] == ["m9"]

    # Update `010` (multi-comment indented sequence + YAML 1.1 octal int `8` key)
    upd2, _ = bs.edit_backends_yaml(
        upd1,
        doc1,
        "010",
        {"provider": "vllm", "base_url": "http://127.0.0.1:8000/v1", "models": ["m4"]},
        target,
    )
    doc2 = yaml.safe_load(upd2)
    assert "010" in doc2["backends"] and 8 not in doc2["backends"]

    # Delete `010` (which contains a repeated `# ---` divider comment that also appears at line 1)
    upd3, _ = bs.edit_backends_yaml(upd2, doc2, "010", None, target)
    assert upd3.startswith("# ---\n") and "# middle comment\n" in upd3 and "# tail comment\n" in upd3
    assert list(yaml.safe_load(upd3)["backends"].keys()) == ["on"]

    # M2 + L1 + L2:
    # - Short key ("k/9") & key straddling byte 500 redacted in logs;
    # - Missing key variable NEVER leaks env variable name in `GET /api/backends` `row["error"]`;
    # - Key present ONLY in env file (not `os.environ`) works across `probe_backend` and `/test`;
    # - `/test` executes ONE non-retried attempt on 500 (not 4 retries);
    # - Whitespace-only `api_key: "   "` returns `400 bad_key`;
    # - Partial edit of `context_limit` when `saved.models` has an unloaded secondary LM Studio model succeeds!
    short_key = "k/9"
    boundary_key = "secretBoundaryKey-" + secrets.token_hex(8)
    env_only_key = "envOnly-" + secrets.token_hex(8)

    with (
        _standin() as primary,
        _standin(require_bearer=env_only_key) as env_srv,
        _standin(tool_behavior="error_500") as err500_srv,
        _standin(
            mode="lm_studio",
            models=[
                {"id": "loaded-m1", "type": "llm", "state": "loaded", "loaded_context_length": 65536},
                {"id": "unloaded-m2", "type": "llm", "state": "not-loaded"},
            ],
        ) as lms_srv,
    ):
        # Boundary redaction unit check (straddling char 500 + JSON-escaped slash)
        prefix = "x" * 492
        redacted_b = bs.redact_bearer_preview(prefix + boundary_key + "-tail", boundary_key, limit=500)
        assert boundary_key not in redacted_b and boundary_key[:6] not in redacted_b
        redacted_s = bs.redact_bearer_preview('{"err":"bad key k\\/9"}', short_key, limit=500)
        assert "k/9" not in redacted_s and "k\\/9" not in redacted_s

        # Missing hand-written key variable -> scrubbed from HTTP `/api/backends` response
        yaml_with_unset = (
            "model:\n"
            f'  provider: "vllm"\n'
            f'  base_url: "{primary.base_url}"\n'
            '  model: "primary-7b"\n'
            "backends:\n"
            "  unset_box:\n"
            '    provider: "vllm"\n'
            f'    base_url: "{env_srv.base_url}"\n'
            '    api_key_env: "SECRET_CUSTOM_VAR_NAME"\n'
        )
        w = _make_world(tmp_path, monkeypatch, yaml_text=yaml_with_unset, primary_url=primary.base_url)
        list_unset = w["client"].get("/api/backends", headers=w["headers"]).text
        assert "SECRET_CUSTOM_VAR_NAME" not in list_unset

        # Put key ONLY in env file (not os.environ) -> probe & test both find it!
        set_env_values({"SECRET_CUSTOM_VAR_NAME": env_only_key})
        monkeypatch.delenv("SECRET_CUSTOM_VAR_NAME", raising=False)
        rows_now = {
            r["name"]: r
            for r in w["client"].get("/api/backends?refresh=1", headers=w["headers"]).json()["backends"]
        }
        assert rows_now["unset_box"]["ok"] is True and rows_now["unset_box"]["key_set"] is True
        r_env_test = w["client"].post("/api/backends/unset_box/test", headers=w["headers"])
        assert r_env_test.status_code == 200 and r_env_test.json()["answers"] is True

        # L1: `/test` against a 500 server makes ONE `/chat/completions` attempt (no 4x retry backoff)
        assert w["client"].put(
            "/api/backends/err_box",
            headers=w["headers"],
            json={"base_url": err500_srv.base_url},
        ).status_code == 200
        err500_srv.chat_requests.clear()
        r_500 = w["client"].post("/api/backends/err_box/test", headers=w["headers"])
        assert r_500.status_code == 200 and r_500.json()["answers"] is False
        assert len(err500_srv.chat_requests) == 1

        # L2(a): Whitespace-only `api_key: "   "` -> 400 bad_key
        r_ws_key = w["client"].put(
            "/api/backends/err_box",
            headers=w["headers"],
            json={"api_key": "   "},
        )
        assert r_ws_key.status_code == 400 and r_ws_key.json()["error"] == "bad_key"

        # L2(b): LM Studio with `saved.models` containing an unloaded secondary model allows partial edit of `context_limit`
        lms_yaml = (
            "model:\n"
            f'  provider: "vllm"\n'
            f'  base_url: "{primary.base_url}"\n'
            '  model: "primary-7b"\n'
            "backends:\n"
            "  lms_box:\n"
            '    provider: "lm_studio"\n'
            f'    base_url: "{lms_srv.base_url}"\n'
            '    model: "loaded-m1"\n'
            '    models: ["loaded-m1", "unloaded-m2"]\n'
        )
        d2 = tmp_path / "lms"
        d2.mkdir()
        w2 = _make_world(d2, monkeypatch, yaml_text=lms_yaml, primary_url=primary.base_url)
        r_lms_ctx = w2["client"].put(
            "/api/backends/lms_box",
            headers=w2["headers"],
            json={"context_limit": 32768},
        )
        assert r_lms_ctx.status_code == 200
        assert r_lms_ctx.json()["backend"]["saved"] == {
            "model": "loaded-m1",
            "models": ["loaded-m1", "unloaded-m2"],
            "context_limit": 32768,
        }

        # R2-L1(b): `POST /api/backends/{name}/probe` also scrubs hand-written `api_key_env` names
        monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(tmp_path / "empty-env"))
        r_probe_unset = w["client"].post("/api/backends/unset_box/probe", headers=w["headers"])
        assert r_probe_unset.status_code == 200
        assert "SECRET_CUSTOM_VAR_NAME" not in r_probe_unset.text


def test_review1_round2_real_https_sni_dual_stack_failover_and_yaml_alias_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime
    import socket as _socket
    import ssl as _ssl

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    # 1) R2-L1(a): Adding `"on"` into a block `backends:` that already has an unquoted `yes:` entry
    alias_yaml = (
        "backends:\n"
        "  yes:\n"
        '    provider: "vllm"\n'
        '    base_url: "http://127.0.0.1:8000/v1"\n'
    )
    upd_alias, norm_alias = bs.edit_backends_yaml(
        alias_yaml,
        yaml.safe_load(alias_yaml),
        "on",
        {"provider": "vllm", "base_url": "http://127.0.0.1:8001/v1"},
        tmp_path / "alias.yaml",
    )
    reparsed_alias = yaml.safe_load(upd_alias)
    assert True in reparsed_alias["backends"] and "on" in reparsed_alias["backends"]
    assert "on" in norm_alias

    # 2) R2-H1 + R2-M1: Real TLS (`https://tls-box.local:<port>/v1`) over `httpx` + `_PinnedIPTransport`
    #    with SNI `str` verification AND dual-stack IPv6 `[::1]` failover when IPv4 `127.0.0.1` refuses!
    has_ipv6_loopback = True
    try:
        probe_v6 = _socket.socket(_socket.AF_INET6, _socket.SOCK_STREAM)
        try:
            probe_v6.bind(("::1", 0))
        finally:
            probe_v6.close()
    except OSError:
        has_ipv6_loopback = False

    key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "tls-box.local")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("tls-box.local")]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_pem = tmp_path / "tls_cert.pem"
    key_pem = tmp_path / "tls_key.pem"
    cert_pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_pem.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    monkeypatch.setenv("SSL_CERT_FILE", str(cert_pem))

    tls_secret = "tlsKey-" + secrets.token_hex(8)

    class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
        address_family = _socket.AF_INET6

    with _standin() as primary, _standin(require_bearer=tls_secret) as tls_srv:
        # Re-bind `tls_srv` onto TLS (on `[::1]` if IPv6 loopback is available so `127.0.0.1` on that port
        # refuses and exercises dual-stack IPv4 -> IPv6 failover; else `127.0.0.1` TLS).
        handler_cls = tls_srv._httpd.RequestHandlerClass
        tls_srv.close()

        server_ctx = _ssl.SSLContext(_ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(certfile=str(cert_pem), keyfile=str(key_pem))

        if has_ipv6_loopback:
            https_httpd: ThreadingHTTPServer = _IPv6ThreadingHTTPServer(("::1", 0), handler_cls)
        else:
            https_httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        https_httpd.daemon_threads = True
        https_port = int(https_httpd.server_address[1])
        https_httpd.socket = server_ctx.wrap_socket(https_httpd.socket, server_side=True)
        https_thread = threading.Thread(target=https_httpd.serve_forever, daemon=True)
        https_thread.start()
        try:
            if has_ipv6_loopback:
                resolved_list = [(_socket.AF_INET, "127.0.0.1"), (_socket.AF_INET6, "::1")]
            else:
                resolved_list = [(_socket.AF_INET, "127.0.0.1")]

            orig_resolve = local_probe._resolve
            monkeypatch.setattr(
                local_probe,
                "_resolve",
                lambda host: list(resolved_list) if host == "tls-box.local" else orig_resolve(host),
            )

            w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)
            https_url = f"https://tls-box.local:{https_port}/v1"

            r_chk = w["client"].post(
                "/api/backends/check",
                headers=w["headers"],
                json={"base_url": https_url, "api_key": tls_secret},
            )
            assert r_chk.status_code == 200 and r_chk.json()["ok"] is True, r_chk.text

            r_put = w["client"].put(
                "/api/backends/tls_box",
                headers=w["headers"],
                json={"base_url": https_url, "api_key": tls_secret, "model": "served-7b"},
            )
            assert r_put.status_code == 200, r_put.text
            assert r_put.json()["backend"]["ok"] is True

            r_test = w["client"].post("/api/backends/tls_box/test", headers=w["headers"])
            assert r_test.status_code == 200, r_test.text
            assert r_test.json()["answers"] is True and r_test.json()["tools"] is True
        finally:
            https_httpd.shutdown()
            https_httpd.server_close()


# ---------------------------------------------------------------------------
# 9. Review #2: names people really use at home, machines already in the file, thinking models
# ---------------------------------------------------------------------------

_V4, _V6 = 2, 10


@pytest.mark.parametrize(
    ("host", "extra", "place"),
    [
        ("studio.local", [(_V6, "fe80::1c2a:3bff:fe4d:5e6f")], "home_network"),  # what a Mac answers with
        ("studio.local", [(_V6, "2001:db8:1::25")], "home_network"),  # and a public IPv6 one from the provider
        ("gpu.example.com", [], "this_computer"),  # an own domain that points home
        ("gpu_box", [], "home_network"),  # a Compose service name
        ("0.0.0.0", [], "this_computer"),  # what a server prints when it listens everywhere
    ],
)
def test_names_people_use_at_home_can_be_saved_with_a_key(
    host: str, extra: list[tuple[int, str]], place: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _standin() as primary, _standin() as srv:
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)
        real = local_probe._resolve
        monkeypatch.setattr(local_probe, "_resolve", lambda h: [*extra, (_V4, "127.0.0.1")] if h == host else real(h))
        url = f"http://{host}:{srv.port}/v1"
        checked = w["client"].post("/api/backends/check", headers=w["headers"], json={"base_url": url}).json()
        assert checked["ok"] is True and checked["place"] == place, checked
        saved = w["client"].put("/api/backends/home_box", headers=w["headers"],
                                json={"base_url": url, "api_key": "key-for-the-box-1"})
        assert saved.status_code == 200 and saved.json()["backend"]["ok"] is True, saved.text


def test_a_metadata_address_refuses_the_name_even_beside_a_private_one() -> None:
    for answers in ([(_V4, "169.254.169.254"), (_V4, "192.168.1.5")], [(_V6, "fe80::1")]):
        with pytest.raises(bs.BackendSettingsRefused) as refused:
            bs.vet_resolved("home_network", answers)
        assert refused.value.code == "blocked_address"
    assert bs.vet_resolved("home_network", [(_V4, "203.0.113.10")])[0] == "internet"
    assert bs.vet_resolved("internet", [(_V4, "203.0.113.10"), (_V4, "192.168.1.5")])[0] == "internet"


@pytest.mark.parametrize("name_and_host", [("box", "gpu_box"), ("box", "0.0.0.0"), ("box", "studio.local"), ("test", "gpu-box")])
def test_a_machine_already_in_the_file_is_still_asked_where_the_file_says(
    name_and_host: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rules for saving a machine must not take down one that works today."""
    import socket

    name, host = name_and_host
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda h, *a, **k: real(
        "127.0.0.1" if (h.decode() if isinstance(h, bytes) else h) == host else h, *a, **k))
    monkeypatch.setattr(local_probe, "_resolve", lambda h: [(_V6, "fe80::1")])
    with _standin() as srv:
        reg = BackendRegistry.from_config({
            "model": {"provider": "anthropic"},
            "backends": {name: {"provider": "vllm", "base_url": f"http://{host}:{srv.port}/v1"}},
        })
        assert reg.config_errors == []
        status = asyncio.run(reg.probe(name))
        assert status.ok is True, status.error


def test_a_saved_machine_named_test_can_be_edited_but_a_new_one_cannot_take_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _standin() as primary, _standin() as srv:
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)
        body = {"base_url": srv.base_url}
        refused = w["client"].put("/api/backends/test", headers=w["headers"], json=body)
        assert refused.status_code == 400 and refused.json()["error"] == "reserved_name"
        w["reg"].upsert(backends_mod.BackendSpec(name="test", provider="vllm", base_url=srv.base_url))
        assert w["client"].put("/api/backends/test", headers=w["headers"], json=body).status_code == 200


def test_an_edit_keeps_a_key_line_whose_variable_is_not_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MY_BOX_KEY", raising=False)
    with _standin() as primary, _standin() as srv:
        w = _make_world(tmp_path, monkeypatch, primary_url=primary.base_url)
        w["reg"].upsert(backends_mod.BackendSpec(
            name="box", provider="vllm", base_url=srv.base_url, api_key_env="MY_BOX_KEY"))
        saved = w["client"].put("/api/backends/box", headers=w["headers"], json={"context_limit": 40000})
        assert saved.status_code == 200, saved.text
        entry = yaml.safe_load(Path(w["app"].state.config_path).read_text(encoding="utf-8"))["backends"]["box"]
        assert entry["api_key_env"] == "MY_BOX_KEY" and entry["context_limit"] == 40000


def test_a_model_that_only_thought_still_answered() -> None:
    from types import SimpleNamespace

    from prometheus.engine.messages import ConversationMessage
    from prometheus.engine.usage import UsageSnapshot
    from prometheus.providers.base import ApiMessageCompleteEvent

    async def turn(tokens: int) -> tuple[bool, bool]:
        async def stream(_request: Any):
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(role="assistant", content=[]),
                usage=UsageSnapshot(input_tokens=5, output_tokens=tokens), stop_reason="length")
        return await bs._consume_single_turn(SimpleNamespace(_call_once=stream), SimpleNamespace())

    assert asyncio.run(turn(1024)) == (True, False)
    assert asyncio.run(turn(0)) == (False, False)
    assert bs.TEST_MAX_TOKENS >= 1024, "a thinking model needs room before it calls the tool"


def test_the_loaded_model_is_found_far_down_a_long_list() -> None:
    entries = [{"id": f"model-{i}", "type": "llm", "state": "not-loaded"} for i in range(30)]
    entries.append({"id": "the-loaded-one", "type": "llm", "state": "loaded", "loaded_context_length": 65536})
    found = local_probe._lm_studio_found("http://desk-box:1234", entries, max_models=bs.CHECK_MAX_MODELS)
    assert [m.id for m in found.models if m.usable] == ["the-loaded-one"]


def test_a_machine_removed_while_it_is_being_checked_does_not_come_back() -> None:
    async def slow(spec: Any, _timeout: float) -> Any:
        await asyncio.sleep(0.2)
        return backends_mod.BackendStatus(name=spec.name, provider=spec.provider, base_url=spec.base_url)

    async def run() -> tuple[list[str], list[str]]:
        reg = BackendRegistry.from_config({"model": {"provider": "anthropic"}, "backends": {
            "going": {"provider": "vllm", "base_url": "http://gpu-box:8000/v1"},
            "staying": {"provider": "vllm", "base_url": "http://gpu-box:8001/v1"},
        }}, probe=slow)
        task = asyncio.create_task(reg.probe_all(force=True))
        await asyncio.sleep(0.05)
        reg.remove("going")
        return list(await task), list(reg.snapshot())

    assert asyncio.run(run()) == (["staying"], ["staying"])
