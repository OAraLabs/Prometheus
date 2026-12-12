"""Regression tests for live dogfood kinks (DOGFOOD-002/004/005/006/009/010)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from prometheus.api.turn_errors import KIND_RATE_LIMIT, classify_turn_error
from prometheus.cli.doctor import check_bash_floors
from prometheus.infra.doctor import Doctor
from prometheus.permissions import confinement as C

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.skills.registry import SkillRegistry  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# DOGFOOD-002: _check_cloud_keys reads ~/.config/prometheus/env like Inference
# ---------------------------------------------------------------------------


def test_cloud_keys_reads_env_file_without_leaking_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "env"
    secret = "zai-super-secret-value-999"
    env_file.write_text(f"ZAI_API_KEY={secret}\nQWEN_API_KEY=qwen-secret-888\n", encoding="utf-8")
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(env_file))
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)

    check = Doctor(config={})._check_cloud_keys()
    assert check.name == "Cloud keys"
    assert check.status == "info"
    assert "GLM set" in check.message
    assert "Qwen set" in check.message
    assert secret not in check.message
    assert "qwen-secret-888" not in check.message
    # Must NOT mutate os.environ as a side effect of diagnostics
    assert "ZAI_API_KEY" not in __import__("os").environ


# ---------------------------------------------------------------------------
# DOGFOOD-004: macOS bash write-floor doctor fix does not suggest apt/bwrap
# ---------------------------------------------------------------------------


def test_macos_bash_write_floor_fix_omits_apt_bubblewrap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(C, "BWRAP_BIN", "bwrap-not-installed-probe")
    C.reset_cache()
    C.reset_write_cache()
    try:
        rows = check_bash_floors({"security": {"bash_write_confinement": "auto"}})
        write_row = next(r for r in rows if r.name == "Bash write floor")
        assert write_row.fix is not None
        assert "apt install bubblewrap" not in write_row.fix
        assert "macOS" in write_row.fix
    finally:
        C.reset_cache()
        C.reset_write_cache()


# ---------------------------------------------------------------------------
# DOGFOOD-009: doctor explicitly reports optional Playwright / BrowserTool
# ---------------------------------------------------------------------------


def test_doctor_reports_browser_automation_presence_and_absence(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = Doctor(config={})

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "playwright" else object())
    absent = doc._check_browser_automation()
    assert absent.name == "Browser tool"
    assert absent.status == "info"
    assert "playwright not installed" in absent.message
    assert absent.fix and "playwright" in absent.fix

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "playwright" else None)
    present = doc._check_browser_automation()
    assert present.name == "Browser tool"
    assert present.status == "ok"
    assert "playwright installed" in present.message


# ---------------------------------------------------------------------------
# DOGFOOD-006: turn_errors recognizes Z.ai + Qwen hosts; POST /api/chat maps 429
# ---------------------------------------------------------------------------


def test_turn_errors_recognizes_zai_and_dashscope_hosts() -> None:
    req_glm = httpx.Request("POST", "https://api.z.ai/api/coding/paas/v4/chat/completions")
    resp_glm = httpx.Response(429, request=req_glm, headers={"Retry-After": "12"})
    exc_glm = httpx.HTTPStatusError("429 Too Many Requests", request=req_glm, response=resp_glm)

    info_glm = classify_turn_error(exc_glm)
    assert info_glm["kind"] == KIND_RATE_LIMIT
    assert info_glm["provider"] == "glm"
    assert info_glm["status"] == 429

    req_qwen = httpx.Request("POST", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions")
    resp_qwen = httpx.Response(429, request=req_qwen)
    exc_qwen = httpx.HTTPStatusError("429 Too Many Requests", request=req_qwen, response=resp_qwen)
    assert classify_turn_error(exc_qwen)["provider"] == "qwen"


def test_post_chat_maps_upstream_429_to_http_429_and_redacts_query_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))

    class _RateLimitedLoop:
        async def run_async(self, **kwargs):
            req = httpx.Request("POST", "https://api.z.ai/v4/chat/completions?key=LEAK_ME_NOT")
            resp = httpx.Response(429, request=req, headers={"Retry-After": "15"})
            raise httpx.HTTPStatusError(
                "Client error '429 Too Many Requests' for url 'https://api.z.ai/v4/chat/completions?key=LEAK_ME_NOT'",
                request=req,
                response=resp,
            )

    app = create_app(
        {},
        session_mgr=SessionManager(),
        skill_registry=SkillRegistry(),
        agent_loop=_RateLimitedLoop(),
    )
    app.state.ws_bridge = SimpleNamespace(loop_context=SimpleNamespace(system_prompt="sys"))
    client = TestClient(app)

    r = client.post("/api/chat", json={"session_id": "s-429", "content": "hello"})
    assert r.status_code == 429
    assert r.headers.get("retry-after") == "15"
    body = r.json()
    assert body["kind"] == KIND_RATE_LIMIT
    assert body["provider"] == "glm"
    assert body["retry_after"] == "15"
    assert "LEAK_ME_NOT" not in str(body)


# ---------------------------------------------------------------------------
# DOGFOOD-010: GET /api/status exposes capabilities (video_ingest, coding, browser)
# ---------------------------------------------------------------------------


def test_status_exposes_runtime_capabilities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "playwright" else object())

    app_off = create_app({})
    c_off = TestClient(app_off)
    r_off = c_off.get("/api/status")
    assert r_off.status_code == 200
    assert r_off.json()["capabilities"] == {
        "video_ingest": False,
        "coding": False,
        "browser": False,
    }

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "playwright" else None)
    app_on = create_app({
        "learning": {"video_ingest": {"enabled": True}},
        "coding": {"enabled": True},
    })
    c_on = TestClient(app_on)
    r_on = c_on.get("/api/status")
    assert r_on.status_code == 200
    assert r_on.json()["capabilities"] == {
        "video_ingest": True,
        "coding": True,
        "browser": True,
    }


# ---------------------------------------------------------------------------
# DOGFOOD-005: CLI --once loads PROMETHEUS_ENV_FILE (without touching --worker)
# ---------------------------------------------------------------------------


def test_cli_once_loads_env_file_before_create_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import prometheus.__main__ as main_mod

    env_file = tmp_path / "env"
    env_file.write_text("ZAI_API_KEY=from-env-file-test\n", encoding="utf-8")
    cfg_file = tmp_path / "prometheus.yaml"
    cfg_file.write_text("model:\n  provider: glm\n  model: glm-5.3\n", encoding="utf-8")

    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(env_file))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["oara", "--config", str(cfg_file), "--once", "ping"])

    observed: dict[str, str | None] = {}

    def _stop_at_provider(model_cfg):
        observed["ZAI_API_KEY"] = os.environ.get("ZAI_API_KEY")
        raise SystemExit(0)

    monkeypatch.setattr(main_mod, "create_provider", _stop_at_provider)

    with pytest.raises(SystemExit) as exc:
        main_mod.main()
    assert exc.value.code == 0
    assert observed["ZAI_API_KEY"] == "from-env-file-test"
