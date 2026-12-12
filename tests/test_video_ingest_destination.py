"""Where video-ingest keyframes go: local by default, and a hosted vision model is announced.

A keyframe is a picture of the recorded screen. The default is the template's local model; a hosted one (a cloud
provider, or a server outside this machine's network) gets a boot WARNING, a doctor row, and a named destination in
the route's answer. Loud-failure law, PROMETHEUS.md.
"""

from __future__ import annotations

import ipaddress
import logging
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.infra.doctor import check_video_ingest  # noqa: E402
from prometheus.learning.skill_creator import SkillCreator  # noqa: E402
from prometheus.learning.video_ingest.destination import (  # noqa: E402
    DEFAULT_VISION_MODEL,
    frames_destination,
    hosted_warning,
    resolve_vision_model,
    warn_if_hosted,
)
from prometheus.web.server import create_app  # noqa: E402


# An address inside Tailscale's CGNAT range, taken from the range itself rather than written out.
_TAILNET_HOST = str(ipaddress.ip_network("100.64.0.0/10")[5])


@pytest.mark.parametrize("cfg, kind", [
    ({"provider": "llama_cpp", "model": "m"}, "local"),
    ({"provider": "llama_cpp", "model": "m", "base_url": "http://localhost:8080"}, "local"),
    ({"provider": "ollama", "model": "m", "base_url": "http://127.0.0.1:11434"}, "local"),
    ({"provider": "vllm", "model": "m", "base_url": "http://192.168.1.50:8000/v1"}, "local"),
    ({"provider": "vllm", "model": "m", "base_url": f"http://{_TAILNET_HOST}:8000"}, "local"),   # tailnet
    ({"provider": "vllm", "model": "m", "base_url": "http://gpu-box.tail1234.ts.net:8000"}, "local"),
    ({"provider": "llama_cpp", "model": "m", "base_url": "http://tower:8080"}, "local"),         # bare hostname
    ({"provider": "anthropic", "model": "claude-x"}, "hosted"),
    ({"provider": "openai", "model": "gpt-x"}, "hosted"),
    ({"provider": "openrouter", "model": "x"}, "hosted"),
    # a loopback address in front of a cloud provider is a proxy to it
    ({"provider": "openai", "model": "gpt-x", "base_url": "http://localhost:4000"}, "hosted"),
    # a local-kind provider pointed at a public host sends frames outside
    ({"provider": "openai_compatible", "model": "m", "base_url": "https://api.example.com/v1"}, "hosted"),
    ({"provider": "llama_cpp", "model": "m", "base_url": "http://8.8.8.8:8080"}, "hosted"),
    ({"provider": "llama_cpp"}, "unset"),
    ({}, "unset"),
])
def test_destination_kind(cfg, kind):
    assert frames_destination(cfg).kind == kind


def test_no_vision_model_resolves_to_the_local_default():
    assert resolve_vision_model(None) == DEFAULT_VISION_MODEL
    assert resolve_vision_model({"learning": {"video_ingest": {"vision_model": {}}}}) == DEFAULT_VISION_MODEL
    assert resolve_vision_model({"learning": {"video_ingest": {"vision_model": {"provider": "anthropic"}}}}) == DEFAULT_VISION_MODEL
    assert frames_destination(DEFAULT_VISION_MODEL).kind == "local"


def test_owner_choice_is_kept():
    given = {"provider": "anthropic", "model": "claude-x"}
    assert resolve_vision_model({"learning": {"video_ingest": {"vision_model": given}}}) == given


def test_off_or_local_is_silent(caplog):
    with caplog.at_level(logging.WARNING):
        assert not warn_if_hosted({})
        assert not warn_if_hosted({"learning": {"video_ingest": {"enabled": False,
                                   "vision_model": {"provider": "anthropic", "model": "x"}}}})
        assert not warn_if_hosted({"learning": {"video_ingest": {"enabled": True}}})
    assert not caplog.records


def test_hosted_and_enabled_warns_at_boot(caplog):
    cfg = {"learning": {"video_ingest": {"enabled": True,
                                         "vision_model": {"provider": "anthropic", "model": "claude-x"}}}}
    with caplog.at_level(logging.WARNING):
        assert warn_if_hosted(cfg) is True
    text = caplog.records[-1].getMessage()
    assert "HOSTED" in text and "anthropic/claude-x" in text


def test_warning_names_no_key():
    cfg = {"learning": {"video_ingest": {"enabled": True, "vision_model": {
        "provider": "openai", "model": "gpt-x", "api_key": "sk-secret-123"}}}}
    assert "sk-secret-123" not in (hosted_warning(cfg) or "")


def test_doctor_row():
    assert check_video_ingest({}) is None
    assert check_video_ingest({"learning": {"video_ingest": {"enabled": False}}}) is None
    ok = check_video_ingest({"learning": {"video_ingest": {"enabled": True}}})
    assert ok is not None and ok.status == "ok" and "local" in ok.message
    bad = check_video_ingest({"learning": {"video_ingest": {
        "enabled": True, "vision_model": {"provider": "gemini", "model": "g"}}}})
    assert bad is not None and bad.status == "warning" and "HOSTED" in bad.message and bad.fix


def test_route_names_a_hosted_destination(tmp_path, monkeypatch, caplog):
    async def fake_pipeline(source, *, vision_model_cfg, force=False, **kwargs):
        return {"status": "error", "error": "stop here"}

    monkeypatch.setattr(
        "prometheus.learning.video_ingest.pipeline.ingest_video_to_skill", fake_pipeline)
    cfg = {"learning": {"video_ingest": {"enabled": True,
                                         "vision_model": {"provider": "openai", "model": "gpt-x"}}}}
    app = create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=tmp_path))
    with caplog.at_level(logging.WARNING), TestClient(app) as client:
        resp = client.post("/api/learning/video-ingest", json={"source": "x.mp4"})
    assert resp.status_code == 200
    assert resp.json()["frames_go_to"] == {"kind": "hosted", "provider": "openai", "model": "gpt-x", "host": ""}
    assert any("HOSTED vision model" in r.getMessage() for r in caplog.records)
