"""Tests for VLMGrounderChooser and VLMCoordinateGrounder (CUA Phase D)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from prometheus.computer.chooser import RuleChooser
from prometheus.computer.types import (
    CANDIDATE_ABSTAIN,
    CANDIDATE_REOBSERVE,
    ChoiceRequest,
)
from prometheus.computer.vlm_chooser import (
    VLMCoordinateGrounder,
    VLMGrounderChooser,
    VLMGrounderConfig,
    build_chooser,
    is_on_prem_url,
    parse_grounded_point,
)


def _sample_request(goal: str = "click Save") -> ChoiceRequest:
    return ChoiceRequest(
        goal=goal,
        snapshot_id="snap-1",
        candidates=[
            {"id": "c1", "description": "Click the button 'Cancel'"},
            {"id": "c2", "description": "Click the button 'Save'"},
        ],
        history=["Click the button 'Edit'"],
    )


def _fake_chat_resp(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


class TestOnPremLocalityGuard:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8080/v1",
            "http://localhost:11434/v1",
            "http://192.168.1.50:8080/v1",
            "http://10.0.0.12:8000/v1",
            "http://" + ".".join(("100", "64", "0", "1")) + ":8080/v1",
            "http://gpu-node.ts.net:8080/v1",
            "http://workstation.local:8080/v1",
            "https://[::1]:8443/v1",
        ],
    )
    def test_allows_local_lan_and_tailscale(self, url: str) -> None:
        assert is_on_prem_url(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.openai.com/v1",
            "https://8.8.8.8/v1",
            "http://example.com:8080/v1",
            "ftp://127.0.0.1/v1",
            "not-a-url",
            "",
        ],
    )
    def test_rejects_public_or_invalid_urls(self, url: str) -> None:
        assert is_on_prem_url(url) is False


class TestVLMGrounderChooser:
    def test_selects_valid_candidate_and_respects_view_boundary(self) -> None:
        seen_payloads: list[dict[str, Any]] = []

        def fake_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
            assert url == "http://127.0.0.1:8080/v1/chat/completions"
            assert timeout_s == 5.0
            seen_payloads.append(payload)
            return _fake_chat_resp('{"candidate_id": "c2", "confidence": 0.94}')

        cfg = VLMGrounderConfig(enabled=True, base_url="http://127.0.0.1:8080/v1", model="fara-7b", timeout_s=5.0)
        chooser = VLMGrounderChooser(cfg, fallback=RuleChooser(), transport=fake_transport)
        choice = chooser.choose(_sample_request())

        assert choice.candidate_id == "c2"
        assert choice.confidence == pytest.approx(0.94)
        assert choice.source == "vlm_grounder"
        assert len(seen_payloads) == 1
        user_msg = seen_payloads[0]["messages"][1]["content"]
        assert "c1: Click the button 'Cancel'" in user_msg
        assert "c2: Click the button 'Save'" in user_msg
        assert "computer_click" not in user_msg

    def test_accepts_reserved_reobserve_and_abstain(self) -> None:
        cfg = VLMGrounderConfig(enabled=True, model="mai-ui-8b")
        chooser = VLMGrounderChooser(
            cfg,
            transport=lambda *_a: _fake_chat_resp('```json\n{"candidate_id": "reobserve", "confidence": 0.8}\n```'),
        )
        assert chooser.choose(_sample_request()).candidate_id == CANDIDATE_REOBSERVE

    def test_fabricated_id_never_returned_and_degrades(self) -> None:
        cfg = VLMGrounderConfig(enabled=True, model="gui-owl-7b")
        # Without fallback -> abstains
        chooser_no_fb = VLMGrounderChooser(
            cfg,
            fallback=None,
            transport=lambda *_a: _fake_chat_resp('{"candidate_id": "c999", "confidence": 0.99}'),
        )
        res = chooser_no_fb.choose(_sample_request())
        assert res.candidate_id == CANDIDATE_ABSTAIN
        assert res.source == "vlm_grounder:unknown_id"

        # With RuleChooser fallback -> degrades cleanly
        chooser_fb = VLMGrounderChooser(
            cfg,
            fallback=RuleChooser(),
            transport=lambda *_a: _fake_chat_resp('{"candidate_id": "c999", "confidence": 0.99}'),
        )
        res_fb = chooser_fb.choose(_sample_request("click Save"))
        assert res_fb.candidate_id == "c2"
        assert res_fb.source == "rule"

    def test_timeout_single_attempt_no_retry_and_degrades(self) -> None:
        calls = 0

        def boom(*_args: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            raise TimeoutError("timed out")

        cfg = VLMGrounderConfig(enabled=True, model="fara-7b", timeout_s=2.0)
        chooser = VLMGrounderChooser(cfg, fallback=None, transport=boom)
        res = chooser.choose(_sample_request())
        assert calls == 1  # single attempt — never retried in hot path
        assert res.candidate_id == CANDIDATE_ABSTAIN
        assert res.source == "vlm_grounder:transport_error"

    def test_refuses_public_endpoint_by_default(self) -> None:
        called = False

        def should_not_run(*_args: Any) -> dict[str, Any]:
            nonlocal called
            called = True
            return _fake_chat_resp('{"candidate_id": "c2"}')

        cfg = VLMGrounderConfig(enabled=True, base_url="https://api.example.com/v1", model="remote-vlm")
        chooser = VLMGrounderChooser(cfg, fallback=None, transport=should_not_run)
        res = chooser.choose(_sample_request())
        assert called is False
        assert res.candidate_id == CANDIDATE_ABSTAIN
        assert res.source == "vlm_grounder:remote_refused"

    def test_min_confidence_enforced(self) -> None:
        cfg = VLMGrounderConfig(enabled=True, model="fara-7b", min_confidence=0.75)
        chooser = VLMGrounderChooser(
            cfg,
            transport=lambda *_a: _fake_chat_resp('{"candidate_id": "c2", "confidence": 0.42}'),
        )
        res = chooser.choose(_sample_request())
        assert res.candidate_id == CANDIDATE_ABSTAIN
        assert res.source == "vlm_grounder:low_confidence"


class TestCoordinateGrounder:
    def test_parses_all_specialist_vlm_formats(self) -> None:
        p1 = parse_grounded_point('{"x": 500, "y": 250, "confidence": 0.91}', width=1280, height=800, model="fara-7b")
        assert p1 is not None
        assert (p1.x_norm, p1.y_norm) == (500.0, 250.0)
        assert (p1.x_px, p1.y_px) == (640, 200)
        assert p1.span_trust == "screen/web"

        p2 = parse_grounded_point('{"point": [0.25, 0.5]}', width=1000, height=1000)
        assert p2 is not None and (p2.x_norm, p2.y_norm) == (250.0, 500.0)

        p3 = parse_grounded_point('{"bbox": [100, 200, 300, 400]}', width=1280, height=800)
        assert p3 is not None and (p3.x_norm, p3.y_norm) == (200.0, 300.0)

        p4 = parse_grounded_point("<point>412 238</point>", width=1280, height=800)
        assert p4 is not None and (p4.x_norm, p4.y_norm) == (412.0, 238.0)

        p5 = parse_grounded_point("click(start_box='(810,120)')", width=1280, height=800)
        assert p5 is not None and (p5.x_norm, p5.y_norm) == (810.0, 120.0)

        # Out of range or not found -> fail closed (None)
        assert parse_grounded_point('{"found": false}') is None
        assert parse_grounded_point('{"x": 1500, "y": 200}') is None
        assert parse_grounded_point('{"x": -10, "y": 200}') is None
        assert parse_grounded_point("not coordinates") is None

    def test_ground_sends_multimodal_payload_locally_and_refuses_remote(self) -> None:
        seen: list[dict[str, Any]] = []

        def fake_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
            seen.append(payload)
            return _fake_chat_resp('{"x": 320, "y": 640, "confidence": 0.88}')

        cfg = VLMGrounderConfig(enabled=True, base_url="http://127.0.0.1:8080/v1", model="gui-owl-7b")
        grounder = VLMCoordinateGrounder(cfg, transport=fake_transport)
        pt = grounder.ground("Click Submit button", b"\x89PNG\r\n\x1a\nfake", width=1280, height=800)
        assert pt is not None
        assert (pt.x_norm, pt.y_norm) == (320.0, 640.0)
        assert (pt.x_px, pt.y_px) == (410, 512)
        assert "untrusted screen/web data" in seen[0]["messages"][0]["content"]

        # Remote URL refused without allow_remote=True
        remote_cfg = VLMGrounderConfig(enabled=True, base_url="https://api.example.com/v1", model="gui-owl-7b")
        remote_grounder = VLMCoordinateGrounder(remote_cfg, transport=fake_transport)
        assert remote_grounder.ground("Click Submit", b"\x89PNGfake") is None


class TestBuildChooserConfig:
    def test_defaults_to_rule_chooser_when_disabled(self) -> None:
        c = build_chooser({})
        assert isinstance(c, RuleChooser)
        c2 = build_chooser({"computer_use": {"vlm_grounder": {"enabled": "true", "model": "fara-7b"}}})
        assert isinstance(c2, RuleChooser)  # only literal True enables

    def test_builds_vlm_chooser_when_explicitly_enabled(self) -> None:
        c = build_chooser(
            {"computer_use": {"vlm_grounder": {"enabled": True, "model": "fara-7b", "base_url": "http://127.0.0.1:8080/v1"}}}
        )
        assert isinstance(c, VLMGrounderChooser)
