"""Tests for standardized `cua-trace/1` trajectory exporter."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from prometheus.learning.cua_trace import (
    SCHEMA_CUA_TRACE,
    SPAN_TRUST_SCREEN,
    build_cua_trace_from_live_recording,
    build_cua_trace_from_video_ingest,
    store_screenshot,
    write_cua_trace_jsonl,
)


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (640, 400)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_store_screenshot_normalizes_to_1280x800_and_dedups_by_sha256(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    raw = _png_bytes((20, 40, 80), size=(640, 400))

    ref1 = store_screenshot(raw, blobs, base_dir=tmp_path)
    ref2 = store_screenshot(raw, blobs, base_dir=tmp_path)
    assert ref1 is not None and ref2 is not None
    assert ref1.sha256 == ref2.sha256
    assert ref1.path == ref2.path
    assert (ref1.width, ref1.height) == (1280, 800)
    assert (tmp_path / ref1.path).is_file()
    with Image.open(tmp_path / ref1.path) as saved:
        assert saved.size == (1280, 800)


def test_live_recording_cua_trace_normalizes_coords_window_noop_and_loop(tmp_path: Path) -> None:
    frames_dir = tmp_path / "raw"
    frames_dir.mkdir()
    f0 = frames_dir / "f0.png"
    f1 = frames_dir / "f1.png"
    f2 = frames_dir / "f2.png"
    f3 = frames_dir / "f3.png"
    f0.write_bytes(_png_bytes((10, 10, 10)))
    f1.write_bytes(_png_bytes((30, 30, 30)))  # changed after step 0
    f2.write_bytes(_png_bytes((30, 30, 30)))  # identical to f1 -> noop on step 1
    f3.write_bytes(_png_bytes((30, 30, 30)))  # identical repeat -> loop on step 2

    actions = [
        {"action_type": "click", "target": "Search button", "x": 640, "y": 400},
        {"action_type": "click", "target": "Submit", "bbox": {"x": 128, "y": 80, "width": 256, "height": 160}},
        {"action_type": "click", "target": "Submit", "bbox": {"x": 128, "y": 80, "width": 256, "height": 160}},
    ]
    meta = {"title": "Portal Lookup", "viewport": {"width": 1280, "height": 800}}

    steps = build_cua_trace_from_live_recording(
        "rec-demo-1",
        actions,
        [f0, f1, f2, f3],
        meta,
        blobs_dir=tmp_path / "blobs",
        base_dir=tmp_path,
        window_size=3,
    )
    assert len(steps) == 3

    # Step 0: changed state, normalized coords (500, 500)
    assert steps[0].schema == SCHEMA_CUA_TRACE
    assert steps[0].span_trust == SPAN_TRUST_SCREEN
    assert steps[0].on_prem_only is True
    assert (steps[0].action.x_norm, steps[0].action.y_norm) == (500.0, 500.0)
    assert steps[0].state_changed is True
    assert steps[0].loop_detected is False
    assert steps[0].outcome == "ok"
    assert steps[0].action_history == []

    # Step 1: bbox centered -> (200, 200), same pre/post image -> noop
    assert steps[1].action.dom_bbox == [100.0, 100.0, 300.0, 300.0]
    assert (steps[1].action.x_norm, steps[1].action.y_norm) == (200.0, 200.0)
    assert steps[1].state_changed is False
    assert steps[1].outcome == "noop"
    assert len(steps[1].action_history) == 1

    # Step 2: identical repeated action with no state change -> loop
    assert steps[2].state_changed is False
    assert steps[2].loop_detected is True
    assert steps[2].outcome == "loop"
    assert len(steps[2].action_history) == 2
    assert 1 <= len(steps[2].window_screenshots) <= 3

    out_jsonl = tmp_path / "cua_trace.jsonl"
    n = write_cua_trace_jsonl(steps, out_jsonl)
    assert n == 3
    text = out_jsonl.read_text(encoding="utf-8")
    assert "data:image/" not in text
    assert ";base64," not in text
    parsed_rows = [json.loads(ln) for ln in text.strip().splitlines()]
    assert len(parsed_rows) == 3
    assert parsed_rows[0]["pre_screenshot"]["sha256"] != parsed_rows[0]["post_screenshot"]["sha256"]


def test_video_ingest_cua_trace_and_base64_rejection(tmp_path: Path) -> None:
    kf0 = tmp_path / "kf0.png"
    kf1 = tmp_path / "kf1.png"
    kf0.write_bytes(_png_bytes((5, 50, 5)))
    kf1.write_bytes(_png_bytes((5, 90, 5)))

    steps = build_cua_trace_from_video_ingest(
        "vid-sess-1",
        [{"action_type": "type", "target": "Search box", "value": "{{candidate_name}}"}],
        [{"filepath": str(kf0)}, {"filepath": str(kf1)}],
        {"title": "ATS Candidate Search"},
        blobs_dir=tmp_path / "blobs",
        base_dir=tmp_path,
    )
    assert len(steps) == 1
    assert steps[0].source == "video_ingestion"
    assert steps[0].action.text == "{{candidate_name}}"
    assert steps[0].state_changed is True

    # Embedded base64 inside action text is refused on write
    bad_steps = build_cua_trace_from_video_ingest(
        "vid-bad",
        [{"action_type": "type", "target": "x", "value": "data:image/png;base64,AAAA"}],
        [],
        {"title": "Bad"},
        blobs_dir=tmp_path / "blobs",
        base_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="base64"):
        write_cua_trace_jsonl(bad_steps, tmp_path / "bad.jsonl")
