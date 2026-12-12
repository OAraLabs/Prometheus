"""Tests for standardized ``cua-trace/1`` exporter, privacy controls, and redaction."""

from __future__ import annotations

import ast
import io
import json
import os
import stat
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from prometheus.learning.cua_trace import (
    CACHEDIR_TAG_SIGNATURE,
    DEFAULT_RETENTION_DAYS,
    SCHEMA_CUA_TRACE,
    SPAN_TRUST_SCREEN,
    CuaTraceConfig,
    build_cua_trace_from_live_recording,
    build_cua_trace_from_video_ingest,
    prune_expired_cua_traces,
    store_screenshot,
    write_cua_trace_jsonl,
)
from prometheus.learning.live_recorder.service import LiveRecorderService
from prometheus.learning.skill_creator import SkillCreator
from prometheus.learning.skill_drafts import SkillDraftStore
from prometheus.security import REDACTED
from prometheus.security import scrub_capture_stores as scrub

# Below .githooks/pre-commit length floors (matches tests/test_capture_redaction.py)
FAKE_TG_TOKEN = "123456:AAF-FakeTokenForTestsOnly_0123456789x"
FAKE_BEARER = "bearer fake.bearer.token.0123456789"
FAKE_SK = "sk-fakekey-0123456789ab"


def _png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (640, 400)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sample_live_events() -> list[dict]:
    elem = {
        "tagName": "INPUT",
        "id": "name",
        "className": "",
        "textContent": "",
        "ariaLabel": "",
        "name": "name",
        "type": "text",
        "value": "Ada Lovelace",
        "placeholder": "",
        "cssSelector": "#name",
        "xpath": "/input",
        "closestLabel": "Full name",
    }
    btn = {
        "tagName": "BUTTON",
        "id": "save",
        "className": "save",
        "textContent": "Save contact",
        "ariaLabel": "",
        "name": "",
        "type": "",
        "value": "",
        "placeholder": "",
        "cssSelector": "button.save",
        "xpath": "/button",
        "closestLabel": "",
    }
    return [
        {
            "timestamp": 1000,
            "type": "navigation",
            "fromUrl": "https://app.example.com/",
            "toUrl": "https://app.example.com/contacts/new",
            "url": "https://app.example.com/contacts/new",
            "pageTitle": "New Contact",
        },
        {
            "timestamp": 2000,
            "type": "click",
            "url": "https://app.example.com/contacts/new",
            "pageTitle": "New Contact",
            "element": elem,
        },
        {
            "timestamp": 2500,
            "type": "input",
            "inputValue": "Ada Lovelace",
            "url": "https://app.example.com/contacts/new",
            "pageTitle": "New Contact",
            "element": elem,
        },
        {
            "timestamp": 4000,
            "type": "input",
            "inputValue": "ada@example.com",
            "url": "https://app.example.com/contacts/new",
            "pageTitle": "New Contact",
            "element": {**elem, "id": "email", "name": "email", "type": "email", "cssSelector": "#email", "closestLabel": "Email", "value": "ada@example.com"},
        },
        {
            "timestamp": 6000,
            "type": "click",
            "url": "https://app.example.com/contacts/new",
            "pageTitle": "New Contact",
            "element": btn,
        },
        {
            "timestamp": 6100,
            "type": "submit",
            "url": "https://app.example.com/contacts/new",
            "pageTitle": "New Contact",
            "element": {**btn, "tagName": "FORM", "cssSelector": "form", "textContent": ""},
        },
    ]


class TestOptInAndStoragePolicy:
    def test_config_is_off_by_default_and_requires_literal_true(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / ".prometheus"))
        monkeypatch.delenv("PROMETHEUS_DATA_DIR", raising=False)

        default_cfg = CuaTraceConfig.from_config({})
        assert default_cfg.enabled is False
        assert default_cfg.capture_screenshots is False
        assert default_cfg.retention_days == DEFAULT_RETENTION_DAYS
        assert default_cfg.resolved_root_dir() == (tmp_path / ".prometheus" / "data" / "cua_traces")
        # Default query must not create the directory
        assert not default_cfg.resolved_root_dir().exists()

        # Truthy strings/ints must NOT enable trace or screenshot capture
        for bad_val in ("true", "1", 1, "yes", ["true"]):
            cfg = CuaTraceConfig.from_config(
                {"learning": {"cua_trace": {"enabled": bad_val, "capture_screenshots": bad_val}}}
            )
            assert cfg.enabled is False
            assert cfg.capture_screenshots is False

        # capture_screenshots alone without enabled=True stays False
        cfg_shots_only = CuaTraceConfig.from_config(
            {"learning": {"cua_trace": {"enabled": False, "capture_screenshots": True}}}
        )
        assert cfg_shots_only.enabled is False
        assert cfg_shots_only.capture_screenshots is False

        # Explicit literal True enables opt-in
        cfg_on = CuaTraceConfig.from_config(
            {"learning": {"cua_trace": {"enabled": True, "capture_screenshots": True, "expiry_days": 7}}}
        )
        assert cfg_on.enabled is True
        assert cfg_on.capture_screenshots is True
        assert cfg_on.retention_days == 7

    def test_cua_trace_module_has_zero_network_imports(self) -> None:
        """Hard never-upload guarantee: cua_trace.py cannot import any network stack."""
        import prometheus.learning.cua_trace as mod

        source = Path(mod.__file__ or "").read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {"urllib", "http", "socket", "httpx", "requests", "aiohttp", "websockets", "ftplib", "smtplib"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden), f"network imports forbidden in cua_trace.py: {imported & forbidden}"

    def test_written_traces_use_0600_files_0700_dirs_and_backup_exclusion_markers(self, tmp_path: Path) -> None:
        cua_dir = tmp_path / ".prometheus" / "data" / "cua_traces"
        steps = build_cua_trace_from_live_recording(
            "rec-perm-1",
            [{"action_type": "click", "target": "Save", "x": 100, "y": 200}],
            [],
            {"title": "Perm Test", "viewport": {"width": 1000, "height": 1000}},
            capture_screenshots=False,
        )
        out = cua_dir / "rec-perm-1.jsonl"
        assert write_cua_trace_jsonl(steps, out) == 1

        # Permissions: 0700 dir, 0600 trace & markers
        assert stat.S_IMODE(cua_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(out.stat().st_mode) == 0o600

        cachedir_tag = cua_dir / "CACHEDIR.TAG"
        nobackup = cua_dir / ".nobackup"
        no_upload = cua_dir / ".no-upload"
        assert cachedir_tag.is_file()
        assert cachedir_tag.read_text(encoding="utf-8").startswith(CACHEDIR_TAG_SIGNATURE)
        assert nobackup.is_file()
        assert no_upload.is_file()
        assert "never_upload=true" in no_upload.read_text(encoding="utf-8")
        for marker in (cachedir_tag, nobackup, no_upload):
            assert stat.S_IMODE(marker.stat().st_mode) == 0o600

        row = json.loads(out.read_text(encoding="utf-8").strip())
        assert row["on_prem_only"] is True
        assert row["never_upload"] is True
        assert row["span_trust"] == SPAN_TRUST_SCREEN

    def test_retention_prunes_expired_traces_and_preserves_fresh_and_markers(self, tmp_path: Path) -> None:
        cua_dir = tmp_path / "cua_traces"
        steps = build_cua_trace_from_live_recording(
            "rec-ret",
            [{"action_type": "click", "target": "Go"}],
            [],
            {"title": "Retention"},
            capture_screenshots=False,
        )
        old_trace = cua_dir / "old.jsonl"
        fresh_trace = cua_dir / "fresh.jsonl"
        write_cua_trace_jsonl(steps, old_trace)
        write_cua_trace_jsonl(steps, fresh_trace)

        now = time.time()
        old_ts = now - (20 * 86400)
        os.utime(old_trace, (old_ts, old_ts))

        # Also plant an expired private blob
        blob_ref = store_screenshot(_png_bytes((1, 2, 3)), cua_dir / "blobs", base_dir=cua_dir)
        assert blob_ref is not None
        blob_path = cua_dir / blob_ref.path
        os.utime(blob_path, (old_ts, old_ts))

        stats = prune_expired_cua_traces(cua_dir, retention_days=14, now=now)
        assert stats == {"traces_removed": 1, "blobs_removed": 1}
        assert not old_trace.exists()
        assert not blob_path.exists()
        assert fresh_trace.exists()
        # Backup / no-upload markers stay intact
        assert (cua_dir / "CACHEDIR.TAG").exists()
        assert (cua_dir / ".nobackup").exists()
        assert (cua_dir / ".no-upload").exists()


class TestScreenshotReuseAndDedupe:
    def test_store_screenshot_normalizes_to_1280x800_and_enforces_0600(self, tmp_path: Path) -> None:
        blobs = tmp_path / "blobs"
        raw = _png_bytes((20, 40, 80), size=(640, 400))

        ref1 = store_screenshot(raw, blobs, base_dir=tmp_path)
        ref2 = store_screenshot(raw, blobs, base_dir=tmp_path)
        assert ref1 is not None and ref2 is not None
        assert ref1.sha256 == ref2.sha256
        assert ref1.path == ref2.path
        assert (ref1.width, ref1.height) == (1280, 800)
        saved_path = tmp_path / ref1.path
        assert saved_path.is_file()
        assert stat.S_IMODE(saved_path.stat().st_mode) == 0o600
        assert (blobs / "CACHEDIR.TAG").is_file()
        with Image.open(saved_path) as saved:
            assert saved.size == (1280, 800)

    def test_live_recording_reuses_existing_screenshots_and_dedupes_without_blobs(self, tmp_path: Path) -> None:
        frames_dir = tmp_path / "recordings" / "rec-demo-1" / "screenshots"
        frames_dir.mkdir(parents=True)
        f0 = frames_dir / "0.jpg"
        f1 = frames_dir / "1.jpg"
        f2 = frames_dir / "2.jpg"
        f3 = frames_dir / "3.jpg"
        f0.write_bytes(_png_bytes((10, 10, 10)))
        f1.write_bytes(_png_bytes((30, 30, 30)))  # changed after step 0
        f2.write_bytes(_png_bytes((30, 30, 30)))  # identical to f1 -> deduped & noop on step 1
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
            {0: str(f0), 1: str(f1), 2: str(f2), 3: str(f3)},
            meta,
            base_dir=tmp_path,
            window_size=3,
        )
        assert len(steps) == 3

        # Zero duplicate blobs/ directory created!
        assert not (tmp_path / "blobs").exists()
        assert not (tmp_path / "recordings" / "rec-demo-1" / "blobs").exists()

        # Reuses original screenshot paths (and dedupes identical frames to f1's path)
        assert steps[0].pre_screenshot is not None
        assert steps[0].post_screenshot is not None
        assert steps[0].pre_screenshot.path == "recordings/rec-demo-1/screenshots/0.jpg"
        assert steps[0].post_screenshot.path == "recordings/rec-demo-1/screenshots/1.jpg"
        assert steps[1].pre_screenshot is not None and steps[1].post_screenshot is not None
        assert steps[1].pre_screenshot.path == "recordings/rec-demo-1/screenshots/1.jpg"
        assert steps[1].post_screenshot.path == "recordings/rec-demo-1/screenshots/1.jpg"  # deduped by sha256
        assert steps[1].pre_screenshot.sha256 == steps[1].post_screenshot.sha256
        # Existing screenshot file hardened to 0600 + backup markers in screenshots/
        assert stat.S_IMODE(f0.stat().st_mode) == 0o600
        assert (frames_dir / "CACHEDIR.TAG").is_file()

        # Coordinates, noop, loop detection preserved
        assert steps[0].schema == SCHEMA_CUA_TRACE
        assert steps[0].span_trust == SPAN_TRUST_SCREEN
        assert steps[0].on_prem_only is True
        assert steps[0].never_upload is True
        assert (steps[0].action.x_norm, steps[0].action.y_norm) == (500.0, 500.0)
        assert steps[0].state_changed is True
        assert steps[0].outcome == "ok"

        assert steps[1].action.dom_bbox == [100.0, 100.0, 300.0, 300.0]
        assert (steps[1].action.x_norm, steps[1].action.y_norm) == (200.0, 200.0)
        assert steps[1].state_changed is False
        assert steps[1].outcome == "noop"

        assert steps[2].loop_detected is True
        assert steps[2].outcome == "loop"
        assert 1 <= len(steps[2].window_screenshots) <= 3

    async def test_live_recorder_service_opt_in_and_reuse_no_blobs_copy(self, tmp_path: Path) -> None:
        auto_dir = tmp_path / "auto"
        auto_dir.mkdir()
        creator = SkillCreator(MagicMock(), auto_dir=auto_dir)
        data_dir = tmp_path / ".prometheus" / "data"
        rec_root = data_dir / "recordings"
        cua_root = data_dir / "cua_traces"
        drafts = SkillDraftStore(tmp_path / "drafts")

        # 1. Default (opt-out): NO cua_traces written
        svc_default = LiveRecorderService(creator, recordings_dir=rec_root, draft_store=drafts)
        res_off = await svc_default.handle_upload(
            _sample_live_events(),
            {"startUrl": "https://app.example.com/contacts/new", "duration": 6000},
            screenshots=[_png_bytes((10, 20, 30))],
        )
        assert res_off["status"] == "draft"
        assert not cua_root.exists()
        assert not (rec_root / res_off["recording_id"] / "blobs").exists()
        assert not (rec_root / res_off["recording_id"] / "cua_trace.jsonl").exists()

        # 2. Enabled text-only (capture_screenshots=False): writes 0600 trace with NO screenshot refs
        svc_text = LiveRecorderService(
            creator,
            recordings_dir=rec_root,
            draft_store=drafts,
            cua_trace_config=CuaTraceConfig(enabled=True, capture_screenshots=False, root_dir=cua_root),
        )
        res_text = await svc_text.handle_upload(
            _sample_live_events(),
            {"startUrl": "https://app.example.com/contacts/new", "duration": 6000},
            screenshots=[_png_bytes((11, 22, 33))],
        )
        trace_text = cua_root / f"{res_text['recording_id']}.jsonl"
        assert trace_text.is_file()
        assert stat.S_IMODE(trace_text.stat().st_mode) == 0o600
        rows_text = [json.loads(ln) for ln in trace_text.read_text(encoding="utf-8").splitlines()]
        assert all(r["pre_screenshot"] is None and r["window_screenshots"] == [] for r in rows_text)

        # 3. Enabled WITH capture_screenshots=True: reuses live_recorder's screenshots/{i}.jpg, zero blobs/
        svc_on = LiveRecorderService(
            creator,
            recordings_dir=rec_root,
            draft_store=drafts,
            cua_trace_config=CuaTraceConfig(enabled=True, capture_screenshots=True, root_dir=cua_root),
        )
        res_on = await svc_on.handle_upload(
            _sample_live_events(),
            {"startUrl": "https://app.example.com/contacts/new", "duration": 6000},
            screenshots=[_png_bytes((40, 50, 60)), _png_bytes((70, 80, 90))],
        )
        rec_id = res_on["recording_id"]
        trace_on = cua_root / f"{rec_id}.jsonl"
        assert trace_on.is_file()
        assert not (rec_root / rec_id / "blobs").exists()
        assert not (cua_root / "blobs").exists()
        rows_on = [json.loads(ln) for ln in trace_on.read_text(encoding="utf-8").splitlines()]
        assert rows_on[0]["pre_screenshot"]["path"] == f"recordings/{rec_id}/screenshots/0.jpg"
        assert rows_on[0]["post_screenshot"]["path"] == f"recordings/{rec_id}/screenshots/1.jpg"
        assert stat.S_IMODE((rec_root / rec_id / "screenshots" / "0.jpg").stat().st_mode) == 0o600


class TestCaptureTimeRedactionAndScrub:
    def test_capture_time_redaction_strips_secrets_and_preserves_sha_and_paths(self, tmp_path: Path) -> None:
        shot = tmp_path / "screenshots" / "0.jpg"
        shot.parent.mkdir(parents=True)
        shot.write_bytes(_png_bytes((9, 9, 9)))

        actions = [
            {
                "action_type": "type",
                "target": f"Authorization {FAKE_BEARER}",
                "value": f"https://api.telegram.org/bot{FAKE_TG_TOKEN}/getMe",
            },
            {
                "action_type": "type",
                "target": "API Key field",
                "value": f"key={FAKE_SK}",
            },
        ]
        steps = build_cua_trace_from_live_recording(
            "rec-redact-1",
            actions,
            [shot],
            {"title": f"Configure bot{FAKE_TG_TOKEN}"},
            base_dir=tmp_path,
        )
        out = tmp_path / "cua_traces" / "rec-redact-1.jsonl"
        write_cua_trace_jsonl(steps, out)
        raw_text = out.read_text(encoding="utf-8")

        assert FAKE_TG_TOKEN not in raw_text
        assert "fake.bearer.token.0123456789" not in raw_text
        assert FAKE_SK not in raw_text
        assert REDACTED in raw_text

        rows = [json.loads(ln) for ln in raw_text.splitlines()]
        assert len(rows) == 2
        # action_history of step 1 must also be redacted
        assert FAKE_TG_TOKEN not in json.dumps(rows[1]["action_history"])
        # Clean screenshot ref & 64-hex sha256 preserved untouched
        ref = rows[0]["pre_screenshot"]
        assert ref["path"] == "screenshots/0.jpg"
        assert len(ref["sha256"]) == 64

    def test_oara_scrub_dry_run_and_apply_cover_cua_traces_preserving_0600(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cua_dir = tmp_path / "cua_traces"
        cua_dir.mkdir(mode=0o700)
        trace_file = cua_dir / "legacy-rec.jsonl"

        # Simulate a pre-redaction legacy cua-trace/1 line containing a secret
        dirty_row = {
            "schema": SCHEMA_CUA_TRACE,
            "trace_id": "legacy-rec",
            "step_index": 0,
            "on_prem_only": True,
            "never_upload": True,
            "goal": f"Send to bot{FAKE_TG_TOKEN}",
            "action": {"verb": "type", "target": "token", "text": FAKE_SK},
            "action_history": [f"used {FAKE_BEARER}"],
        }
        clean_row = {
            "schema": SCHEMA_CUA_TRACE,
            "trace_id": "legacy-rec",
            "step_index": 1,
            "on_prem_only": True,
            "never_upload": True,
            "goal": "Click Save",
            "action": {"verb": "click", "target": "Save", "text": None},
            "action_history": [],
        }
        trace_file.write_text(
            json.dumps(dirty_row) + "\n" + json.dumps(clean_row) + "\n",
            encoding="utf-8",
        )
        os.chmod(trace_file, 0o600)
        before_text = trace_file.read_text(encoding="utf-8")

        missing = tmp_path / "absent"
        base_args = [
            "--telemetry", str(missing / "telemetry.db"),
            "--training", str(missing / "training.db"),
            "--trajectories", str(missing / "trajectories"),
            "--cua-traces", str(cua_dir),
            "--lcm", str(missing / "lcm.db"),
            "--memory", str(missing / "memory.db"),
        ]

        # 1. Dry run reports 1 line would change, prints no secret, modifies nothing
        assert scrub.main(base_args) == 0
        dry_out = capsys.readouterr().out
        assert "cua_traces/:" in dry_out
        assert "legacy-rec.jsonl" in dry_out and "1 would change" in dry_out
        assert FAKE_TG_TOKEN not in dry_out
        assert FAKE_SK not in dry_out
        assert trace_file.read_text(encoding="utf-8") == before_text

        # 2. --apply rewrites in place, strips every secret, keeps valid JSONL and 0600 mode
        assert scrub.main(["--apply", *base_args]) == 0
        apply_out = capsys.readouterr().out
        assert "1 rewritten" in apply_out
        assert FAKE_TG_TOKEN not in apply_out

        after_text = trace_file.read_text(encoding="utf-8")
        assert FAKE_TG_TOKEN not in after_text
        assert FAKE_SK not in after_text
        assert "fake.bearer.token.0123456789" not in after_text
        assert REDACTED in after_text
        parsed = [json.loads(ln) for ln in after_text.splitlines()]
        assert len(parsed) == 2
        assert parsed[1]["goal"] == "Click Save"
        assert stat.S_IMODE(trace_file.stat().st_mode) == 0o600

        # 3. Re-running dry run is now 0 changes (idempotent)
        assert scrub.main(base_args) == 0
        second_out = capsys.readouterr().out
        assert "0 row(s)/line(s) would change" in second_out


def test_video_ingest_cua_trace_reuses_keyframes_and_rejects_base64(tmp_path: Path) -> None:
    kf0 = tmp_path / "kf0.png"
    kf1 = tmp_path / "kf1.png"
    kf0.write_bytes(_png_bytes((5, 50, 5)))
    kf1.write_bytes(_png_bytes((5, 90, 5)))

    steps = build_cua_trace_from_video_ingest(
        "vid-sess-1",
        [{"action_type": "type", "target": "Search box", "value": "{{candidate_name}}"}],
        [{"filepath": str(kf0)}, {"filepath": str(kf1)}],
        {"title": "ATS Candidate Search"},
        base_dir=tmp_path,
    )
    assert len(steps) == 1
    assert steps[0].source == "video_ingestion"
    assert steps[0].action.text == "{{candidate_name}}"
    assert steps[0].state_changed is True
    assert steps[0].pre_screenshot is not None and steps[0].pre_screenshot.path == "kf0.png"
    assert not (tmp_path / "blobs").exists()

    # Embedded base64 inside action text is refused on write
    bad_steps = build_cua_trace_from_video_ingest(
        "vid-bad",
        [{"action_type": "type", "target": "x", "value": "data:image/png;base64,AAAA"}],
        [],
        {"title": "Bad"},
        base_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="base64"):
        write_cua_trace_jsonl(bad_steps, tmp_path / "bad.jsonl")
