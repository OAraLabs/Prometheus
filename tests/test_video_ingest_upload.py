"""Tests for remote multipart video-ingest upload, Homebrew ffmpeg fallback, and local STT narration."""

from __future__ import annotations

import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.learning.video_ingest.ingest import (  # noqa: E402
    _FFMPEG_FORMAT_WHITELIST,
    _FFMPEG_PROTOCOL_WHITELIST,
    _extract_audio,
    _find_ffmpeg,
    _is_loopback_stt_url,
    _transcribe_via_local_stt,
    extract_frames,
)
from prometheus.web.route_access import (  # noqa: E402
    OPERATOR_ONLY,
    is_scoped_allowed,
    is_upload_only_allowed,
)
from prometheus.web.server import create_app  # noqa: E402

CFG_ENABLED = {
    "learning": {
        "video_ingest": {
            "enabled": True,
            "vision_model": {"provider": "ollama", "model": "gemma4:12b"},
        }
    },
    "stt": {"url": "http://127.0.0.1:8015"},
}


def test_upload_route_is_owner_only() -> None:
    assert ("POST", "/api/learning/video-ingest/upload") in OPERATOR_ONLY
    assert not is_scoped_allowed("POST", "/api/learning/video-ingest/upload")
    assert not is_upload_only_allowed("POST", "/api/learning/video-ingest/upload")


def test_upload_disabled_returns_503() -> None:
    app = create_app({"learning": {"video_ingest": {"enabled": False}}})
    client = TestClient(app)
    resp = client.post(
        "/api/learning/video-ingest/upload",
        files={"file": ("demo.mov", b"fake-mov-bytes", "video/quicktime")},
    )
    assert resp.status_code == 503


def test_upload_refuses_browser_origin_and_preflight() -> None:
    app = create_app(CFG_ENABLED)
    client = TestClient(app)
    pre = client.options(
        "/api/learning/video-ingest/upload",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert pre.status_code == 400
    assert pre.json()["error"] == "browser_not_allowed"

    post = client.post(
        "/api/learning/video-ingest/upload",
        headers={"Origin": "https://evil.example"},
        files={"file": ("demo.mov", b"fake-mov-bytes", "video/quicktime")},
    )
    assert post.status_code == 400
    assert post.json()["error"] == "browser_not_allowed"


def test_upload_rejects_bad_extension_and_empty_file() -> None:
    app = create_app(CFG_ENABLED)
    client = TestClient(app)
    bad = client.post(
        "/api/learning/video-ingest/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400
    assert "unsupported video format" in bad.json()["error"]

    empty = client.post(
        "/api/learning/video-ingest/upload",
        files={"file": ("empty.mov", b"", "video/quicktime")},
    )
    assert empty.status_code == 400
    assert "empty" in empty.json()["error"]


def test_upload_stages_0600_runs_pipeline_with_stt_url_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("prometheus.config.paths.get_data_dir", lambda: tmp_path)
    observed: dict[str, object] = {}

    async def _fake_ingest(source: str, *, vision_model_cfg, stt_url=None, force=False):
        p = Path(source)
        observed["exists_during_ingest"] = p.is_file()
        observed["mode"] = stat.S_IMODE(p.stat().st_mode)
        observed["dir_mode"] = stat.S_IMODE(p.parent.stat().st_mode)
        observed["cachedir_tag"] = (p.parent / "CACHEDIR.TAG").is_file()
        observed["nobackup"] = (p.parent / ".nobackup").is_file()
        observed["stt_url"] = stt_url
        observed["path"] = p
        return {"status": "rejected", "reason": "test_stub"}

    app = create_app(CFG_ENABLED)
    with patch("prometheus.learning.video_ingest.pipeline.ingest_video_to_skill", side_effect=_fake_ingest):
        with TestClient(app) as client:
            resp = client.post(
                "/api/learning/video-ingest/upload",
                files={"file": ("skill-recording-20261211.mov", b"fake-video-data", "video/quicktime")},
            )
            assert resp.status_code == 202
            body = resp.json()
            assert body["status"] == "started"
            assert body["source"] == "skill-recording-20261211.mov"
            assert body["bytes"] == len(b"fake-video-data")

    assert observed["exists_during_ingest"] is True
    assert observed["mode"] == 0o600
    assert observed["dir_mode"] == 0o700
    assert observed["cachedir_tag"] is True
    assert observed["nobackup"] is True
    assert observed["stt_url"] == "http://127.0.0.1:8015"
    # Temp staged upload MUST be cleaned up in finally
    assert not Path(observed["path"]).exists()  # type: ignore[arg-type]


def test_find_ffmpeg_uses_homebrew_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "ffmpeg"
    fake_bin.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setitem(__import__("sys").modules, "imageio_ffmpeg", None)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setattr(
        "prometheus.learning.video_ingest.ingest._FFMPEG_FALLBACK_PATHS",
        (str(fake_bin),),
    )
    assert _find_ffmpeg() == str(fake_bin)


def test_local_stt_loopback_guard_and_response_parse(tmp_path: Path) -> None:
    assert _is_loopback_stt_url("http://127.0.0.1:8015")
    assert _is_loopback_stt_url("http://localhost:8081")
    assert not _is_loopback_stt_url("https://api.example.com/stt")
    assert not _is_loopback_stt_url("http://192.168.1.50:8015")

    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 100)
    assert _transcribe_via_local_stt(wav, "https://remote.example") is None

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "text": "Click export then save.",
        "language": "en",
        "segments": [
            {"start": 0.5, "end": 2.1, "text": "Click export"},
            {"start": 2.2, "end": 3.8, "text": "then save."},
        ],
    }
    fake_client = MagicMock()
    fake_client.__enter__.return_value = fake_client
    fake_client.post.return_value = fake_resp

    with patch("httpx.Client", return_value=fake_client):
        result = _transcribe_via_local_stt(wav, "http://127.0.0.1:8015")

    assert result is not None
    assert result["text"] == "Click export then save."
    assert len(result["segments"]) == 2
    assert result["segments"][0]["start"] == 0.5


def test_ffmpeg_calls_pin_protocol_and_format_whitelists(tmp_path: Path) -> None:
    """Every ffmpeg call must pin -protocol_whitelist file and -format_whitelist before -i."""
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        out = MagicMock()
        out.returncode = 1
        out.stderr = "stub"
        return out

    video = tmp_path / "demo.mp4"
    video.write_bytes(b"stub")

    with (
        patch("prometheus.learning.video_ingest.ingest._find_ffmpeg", return_value="/usr/bin/ffmpeg"),
        patch("subprocess.run", side_effect=_fake_run),
    ):
        with pytest.raises(RuntimeError):
            extract_frames(video, tmp_path / "sess1")
        _extract_audio(video, tmp_path / "sess2")

    assert len(seen_cmds) == 2
    for cmd in seen_cmds:
        i_idx = cmd.index("-i")
        pw_idx = cmd.index("-protocol_whitelist")
        fw_idx = cmd.index("-format_whitelist")
        assert pw_idx < i_idx and fw_idx < i_idx
        assert cmd[pw_idx + 1] == _FFMPEG_PROTOCOL_WHITELIST == "file"
        assert cmd[fw_idx + 1] == _FFMPEG_FORMAT_WHITELIST
        allowed = set(_FFMPEG_FORMAT_WHITELIST.split(","))
        assert {"mov", "mp4", "matroska", "webm"}.issubset(allowed)
        assert allowed.isdisjoint({"hls", "concat", "http", "https", "crypto", "subfile", "pipe"})


def test_ffmpeg_refuses_playlist_and_concat_disguised_as_mp4(tmp_path: Path) -> None:
    """Real ffmpeg must refuse HLS playlists and ffconcat files named .mp4 while accepting real MP4."""
    import subprocess

    try:
        ffmpeg = _find_ffmpeg()
    except RuntimeError:
        pytest.skip("ffmpeg not installed in this test environment")

    # 1. Malicious HLS playlist disguised as .mp4
    hls_evil = tmp_path / "playlist.mp4"
    hls_evil.write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n"
        "#EXTINF:1.0,\nfile:///etc/hosts\n#EXT-X-ENDLIST\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        extract_frames(hls_evil, tmp_path / "sess_hls")
    assert _extract_audio(hls_evil, tmp_path / "sess_hls_audio") is None

    # 2. Malicious ffconcat file disguised as .mp4
    concat_evil = tmp_path / "concat.mp4"
    concat_evil.write_text("ffconcat version 1.0\nfile '/etc/hosts'\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        extract_frames(concat_evil, tmp_path / "sess_concat")
    assert _extract_audio(concat_evil, tmp_path / "sess_concat_audio") is None

    # 3. Genuine MP4 container still extracts frames cleanly
    real_mp4 = tmp_path / "valid.mp4"
    gen = subprocess.run(
        [ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.6", "-c:v", "mpeg4", str(real_mp4)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if gen.returncode == 0 and real_mp4.is_file():
        count = extract_frames(real_mp4, tmp_path / "sess_ok", fps=2.0)
        assert count >= 1
