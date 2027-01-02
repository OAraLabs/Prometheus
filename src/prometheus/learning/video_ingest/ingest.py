"""Video acquisition, frame extraction, and narration transcription.

Ported from skillforge-engine ``ingest_video.py`` and
``core/audio_transcribe.py``. Frame extraction uses the ffmpeg subprocess
invocation from ``core/capture.py::extract_frames_from_video`` (the
imageio frame-iterator approach in the original ``ingest_video.py``
assumed a 30fps source; ffmpeg's ``fps=`` filter is exact).

Optional dependencies are import-guarded with actionable errors:

- ``yt-dlp`` — only needed for :func:`download_video` (URL sources).
- ``imageio-ffmpeg`` — preferred ffmpeg source; falls back to a system
  ``ffmpeg`` on PATH.
- ``faster-whisper`` — only needed for :func:`transcribe`; already part
  of Prometheus's ``voice`` extra.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from prometheus.user_agent import with_user_agent

log = logging.getLogger(__name__)

# Narration segments within this many seconds of a keyframe's timestamp
# are attached to it (port of align_to_frames' WINDOW).
_NARRATION_WINDOW_SECONDS = 3.0


_FFMPEG_FALLBACK_PATHS = (
    "/opt/homebrew/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
    "/usr/bin/ffmpeg",
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Strict input pinning for every ffmpeg invocation: allow only local files and the
# container demuxers matching _ALLOWED_VIDEO_EXTS (.mov/.mp4/.m4v -> QuickTime/MP4
# family; .mkv/.webm -> Matroska/WebM). Blocks HLS/M3U8, ffconcat, subfile, http(s),
# and other playlist/SSRF/LFI demuxers even if disguised as a .mp4/.mov upload.
_FFMPEG_PROTOCOL_WHITELIST = "file"
_FFMPEG_FORMAT_WHITELIST = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"


def _ffmpeg_input_args(video_path: Path | str) -> list[str]:
    return [
        "-protocol_whitelist",
        _FFMPEG_PROTOCOL_WHITELIST,
        "-format_whitelist",
        _FFMPEG_FORMAT_WHITELIST,
        "-i",
        str(video_path),
    ]


def _find_ffmpeg() -> str:
    """Return a path to an ffmpeg binary.

    Prefers the bundled imageio-ffmpeg binary (no system install needed),
    then ``ffmpeg`` on PATH, then standard Homebrew/system locations so
    launchd/systemd daemons with minimal PATH still locate ffmpeg.
    """
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 — ImportError or missing-binary RuntimeError
        pass

    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    for candidate in _FFMPEG_FALLBACK_PATHS:
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate

    raise RuntimeError(
        "ffmpeg not found. Install the bundled binary with "
        "`pip install imageio-ffmpeg`, or install ffmpeg system-wide "
        "(e.g. `brew install ffmpeg`)."
    )


# ── Video download ───────────────────────────────────────────────────


def download_video(url: str, dest_dir: Path | str) -> Path:
    """Download a video from a URL (YouTube etc.) via yt-dlp.

    Prefers mp4 and caps resolution at 1080p — frames are downscaled to
    1280x720 for the vision model anyway, so higher source resolution is
    wasted bandwidth.

    Returns:
        Path to the downloaded video file inside ``dest_dir``.
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required to download videos from URLs. "
            "Install it with: pip install yt-dlp"
        ) from exc

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": (
            "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]"
            "/best[height<=1080][ext=mp4]"
            "/best[height<=1080]"
            "/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(dest / "%(title).100s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    log.info("Downloading video from %s", url)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))

    if not path.exists():
        # Post-merge the container extension may differ from the template.
        merged = path.with_suffix(".mp4")
        if merged.exists():
            path = merged
        else:
            raise RuntimeError(f"yt-dlp reported success but no file found at {path}")

    log.info("Downloaded %s (%.1f MB)", path.name, path.stat().st_size / 1_000_000)
    return path


# ── Frame extraction ─────────────────────────────────────────────────


def extract_frames(video_path: Path | str, session_dir: Path | str, fps: float = 2.0) -> int:
    """Extract PNG frames at ``fps`` into ``session_dir/screenshots/``.

    Frames are scaled to 1280x720 (lanczos) — the resolution the
    keyframe SSIM filter and the vision prompts were tuned against.

    Returns:
        Number of frames written.
    """
    shots_dir = Path(session_dir) / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg,
        *_ffmpeg_input_args(video_path),
        "-vf", f"fps={fps},scale=1280:720:flags=lanczos",
        "-q:v", "2",
        str(shots_dir / "frame_%04d.png"),
        "-y",
    ]
    log.info("Extracting frames at %.1ffps from %s", fps, Path(video_path).name)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    count = len(list(shots_dir.glob("*.png")))
    if count == 0:
        stderr_tail = (result.stderr or "")[-300:]
        raise RuntimeError(f"ffmpeg frame extraction produced no frames: {stderr_tail}")

    log.info("Extracted %d frames -> %s", count, shots_dir)
    return count


# ── Audio transcription ──────────────────────────────────────────────


def _extract_audio(video_path: Path | str, session_dir: Path | str) -> Path | None:
    """Extract mono 16kHz WAV audio (Whisper's expected input). Best-effort."""
    try:
        ffmpeg = _find_ffmpeg()
    except RuntimeError as exc:
        log.warning("Audio extraction skipped: %s", exc)
        return None

    out_dir = Path(session_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = out_dir / "audio.wav"

    cmd = [
        ffmpeg, "-y",
        *_ffmpeg_input_args(video_path),
        "-vn",                    # no video
        "-acodec", "pcm_s16le",
        "-ar", "16000",           # 16 kHz — Whisper requirement
        "-ac", "1",               # mono
        str(audio_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log.warning("Audio extraction timed out")
        return None

    if result.returncode != 0:
        log.warning("Audio extraction failed: %s", (result.stderr or "")[-300:])
        return None
    if not audio_path.exists() or audio_path.stat().st_size < 1000:
        log.info("No usable audio track (video may be silent)")
        return None
    return audio_path


def _is_loopback_stt_url(url: str) -> bool:
    """Only send video narration audio to a local loopback STT server (no creds/query/fragment)."""
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def _transcribe_via_local_stt(audio_path: Path, stt_url: str) -> dict[str, Any] | None:
    """Fallback narration transcription against a local loopback Whisper/STT server."""
    if not _is_loopback_stt_url(stt_url):
        log.warning("Skipping non-loopback stt_url for video narration: %s", stt_url)
        return None
    try:
        import httpx
    except ImportError:
        return None

    base = stt_url.rstrip("/")
    root_base = base[:-3] if base.endswith("/v1") else base
    candidates = [
        (f"{root_base}/v1/audio/transcriptions", {"response_format": "verbose_json", "language": "en"}),
        (f"{root_base}/inference", {"response_format": "verbose_json"}),
    ]
    wav_bytes = audio_path.read_bytes()
    for endpoint, data in candidates:
        try:
            with httpx.Client(timeout=120.0, follow_redirects=False, trust_env=False, headers=with_user_agent()) as client:
                resp = client.post(
                    endpoint,
                    files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                    data=data,
                )
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if not isinstance(payload, dict):
                continue
            text = str(payload.get("text") or "").strip()
            raw_segs = payload.get("segments")
            segments: list[dict[str, Any]] = []
            if isinstance(raw_segs, list):
                for seg in raw_segs:
                    if not isinstance(seg, dict):
                        continue
                    seg_text = str(seg.get("text") or "").strip()
                    if not seg_text:
                        continue
                    segments.append({
                        "start": round(float(seg.get("start", 0.0)), 2),
                        "end": round(float(seg.get("end", 0.0)), 2),
                        "text": seg_text,
                    })
            if not segments and text:
                segments.append({"start": 0.0, "end": 0.0, "text": text})
            if not text and segments:
                text = " ".join(s["text"] for s in segments)
            if not text:
                return None
            return {
                "text": text,
                "segments": segments,
                "language": str(payload.get("language") or "en"),
            }
        except Exception as exc:  # noqa: BLE001 — best-effort local fallback
            log.debug("Local STT endpoint %s failed: %s", endpoint, exc)
    return None


def transcribe(
    video_path: Path | str,
    session_dir: Path | str,
    *,
    model_size: str = "base",
    stt_url: str | None = None,
) -> dict[str, Any] | None:
    """Transcribe the video's narration with faster-whisper or a local loopback STT server.

    Saves ``session_dir/transcription.json`` on success.

    Returns:
        ``{"text": str, "segments": [{"start", "end", "text"}, ...],
        "language": str}`` or ``None`` if there is no audio, or no local
        transcriber is available.
    """
    audio_path = _extract_audio(video_path, session_dir)
    if audio_path is None:
        return None

    transcription: dict[str, Any] | None = None
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        if stt_url:
            transcription = _transcribe_via_local_stt(audio_path, stt_url)
        if transcription is None:
            log.warning(
                "faster-whisper not installed (and no local STT server answered) — "
                "narration will be skipped. Install Prometheus's voice extra or configure stt.url."
            )
            return None
    else:
        try:
            log.info("Transcribing narration with Whisper (%s)...", model_size)
            # device="cpu", compute_type="int8" — works anywhere without GPU
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            segments_gen, info = model.transcribe(str(audio_path), language="en", beam_size=5)

            segments: list[dict[str, Any]] = []
            full_text_parts: list[str] = []
            for seg in segments_gen:
                segments.append({
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                    "text": seg.text.strip(),
                })
                full_text_parts.append(seg.text.strip())

            transcription = {
                "text": " ".join(full_text_parts),
                "segments": segments,
                "language": info.language,
            }
        except Exception as exc:  # noqa: BLE001 — narration is best-effort
            log.warning("Whisper transcription failed: %s", exc)
            if stt_url:
                transcription = _transcribe_via_local_stt(audio_path, stt_url)
            if transcription is None:
                return None

    out_path = Path(session_dir) / "transcription.json"
    try:
        out_path.write_text(json.dumps(transcription, indent=2), encoding="utf-8")
        log.info(
            "Transcription complete: %d segments, %d chars -> %s",
            len(transcription.get("segments", [])), len(transcription["text"]), out_path,
        )
    except OSError:
        log.warning("Failed to write %s", out_path, exc_info=True)

    return transcription


# ── Narration alignment ──────────────────────────────────────────────


def align_narration(
    transcription: dict[str, Any] | None,
    keyframes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach narration text to each keyframe by timestamp overlap.

    Port of ``align_to_frames``: every transcript segment within a ±3s
    window of the keyframe's timestamp contributes to that keyframe's
    narration string.

    Returns:
        List of ``{frame_index, timestamp, narration}`` dicts (empty if
        there is no transcription).
    """
    if not transcription or not transcription.get("segments"):
        return []

    segments = transcription["segments"]
    result = []

    for kf in keyframes:
        # Prefer the explicit timestamp; fall back to index (1fps assumption)
        ts = kf.get("timestamp")
        if ts is None:
            ts = kf.get("estimated_timestamp")
        if ts is None:
            ts = float(kf.get("index", 0))

        narration_parts = [
            seg["text"] for seg in segments
            if seg["start"] - _NARRATION_WINDOW_SECONDS <= ts <= seg["end"] + _NARRATION_WINDOW_SECONDS
        ]

        result.append({
            "frame_index": kf.get("index", 0),
            "timestamp": ts,
            "narration": " ".join(narration_parts).strip(),
        })

    return result
