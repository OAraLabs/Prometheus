"""Standardized ``cua-trace/1`` trajectory exporter for OAra Gym ingestion.

Converts browser live recordings (``live_recorder``) and video-ingestion runs
(``video_ingest``) into deterministic ``cua-trace/1`` JSONL records suitable
for local Vision SFT / Visual Near-Miss DPO training:

- **Opt-in by default:** both ``cua-trace/1`` emission and screenshot capture
  are disabled unless explicitly enabled with literal ``true`` under
  ``learning.cua_trace`` (``enabled: true`` and ``capture_screenshots: true``).
- **Private local storage under ``~/.prometheus``:** traces are stored under
  ``~/.prometheus/data/cua_traces/`` with ``0700`` directory permissions and
  ``0600`` file permissions.
- **Reuse & deduplicate existing screenshots:** references existing files
  already written by ``live_recorder`` (``recordings/<id>/screenshots/{i}.jpg``)
  or ``video_ingest`` by path + SHA-256 rather than keeping a second permanent
  copy in ``blobs/``. Identical SHA-256 frames deduplicate to one canonical ref.
- **Backup exclusion & never-upload guarantees:** writes ``CACHEDIR.TAG``
  (standard signature ``8a477f597d28d172789f06886806bc55``), ``.nobackup``,
  ``.no-upload``, and (on macOS) the Time Machine
  ``com.apple.metadata:com_apple_backup_excludeItem`` xattr. Every record is
  stamped ``on_prem_only: true``, ``never_upload: true``, and
  ``span_trust: "screen/web"``. Zero network imports live in this module.
- **Retention / expiry:** configurable ``retention_days`` (default 14 days)
  with :func:`prune_expired_cua_traces`.
- **Capture-time redaction:** every emitted record passes through
  :func:`prometheus.security.log_redaction.redact_capture`, and the store is
  covered by ``oara scrub`` (:mod:`prometheus.security.scrub_capture_stores`).
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import logging
import math
import os
import plistlib
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from prometheus.config.paths import data_dir_path
from prometheus.security.log_redaction import redact_capture, redact_secrets

log = logging.getLogger(__name__)

SCHEMA_CUA_TRACE = "cua-trace/1"
SPAN_TRUST_SCREEN = "screen/web"
DEFAULT_TARGET_SIZE = (1280, 800)
MAX_WINDOW_FRAMES = 3
DEFAULT_RETENTION_DAYS = 14

CACHEDIR_TAG_SIGNATURE = "Signature: 8a477f597d28d172789f06886806bc55"
_CACHEDIR_TAG_CONTENT = (
    f"{CACHEDIR_TAG_SIGNATURE}\n"
    "# This file is a cache directory tag created by Prometheus.\n"
    "# Local CUA traces and screenshots are excluded from unencrypted backups.\n"
)
_NO_UPLOAD_CONTENT = "on_prem_only=true\nnever_upload=true\n"
_NOBACKUP_CONTENT = "excluded from backups by Prometheus CUA trace policy\n"
_MARKER_FILES = frozenset({"CACHEDIR.TAG", ".nobackup", ".no-upload"})


def default_cua_traces_dir() -> Path:
    """Default on-prem storage root under ``~/.prometheus`` (creates nothing)."""
    return data_dir_path() / "cua_traces"


@dataclass(frozen=True)
class CuaTraceConfig:
    """Opt-in policy for ``cua-trace/1`` capture, screenshot reuse, and retention."""

    enabled: bool = False
    capture_screenshots: bool = False
    retention_days: int = DEFAULT_RETENTION_DAYS
    root_dir: Path | None = None

    def resolved_root_dir(self) -> Path:
        return self.root_dir if self.root_dir is not None else default_cua_traces_dir()

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "CuaTraceConfig":
        """Parse ``learning.cua_trace`` (or a direct block); strictly OFF by default."""
        if not isinstance(config, Mapping):
            return cls()
        learning = config.get("learning")
        if isinstance(learning, Mapping) and isinstance(learning.get("cua_trace"), Mapping):
            raw: Mapping[str, Any] = learning["cua_trace"]
        elif isinstance(config.get("cua_trace"), Mapping):
            raw = config["cua_trace"]
        else:
            raw = config

        # Strict literal boolean True only — truthy strings/ints never enable capture.
        enabled = raw.get("enabled") is True
        capture_screenshots = enabled and (raw.get("capture_screenshots") is True)

        ret_raw = raw.get("retention_days", DEFAULT_RETENTION_DAYS)
        if isinstance(ret_raw, bool) or not isinstance(ret_raw, (int, float)):
            retention_days = DEFAULT_RETENTION_DAYS
        else:
            retention_days = max(1, int(ret_raw))

        root_raw = raw.get("root_dir")
        root_dir = Path(str(root_raw)).expanduser() if isinstance(root_raw, str) and root_raw.strip() else None

        return cls(
            enabled=enabled,
            capture_screenshots=capture_screenshots,
            retention_days=retention_days,
            root_dir=root_dir,
        )


def _apply_macos_backup_exclusion(path: Path) -> bool:
    """Best-effort macOS Time Machine exclusion xattr (no-op on non-darwin)."""
    if sys.platform != "darwin":
        return False
    try:
        libc = ctypes.CDLL(None)
        setxattr = libc.setxattr
        setxattr.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        setxattr.restype = ctypes.c_int
        payload = plistlib.dumps("com.apple.backupd", fmt=plistlib.FMT_BINARY)
        rc = setxattr(
            os.fsencode(path),
            b"com.apple.metadata:com_apple_backup_excludeItem",
            payload,
            len(payload),
            0,
            0,
        )
        return rc == 0
    except Exception:
        return False


def _chmod_best_effort(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically write *data* with ``0600`` file mode inside a ``0700`` parent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_best_effort(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _chmod_best_effort(tmp, 0o600)
    os.replace(tmp, path)


def _write_private_text(path: Path, text: str) -> None:
    _write_private_bytes(path, text.encode("utf-8"))


def ensure_private_cua_dir(directory: Path) -> Path:
    """Create *directory* with ``0700`` perms, backup-exclusion markers, and no-upload sentinel."""
    directory.mkdir(parents=True, exist_ok=True)
    _chmod_best_effort(directory, 0o700)
    markers = (
        ("CACHEDIR.TAG", _CACHEDIR_TAG_CONTENT),
        (".nobackup", _NOBACKUP_CONTENT),
        (".no-upload", _NO_UPLOAD_CONTENT),
    )
    for name, content in markers:
        marker = directory / name
        if not marker.exists():
            _write_private_text(marker, content)
        else:
            _chmod_best_effort(marker, 0o600)
    _apply_macos_backup_exclusion(directory)
    return directory


@dataclass(frozen=True)
class ScreenshotRef:
    """Content-addressed pointer to one screenshot on disk (never base64)."""

    path: str
    sha256: str
    width: int | None = None
    height: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CuaActionRecord:
    """Normalized GUI/DOM action for a single trajectory step."""

    verb: str
    target: str = ""
    x_norm: float | None = None
    y_norm: float | None = None
    dom_bbox: list[float] | None = None
    text: str | None = None

    def summary(self) -> str:
        parts = [self.verb]
        if self.target:
            parts.append(self.target)
        if self.x_norm is not None and self.y_norm is not None:
            parts.append(f"@({self.x_norm:.0f},{self.y_norm:.0f})")
        if self.text:
            parts.append(f"text={self.text!r}")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CuaTraceStep:
    """One ``cua-trace/1`` step record ready for OAra Gym ingestion."""

    schema: str = SCHEMA_CUA_TRACE
    trace_id: str = ""
    step_index: int = 0
    source: str = "live_recorder"
    span_trust: str = SPAN_TRUST_SCREEN
    on_prem_only: bool = True
    never_upload: bool = True
    goal: str = ""
    action: CuaActionRecord = field(default_factory=lambda: CuaActionRecord(verb="click"))
    pre_screenshot: ScreenshotRef | None = None
    post_screenshot: ScreenshotRef | None = None
    window_screenshots: list[ScreenshotRef] = field(default_factory=list)
    action_history: list[str] = field(default_factory=list)
    state_changed: bool | None = None
    loop_detected: bool = False
    outcome: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "trace_id": self.trace_id,
            "step_index": self.step_index,
            "source": self.source,
            "span_trust": self.span_trust,
            "on_prem_only": True,
            "never_upload": True,
            "goal": self.goal,
            "action": self.action.to_dict(),
            "pre_screenshot": self.pre_screenshot.to_dict() if self.pre_screenshot else None,
            "post_screenshot": self.post_screenshot.to_dict() if self.post_screenshot else None,
            "window_screenshots": [w.to_dict() for w in self.window_screenshots],
            "action_history": list(self.action_history),
            "state_changed": self.state_changed,
            "loop_detected": self.loop_detected,
            "outcome": self.outcome,
        }


def _probe_image_size(raw_bytes: bytes) -> tuple[int | None, int | None]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            return int(img.size[0]), int(img.size[1])
    except Exception:
        return None, None


def _normalize_png_bytes(
    raw_bytes: bytes,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> tuple[bytes, int | None, int | None]:
    """Normalize decodable image bytes to ``1280x800`` PNG; pass through raw if non-image."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            if rgb.size != target_size:
                rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", optimize=True)
            return buf.getvalue(), rgb.size[0], rgb.size[1]
    except Exception:
        return raw_bytes, None, None


def _relative_posix_path(target: Path, base_dir: Path | None) -> str:
    if base_dir is None:
        return target.as_posix()
    resolved_target = target.resolve()
    resolved_base = base_dir.resolve()
    try:
        return resolved_target.relative_to(resolved_base).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(resolved_target, resolved_base)).as_posix()
        except ValueError:
            return resolved_target.as_posix()


def reference_screenshot(
    path: Path | str,
    *,
    base_dir: Path | None = None,
    ensure_private: bool = True,
    dedupe_index: dict[str, ScreenshotRef] | None = None,
) -> ScreenshotRef | None:
    """Reference an existing on-disk screenshot by path + SHA-256 without copying.

    Reuses screenshots already archived by ``live_recorder`` or ``video_ingest``
    rather than duplicating them into ``blobs/``. When *dedupe_index* is passed,
    duplicate identical files reuse the first canonical :class:`ScreenshotRef`.
    When *ensure_private* is True, hardens the screenshot file to ``0600`` and
    marks its parent directory ``0700`` with backup-exclusion sentinels.
    """
    p = Path(path)
    if not p.is_file():
        return None
    raw = p.read_bytes()
    if not raw:
        return None

    digest = hashlib.sha256(raw).hexdigest()
    if ensure_private:
        ensure_private_cua_dir(p.parent)
        _chmod_best_effort(p, 0o600)

    if dedupe_index is not None and digest in dedupe_index:
        return dedupe_index[digest]

    width, height = _probe_image_size(raw)
    ref = ScreenshotRef(
        path=_relative_posix_path(p, base_dir),
        sha256=digest,
        width=width,
        height=height,
    )
    if dedupe_index is not None:
        dedupe_index[digest] = ref
    return ref


def store_screenshot(
    source: bytes | Path | str,
    blobs_dir: Path,
    *,
    base_dir: Path | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> ScreenshotRef | None:
    """Normalize and store raw screenshot bytes by SHA-256 under *blobs_dir* (``0600``).

    Prefer :func:`reference_screenshot` whenever the screenshot already exists on
    disk (e.g. ``live_recorder`` or ``video_ingest``) to avoid keeping a second
    permanent copy. Use this helper only for in-memory bytes without an archive file.
    """
    if isinstance(source, (Path, str)):
        p = Path(source)
        if not p.is_file():
            return None
        raw = p.read_bytes()
    else:
        raw = bytes(source)
    if not raw:
        return None

    ensure_private_cua_dir(blobs_dir)
    norm_bytes, width, height = _normalize_png_bytes(raw, target_size=target_size)
    digest = hashlib.sha256(norm_bytes).hexdigest()
    shard = blobs_dir / digest[:2]
    shard.mkdir(parents=True, exist_ok=True)
    _chmod_best_effort(shard, 0o700)
    dest = shard / f"{digest}.png"
    if not dest.exists():
        _write_private_bytes(dest, norm_bytes)
    else:
        _chmod_best_effort(dest, 0o600)

    rel_base = base_dir or blobs_dir.parent
    return ScreenshotRef(
        path=_relative_posix_path(dest, rel_base),
        sha256=digest,
        width=width,
        height=height,
    )


def _norm_coord(
    val: Any,
    dim: float | None,
) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        return None
    if dim and dim > 0:
        scaled = (f / dim) * 1000.0
    elif f <= 1.0 and f > 0.0:
        scaled = f * 1000.0
    else:
        scaled = f
    if scaled < 0.0 or scaled > 1000.0:
        return None
    return round(scaled, 2)


def _extract_action_record(
    raw: Mapping[str, Any],
    *,
    viewport_w: float | None = None,
    viewport_h: float | None = None,
) -> CuaActionRecord:
    verb = str(raw.get("action_type") or raw.get("type") or raw.get("verb") or "click").strip().lower()
    target = redact_secrets(str(raw.get("target") or raw.get("selector") or raw.get("description") or "").strip())
    text_raw = raw.get("value") if raw.get("value") is not None else raw.get("text")
    text = redact_secrets(str(text_raw)) if text_raw not in (None, "") else None

    x_norm = _norm_coord(raw.get("x_norm"), None)
    y_norm = _norm_coord(raw.get("y_norm"), None)
    if x_norm is None and raw.get("x") is not None:
        x_norm = _norm_coord(raw.get("x"), viewport_w)
    if y_norm is None and raw.get("y") is not None:
        y_norm = _norm_coord(raw.get("y"), viewport_h)

    dom_bbox: list[float] | None = None
    bbox_raw = raw.get("dom_bbox") or raw.get("bbox") or raw.get("rect")
    if isinstance(bbox_raw, Mapping):
        bx = bbox_raw.get("x") if bbox_raw.get("x") is not None else bbox_raw.get("left")
        by = bbox_raw.get("y") if bbox_raw.get("y") is not None else bbox_raw.get("top")
        bw = bbox_raw.get("width")
        bh = bbox_raw.get("height")
        if (
            isinstance(bx, (int, float))
            and not isinstance(bx, bool)
            and isinstance(by, (int, float))
            and not isinstance(by, bool)
            and isinstance(bw, (int, float))
            and not isinstance(bw, bool)
            and isinstance(bh, (int, float))
            and not isinstance(bh, bool)
        ):
            x1 = _norm_coord(bx, viewport_w)
            y1 = _norm_coord(by, viewport_h)
            x2 = _norm_coord(float(bx) + float(bw), viewport_w)
            y2 = _norm_coord(float(by) + float(bh), viewport_h)
            if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
                dom_bbox = [x1, y1, x2, y2]
                if x_norm is None and y_norm is None:
                    x_norm = round((x1 + x2) / 2.0, 2)
                    y_norm = round((y1 + y2) / 2.0, 2)
    elif isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
        vals = [
            _norm_coord(bbox_raw[0], viewport_w),
            _norm_coord(bbox_raw[1], viewport_h),
            _norm_coord(bbox_raw[2], viewport_w),
            _norm_coord(bbox_raw[3], viewport_h),
        ]
        if all(v is not None for v in vals):
            dom_bbox = [vals[0], vals[1], vals[2], vals[3]]  # type: ignore[list-item]
            if x_norm is None and y_norm is None:
                x_norm = round((vals[0] + vals[2]) / 2.0, 2)  # type: ignore[operator]
                y_norm = round((vals[1] + vals[3]) / 2.0, 2)  # type: ignore[operator]

    return CuaActionRecord(
        verb=verb or "click",
        target=target,
        x_norm=x_norm,
        y_norm=y_norm,
        dom_bbox=dom_bbox,
        text=text,
    )


def _detect_state_change(
    pre: ScreenshotRef | None,
    post: ScreenshotRef | None,
    explicit_effect: str | None = None,
) -> bool | None:
    if explicit_effect:
        eff = explicit_effect.strip().upper()
        if eff in ("CONFIRMED", "PARTIAL"):
            return True
        if eff in ("SUSPECTED_NOOP", "REFUSED"):
            return False
    if pre is not None and post is not None:
        return pre.sha256 != post.sha256
    return None


def _build_steps(
    *,
    trace_id: str,
    source: str,
    goal: str,
    actions: Sequence[Mapping[str, Any]],
    frame_refs: Sequence[ScreenshotRef | None],
    viewport_w: float | None = None,
    viewport_h: float | None = None,
    window_size: int = MAX_WINDOW_FRAMES,
) -> list[CuaTraceStep]:
    win_cap = max(1, min(MAX_WINDOW_FRAMES, int(window_size)))
    safe_goal = redact_secrets(goal)
    steps: list[CuaTraceStep] = []
    history: list[str] = []
    recent_frames: list[ScreenshotRef] = []
    prev_sig: str | None = None

    for idx, raw in enumerate(actions):
        act = _extract_action_record(raw, viewport_w=viewport_w, viewport_h=viewport_h)
        pre = frame_refs[idx] if idx < len(frame_refs) else None
        post = frame_refs[idx + 1] if (idx + 1) < len(frame_refs) else None
        if pre is not None and (not recent_frames or recent_frames[-1].sha256 != pre.sha256):
            recent_frames.append(pre)
        window = list(recent_frames[-win_cap:])

        state_changed = _detect_state_change(pre, post, raw.get("effect"))
        sig = f"{act.verb}|{act.target}|{act.x_norm}|{act.y_norm}|{act.text}"
        loop_detected = (sig == prev_sig and state_changed is not True) or (
            state_changed is False and len(history) > 0 and history[-1] == act.summary()
        )
        if loop_detected:
            outcome = "loop"
        elif state_changed is False:
            outcome = "noop"
        elif raw.get("error"):
            outcome = "failed"
        else:
            outcome = "ok"

        steps.append(
            CuaTraceStep(
                schema=SCHEMA_CUA_TRACE,
                trace_id=trace_id,
                step_index=idx,
                source=source,
                span_trust=SPAN_TRUST_SCREEN,
                on_prem_only=True,
                never_upload=True,
                goal=safe_goal,
                action=act,
                pre_screenshot=pre,
                post_screenshot=post,
                window_screenshots=window,
                action_history=list(history),
                state_changed=state_changed,
                loop_detected=loop_detected,
                outcome=outcome,
            )
        )
        history.append(act.summary())
        prev_sig = sig
        if post is not None and (not recent_frames or recent_frames[-1].sha256 != post.sha256):
            recent_frames.append(post)

    return steps


def build_cua_trace_from_live_recording(
    recording_id: str,
    actions: Sequence[Mapping[str, Any]],
    screenshot_paths: Sequence[Path | str] | Mapping[int, Path | str],
    metadata: Mapping[str, Any] | None,
    *,
    blobs_dir: Path | None = None,
    base_dir: Path | None = None,
    capture_screenshots: bool = True,
    ensure_private: bool = True,
    window_size: int = MAX_WINDOW_FRAMES,
) -> list[CuaTraceStep]:
    """Build ``cua-trace/1`` steps from a ``LiveRecorderService`` upload.

    Reuses ``live_recorder``'s already-archived screenshots in place (by path +
    SHA-256 with SHA deduplication) instead of duplicating them into ``blobs/``.
    """
    del blobs_dir  # Live recordings reuse existing archived screenshots in place.
    meta = metadata or {}
    vp_raw = meta.get("viewport")
    vp: Mapping[str, Any] = vp_raw if isinstance(vp_raw, Mapping) else {}
    raw_w = vp.get("width")
    raw_h = vp.get("height")
    vw = float(raw_w) if isinstance(raw_w, (int, float)) and not isinstance(raw_w, bool) else None
    vh = float(raw_h) if isinstance(raw_h, (int, float)) and not isinstance(raw_h, bool) else None
    goal = str(meta.get("title") or meta.get("goal") or meta.get("start_url") or recording_id).strip()

    refs: list[ScreenshotRef | None] = []
    if capture_screenshots:
        ordered_paths: list[Path | str] = (
            [screenshot_paths[k] for k in sorted(screenshot_paths)]
            if isinstance(screenshot_paths, Mapping)
            else list(screenshot_paths)
        )
        dedupe_index: dict[str, ScreenshotRef] = {}
        refs = [
            reference_screenshot(
                p,
                base_dir=base_dir,
                ensure_private=ensure_private,
                dedupe_index=dedupe_index,
            )
            for p in ordered_paths
        ]

    return _build_steps(
        trace_id=recording_id,
        source="live_recorder",
        goal=goal,
        actions=actions,
        frame_refs=refs,
        viewport_w=vw,
        viewport_h=vh,
        window_size=window_size,
    )


def build_cua_trace_from_video_ingest(
    session_id: str,
    actions: Sequence[Mapping[str, Any]],
    keyframes: Sequence[Any],
    metadata: Mapping[str, Any] | None,
    *,
    blobs_dir: Path | None = None,
    base_dir: Path | None = None,
    capture_screenshots: bool = True,
    ensure_private: bool = True,
    window_size: int = MAX_WINDOW_FRAMES,
) -> list[CuaTraceStep]:
    """Build ``cua-trace/1`` steps from a ``video_ingest`` pipeline run.

    References existing keyframe files in place (by path + SHA-256 with SHA
    deduplication) without duplicating them into ``blobs/``.
    """
    del blobs_dir
    meta = metadata or {}
    goal = str(meta.get("title") or meta.get("goal") or session_id).strip()

    refs: list[ScreenshotRef | None] = []
    if capture_screenshots:
        dedupe_index: dict[str, ScreenshotRef] = {}
        for kf in keyframes:
            if isinstance(kf, (Path, str)):
                kf_path = Path(kf)
            elif isinstance(kf, Mapping):
                kf_path = Path(str(kf.get("filepath") or kf.get("path") or ""))
            else:
                kf_path = Path(str(getattr(kf, "filepath", "") or getattr(kf, "path", "")))
            refs.append(
                reference_screenshot(
                    kf_path,
                    base_dir=base_dir,
                    ensure_private=ensure_private,
                    dedupe_index=dedupe_index,
                )
                if str(kf_path)
                else None
            )

    return _build_steps(
        trace_id=session_id,
        source="video_ingestion",
        goal=goal,
        actions=actions,
        frame_refs=refs,
        window_size=window_size,
    )


def write_cua_trace_jsonl(
    steps: Sequence[CuaTraceStep],
    out_path: Path,
    *,
    ensure_private: bool = True,
) -> int:
    """Atomically write redacted ``cua-trace/1`` JSONL with ``0600`` perms and zero base64."""
    if ensure_private:
        ensure_private_cua_dir(out_path.parent)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for st in steps:
        row = redact_capture(st.to_dict())
        row["on_prem_only"] = True
        row["never_upload"] = True
        encoded = json.dumps(row, ensure_ascii=False)
        if "data:image/" in encoded or ";base64," in encoded:
            raise ValueError("cua-trace/1 refuses embedded base64 image payloads")
        lines.append(encoded)

    payload = ("\n".join(lines) + "\n") if lines else ""
    _write_private_text(out_path, payload)
    return len(lines)


def prune_expired_cua_traces(
    root_dir: Path | None = None,
    *,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    now: float | None = None,
) -> dict[str, int]:
    """Remove ``cua-trace/1`` JSONL files (and optional private blobs) older than *retention_days*."""
    target = root_dir if root_dir is not None else default_cua_traces_dir()
    if not target.exists():
        return {"traces_removed": 0, "blobs_removed": 0}

    cutoff = (time.time() if now is None else float(now)) - max(1, int(retention_days)) * 86400.0
    traces_removed = 0
    blobs_removed = 0

    for trace_file in list(target.rglob("*.jsonl")):
        try:
            if trace_file.stat().st_mtime < cutoff:
                trace_file.unlink(missing_ok=True)
                traces_removed += 1
        except OSError:
            continue

    blobs_dir = target / "blobs"
    if blobs_dir.is_dir():
        for blob in list(blobs_dir.rglob("*")):
            if not blob.is_file() or blob.name in _MARKER_FILES:
                continue
            try:
                if blob.stat().st_mtime < cutoff:
                    blob.unlink(missing_ok=True)
                    blobs_removed += 1
            except OSError:
                continue

    # Clean up empty subdirectories under root_dir (never root_dir itself).
    for sub in sorted(target.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if sub.is_dir() and sub != target:
            try:
                if not any(sub.iterdir()):
                    sub.rmdir()
            except OSError:
                pass

    return {"traces_removed": traces_removed, "blobs_removed": blobs_removed}
