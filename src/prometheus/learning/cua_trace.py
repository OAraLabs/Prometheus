"""Standardized ``cua-trace/1`` trajectory exporter for OAra Gym ingestion.

Converts browser live recordings (``live_recorder``) and video-ingestion runs
(``video_ingest``) into deterministic, content-addressed ``cua-trace/1`` JSONL
records suitable for local Vision SFT / Visual Near-Miss DPO training:

- **Content-addressed screenshots:** normalized to ``1280x800`` PNG (when
  Pillow can decode the image), stored under ``blobs/<sha[:2]>/<sha>.png`` and
  referenced ONLY by relative ``path`` + ``sha256`` — never base64 inside JSONL.
- **Normalized coordinates:** ``0..1000`` ``(x_norm, y_norm)`` plus optional
  DOM bounding box ``[x1, y1, x2, y2]``.
- **Automatic no-op & loop detection:** compares pre/post screenshot SHA-256
  digests (and explicit Cua ``ActionEffect`` when supplied) to flag
  ``state_changed`` and ``loop_detected``.
- **Sliding screenshot window:** carries the last ``2..3`` screenshot refs
  plus the full text ``action_history`` up to each step.
- **Hard privacy & trust framing:** every record is stamped with
  ``span_trust: "screen/web"`` (all pixels are untrusted injection surfaces)
  and ``on_prem_only: true`` (visual PII cannot be regex-scrubbed).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

log = logging.getLogger(__name__)

SCHEMA_CUA_TRACE = "cua-trace/1"
SPAN_TRUST_SCREEN = "screen/web"
DEFAULT_TARGET_SIZE = (1280, 800)
MAX_WINDOW_FRAMES = 3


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
            "on_prem_only": self.on_prem_only,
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


def store_screenshot(
    source: bytes | Path | str,
    blobs_dir: Path,
    *,
    base_dir: Path | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> ScreenshotRef | None:
    """Normalize and store a screenshot by SHA-256 under *blobs_dir*.

    Returns a :class:`ScreenshotRef` with a path relative to *base_dir* (or
    *blobs_dir.parent*), never embedding base64 image bytes.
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

    norm_bytes, width, height = _normalize_png_bytes(raw, target_size=target_size)
    digest = hashlib.sha256(norm_bytes).hexdigest()
    shard = blobs_dir / digest[:2]
    shard.mkdir(parents=True, exist_ok=True)
    dest = shard / f"{digest}.png"
    if not dest.exists():
        dest.write_bytes(norm_bytes)

    rel_base = base_dir or blobs_dir.parent
    try:
        rel_path = dest.relative_to(rel_base).as_posix()
    except ValueError:
        rel_path = dest.name
    return ScreenshotRef(path=rel_path, sha256=digest, width=width, height=height)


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
    target = str(raw.get("target") or raw.get("selector") or raw.get("description") or "").strip()
    text_raw = raw.get("value") if raw.get("value") is not None else raw.get("text")
    text = str(text_raw) if text_raw not in (None, "") else None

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
                goal=goal,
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
    blobs_dir: Path,
    base_dir: Path | None = None,
    window_size: int = MAX_WINDOW_FRAMES,
) -> list[CuaTraceStep]:
    """Build ``cua-trace/1`` steps from a ``LiveRecorderService`` upload."""
    meta = metadata or {}
    vp_raw = meta.get("viewport")
    vp: Mapping[str, Any] = vp_raw if isinstance(vp_raw, Mapping) else {}
    raw_w = vp.get("width")
    raw_h = vp.get("height")
    vw = float(raw_w) if isinstance(raw_w, (int, float)) and not isinstance(raw_w, bool) else None
    vh = float(raw_h) if isinstance(raw_h, (int, float)) and not isinstance(raw_h, bool) else None
    goal = str(meta.get("title") or meta.get("goal") or meta.get("start_url") or recording_id).strip()

    ordered_paths: list[Path | str] = (
        [screenshot_paths[k] for k in sorted(screenshot_paths)]
        if isinstance(screenshot_paths, Mapping)
        else list(screenshot_paths)
    )
    refs: list[ScreenshotRef | None] = [
        store_screenshot(p, blobs_dir, base_dir=base_dir) for p in ordered_paths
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
    blobs_dir: Path,
    base_dir: Path | None = None,
    window_size: int = MAX_WINDOW_FRAMES,
) -> list[CuaTraceStep]:
    """Build ``cua-trace/1`` steps from a ``video_ingest`` pipeline run."""
    meta = metadata or {}
    goal = str(meta.get("title") or meta.get("goal") or session_id).strip()

    refs: list[ScreenshotRef | None] = []
    for kf in keyframes:
        if isinstance(kf, (Path, str)):
            kf_path = Path(kf)
        elif isinstance(kf, Mapping):
            kf_path = Path(str(kf.get("filepath") or kf.get("path") or ""))
        else:
            kf_path = Path(str(getattr(kf, "filepath", "") or getattr(kf, "path", "")))
        refs.append(store_screenshot(kf_path, blobs_dir, base_dir=base_dir) if str(kf_path) else None)

    return _build_steps(
        trace_id=session_id,
        source="video_ingestion",
        goal=goal,
        actions=actions,
        frame_refs=refs,
        window_size=window_size,
    )


def write_cua_trace_jsonl(steps: Sequence[CuaTraceStep], out_path: Path) -> int:
    """Atomically write ``cua-trace/1`` JSONL, enforcing zero embedded base64."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for st in steps:
        row = st.to_dict()
        encoded = json.dumps(row, ensure_ascii=False)
        if "data:image/" in encoded or ";base64," in encoded:
            raise ValueError("cua-trace/1 refuses embedded base64 image payloads")
        lines.append(encoded)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    tmp.replace(out_path)
    return len(lines)
