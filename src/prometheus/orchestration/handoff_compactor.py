"""HandoffEnvelopeCompactor — bounded subagent reports with workspace spill and cleanup.

- Enforces a hard inline return cap (default ``<= 4,000`` chars) formatted as
  ``{status, files_changed, test_result, key_findings, artifact_path}``.
- Spills oversized reports atomically inside ``<workspace>/.prometheus/handoffs/<task_id>.md``
  and refuses any symlink/traversal escape outside ``workspace_root``.
- Cleans up old handoff files automatically by age (``max_file_age_sec``) and
  retained count (``max_retained_files``).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prometheus.orchestration.config import HandoffCompactorConfig
from prometheus.orchestration.types import HandoffEnvelope

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_FILE_LINE_RE = re.compile(
    r"(?:^|[\s`\"'(])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9_]+)(?:$|[\s`\"'):,])"
)
_TEST_LINE_RE = re.compile(
    r"(?:^|\b)(\d+\s+passed(?:,\s*\d+\s+(?:failed|skipped|warnings?))*|"
    r"ALL\s+TESTS?\s+PASSED|FAIL(?:ED)?:\s*[^\n]{1,120}|"
    r"pytest[^\n]{0,80}(?:passed|failed|error))",
    re.IGNORECASE,
)


def _sanitize_task_id(task_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", (task_id or "task").strip()).strip("._")
    return cleaned[:96] or "task"


def _extract_files_changed(
    text: str, explicit: list[str] | tuple[str, ...] | None = None
) -> tuple[str, ...]:
    seen: list[str] = []
    if explicit:
        for item in explicit:
            s = str(item).strip()
            if s and s not in seen:
                seen.append(s)
    if not seen and text:
        for match in _FILE_LINE_RE.finditer(text):
            candidate = match.group(1)
            if candidate not in seen:
                seen.append(candidate)
                if len(seen) >= 20:
                    break
    return tuple(seen)


def _extract_test_result(text: str, explicit: str | None = None) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()[:240]
    if text:
        match = _TEST_LINE_RE.search(text)
        if match:
            return match.group(1).strip()[:240]
    return "not_reported"


def _extract_key_findings(
    text: str,
    *,
    explicit: list[str] | tuple[str, ...] | None = None,
    max_items: int = 12,
    max_item_chars: int = 240,
) -> tuple[str, ...]:
    if explicit:
        return tuple(str(x).strip()[:max_item_chars] for x in explicit if str(x).strip())[:max_items]
    findings: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("- ", "* ", "• ", "## ", "### ")) or re.match(r"^\d+\.\s+", line):
            cleaned = re.sub(r"^(?:[-*•#]+|\d+\.)\s*", "", line).strip()
            if cleaned and cleaned not in findings:
                findings.append(cleaned[:max_item_chars])
                if len(findings) >= max_items:
                    break
    if not findings and text.strip():
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line:
                findings.append(line[:max_item_chars])
                if len(findings) >= min(5, max_items):
                    break
    return tuple(findings)


def _atomic_write_text(dest: Path, content: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".handoff-", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_confined_spill_dir(root: Path, rel: str) -> Path:
    """Resolve ``root / rel`` as a strict subdirectory inside *root* (no symlink/root escape)."""
    if not rel or not rel.strip():
        raise ValueError("spill_dir_rel must be a non-empty relative subdirectory")
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise ValueError(f"spill_dir_rel must be relative, not absolute: {rel!r}")
    resolved_root = root.resolve()
    candidate = resolved_root / rel_path
    # Reject symlinks or parent traversals anywhere along the relative components inside root.
    cur = resolved_root
    for part in rel_path.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"spill_dir_rel must stay inside workspace: {rel!r}")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"refusing symlink in handoff spill path: {cur}")
    resolved_dir = candidate.resolve()
    if resolved_dir == resolved_root:
        raise ValueError(f"spill_dir_rel must name a subdirectory, not workspace root: {rel!r}")
    try:
        resolved_dir.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"spill dir escapes workspace root: {resolved_dir}") from exc
    return resolved_dir


class HandoffEnvelopeCompactor:
    """Compact oversized subagent reports to <= max_inline_chars and spill inside workspace."""

    def __init__(
        self,
        config: HandoffCompactorConfig | None = None,
        *,
        workspace_root: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config or HandoffCompactorConfig()
        self._workspace_root = workspace_root
        self._clock = clock

    @property
    def config(self) -> HandoffCompactorConfig:
        return self._config

    def cleanup_old_files(
        self,
        workspace_root: Path | None = None,
        *,
        keep: Path | None = None,
    ) -> int:
        """Delete expired or excess ``.md`` files in the handoff spill directory."""
        root = workspace_root or self._workspace_root
        if root is None:
            return 0
        try:
            spill_dir = _resolve_confined_spill_dir(root, self._config.spill_dir_rel)
        except ValueError:
            return 0
        if not spill_dir.is_dir():
            return 0

        now = self._clock()
        max_age = self._config.max_file_age_sec
        max_keep = self._config.max_retained_files
        keep_resolved = keep.resolve() if keep is not None else None

        entries: list[tuple[bool, float, Path]] = []
        removed = 0
        for p in spill_dir.iterdir():
            if p.is_symlink() or not p.is_file() or p.suffix != ".md":
                continue
            is_kept = keep_resolved is not None and p.resolve() == keep_resolved
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue
            if not is_kept and (now - mtime) > max_age:
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
            else:
                entries.append((is_kept, mtime, p))

        # Keep newest max_keep files (always retaining *keep* on equal mtime); prune oldest overflow.
        if len(entries) > max_keep:
            entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, old_path in entries[max_keep:]:
                try:
                    old_path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def compact(
        self,
        *,
        task_id: str,
        raw_output: str,
        status: str = "completed",
        files_changed: list[str] | tuple[str, ...] | None = None,
        test_result: str | None = None,
        key_findings: list[str] | tuple[str, ...] | None = None,
        workspace_root: Path | None = None,
    ) -> HandoffEnvelope:
        """Return a bounded :class:`HandoffEnvelope`; short reports stay untouched."""
        raw_text = raw_output or ""
        raw_chars = len(raw_text)
        extracted_files = _extract_files_changed(raw_text, files_changed)
        extracted_test = _extract_test_result(raw_text, test_result)
        extracted_findings = _extract_key_findings(
            raw_text,
            explicit=key_findings,
            max_items=self._config.max_key_findings,
        )

        if not self._config.enabled or raw_chars <= self._config.max_inline_chars:
            return HandoffEnvelope(
                status=status,
                files_changed=extracted_files,
                test_result=extracted_test,
                key_findings=extracted_findings,
                artifact_path=None,
                inline_text=raw_text,
                spilled=False,
                raw_chars=raw_chars,
            )

        cap = self._config.max_inline_chars
        root = workspace_root or self._workspace_root or Path.cwd()
        resolved_root = root.resolve()
        spill_dir = _resolve_confined_spill_dir(resolved_root, self._config.spill_dir_rel)
        safe_id = _sanitize_task_id(task_id)
        spill_file = spill_dir / f"{safe_id}.md"
        if spill_file.is_symlink():
            raise ValueError(f"refusing symlink at handoff target: {spill_file}")
        _atomic_write_text(spill_file, raw_text)
        self.cleanup_old_files(resolved_root, keep=spill_file)

        artifact_path = str(spill_file.relative_to(resolved_root))
        envelope_dict = {
            "status": status,
            "files_changed": list(extracted_files),
            "test_result": extracted_test,
            "key_findings": list(extracted_findings),
            "artifact_path": artifact_path,
        }
        rendered = self._render_bounded(envelope_dict, cap=cap)
        return HandoffEnvelope(
            status=status,
            files_changed=extracted_files,
            test_result=extracted_test,
            key_findings=extracted_findings,
            artifact_path=artifact_path,
            inline_text=rendered,
            spilled=True,
            raw_chars=raw_chars,
        )

    @staticmethod
    def _render_bounded(envelope_dict: dict[str, Any], *, cap: int) -> str:
        payload = json.dumps(envelope_dict, ensure_ascii=False, indent=2)
        if len(payload) <= cap:
            return payload

        trimmed = {
            "status": envelope_dict["status"],
            "files_changed": list(envelope_dict["files_changed"]),
            "test_result": str(envelope_dict["test_result"])[:160],
            "key_findings": list(envelope_dict["key_findings"]),
            "artifact_path": envelope_dict["artifact_path"],
        }
        while len(json.dumps(trimmed, ensure_ascii=False, indent=2)) > cap and trimmed["key_findings"]:
            trimmed["key_findings"].pop()
        while len(json.dumps(trimmed, ensure_ascii=False, indent=2)) > cap and trimmed["files_changed"]:
            trimmed["files_changed"].pop()
        out = json.dumps(trimmed, ensure_ascii=False, indent=2)
        if len(out) <= cap:
            return out
        out = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
        return out[:cap]
