"""HandoffEnvelopeCompactor — bounded subagent return envelopes with automatic disk spill.

Enforces a hard inline return cap (default ``<= 4,000`` chars) formatted as a
structured envelope ``{status, files_changed, test_result, key_findings, artifact_path}``.
Whenever a subagent's raw output exceeds the inline budget, the full report is
written atomically to ``<workspace>/.prometheus/handoffs/<task_id>.md`` and only
the compact structured envelope + artifact pointer is returned inline.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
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


def _extract_files_changed(text: str, explicit: list[str] | tuple[str, ...] | None = None) -> tuple[str, ...]:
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
        # Fall back to first non-empty lines.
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


class HandoffEnvelopeCompactor:
    """Compact subagent results to <= max_inline_chars with automatic spill-to-disk."""

    def __init__(
        self,
        config: HandoffCompactorConfig | None = None,
        *,
        workspace_root: Path | None = None,
    ) -> None:
        self._config = config or HandoffCompactorConfig()
        self._workspace_root = workspace_root

    @property
    def config(self) -> HandoffCompactorConfig:
        return self._config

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
        """Return a bounded :class:`HandoffEnvelope` guaranteed ``<= max_inline_chars``."""
        raw_text = raw_output or ""
        raw_chars = len(raw_text)
        extracted_files = _extract_files_changed(raw_text, files_changed)
        extracted_test = _extract_test_result(raw_text, test_result)
        extracted_findings = _extract_key_findings(
            raw_text,
            explicit=key_findings,
            max_items=self._config.max_key_findings,
        )

        if not self._config.enabled:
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
        artifact_path: str | None = None
        spilled = False

        # Candidate inline rendering when raw text fits cleanly.
        if raw_chars <= cap:
            envelope_dict = {
                "status": status,
                "files_changed": list(extracted_files),
                "test_result": extracted_test,
                "key_findings": list(extracted_findings),
                "artifact_path": None,
            }
            rendered = self._render_bounded(envelope_dict, raw_text=raw_text, cap=cap, spilled=False)
            if len(rendered) <= cap:
                return HandoffEnvelope(
                    status=status,
                    files_changed=extracted_files,
                    test_result=extracted_test,
                    key_findings=extracted_findings,
                    artifact_path=None,
                    inline_text=rendered,
                    spilled=False,
                    raw_chars=raw_chars,
                )

        # Oversized output: spill full text to .prometheus/handoffs/<task_id>.md.
        root = workspace_root or self._workspace_root or Path.cwd()
        spill_dir = (root / self._config.spill_dir_rel).resolve()
        safe_id = _sanitize_task_id(task_id)
        spill_file = spill_dir / f"{safe_id}.md"
        _atomic_write_text(spill_file, raw_text)
        # Store workspace-relative path when inside root, else absolute path.
        try:
            artifact_path = str(spill_file.relative_to(root.resolve()))
        except ValueError:
            artifact_path = str(spill_file)
        spilled = True

        envelope_dict = {
            "status": status,
            "files_changed": list(extracted_files),
            "test_result": extracted_test,
            "key_findings": list(extracted_findings),
            "artifact_path": artifact_path,
        }
        rendered = self._render_bounded(envelope_dict, raw_text=None, cap=cap, spilled=True)
        return HandoffEnvelope(
            status=status,
            files_changed=extracted_files,
            test_result=extracted_test,
            key_findings=extracted_findings,
            artifact_path=artifact_path,
            inline_text=rendered,
            spilled=spilled,
            raw_chars=raw_chars,
        )

    @staticmethod
    def _render_bounded(
        envelope_dict: dict[str, Any],
        *,
        raw_text: str | None,
        cap: int,
        spilled: bool,
    ) -> str:
        payload = json.dumps(envelope_dict, ensure_ascii=False, indent=2)
        if not spilled and raw_text is not None:
            combined = f"{payload}\n\n{raw_text}"
            if len(combined) <= cap:
                return combined
            # Envelope alone fits within cap, omit redundant raw tail.
            if len(payload) <= cap:
                return payload

        if len(payload) <= cap:
            return payload

        # Progressively trim key_findings and files_changed so the JSON stays valid and <= cap.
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
        # Compact JSON fallback if indent pushed over a very small cap.
        out = json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"))
        return out[:cap]
