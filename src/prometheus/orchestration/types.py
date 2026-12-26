"""Core types for the Prometheus orchestration middleware."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolHint:
    """Advisory hint emitted by an orchestration guard without blocking execution."""

    code: str
    message: str


@dataclass(frozen=True)
class HandoffEnvelope:
    """Bounded structured summary returned after a subagent completes."""

    status: str
    files_changed: tuple[str, ...]
    test_result: str
    key_findings: tuple[str, ...]
    artifact_path: str | None
    inline_text: str
    spilled: bool = False
    raw_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "files_changed": list(self.files_changed),
            "test_result": self.test_result,
            "key_findings": list(self.key_findings),
            "artifact_path": self.artifact_path,
        }
