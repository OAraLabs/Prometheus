"""Core types for the Prometheus orchestration middleware."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolHint:
    """Advisory hint emitted by an orchestration guard without blocking execution."""

    code: str
    message: str


@dataclass(frozen=True)
class HandoffEnvelope:
    """Result of evaluating a subagent report against the handoff spill threshold."""

    inline_text: str
    artifact_path: str | None = None
    spilled: bool = False
    raw_chars: int = 0
    raw_tokens: int = 0
