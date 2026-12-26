"""LoopCircuitBreakerMiddleware — Read-before-Edit precondition and retry circuit breakers.

Prevents subagent error-loop and schema-validation spirals by enforcing:
1. ``ReadBeforeEditPrecondition``: blocks Edit/Write calls targeting an existing
   file on disk that has not yet been read in the active session, returning an
   explicit hint to read the file first.
2. Consecutive hard-error breaker (default ``max_consecutive_hard_errors=2``).
3. Structured-output / schema-validation retry breaker (default
   ``max_structured_output_retries=3``).

All state is session-scoped and thread-safe.
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.orchestration.config import LoopCircuitBreakerConfig
from prometheus.orchestration.types import (
    PostToolAction,
    ToolCallEvent,
    ToolGateDecision,
    ToolOutcomeEvent,
)

READ_TOOLS = frozenset({"read_file", "file_read", "read", "view_file"})
EDIT_TOOLS = frozenset({"edit_file", "file_edit", "edit", "write_file", "file_write", "write"})
STRUCTURED_OUTPUT_TOOLS = frozenset({"structured_output", "structuredoutput"})

_SCHEMA_ERROR_RE = re.compile(
    r"(?:does not match required schema|schema[\s_-]*validation|"
    r"validation error for|json[\s_-]*schema|invalid structured output|"
    r"field required|extra_forbidden|missing required property)",
    re.IGNORECASE,
)


def _extract_file_path(tool_input: dict[str, Any]) -> str | None:
    for key in ("path", "file_path", "filepath", "target_path", "filename"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _normalize_path(raw_path: str, cwd: str = "") -> Path:
    p = Path(raw_path).expanduser()
    if not p.is_absolute() and cwd:
        p = Path(cwd) / p
    return Path(os.path.normpath(str(p)))


@dataclass
class _SessionBreakerState:
    read_files: set[str] = field(default_factory=set)
    consecutive_hard_errors: int = 0
    consecutive_schema_retries: int = 0
    tripped: bool = False
    trip_reason: str = ""
    last_diagnostic: dict[str, Any] = field(default_factory=dict)


class LoopCircuitBreakerMiddleware:
    """Pre-tool and post-tool circuit breaker for runaway error and schema loops."""

    def __init__(self, config: LoopCircuitBreakerConfig | None = None) -> None:
        self._config = config or LoopCircuitBreakerConfig()
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionBreakerState] = {}

    @property
    def config(self) -> LoopCircuitBreakerConfig:
        return self._config

    def _state(self, session_id: str) -> _SessionBreakerState:
        key = session_id or "__default__"
        st = self._sessions.get(key)
        if st is None:
            st = _SessionBreakerState()
            self._sessions[key] = st
        return st

    def clear_session(self, session_id: str) -> None:
        """Remove all tracked state for a closed session."""
        with self._lock:
            self._sessions.pop(session_id or "__default__", None)

    def reset_circuit(self, session_id: str) -> None:
        """Manually clear a tripped circuit while keeping read-file knowledge."""
        with self._lock:
            st = self._state(session_id)
            st.consecutive_hard_errors = 0
            st.consecutive_schema_retries = 0
            st.tripped = False
            st.trip_reason = ""
            st.last_diagnostic = {}

    def is_tripped(self, session_id: str) -> bool:
        with self._lock:
            st = self._sessions.get(session_id or "__default__")
            return bool(st and st.tripped)

    def diagnostic_for(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._sessions.get(session_id or "__default__")
            return dict(st.last_diagnostic) if st else {}

    def mark_file_read(self, session_id: str, file_path: str, *, cwd: str = "") -> None:
        """Record that *file_path* has been read (or seeded via shared context) in *session_id*."""
        norm = str(_normalize_path(file_path, cwd))
        with self._lock:
            self._state(session_id).read_files.add(norm)

    def pre_tool_call(self, event: ToolCallEvent) -> ToolGateDecision:
        """Gate tool calls against tripped circuits and the Read-before-Edit precondition."""
        if not self._config.enabled:
            return ToolGateDecision(allowed=True)

        with self._lock:
            st = self._state(event.session_id)
            if st.tripped:
                return ToolGateDecision(
                    allowed=False,
                    code="CIRCUIT_BREAKER_OPEN",
                    reason=(
                        f"Circuit breaker tripped ({st.trip_reason}). "
                        "Stop retrying and return a structured diagnostic escalation."
                    ),
                    metadata={"status": "escalated_error", "diagnostic": dict(st.last_diagnostic)},
                )

            tool_lower = event.tool_name.strip().lower()
            if self._config.read_before_edit and tool_lower in EDIT_TOOLS:
                raw_path = _extract_file_path(event.tool_input)
                if raw_path:
                    resolved = _normalize_path(raw_path, event.cwd)
                    key = str(resolved)
                    # Block edits/overwrites of *existing* files that have not yet been read.
                    # Creating a brand-new file with write_file/Write is permitted.
                    if resolved.exists() and resolved.is_file() and key not in st.read_files:
                        return ToolGateDecision(
                            allowed=False,
                            code="READ_BEFORE_EDIT_REQUIRED",
                            reason=(
                                f"Cannot {event.tool_name} existing file '{raw_path}' "
                                "before reading it in this session."
                            ),
                            hint=(
                                f"Call read_file on '{raw_path}' first to inspect its current "
                                "contents before editing or overwriting it."
                            ),
                            metadata={"path": key, "required_action": "read_file"},
                        )

        return ToolGateDecision(allowed=True)

    def post_tool_call(self, event: ToolOutcomeEvent) -> PostToolAction:
        """Update read-file tracking and evaluate consecutive error / schema retry breakers."""
        if not self._config.enabled:
            return PostToolAction(halt=False, status="ok")

        tool_lower = event.tool_name.strip().lower()

        with self._lock:
            st = self._state(event.session_id)

            if not event.is_error:
                # Successful read marks the file known; creating a new file via write also marks it known.
                if tool_lower in READ_TOOLS or tool_lower in EDIT_TOOLS:
                    raw_path = _extract_file_path(event.tool_input)
                    if raw_path:
                        st.read_files.add(str(_normalize_path(raw_path, event.cwd)))
                st.consecutive_hard_errors = 0
                if tool_lower in STRUCTURED_OUTPUT_TOOLS or event.error_type == "structured_output":
                    st.consecutive_schema_retries = 0
                else:
                    st.consecutive_schema_retries = 0
                return PostToolAction(halt=False, status="ok")

            # Distinguish structured-output schema validation retries from general hard errors.
            is_schema_failure = self._is_schema_error(event)
            if is_schema_failure:
                st.consecutive_schema_retries += 1
                diag = {
                    "status": "escalated_error",
                    "reason": "structured_output_retry_limit",
                    "tool_name": event.tool_name,
                    "retry_count": st.consecutive_schema_retries,
                    "limit": self._config.max_structured_output_retries,
                    "error_excerpt": event.output[:600],
                }
                st.last_diagnostic = diag
                if st.consecutive_schema_retries >= self._config.max_structured_output_retries:
                    st.tripped = True
                    st.trip_reason = "structured_output_retry_limit"
                    return PostToolAction(
                        halt=True,
                        status="escalated_error",
                        reason=(
                            f"Structured output validation failed "
                            f"{st.consecutive_schema_retries} consecutive times "
                            f"(limit={self._config.max_structured_output_retries})."
                        ),
                        diagnostic=diag,
                    )
                return PostToolAction(halt=False, status="warning", diagnostic=diag)

            # General hard tool error.
            st.consecutive_hard_errors += 1
            diag = {
                "status": "escalated_error",
                "reason": "consecutive_hard_errors",
                "tool_name": event.tool_name,
                "error_count": st.consecutive_hard_errors,
                "limit": self._config.max_consecutive_hard_errors,
                "error_type": event.error_type or "tool_error",
                "error_excerpt": event.output[:600],
            }
            st.last_diagnostic = diag
            if st.consecutive_hard_errors >= self._config.max_consecutive_hard_errors:
                st.tripped = True
                st.trip_reason = "consecutive_hard_errors"
                return PostToolAction(
                    halt=True,
                    status="escalated_error",
                    reason=(
                        f"Consecutive hard tool errors reached "
                        f"{st.consecutive_hard_errors} "
                        f"(limit={self._config.max_consecutive_hard_errors}) on {event.tool_name}."
                    ),
                    diagnostic=diag,
                )
            return PostToolAction(halt=False, status="warning", diagnostic=diag)

    def record_structured_output_failure(
        self,
        session_id: str,
        *,
        error_detail: str,
        tool_name: str = "StructuredOutput",
    ) -> PostToolAction:
        """Direct helper for structured-output validators outside tool execution."""
        return self.post_tool_call(
            ToolOutcomeEvent(
                session_id=session_id,
                tool_name=tool_name,
                tool_input={},
                output=error_detail,
                is_error=True,
                error_type="schema_validation",
            )
        )

    def record_structured_output_success(self, session_id: str) -> None:
        """Reset structured-output retry count after a valid structured response."""
        with self._lock:
            st = self._state(session_id)
            st.consecutive_schema_retries = 0

    @staticmethod
    def _is_schema_error(event: ToolOutcomeEvent) -> bool:
        if event.tool_name.strip().lower() in STRUCTURED_OUTPUT_TOOLS:
            return True
        if event.error_type.strip().lower() in {
            "schema_validation",
            "structured_output",
            "validation_error",
        }:
            return True
        return bool(_SCHEMA_ERROR_RE.search(event.output or ""))
