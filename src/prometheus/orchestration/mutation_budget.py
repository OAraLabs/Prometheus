"""FileMutationBudgetGuard — stop edit thrashing by requiring verification after N edits.

Tracks per-session edits per file since the last passing verification run:
- When a file reaches ``max_same_file_edits_without_verify`` (default 4),
  further edits to that file are paused until the agent runs a verification
  command (matching the brief's registered ``verification_cmd`` or standard test
  / lint runners) AND ``git diff --stat`` (when ``require_git_diff_stat=True``).
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.orchestration.config import FileMutationBudgetConfig
from prometheus.orchestration.types import (
    PostToolAction,
    ToolCallEvent,
    ToolGateDecision,
    ToolOutcomeEvent,
)

EDIT_TOOLS = frozenset({"edit_file", "file_edit", "edit", "write_file", "file_write", "write"})
BASH_TOOLS = frozenset({"bash", "shell", "run_command", "local_bash"})

_VERIFY_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|ruff|mypy|flake8|npm\s+test|pnpm\s+test|"
    r"yarn\s+test|vitest|jest|cargo\s+test|go\s+test|make\s+test|tox)\b",
    re.IGNORECASE,
)
_GIT_DIFF_STAT_RE = re.compile(r"\bgit\s+diff\b[^\n]*--stat\b", re.IGNORECASE)


def _extract_file_path(tool_input: dict[str, Any]) -> str | None:
    for key in ("path", "file_path", "filepath", "target_path", "filename"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _normalize_path(raw_path: str, cwd: str = "") -> str:
    p = Path(raw_path).expanduser()
    if not p.is_absolute() and cwd:
        p = Path(cwd) / p
    return os.path.normpath(str(p))


def _extract_command(tool_input: dict[str, Any]) -> str:
    for key in ("command", "cmd", "script"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


@dataclass
class _BudgetState:
    edits_since_verify: dict[str, int] = field(default_factory=dict)
    paused_files: set[str] = field(default_factory=set)
    verification_cmd: str = ""
    saw_verify_pass: bool = False
    saw_diff_stat: bool = False


class FileMutationBudgetGuard:
    """Pause repeated edits to the same file until verification + git diff --stat pass."""

    def __init__(self, config: FileMutationBudgetConfig | None = None) -> None:
        self._config = config or FileMutationBudgetConfig()
        self._lock = threading.Lock()
        self._sessions: dict[str, _BudgetState] = {}

    @property
    def config(self) -> FileMutationBudgetConfig:
        return self._config

    def _state(self, session_id: str) -> _BudgetState:
        key = session_id or "__default__"
        st = self._sessions.get(key)
        if st is None:
            st = _BudgetState()
            self._sessions[key] = st
        return st

    def set_verification_cmd(self, session_id: str, verification_cmd: str) -> None:
        """Bind a brief's explicit verification command to *session_id*."""
        with self._lock:
            self._state(session_id).verification_cmd = verification_cmd.strip()

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id or "__default__", None)

    def edit_count(self, session_id: str, raw_path: str, *, cwd: str = "") -> int:
        norm = _normalize_path(raw_path, cwd)
        with self._lock:
            st = self._sessions.get(session_id or "__default__")
            return st.edits_since_verify.get(norm, 0) if st else 0

    def pre_tool_call(self, event: ToolCallEvent) -> ToolGateDecision:
        """Block edits to a paused file until verification requirements are satisfied."""
        if not self._config.enabled:
            return ToolGateDecision(allowed=True)
        if event.tool_name.strip().lower() not in EDIT_TOOLS:
            return ToolGateDecision(allowed=True)
        raw_path = _extract_file_path(event.tool_input)
        if not raw_path:
            return ToolGateDecision(allowed=True)
        norm = _normalize_path(raw_path, event.cwd)

        with self._lock:
            st = self._state(event.session_id)
            if norm in st.paused_files:
                need_parts: list[str] = []
                if not st.saw_verify_pass:
                    need_parts.append(
                        f"verification command ({st.verification_cmd or 'e.g. pytest'})"
                    )
                if self._config.require_git_diff_stat and not st.saw_diff_stat:
                    need_parts.append("git diff --stat")
                requirement = " and ".join(need_parts) or "verification"
                return ToolGateDecision(
                    allowed=False,
                    code="MUTATION_BUDGET_EXCEEDED",
                    reason=(
                        f"File '{raw_path}' reached {st.edits_since_verify.get(norm, 0)} edits "
                        f"(limit={self._config.max_same_file_edits_without_verify}) without verification."
                    ),
                    hint=f"Run {requirement} before making further edits to '{raw_path}'.",
                    metadata={
                        "path": norm,
                        "edits": st.edits_since_verify.get(norm, 0),
                        "limit": self._config.max_same_file_edits_without_verify,
                        "needs_verify": not st.saw_verify_pass,
                        "needs_diff_stat": self._config.require_git_diff_stat and not st.saw_diff_stat,
                    },
                )
        return ToolGateDecision(allowed=True)

    def post_tool_call(self, event: ToolOutcomeEvent) -> PostToolAction:
        """Count successful file mutations and reset budgets after verification commands."""
        if not self._config.enabled or event.is_error:
            return PostToolAction(halt=False, status="ok")

        tool_lower = event.tool_name.strip().lower()

        with self._lock:
            st = self._state(event.session_id)

            if tool_lower in EDIT_TOOLS:
                raw_path = _extract_file_path(event.tool_input)
                if not raw_path:
                    return PostToolAction(halt=False, status="ok")
                norm = _normalize_path(raw_path, event.cwd)
                count = st.edits_since_verify.get(norm, 0) + 1
                st.edits_since_verify[norm] = count
                if count >= self._config.max_same_file_edits_without_verify:
                    st.paused_files.add(norm)
                    st.saw_verify_pass = False
                    st.saw_diff_stat = False
                    cmd_hint = st.verification_cmd or "your verification command"
                    diff_hint = " and `git diff --stat`" if self._config.require_git_diff_stat else ""
                    return PostToolAction(
                        halt=False,
                        status="budget_paused",
                        reason=(
                            f"Mutation budget reached ({count}/{self._config.max_same_file_edits_without_verify}) "
                            f"for '{raw_path}'."
                        ),
                        injected_note=(
                            f"[MUTATION_BUDGET_PAUSE] '{raw_path}' has been edited {count} times "
                            f"without verification. Run {cmd_hint}{diff_hint} before editing it again."
                        ),
                        diagnostic={"path": norm, "edits": count},
                    )
                return PostToolAction(halt=False, status="ok")

            if tool_lower in BASH_TOOLS:
                cmd = _extract_command(event.tool_input)
                if not cmd:
                    return PostToolAction(halt=False, status="ok")
                is_verify = bool(_VERIFY_CMD_RE.search(cmd)) or (
                    bool(st.verification_cmd) and st.verification_cmd in cmd
                )
                is_diff_stat = bool(_GIT_DIFF_STAT_RE.search(cmd))
                if is_verify:
                    st.saw_verify_pass = True
                if is_diff_stat:
                    st.saw_diff_stat = True

                diff_ok = (not self._config.require_git_diff_stat) or st.saw_diff_stat
                if st.saw_verify_pass and diff_ok:
                    st.edits_since_verify.clear()
                    st.paused_files.clear()
                    st.saw_verify_pass = False
                    st.saw_diff_stat = False

        return PostToolAction(halt=False, status="ok")
