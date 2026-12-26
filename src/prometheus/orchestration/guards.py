"""Per-run advisory tool guards (hint-only, never blocking, freed when the run ends).

Three lightweight guards scoped strictly to a single ``run_loop`` invocation via
``run_key`` (minted at run start and discarded in ``run_loop``'s ``finally``):

1. **Repeated identical error-loop hint**: tracks consecutive failures of the
   same tool returning the same normalized error ``(tool_name, normalized_error)``
   within a run (complementing ``AgentLoop``'s exact-args repeat guard). Never
   locks or blocks any tool. On the 3rd consecutive matching failure, appends
   one short hint to the tool result. Resets on any successful tool call, on any
   different tool/error, and automatically at every new user turn.
2. **Read-before-edit hint**: if ``edit_file`` / ``write_file`` targets an
   existing regular file not yet read during the current run, appends a short
   advisory hint after execution without blocking.
3. **Sleep-polling hint**: if ``bash`` invokes a shell ``sleep`` polling loop,
   appends a short advisory hint after execution without blocking.

All guards run AFTER Prometheus's permission check has already approved the call.
"""

from __future__ import annotations

import os
import re
import shlex
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from prometheus.orchestration.config import (
    ErrorLoopConfig,
    ReadBeforeEditConfig,
    SleepPollingConfig,
)
from prometheus.orchestration.types import ToolHint

READ_TOOLS = frozenset({"read_file", "file_read", "read", "view_file"})
EDIT_TOOLS = frozenset({"edit_file", "file_edit", "edit", "write_file", "file_write", "write"})
BASH_TOOLS = frozenset({"bash", "shell", "run_command", "local_bash"})

#: Safety ceiling on tracked live runs in case an external caller forgets end_run().
MAX_LIVE_RUNS = 128

_CLAUSE_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "\n"})
_LEADING_CONTROL_KEYWORDS = frozenset({"do", "then", "else", "elif", "while", "until", "if"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_INLINE_PY_SLEEP_RE = re.compile(r"\btime\.sleep\s*\(", re.IGNORECASE)
_INLINE_NODE_SLEEP_RE = re.compile(r"\bsetTimeout\s*\(", re.IGNORECASE)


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


def _normalize_error_signature(output: str) -> str:
    collapsed = " ".join((output or "").strip().split())
    return collapsed[:300]


def _tokenize_clauses(command: str) -> list[list[str]]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace_split = True
    used_fallback = False
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
        used_fallback = True

    clauses: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok in _CLAUSE_SEPARATORS:
            if current:
                clauses.append(current)
                current = []
            continue
        if used_fallback and any(sep in tok for sep in (";", "&&", "||")):
            for piece in re.split(r"(?:&&|\|\||;)", tok):
                p = piece.strip()
                if p:
                    current.append(p)
                if current:
                    clauses.append(current)
                    current = []
            continue
        current.append(tok)
    if current:
        clauses.append(current)
    return clauses


def _command_word(clause: list[str]) -> tuple[str, list[str]]:
    idx = 0
    while idx < len(clause):
        tok = clause[idx]
        if tok in _LEADING_CONTROL_KEYWORDS:
            idx += 1
            continue
        if _ENV_ASSIGN_RE.match(tok):
            idx += 1
            continue
        if tok in ("env", "command", "builtin", "nohup", "time"):
            idx += 1
            continue
        if tok == "timeout" and idx + 1 < len(clause):
            idx += 2
            continue
        break
    if idx >= len(clause):
        return "", []
    exe = clause[idx].rsplit("/", 1)[-1].lower()
    return exe, clause[idx + 1 :]


def detect_sleep_polling(command: str) -> str | None:
    """Return a short label if *command* invokes shell sleep polling, else None."""
    if not command or not command.strip():
        return None
    for clause in _tokenize_clauses(command):
        exe, args = _command_word(clause)
        if exe == "sleep":
            dur = args[0] if args else ""
            return f"sleep {dur}".strip()
        if exe in ("python", "python3", "py") and "-c" in args:
            try:
                code_idx = args.index("-c") + 1
                if code_idx < len(args) and _INLINE_PY_SLEEP_RE.search(args[code_idx]):
                    return "python time.sleep()"
            except ValueError:
                pass
        if exe in ("node", "bun", "deno") and ("-e" in args or "--eval" in args):
            flag = "-e" if "-e" in args else "--eval"
            code_idx = args.index(flag) + 1
            if code_idx < len(args) and _INLINE_NODE_SLEEP_RE.search(args[code_idx]):
                return "js setTimeout()"
    return None


@dataclass
class _RunState:
    read_files: set[str] = field(default_factory=set)
    last_failure_sig: tuple[str, str] | None = None
    consecutive_same_failures: int = 0


class RunGuards:
    """Run-scoped, hint-only guards (never blocks tools; freed on ``end_run``)."""

    def __init__(
        self,
        *,
        error_loop: ErrorLoopConfig | None = None,
        read_before_edit: ReadBeforeEditConfig | None = None,
        sleep_polling: SleepPollingConfig | None = None,
    ) -> None:
        self._error_loop = error_loop or ErrorLoopConfig()
        self._read_before_edit = read_before_edit or ReadBeforeEditConfig()
        self._sleep_polling = sleep_polling or SleepPollingConfig()
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, _RunState] = OrderedDict()

    def new_run_key(self) -> str:
        """Mint a fresh run-scoped key (one per ``run_loop`` invocation)."""
        key = f"run_{uuid4().hex}"
        with self._lock:
            self._runs[key] = _RunState()
            while len(self._runs) > MAX_LIVE_RUNS:
                self._runs.popitem(last=False)
        return key

    def end_run(self, run_key: str) -> None:
        """Free all state for *run_key* when the run exits."""
        with self._lock:
            self._runs.pop(run_key, None)

    def live_run_count(self) -> int:
        with self._lock:
            return len(self._runs)

    def _state(self, run_key: str) -> _RunState:
        st = self._runs.get(run_key)
        if st is None:
            st = _RunState()
            self._runs[run_key] = st
            while len(self._runs) > MAX_LIVE_RUNS:
                self._runs.popitem(last=False)
        else:
            self._runs.move_to_end(run_key)
        return st

    def inspect_before_execute(
        self,
        run_key: str,
        *,
        tool_name: str,
        tool_input: dict[str, Any],
        cwd: str = "",
        decided_path: str | None = None,
    ) -> list[ToolHint]:
        """Collect pre-execution advisory hints (called AFTER permission_checker approves).

        Never blocks execution and never reads file contents.
        """
        hints: list[ToolHint] = []
        tool_lower = tool_name.strip().lower()

        if self._read_before_edit.enabled and tool_lower in EDIT_TOOLS:
            raw_path = decided_path or _extract_file_path(tool_input)
            if raw_path:
                resolved = _normalize_path(raw_path, cwd)
                key = str(resolved)
                # Use lstat/is_file check without following links outside workspace.
                exists_regular = False
                try:
                    exists_regular = resolved.exists() and not resolved.is_symlink() and resolved.is_file()
                except OSError:
                    exists_regular = False
                if exists_regular:
                    with self._lock:
                        st = self._state(run_key)
                        unread = key not in st.read_files
                    if unread:
                        hints.append(
                            ToolHint(
                                code="read_before_edit",
                                message=(
                                    f"[hint] Consider calling read_file on '{raw_path}' "
                                    "before modifying existing files in this run."
                                ),
                            )
                        )

        if self._sleep_polling.enabled and tool_lower in BASH_TOOLS:
            cmd = ""
            for k in ("command", "cmd", "script"):
                v = tool_input.get(k)
                if isinstance(v, str) and v.strip():
                    cmd = v
                    break
            detected = detect_sleep_polling(cmd)
            if detected is not None:
                hints.append(
                    ToolHint(
                        code="sleep_polling",
                        message=(
                            f"[hint] Detected shell sleep polling ({detected}); "
                            "prefer waiting on task notifications or task_output instead of sleep loops."
                        ),
                    )
                )

        return hints

    def observe_after_execute(
        self,
        run_key: str,
        *,
        tool_name: str,
        tool_input: dict[str, Any],
        output: str,
        is_error: bool,
        cwd: str = "",
        decided_path: str | None = None,
    ) -> list[ToolHint]:
        """Update run-scoped state after execution and emit a hint on repeated identical errors."""
        hints: list[ToolHint] = []
        tool_lower = tool_name.strip().lower()

        with self._lock:
            st = self._state(run_key)

            if not is_error:
                # Any successful tool call resets the repeated-failure streak.
                st.last_failure_sig = None
                st.consecutive_same_failures = 0
                if tool_lower in READ_TOOLS or tool_lower in EDIT_TOOLS:
                    raw_path = decided_path or _extract_file_path(tool_input)
                    if raw_path:
                        st.read_files.add(str(_normalize_path(raw_path, cwd)))
                return hints

            if self._error_loop.enabled:
                # Key on (tool_name, normalized_error) so it complements AgentLoop's
                # exact-args repeat guard and catches tweaked retries hitting the same error.
                sig = (tool_lower, _normalize_error_signature(output))
                if sig == st.last_failure_sig:
                    st.consecutive_same_failures += 1
                else:
                    st.last_failure_sig = sig
                    st.consecutive_same_failures = 1

                if st.consecutive_same_failures >= self._error_loop.repeat_threshold:
                    count = st.consecutive_same_failures
                    # Reset streak after emitting one hint so we don't spam on every subsequent call,
                    # and never lock or block any tool.
                    st.last_failure_sig = None
                    st.consecutive_same_failures = 0
                    hints.append(
                        ToolHint(
                            code="repeated_error_loop",
                            message=(
                                f"[hint] '{tool_name}' failed {count} times in a row with the same "
                                "error. Change your approach or inspect the target before retrying."
                            ),
                        )
                    )

        return hints
