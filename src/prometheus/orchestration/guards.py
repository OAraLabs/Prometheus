"""Per-run advisory tool guards (hint-only, never blocking, freed when the run ends).

Two lightweight guards scoped strictly to a single ``run_loop`` invocation via
``run_key`` (minted at run start and discarded in ``run_loop``'s ``finally``):

1. **Repeated error-loop hint**: tracks consecutive failures of the same tool
   returning the same normalized error ``(tool_name, normalized_error)`` within
   a run. Never locks or blocks any tool. On the 2nd consecutive matching
   failure (before ``AgentLoop``'s own 3-strike breaker halts the turn), appends
   one short hint so the model can change approach on its next step. Resets on
   any successful tool call, on any different tool/error, and at every new turn.
2. **Read-before-edit hint**: only when an ``edit_file`` / ``write_file`` on an
   existing unread regular file **fails** (``is_error=True``), appends a short
   hint suggesting ``read_file`` first. Never nags after a successful edit.

Both guards run strictly AFTER Prometheus's permission check approves the call.
"""

from __future__ import annotations

import os
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from prometheus.orchestration.config import ErrorLoopConfig, ReadBeforeEditConfig
from prometheus.orchestration.types import ToolHint

READ_TOOLS = frozenset({"read_file", "file_read", "read", "view_file"})
EDIT_TOOLS = frozenset({"edit_file", "file_edit", "edit", "write_file", "file_write", "write"})

#: Safety ceiling on tracked live runs in case an external caller forgets end_run().
MAX_LIVE_RUNS = 128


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


def _canonical_key(raw_path: str, cwd: str = "") -> str:
    norm = _normalize_path(raw_path, cwd)
    try:
        return os.path.realpath(str(norm))
    except (OSError, RuntimeError):
        return str(norm)


def _normalize_error_signature(output: str) -> str:
    collapsed = " ".join((output or "").strip().split())
    return collapsed[:300]


@dataclass(frozen=True)
class PreExecuteNote:
    """Pre-execution observation passed into observe_after_execute (never blocks)."""

    unread_existing_edit_path: str | None = None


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
    ) -> None:
        self._error_loop = error_loop or ErrorLoopConfig()
        self._read_before_edit = read_before_edit or ReadBeforeEditConfig()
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
    ) -> PreExecuteNote:
        """Record whether an edit targets an existing unread regular file (never blocks)."""
        unread_edit_path: str | None = None
        tool_lower = tool_name.strip().lower()

        if self._read_before_edit.enabled and tool_lower in EDIT_TOOLS:
            input_path = _extract_file_path(tool_input)
            raw_path = input_path or decided_path
            if raw_path:
                candidate = _normalize_path(raw_path, cwd)
                exists_regular = False
                try:
                    # lstat the un-resolved input path so symlinks are detected even when
                    # decided_path has already been canonicalized by the permission gate.
                    st = os.lstat(candidate)
                    exists_regular = stat.S_ISREG(st.st_mode)
                except OSError:
                    exists_regular = False
                if exists_regular:
                    key = _canonical_key(decided_path or raw_path, cwd)
                    with self._lock:
                        st_run = self._state(run_key)
                        if key not in st_run.read_files:
                            unread_edit_path = raw_path

        return PreExecuteNote(unread_existing_edit_path=unread_edit_path)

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
        pre_note: PreExecuteNote | None = None,
    ) -> list[ToolHint]:
        """Update run-scoped state after execution and collect advisory hints."""
        hints: list[ToolHint] = []
        tool_lower = tool_name.strip().lower()

        with self._lock:
            st = self._state(run_key)

            if not is_error:
                st.last_failure_sig = None
                st.consecutive_same_failures = 0
                if tool_lower in READ_TOOLS or tool_lower in EDIT_TOOLS:
                    raw_path = decided_path or _extract_file_path(tool_input)
                    if raw_path:
                        st.read_files.add(_canonical_key(raw_path, cwd))
                return hints

            # Read-before-edit hint: only when an edit of an unread existing file FAILED.
            if (
                self._read_before_edit.enabled
                and pre_note is not None
                and pre_note.unread_existing_edit_path
            ):
                hints.append(
                    ToolHint(
                        code="read_before_edit",
                        message=(
                            f"[hint] Editing '{pre_note.unread_existing_edit_path}' failed without "
                            "reading it first in this run; call read_file to inspect the file before retrying."
                        ),
                    )
                )

            if self._error_loop.enabled:
                sig = (tool_lower, _normalize_error_signature(output))
                if sig == st.last_failure_sig:
                    st.consecutive_same_failures += 1
                else:
                    st.last_failure_sig = sig
                    st.consecutive_same_failures = 1

                if st.consecutive_same_failures >= self._error_loop.repeat_threshold:
                    count = st.consecutive_same_failures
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
