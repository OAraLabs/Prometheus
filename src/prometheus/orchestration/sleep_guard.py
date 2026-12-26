"""ZeroSleepPollingGuard — block shell sleep-polling loops in pre_tool_call:Bash.

Redirects coordinators away from busy-waiting with ``sleep`` commands toward
native reactive task/event waiting (``await_tasks`` / completion notifications).
Uses shell-aware tokenization so innocent mentions of the word ``sleep`` inside
quoted strings, ``echo`` arguments, or ``grep`` search terms are NOT blocked.
"""

from __future__ import annotations

import re
import shlex
from typing import Any

from prometheus.orchestration.config import ZeroSleepPollingConfig
from prometheus.orchestration.types import ToolCallEvent, ToolGateDecision

BASH_TOOLS = frozenset({"bash", "shell", "run_command", "local_bash"})
_CLAUSE_SEPARATORS = frozenset({";", "&&", "||", "|", "&", "\n", "do", "then", "else"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_INLINE_PY_SLEEP_RE = re.compile(r"\btime\.sleep\s*\(", re.IGNORECASE)
_INLINE_NODE_SLEEP_RE = re.compile(r"\bsetTimeout\s*\(", re.IGNORECASE)


def _extract_command(tool_input: dict[str, Any]) -> str:
    for key in ("command", "cmd", "script"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _tokenize_clauses(command: str) -> list[list[str]]:
    """Split a shell command string into clauses of tokens, honoring quotes."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace_split = True
    used_fallback = False
    try:
        tokens = list(lexer)
    except ValueError:
        # Unbalanced quotes — fall back to simple whitespace splitting.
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
    """Return (executable_basename, args) skipping leading env assignments & wrappers."""
    idx = 0
    while idx < len(clause):
        tok = clause[idx]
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
    """Return a short reason string if *command* invokes a shell sleep poll, else None."""
    if not command or not command.strip():
        return None
    clauses = _tokenize_clauses(command)
    for clause in clauses:
        exe, args = _command_word(clause)
        if exe == "sleep":
            duration = args[0] if args else ""
            return f"shell sleep command detected ('sleep {duration}'.strip())".replace(
                "'.strip()", "'"
            )
        if exe in ("python", "python3", "py") and "-c" in args:
            try:
                code_idx = args.index("-c") + 1
                if code_idx < len(args) and _INLINE_PY_SLEEP_RE.search(args[code_idx]):
                    return "inline Python time.sleep() polling detected"
            except ValueError:
                pass
        if exe in ("node", "bun", "deno") and ("-e" in args or "--eval" in args):
            flag = "-e" if "-e" in args else "--eval"
            code_idx = args.index(flag) + 1
            if code_idx < len(args) and _INLINE_NODE_SLEEP_RE.search(args[code_idx]):
                return "inline JS setTimeout() polling detected"
    return None


class ZeroSleepPollingGuard:
    """Pre-tool guard rejecting shell sleep-polling loops in Bash tool calls."""

    def __init__(self, config: ZeroSleepPollingConfig | None = None) -> None:
        self._config = config or ZeroSleepPollingConfig()

    @property
    def config(self) -> ZeroSleepPollingConfig:
        return self._config

    def pre_tool_call(self, event: ToolCallEvent) -> ToolGateDecision:
        if not self._config.enabled:
            return ToolGateDecision(allowed=True)
        if event.tool_name.strip().lower() not in BASH_TOOLS:
            return ToolGateDecision(allowed=True)

        command = _extract_command(event.tool_input)
        detected = detect_sleep_polling(command)
        if detected is None:
            return ToolGateDecision(allowed=True)

        return ToolGateDecision(
            allowed=False,
            code="ZERO_SLEEP_POLLING",
            reason=(
                f"Blocked shell sleep-polling command ({detected}). "
                "Do not busy-wait with sleep in Bash."
            ),
            hint=(
                "Use reactive task waiting instead: wait for task completion "
                "notifications or invoke await_tasks / task_output on the active task_id."
            ),
            metadata={"command_preview": command[:200], "redirect": "await_tasks"},
        )
