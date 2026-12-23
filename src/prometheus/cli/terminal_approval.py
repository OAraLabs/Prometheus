"""The owner at their own terminal: who counts as present there, and the y/N question they are asked.

Interactive ``oara`` on a real terminal is a person at the keyboard, like a Beacon or Telegram turn. Its session id
(``cli-<hex>``) names no person, and must not: an id is only a name. So the CLI says it outright, in one place:
:func:`with_owner_at_terminal` sets ``LoopContext.owner_present`` and gives the run an approval prompt.

Everything else keeps the background rules and has nobody to ask: ``--once``, ``--worker``, input or output that is
not a terminal, and an ``oara`` the agent's own confined shell started (it can make itself a pseudo-terminal and type
its own answers).

The prompt is asked only for what the gate sends for approval. A refusal (a denied path, a blocked command) never gets
here, and one yes is for one call: nothing is remembered. Anything but ``y`` or ``yes`` is a no, and so is every way of
not getting an answer: Ctrl+D, Ctrl+C, a closed terminal, an error.

The terminal is shared with text the model chose, so the question does not trust it:

* Every row is wrapped here, at the window's width, and a row that carries on starts with ``  | ``. Nothing in a call or
  a reason can start a row of its own, however it is padded. A question taller than the window is shown a page at a time.
* Model text, tool output and log lines lose their control characters before they are printed (:func:`printable`), and
  each question first undoes the ones that could hide part of it (:data:`RESET`). Log lines wait while one is open.
* A shell the model starts from here gets no keyboard (``engine.tool_context.child_stdin``) and no controlling terminal,
  so it can neither type an answer nor read one.

What that does not cover: a process running as the owner can open the terminal's device by name and draw on it, read
from it, or change the window size this reads. It cannot type an answer. Only the shell floor could stop it. And an MCP
server the owner configured writes its own stderr straight to the terminal, a question open or not.

Source: novel code for Prometheus, 2026-12-22.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import re
import select
import signal
import sys
import threading
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from prometheus.engine.agent_loop import LoopContext

log = logging.getLogger(__name__)

#: Longest value shown for an argument that is not the command or the path. Those two are shown whole.
MAX_OTHER_VALUE_CHARS = 2000
#: Longest block of such arguments. The command and the path come after it, next to the question.
MAX_OTHER_TOTAL_CHARS = 6000

#: Written before each question. Side and top margins off (between a save and a restore, because that moves the cursor),
#: overwriting rather than inserting, plain ink, wrapping on, ordinary letters.
RESET = "\x1b7\x1b[?69l\x1b[r\x1b8\x1b[4l\x1b[0m\x1b[?7h\x1b(B\x0f"
#: Starts every row that carries on from the one above.
GUTTER = "  | "

_POLL_SECONDS = 0.05
#: A terminal hands over one line at a time; an answer longer than this is not a yes.
_MAX_ANSWER_BYTES = 1024
_DEFAULT_WINDOW = (80, 24)
_SMALLEST_WINDOW = (20, 6)
#: Longer runs of spaces are counted, not drawn: drawn, they are how a value pretends to be an empty screen.
_SPACES = re.compile(r" {9,}")
_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def printable(text: str) -> str:
    """*text* without its terminal sequences and control characters (line breaks and tabs stay)."""
    return _CONTROL.sub("", text)


class ConsoleLog(logging.Filter):
    """A log handler that writes on the owner's terminal: its lines are made :func:`printable`, a line break in one is
    marked with :data:`GUTTER`, and they wait while a question is open."""

    def __init__(self, handler: logging.Handler) -> None:
        super().__init__()
        self._handler = handler
        self._waiting: list[logging.LogRecord] | None = None
        self._lock = threading.Lock()  # records come from any thread
        inner = handler.formatter or logging.Formatter()

        class Printable(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                return printable(inner.format(record)).replace("\n", "\n" + GUTTER)

        handler.setFormatter(Printable())
        handler.addFilter(self)

    def filter(self, record: logging.LogRecord) -> bool:
        with self._lock:
            if self._waiting is None:
                return True
            self._waiting.append(record)
            return False

    @contextmanager
    def held(self) -> Iterator[None]:
        with self._lock:
            self._waiting = []
        try:
            yield
        finally:
            with self._lock:
                waiting, self._waiting = self._waiting, None
            for record in waiting or ():
                self._handler.handle(record)


def _console_logs() -> list[ConsoleLog]:
    """The root logger's handlers that write on a terminal (not the log file), each wrapped once."""
    found = []
    for handler in logging.getLogger().handlers:
        try:
            if not (isinstance(handler, logging.StreamHandler) and os.isatty(handler.stream.fileno())):
                continue
        except (AttributeError, OSError, ValueError):
            continue
        known = next((f for f in handler.filters if isinstance(f, ConsoleLog)), None)
        found.append(known or ConsoleLog(handler))
    return found


def owner_at_terminal(stdin: TextIO | None = None, stdout: TextIO | None = None) -> bool:
    """Is a person at this process's terminal? Both ends must be one, and anything that cannot be read is a no."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    try:
        import termios  # noqa: F401 - the prompt needs it to drop what was typed before the question

        if not (os.isatty(stdin.fileno()) and os.isatty(stdout.fileno())):
            return False
        from prometheus.permissions.confinement import this_process_is_floored

        return not this_process_is_floored()
    except Exception:  # noqa: BLE001 - no terminal to speak of (closed, replaced, or not a POSIX one)
        return False


def with_owner_at_terminal(context: LoopContext) -> LoopContext:
    """The context for INTERACTIVE chat: the owner's when they are at the terminal, else *context* unchanged."""
    if not owner_at_terminal():
        return context
    from prometheus.engine.tool_context import OWNER_TERMINAL

    OWNER_TERMINAL.set(True)  # for the rest of this chat: the shells it starts are not handed the keyboard
    return replace(
        context,
        owner_present=True,
        permission_prompt=terminal_prompt(cwd=context.cwd, gate=context.permission_checker, logs=_console_logs()),
    )


def terminal_prompt(
    *,
    cwd: str | os.PathLike[str],
    gate: Any = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    logs: Sequence[ConsoleLog] = (),
) -> Callable[..., Awaitable[bool]]:
    """The loop's ``permission_prompt`` for a terminal. *gate*: where the answer is audited, as the queue does. *logs*:
    held while a question is open."""
    in_fd = (sys.stdin if stdin is None else stdin).fileno()
    out = sys.stdout if stdout is None else stdout
    one_at_a_time = asyncio.Lock()  # read-only calls run together, and two questions must not share one answer

    async def ask(tool_name: str, reason: str, *, arguments: dict[str, Any] | None = None) -> bool:
        async with one_at_a_time:
            try:
                columns, height = _window(out)
                rows, refusal = question(tool_name, reason, arguments, cwd=cwd, columns=columns)
                if refusal:
                    _write(out, "\n".join([RESET, *rows, f"Refused: {refusal}", ""]))
                    approved = False
                else:
                    with _interrupts() as interrupted, ExitStack() as quiet:
                        for console in logs:
                            quiet.enter_context(console.held())
                        approved = await _show_and_ask(in_fd, out, rows, height, interrupted)
                    if not approved:
                        _write(out, "Not allowed.\n")
            except asyncio.CancelledError:
                _audit(gate, tool_name, arguments, approved=False)
                raise
            except Exception:  # noqa: BLE001 - a question that could not be asked was not answered yes
                log.warning("approval for %s could not be asked at the terminal; refusing", tool_name, exc_info=True)
                approved = False
            _audit(gate, tool_name, arguments, approved=approved)
            return approved

    return ask


def question(
    tool_name: str, reason: str, arguments: dict[str, Any] | None, *, cwd: str | os.PathLike[str],
    columns: int = _DEFAULT_WINDOW[0],
) -> tuple[list[str], str | None]:
    """The rows shown before the y/N, and why the call is refused unasked (None = ask).

    Everything goes through the approval cards' own view (permissions/argument_view.py): credentials masked, every
    control or invisible character written out, one line per value. Each line is then cut into rows that fit *columns*
    (:func:`_rows`). The command and the path are shown whole, last, next to the question.
    """
    lines, refusal = _lines(tool_name, reason, arguments or {}, cwd)
    return [row for line in lines for row in _rows(line, columns)], refusal


def _lines(
    tool_name: str, reason: str, arguments: dict[str, Any], cwd: str | os.PathLike[str],
) -> tuple[list[str], str | None]:
    from prometheus.permissions.argument_view import (
        MAX_ARGUMENTS,
        PATH_ARGUMENT_NAMES,
        format_arguments,
        redact_arguments,
        render_arguments,
    )

    lines = [f"Approval needed: {_line(tool_name)}", *_reason_lines(reason, arguments.get("command"))]
    if len(arguments) > MAX_ARGUMENTS:
        return lines, f"{len(arguments)} arguments are too many to show."
    whole = {k: os.fspath(v) for k, v in arguments.items()
             if isinstance(v, (str, os.PathLike)) and (k == "command" or k in PATH_ARGUMENT_NAMES)}
    lines += format_arguments(redact_arguments({k: v for k, v in arguments.items() if k not in whole},
                                               max_value=MAX_OTHER_VALUE_CHARS, max_total=MAX_OTHER_TOTAL_CHARS))
    for key, value in whole.items():
        shown = render_arguments({key: value}, max_value=sys.maxsize, max_total=sys.maxsize)
        if shown.left_out:  # past the size the view will redact in one piece
            return lines, f"the {key} is too long to show in full."
        lines += format_arguments(shown.view)
        if key != "command" and not tool_name.startswith("mcp__"):
            try:
                real = os.path.realpath(os.path.join(os.fspath(cwd), os.path.expanduser(value)))
            except ValueError:  # a NUL byte: no such file can exist
                return lines, f"the {key} is not a possible file name."
            if real != value:
                lines.append(f"    which is: {_line(real)}")
    return lines, None


def _rows(line: str, columns: int) -> list[str]:
    """*line* cut into rows narrower than the window, so the terminal never wraps one itself. Each row after the first
    starts with :data:`GUTTER`. Anything but plain ASCII counts as two columns: at worst a row ends early."""
    line = _SPACES.sub(lambda run: f"⟨{len(run.group())} spaces⟩", line)
    rows, row, width = [], "", 0
    for ch in line:
        wide = 1 if ch.isascii() else 2
        if width + wide > columns - 1:
            rows.append(row)
            row, width = GUTTER, len(GUTTER)
        row += ch
        width += wide
    return [*rows, row]


def _window(out: TextIO) -> tuple[int, int]:
    """(columns, rows) of the terminal; the usual 80x24 when it will not say."""
    try:
        columns, height = os.get_terminal_size(out.fileno())
    except (OSError, ValueError):
        columns, height = 0, 0
    return (max(columns, _SMALLEST_WINDOW[0]) if columns else _DEFAULT_WINDOW[0],
            max(height, _SMALLEST_WINDOW[1]) if height else _DEFAULT_WINDOW[1])


async def _show_and_ask(fd: int, out: TextIO, rows: list[str], height: int, interrupted: list[bool]) -> bool:
    """Show *rows* a window at a time, then ask. The y/N comes only after the last row; stopping before it is a no."""
    page = height - 2  # the row the cursor was on, and the question's own
    _write(out, RESET + "\n")
    while len(rows) > page:
        shown, rows = rows[:page], rows[page:]
        _write(out, "\n".join([*shown, f"-- {len(rows)} more rows: Enter shows them, n is No -- "]))
        if await _read_line(fd, interrupted) != "":
            return False
    _write(out, "\n".join([*rows, "Allow this once? [y/N] "]))
    return (await _read_line(fd, interrupted) or "").lower() in ("y", "yes")


def _line(text: str) -> str:
    """Any text (a reason, a tool name, a path) as the one visible, masked line an argument would be."""
    from prometheus.permissions.argument_view import redact_arguments

    view = redact_arguments({"text": text}, max_value=sys.maxsize, max_total=sys.maxsize) or {}
    return view.get("text", "")


def _reason_lines(reason: str, command: Any) -> list[str]:
    from prometheus.permissions.exfiltration import SENSITIVE_UPLOAD_PREFIX

    if not reason:
        return []
    if isinstance(command, str) and command:
        reason = reason.replace(repr(command), "(below)")  # the gate quotes it; it is shown whole below, once
    # Only the sensitive-upload reason is written in lines (its destination, its warning). In any other, a line break
    # came from a path or an argument, and stays visible as one.
    parts = reason.split("\n") if reason.startswith(SENSITIVE_UPLOAD_PREFIX) else [reason]
    return [f"  why: {_line(part)}" for part in parts]


def _write(out: TextIO, text: str) -> None:
    encoding = getattr(out, "encoding", None) or "utf-8"
    out.write(text.encode(encoding, "backslashreplace").decode(encoding))
    out.flush()


@contextmanager
def _interrupts() -> Iterator[list[bool]]:
    """While the question is open, Ctrl+C answers it (the list becomes non-empty) instead of ending the chat.

    asyncio's own handler would cancel the whole turn. It is put back on the way out, so the next Ctrl+C does.
    """
    pressed: list[bool] = []
    try:
        before = signal.signal(signal.SIGINT, lambda *_: pressed.append(True))
    except ValueError:  # not the main thread: Ctrl+C keeps whatever meaning it has there
        yield pressed
        return
    try:
        yield pressed
    finally:
        signal.signal(signal.SIGINT, before if before is not None else signal.default_int_handler)


def _readable(fd: int) -> bool:
    """Is there something to read on *fd* now? ``select()`` takes no descriptor past 1023. The keyboard is 0, so only a
    process holding very many files, with its terminal opened late (a long test run), needs ``poll()`` here."""
    try:
        return bool(select.select([fd], [], [], 0)[0])
    except ValueError:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        for _fd, event in poller.poll(0):
            if event & select.POLLNVAL:  # not one poll() can watch: reading it could wait for ever
                raise OSError(errno.EBADF, os.strerror(errno.EBADF)) from None
            return True
        return False


async def _read_line(fd: int, interrupted: list[bool]) -> str | None:
    """One line from the terminal, trimmed; None when there was no answer. What was typed (or pasted) before the question is thrown away: it was not an
    answer to it. Polled, not read in a thread, so the wait can always be ended and nothing is left to eat a line."""
    import termios

    termios.tcflush(fd, termios.TCIFLUSH)
    typed = b""
    while len(typed) <= _MAX_ANSWER_BYTES and not interrupted:
        if not _readable(fd):
            await asyncio.sleep(_POLL_SECONDS)
            continue
        chunk = os.read(fd, _MAX_ANSWER_BYTES)
        if not chunk:  # Ctrl+D, or the terminal is gone
            return None
        typed += chunk
        if b"\n" in typed or b"\r" in typed:
            line = re.split(rb"[\r\n]", typed, maxsplit=1)[0]
            return None if interrupted else line.decode("utf-8", "replace").strip()
    return None


def _audit(gate: Any, tool_name: str, arguments: dict[str, Any] | None, *, approved: bool) -> None:
    """The resolution row the approval queue writes for its own answers, with the terminal as the approver."""
    audit = getattr(gate, "_audit", None)
    if audit is None:
        return
    from prometheus.permissions.approver import terminal
    from prometheus.permissions.audit import AuditDecision

    decision = AuditDecision.CONFIRM_APPROVED if approved else AuditDecision.CONFIRM_REJECTED
    args = arguments or {}
    target = args.get("command") or args.get("file_path") or args.get("path")
    try:
        audit.log(
            tool_name=tool_name, decision=decision, trust_level=gate._mode_trust_level(),
            reason=f"{decision.value}: scope=once, grant=none",
            tool_input=str(target) if target else None, user_id=terminal().label,
        )
    except Exception:  # noqa: BLE001 - the record must not change the answer
        log.debug("approval audit write failed", exc_info=True)
