"""Tool for keeping a conversation's to-do list."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

#: Longest item accepted, in characters. A to-do item is a line, not a document.
MAX_ITEM_CHARS = 500
#: A list that reaches this size takes no more items: the file is the model's scratchpad, and a loop that
#: keeps appending must not fill the disk.
MAX_FILE_BYTES = 256 * 1024


class TodoWriteToolInput(BaseModel):
    """Arguments for to-do writes. There is no path: the tool always writes its own file."""

    # A call that names a field this tool does not take (an old `path` argument, say) is refused rather
    # than quietly ignored, so the model learns the list has one fixed home.
    model_config = ConfigDict(extra="forbid")

    item: str = Field(description="The to-do item: one line of text.")
    checked: bool = Field(default=False, description="Mark as already completed.")


def todos_dir() -> Path:
    """Where to-do lists live: ``<config dir>/todos`` (``~/.prometheus/todos`` by default). Creates nothing."""
    from prometheus.config.paths import config_dir_path

    return config_dir_path() / "todos"


def todo_file_for(conversation: str | None) -> Path:
    """The one file *conversation*'s to-do list is kept in.

    The name is derived from the conversation id, never chosen by the caller: the readable part keeps only
    ``[A-Za-z0-9._-]`` (so no separator or ``..`` can survive), and a short hash of the full id keeps two ids
    that clean up to the same text apart.
    """
    raw = conversation or "no-conversation"
    readable = re.sub(r"[^A-Za-z0-9._-]", "_", raw).strip("._")[:64] or "conversation"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return todos_dir() / f"{readable}-{digest}.md"


def item_refusal(item: str) -> str | None:
    """Why *item* cannot be written as one to-do line, or None when it can.

    A line break or a control character would let the text start a new line of its own: the file is a
    checklist, and nothing written through this tool may become anything else. Invisible bidi and zero-width
    characters are refused for the same reason: they make the line read differently from what it holds.
    """
    if not item.strip():
        return "item is empty"
    if len(item) > MAX_ITEM_CHARS:
        return f"item is {len(item)} characters; the limit is {MAX_ITEM_CHARS} (one line)"
    for ch in item:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Zl", "Zp"):
            return (f"item contains a line break or control character (U+{ord(ch):04X}); "
                    f"a to-do item is a single line")
    # The project's one list of characters that hide or reorder text (security/invisible_text.py), so this tool
    # agrees with every other place that refuses them, and allows what they allow (the joiners and marks that
    # Persian and right-to-left text need). A byte-order mark is refused anywhere: an item never starts a file.
    from prometheus.security.invisible_text import describe_invisible, find_invisible

    found = find_invisible(item)
    if found:
        return f"item contains {describe_invisible(found)}"
    if "\ufeff" in item:
        return "item contains a byte-order mark (U+FEFF)"
    return None


class TodoWriteTool(BaseTool):
    """Append an item to this conversation's to-do list."""

    name = "todo_write"
    description = (
        "Append an item to this conversation's to-do list. Prometheus keeps the list in its own folder; "
        "each item is one line."
    )
    input_model = TodoWriteToolInput
    find_me = ("add a TODO item", "append to a checklist")

    async def execute(self, arguments: TodoWriteToolInput, context: ToolExecutionContext) -> ToolResult:
        # FIXED TARGET. This tool used to take a `path` relative to the daemon's working directory and was
        # EXEMPT from the SecurityGate's path check (permissions/tool_paths.PATH_PARAM_EXEMPT) on the theory
        # that the path was a scratchpad name. The working directory is "/" for a launchd daemon and the
        # deployed code folder on a server, so "under the working directory" allowed writing almost anywhere
        # — a shell rc file, a deployed Python module — and the item text could carry newlines, so the write
        # was runnable code. It now takes no path at all: one file per conversation under the config folder,
        # which nothing reads as code, and items are single lines. With no path parameter there is nothing
        # for the gate to rule on, and nothing left to exempt.
        from prometheus.tasks.reengage import conversation_of

        item = arguments.item.strip()
        refusal = item_refusal(item)
        if refusal is not None:
            return ToolResult(output=f"todo_write refused: {refusal}.", is_error=True)

        # Bot owner-state isolation (WP-X.48): in a bot run, confine to-do
        # lists to <bot_workspace>/memory/todos rather than ~/.prometheus/todos.
        from prometheus.engine.tool_context import (
            active_bot_memory_scope,
            is_bot_run_context,
        )

        if is_bot_run_context():
            scope = active_bot_memory_scope()
            bot_todos = (
                scope.safe_path(scope.memory_dir / "todos")
                if scope is not None
                else None
            )
            if bot_todos is None:
                return ToolResult(
                    output=(
                        "todo_write refused: bot run has no validated workspace "
                        "todos directory (fail-closed)."
                    ),
                    is_error=True,
                )
            folder = bot_todos
            target = folder / todo_file_for(conversation_of(context.metadata)).name
        else:
            folder = todos_dir()
            target = todo_file_for(conversation_of(context.metadata))
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            return ToolResult(output=f"todo_write could not create {folder}: {exc.strerror or exc}", is_error=True)
        try:
            # The folder and the file must be what they look like. The folder is opened once, refusing a symlink,
            # and the file is opened relative to that handle, so nothing can swap the folder between a check and
            # the open; the file itself refuses a symlink too.
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            dfd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | nofollow)
        except OSError as exc:
            return ToolResult(output=f"todo_write refused: {folder} is not a plain folder ({exc.strerror or exc}).",
                              is_error=True)
        try:
            fd = os.open(target.name, os.O_WRONLY | os.O_APPEND | os.O_CREAT | nofollow, 0o600, dir_fd=dfd)
        except OSError as exc:
            return ToolResult(output=f"todo_write could not open the to-do list: {exc.strerror or exc}",
                              is_error=True)
        finally:
            os.close(dfd)
        try:
            info = os.fstat(fd)
            # A hard link is a plain file that is ALSO some other file (a shell rc, say): appending here would
            # append there. Only a file with one name is ours.
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return ToolResult(output="todo_write refused: the to-do list is not a plain file of its own.",
                                  is_error=True)
            if info.st_size >= MAX_FILE_BYTES:
                return ToolResult(
                    output=f"todo_write refused: this conversation's to-do list is full ({MAX_FILE_BYTES} bytes).",
                    is_error=True,
                )
            prefix = "- [x]" if arguments.checked else "- [ ]"
            line = f"{prefix} {item}\n"
            data = (("# TODO\n" if info.st_size == 0 else "") + line).encode("utf-8")
            while data:
                data = data[os.write(fd, data):]
        finally:
            os.close(fd)
        return ToolResult(output=f"Added to this conversation's to-do list ({target}): {line.strip()}")
