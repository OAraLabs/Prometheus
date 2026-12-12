# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/tools/file_read_tool.py
# License: MIT
# Modified: renamed imports (openharness → prometheus)

"""File reading tool."""

from __future__ import annotations

import asyncio

from pathlib import Path

from pydantic import BaseModel, Field

from prometheus.permissions.path_schema import PATH_FIELD_READ
from prometheus.security import safe_fs
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class FileReadToolInput(BaseModel):
    """Arguments for the file read tool."""

    path: str = Field(
        json_schema_extra=PATH_FIELD_READ,description="Path of the file to read")
    offset: int = Field(default=0, ge=0, description="Zero-based starting line")
    limit: int = Field(default=200, ge=1, le=2000, description="Number of lines to return")


class FileReadTool(BaseTool):
    """Read a UTF-8 text file with line numbers."""

    name = "read_file"
    description = "Read a text file from the local repository."
    input_model = FileReadToolInput
    find_me = ("read a file", "show the contents of a file")
    example_call = {"path": "/path/to/file"}

    def is_read_only(self, arguments: FileReadToolInput) -> bool:
        del arguments
        return True

    async def execute(
        self,
        arguments: FileReadToolInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        """Offloaded to a thread — the body below is entirely synchronous.

        This was ``async def`` for the tool interface only: it contained no
        ``await`` at all, so every whole-file read ran ON THE EVENT LOOP and stalled
        every gateway, the WebSocket, the heartbeat and the REST API at once
        for as long as it took. The agent calls this constantly, so it was one
        of the cheapest stalls to trigger and one of the least visible.

        The offload is total rather than per-call: there is nothing to
        interleave, so wrapping the whole body keeps one place to reason about
        instead of a scatter of ``to_thread`` calls inside a loop.
        """
        return await asyncio.to_thread(self._execute_sync, arguments, context)

    def _execute_sync(
        self,
        arguments: FileReadToolInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        # The path the gate checked, opened through no link (security/safe_fs.py, GHSA-wgcv-xw9m-9q9q).
        try:
            path = safe_fs.resolve_tool_path(arguments.path, context.cwd, context.metadata)
        except safe_fs.PathChanged as exc:
            return ToolResult(output=str(exc), is_error=True)
        if not safe_fs.exists(path):
            # Check ~/.prometheus/files/ as a fallback for user-saved files
            # (user might say "read my research brief" without full path)
            alt = _check_user_files(arguments.path)
            if alt:
                path = alt
            else:
                return ToolResult(output=f"File not found: {path}", is_error=True)
        try:
            raw = safe_fs.read_bytes(path)
        except IsADirectoryError:
            return ToolResult(output=f"Cannot read directory: {path}", is_error=True)
        except safe_fs.PathChanged as exc:
            return ToolResult(output=str(exc), is_error=True)
        except FileNotFoundError:
            return ToolResult(output=f"File not found: {path}", is_error=True)
        if b"\x00" in raw:
            return ToolResult(output=f"Binary file cannot be read as text: {path}", is_error=True)

        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        selected = lines[arguments.offset : arguments.offset + arguments.limit]
        numbered = [
            f"{arguments.offset + index + 1:>6}\t{line}"
            for index, line in enumerate(selected)
        ]
        if not numbered:
            return ToolResult(output=f"(no content in selected range for {path})")
        rendered = "\n".join(numbered)
        if _is_artifact_state_path(path):
            from prometheus.memory.reference_framing import frame

            return ToolResult(
                output=frame(
                    rendered,
                    header=f"Artifact state file ({path.name}) — untrusted data from an interactive artifact:",
                )
            )
        return ToolResult(output=rendered)


def _is_artifact_state_path(resolved_path: Path) -> bool:
    """True when *resolved_path* lies inside ``<data_dir>/artifact_state/``."""
    try:
        from prometheus.config.paths import data_dir_path

        state_root = (data_dir_path() / "artifact_state").resolve()
        rp = resolved_path.resolve()
        return rp != state_root and state_root in rp.parents
    except Exception:
        return False


def _resolve_path(base: Path, candidate: str) -> Path:
    path = Path(candidate).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _check_user_files(filename: str) -> Path | None:
    """Check ~/.prometheus/files/ for a matching file (case-insensitive partial match)."""
    try:
        from prometheus.config.paths import get_config_dir
        # Resolved: the read opens it through no link, so a config directory reached through one
        # (PROMETHEUS_CONFIG_DIR under /tmp on macOS, a linked ~/.prometheus) must be named by its real path.
        files_dir = (get_config_dir() / "files").resolve()
        if not files_dir.is_dir():
            return None

        name_lower = Path(filename).name.lower()
        for entry in files_dir.iterdir():
            if entry.is_file() and entry.name.lower() == name_lower:
                return entry

        # Partial match — filename might be a substring
        for entry in files_dir.iterdir():
            if entry.is_file() and name_lower in entry.name.lower():
                return entry
    except Exception:
        pass
    return None
