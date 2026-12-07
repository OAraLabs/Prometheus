# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/tools/glob_tool.py
# License: MIT
# Modified: renamed imports (openharness → prometheus)

"""Filesystem globbing tool."""

from __future__ import annotations

import asyncio

from pathlib import Path

from pydantic import BaseModel, Field

from prometheus.permissions.path_schema import DIR_FIELD_READ
from prometheus.tools.denied_prune import (
    is_denied,
    resolve_denied,
    withheld_note,
)
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult
from prometheus.tools import tree_walk
# The one owner of absolute-glob splitting (#134) — imported rather than
# copied, so the two sibling tools cannot drift apart again.
from prometheus.tools.builtin.grep import _split_absolute_glob


class GlobToolInput(BaseModel):
    """Arguments for the glob tool."""

    pattern: str = Field(description="Glob pattern relative to the working directory")
    root: str | None = Field(
        json_schema_extra=DIR_FIELD_READ,default=None, description="Optional search root")
    limit: int = Field(
        default=200, ge=1, le=5000,
        description="Maximum paths to return.",
    )


class GlobTool(BaseTool):
    """List files matching a glob pattern."""

    name = "glob"
    description = "List files matching a glob pattern."
    input_model = GlobToolInput
    find_me = ("find files by name pattern", "list files matching a glob")
    example_call = {"pattern": "**/*.py"}

    def __init__(self, denied_paths=None) -> None:
        self._denied = resolve_denied(denied_paths)

    def is_read_only(self, arguments: GlobToolInput) -> bool:
        del arguments
        return True

    async def execute(self, arguments: GlobToolInput, context: ToolExecutionContext) -> ToolResult:
        """Offloaded to a thread — the body below is entirely synchronous.

        This was ``async def`` for the tool interface only: it contained no
        ``await`` at all, so every directory walk ran ON THE EVENT LOOP and stalled
        every gateway, the WebSocket, the heartbeat and the REST API at once
        for as long as it took. The agent calls this constantly, so it was one
        of the cheapest stalls to trigger and one of the least visible.

        The offload is total rather than per-call: there is nothing to
        interleave, so wrapping the whole body keeps one place to reason about
        instead of a scatter of ``to_thread`` calls inside a loop.
        """
        return await asyncio.to_thread(self._execute_sync, arguments, context)

    def _execute_sync(self, arguments: GlobToolInput, context: ToolExecutionContext) -> ToolResult:
        root = _resolve_path(context.cwd, arguments.root) if arguments.root else context.cwd
        # Same defect grep fixed in #134, unfixed in this sibling until the
        # 2026-08-18 handoff sweep: models frequently pass an ABSOLUTE
        # pattern ("/tmp/x/*.py"), and pathlib raises NotImplementedError on
        # non-relative patterns — killing the call and teaching the model to
        # re-encode. Split it into (anchor dir, relative pattern) with the
        # one helper that already owns this logic.
        root, pattern = _split_absolute_glob(root, arguments.pattern)
        # Bot owner-state isolation (WP-X.48): prune owner state & other bots'
        # workspaces for ALL bots (including read_main, which may only read
        # explicit main-memory surfaces) when globbing a parent dir, omitting
        # root, or passing an absolute pattern.
        from prometheus.engine.tool_context import (
            active_bot_memory_scope,
            bot_can_read_main_memory,
            is_bot_run_context,
        )
        _bot_prune = is_bot_run_context()
        _bot_entries: list[str] = []
        _bot_scope = None
        _bot_allow_rm = False
        _bot_rm_files: tuple[Path, ...] = ()
        _bot_rm_dirs: tuple[Path, ...] = ()
        if _bot_prune:
            from prometheus.permissions.checker import (
                bot_owner_state_denial,
                bot_owner_state_entries,
                bot_read_main_allowed_targets,
                is_bot_read_denied_path,
            )
            _root_denial = bot_owner_state_denial(root, writes=False)
            if _root_denial is not None:
                return ToolResult(output=_root_denial, is_error=True)
            _bot_entries = bot_owner_state_entries()
            _bot_scope = active_bot_memory_scope()
            _bot_allow_rm = bot_can_read_main_memory()
            if _bot_allow_rm:
                _bot_rm_files, _bot_rm_dirs = bot_read_main_allowed_targets()
        # Streamed, pruned and capped (tools/tree_walk.py): this used to be
        # ``list(root.glob(pattern))`` with the limit applied afterwards, so a
        # "**/*" over a big workspace built millions of paths to return 200.
        stats = tree_walk.WalkStats()
        allowed: list[Path] = []
        withheld = 0
        limit_hit = False
        try:
            for p in tree_walk.walk(root, pattern, stats=stats):
                if is_denied(p, self._denied):
                    withheld += 1
                    continue
                if _bot_prune and is_bot_read_denied_path(
                    p,
                    _bot_entries,
                    _bot_scope,
                    allow_read_main=_bot_allow_rm,
                    read_main_files=_bot_rm_files,
                    read_main_dirs=_bot_rm_dirs,
                ) is not None:
                    withheld += 1
                    continue
                if len(allowed) >= arguments.limit:
                    limit_hit = True
                    break
                allowed.append(p)
        except tree_walk.PatternError as exc:
            return ToolResult(output=f"pattern {arguments.pattern!r}: {exc}", is_error=True)
        matches = sorted(str(p.relative_to(root)) for p in allowed)
        note = withheld_note(withheld) + tree_walk.walk_note(
            stats, limit_hit=limit_hit, limit=arguments.limit,
        )
        if not matches:
            return ToolResult(output="(no matches)" + note)
        return ToolResult(output="\n".join(matches) + note)


def _resolve_path(base: Path, candidate: str | None) -> Path:
    path = Path(candidate or ".").expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()
