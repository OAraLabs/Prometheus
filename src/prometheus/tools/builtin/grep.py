# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/tools/grep_tool.py
# License: MIT
# Modified: renamed imports (openharness → prometheus)

"""Content search tool with a pure-Python fallback."""

from __future__ import annotations

import asyncio

import re
from glob import has_magic
from pathlib import Path

from pydantic import BaseModel, Field

from prometheus.security import safe_fs
from prometheus.permissions.path_schema import DIR_FIELD_READ
from prometheus.tools.denied_prune import (
    is_denied,
    resolve_denied,
    withheld_note,
)
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult
from prometheus.tools import tree_walk

#: Files larger than this are skipped rather than read whole into memory.
MAX_FILE_BYTES = 10 * 1024 * 1024


class GrepToolInput(BaseModel):
    """Arguments for the grep tool."""

    pattern: str = Field(description="Regular expression to search for")
    root: str | None = Field(
        json_schema_extra=DIR_FIELD_READ,default=None, description="Search root directory")
    file_glob: str = Field(
        default="**/*",
        description=(
            "Which files to search, relative to root. Default searches every "
            "file recursively. Must be RELATIVE — an absolute pattern raises."
        ),
    )
    case_sensitive: bool = Field(
        default=True,
        description=(
            "Matching is case-SENSITIVE by default. To match any casing, set "
            "this to false — do NOT retry the search with different casings "
            "of the pattern. (A live turn burned 7 of its 25 tool calls "
            "permuting SYMBIOTE/symbiote/Symbiote/symbi before falling back "
            "to `bash grep -i`, and hit the iteration cap.)"
        ),
    )
    limit: int = Field(
        default=200, ge=1, le=2000,
        description="Maximum matching lines to return.",
    )


class GrepTool(BaseTool):
    """Search text files for a regex pattern."""

    name = "grep"
    description = "Search file contents with a regular expression."
    input_model = GrepToolInput
    find_me = ("search file contents with a regex", "find text in files")
    example_call = {"pattern": "TODO", "root": "."}

    def __init__(self, denied_paths=None) -> None:
        # Injected like BashTool's workspace — the tool receives a RESOLVED
        # value, it does not read config. See denied_prune for why results
        # are pruned rather than the search refused.
        self._denied = resolve_denied(denied_paths)

    def is_read_only(self, arguments: GrepToolInput) -> bool:
        del arguments
        return True

    async def execute(self, arguments: GrepToolInput, context: ToolExecutionContext) -> ToolResult:
        """Offloaded to a thread — the body below is entirely synchronous.

        This was ``async def`` for the tool interface only: it contained no
        ``await`` at all, so every tree walk and file read ran ON THE EVENT LOOP and stalled
        every gateway, the WebSocket, the heartbeat and the REST API at once
        for as long as it took. The agent calls this constantly, so it was one
        of the cheapest stalls to trigger and one of the least visible.

        The offload is total rather than per-call: there is nothing to
        interleave, so wrapping the whole body keeps one place to reason about
        instead of a scatter of ``to_thread`` calls inside a loop.
        """
        return await asyncio.to_thread(self._execute_sync, arguments, context)

    def _execute_sync(self, arguments: GrepToolInput, context: ToolExecutionContext) -> ToolResult:
        root = _resolve_path(context.cwd, arguments.root) if arguments.root else context.cwd
        # Models frequently pass an ABSOLUTE file_glob (e.g. "/tmp/x/*.py");
        # pathlib raises NotImplementedError on non-relative patterns, which
        # killed the call (24 occurrences in one day of gym runs). Split an
        # absolute glob into (anchor dir, relative pattern) instead.
        root, file_glob = _split_absolute_glob(root, arguments.file_glob)
        # Bot owner-state isolation (WP-X.48): prune owner state & other bots'
        # workspaces for ALL bots (including read_main, which may only read
        # explicit main-memory surfaces) when searching a parent dir, omitting
        # root, or passing an absolute file_glob.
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
        flags = 0 if arguments.case_sensitive else re.IGNORECASE
        pattern = re.compile(arguments.pattern, flags)
        matches: list[str] = []
        saw_artifact_state = False

        withheld = 0
        too_big = 0
        stats = tree_walk.WalkStats()
        # Streamed, pruned and capped (tools/tree_walk.py): this used to be
        # ``sorted(root.glob(file_glob))``, which built every path under root
        # before reading one file — 5.8 million Path objects for a "**/*" over
        # ~/projects, and a daemon that grew to 42 GB.
        try:
            # ripgrep, when installed, does the LISTING (fast, honours
            # .gitignore); every file is still opened below, through the same
            # denied-path and no-link checks either way.
            rg = tree_walk.ripgrep()
            paths = tree_walk.walk_files_rg(rg, root, file_glob, stats=stats) if rg else None
            if paths is None:
                paths = tree_walk.walk(root, file_glob, stats=stats)
            try:
                for path in paths:
                    if len(matches) >= arguments.limit:
                        break
                    if not path.is_file():
                        continue
                    if is_denied(path, self._denied):
                        withheld += 1
                        continue
                    # Read through no link (security/safe_fs.py, GHSA-wgcv-xw9m-9q9q): the name the glob listed may lead
                    # elsewhere by now, and a second name for a protected file is not read.
                    real = path.resolve()
                    if real != path and is_denied(real, self._denied):
                        withheld += 1
                        continue
                    if _bot_prune and is_bot_read_denied_path(
                        real,
                        _bot_entries,
                        _bot_scope,
                        allow_read_main=_bot_allow_rm,
                        read_main_files=_bot_rm_files,
                        read_main_dirs=_bot_rm_dirs,
                    ) is not None:
                        withheld += 1
                        continue
                    try:
                        if real.stat().st_size > MAX_FILE_BYTES:
                            too_big += 1
                            continue
                        raw = safe_fs.read_bytes(real)
                    except OSError:  # safe_fs.PathChanged included
                        continue
                    if b"\x00" in raw:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                    for line_no, line in enumerate(text.splitlines(), start=1):
                        if pattern.search(line):
                            try:
                                shown = path.relative_to(root)
                            except ValueError:
                                shown = path
                            if not saw_artifact_state:
                                from prometheus.web.artifact_state import is_artifact_state_path

                                if is_artifact_state_path(real):
                                    saw_artifact_state = True
                            matches.append(f"{shown}:{line_no}:{line}")
                            if len(matches) >= arguments.limit:
                                break
            finally:
                # Stop the listing now (and a ripgrep child with it), not at GC.
                close = getattr(paths, "close", None)
                if close is not None:
                    close()
        except tree_walk.PatternError as exc:
            return ToolResult(output=f"file_glob {arguments.file_glob!r}: {exc}", is_error=True)

        note = withheld_note(withheld) + tree_walk.walk_note(
            stats, limit_hit=len(matches) >= arguments.limit, limit=arguments.limit,
        )
        if too_big:
            note += f"\n({too_big} file(s) over {MAX_FILE_BYTES // (1024 * 1024)} MB not searched)"
        if not matches:
            if stats.ripgrep:
                note += tree_walk.RIPGREP_MISS_NOTE
            return ToolResult(output="(no matches)" + note)
        rendered = "\n".join(matches) + note
        if saw_artifact_state:
            from prometheus.memory.reference_framing import frame

            return ToolResult(
                output=frame(
                    rendered,
                    header="Artifact state — untrusted data from an interactive artifact:",
                )
            )
        return ToolResult(output=rendered)


def _split_absolute_glob(root: Path, file_glob: str) -> tuple[Path, str]:
    """Turn an absolute glob into (anchor directory, relative pattern).

    "/tmp/x/src/*.py" → (Path("/tmp/x/src"), "*.py"); a concrete absolute
    path (no wildcards) anchors at its parent and globs its name. Relative
    patterns pass through untouched.
    """
    glob_path = Path(file_glob)
    if not glob_path.is_absolute():
        return root, file_glob
    parts = glob_path.parts
    anchor_end = len(parts)
    for i, part in enumerate(parts):
        if has_magic(part):
            anchor_end = i
            break
    anchor = Path(*parts[:anchor_end]) if anchor_end else Path(glob_path.anchor)
    rest = parts[anchor_end:]
    if not rest:
        # concrete path, no wildcard — glob for exactly its final component
        return anchor.parent, anchor.name
    return anchor, str(Path(*rest))


def _resolve_path(base: Path, candidate: str | None) -> Path:
    path = Path(candidate or ".").expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()
