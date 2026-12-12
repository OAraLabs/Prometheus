"""The agent's default working folder when the daemon runs outside every workspace root.

The daemon's own folder (a deploy clone, "/" under launchd) is where hooks, stdio MCP servers and scheduled jobs
without a folder start, so it is kept out of the agent's writable set. A conversation with no workspace of its own
then works in the FIRST workspace root: the bash tool already fell back there; file tools' relative paths and the
prompt's working directory now do too. The daemon's own folder does not move.
"""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

from prometheus.context.workspace import default_work_folder
from prometheus.engine.agent_loop import AgentLoop, LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.permissions.checker import SecurityGate
from prometheus.providers.base import ApiMessageCompleteEvent, ModelProvider
from prometheus.tools.base import ToolRegistry
from prometheus.tools.builtin.file_write import FileWriteTool


# --------------------------------------------------------------------------- #
# default_work_folder
# --------------------------------------------------------------------------- #

def test_daemon_outside_every_root_gets_the_first_root(tmp_path: Path) -> None:
    daemon = tmp_path / "deploy"
    daemon.mkdir()
    first = tmp_path / "projects"
    first.mkdir()
    second = tmp_path / "scratch"
    second.mkdir()
    cfg = {"workspace_root": [str(first), str(second)]}
    assert default_work_folder(cfg, daemon) == first.resolve()


def test_daemon_inside_a_root_keeps_its_own_folder(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    (root / "repo").mkdir(parents=True)
    cfg = {"workspace_root": [str(tmp_path / "other"), str(root)]}
    assert default_work_folder(cfg, root) is None
    assert default_work_folder(cfg, root / "repo") is None


def test_a_missing_first_root_falls_through_to_the_next(tmp_path: Path) -> None:
    daemon = tmp_path / "deploy"
    daemon.mkdir()
    there = tmp_path / "there"
    there.mkdir()
    cfg = {"workspace_root": [str(tmp_path / "not-there"), str(there)]}
    assert default_work_folder(cfg, daemon) == there.resolve()


def test_no_root_on_disk_keeps_the_daemon_folder(tmp_path: Path) -> None:
    daemon = tmp_path / "deploy"
    daemon.mkdir()
    cfg = {"workspace_root": [str(tmp_path / "a"), str(tmp_path / "b")]}
    assert default_work_folder(cfg, daemon) is None


def test_a_single_string_root(tmp_path: Path) -> None:
    daemon = tmp_path / "deploy"
    daemon.mkdir()
    root = tmp_path / "projects"
    root.mkdir()
    assert default_work_folder({"workspace_root": str(root)}, daemon) == root.resolve()


def test_a_prefix_lookalike_is_not_inside(tmp_path: Path) -> None:
    """``/x/projects-old`` is not inside ``/x/projects``."""
    root = tmp_path / "projects"
    root.mkdir()
    daemon = tmp_path / "projects-old"
    daemon.mkdir()
    assert default_work_folder({"workspace_root": [str(root)]}, daemon) == root.resolve()


def test_a_root_that_is_a_file_is_skipped(tmp_path: Path) -> None:
    daemon = tmp_path / "deploy"
    daemon.mkdir()
    afile = tmp_path / "projects"
    afile.write_text("not a folder")
    there = tmp_path / "there"
    there.mkdir()
    assert default_work_folder({"workspace_root": [str(afile), str(there)]}, daemon) == there.resolve()


# --------------------------------------------------------------------------- #
# the gate and the tool, through run_loop
# --------------------------------------------------------------------------- #

class _Scripted(ModelProvider):
    def __init__(self, calls: list[tuple[str, dict]]) -> None:
        self.calls = calls
        self.requests: list = []

    async def stream_message(self, request):  # noqa: ANN001
        self.requests.append(request)
        if len(self.requests) == 1:
            content = [ToolUseBlock(id=f"t{i}", name=name, input=args) for i, (name, args) in enumerate(self.calls)]
        else:
            content = [TextBlock(text="done")]
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=content),
            usage=UsageSnapshot(input_tokens=1, output_tokens=1), stop_reason="stop",
        )


def _run(tmp_path: Path, calls, *, chosen: bool, session_ws: bool = False, copy_to: str | None = None,
         link_out: bool = False):
    daemon = tmp_path / "deploy"
    daemon.mkdir()
    projects = tmp_path / "projects"
    projects.mkdir()
    if link_out:
        (tmp_path / "outside").mkdir()
        (projects / "link").symlink_to(tmp_path / "outside", target_is_directory=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    registry = ToolRegistry()
    registry.register(FileWriteTool())
    asked: list[tuple[str, str]] = []

    async def deny(tool_name, reason, **_kw):  # noqa: ANN001
        asked.append((tool_name, reason))
        return False

    ctx = LoopContext(
        provider=_Scripted(calls), model="stub", system_prompt="BASE", max_tokens=64,
        tool_registry=registry, permission_checker=SecurityGate(workspace_root=[str(projects)]),
        cwd=projects, chosen_work_root=projects if chosen else None, permission_prompt=deny,
        workspace_resolver=(lambda sid: str(ws)) if session_ws else None,
    )
    if copy_to is not None:   # a copy of the context with another folder (as a bot runner makes)
        other = tmp_path / copy_to
        other.mkdir()
        ctx = dataclasses.replace(ctx, cwd=other)
    messages = [ConversationMessage.from_user_text("go")]

    async def go():
        async for _ in run_loop(ctx, messages, session_id="desktop:default-cwd"):
            pass
    asyncio.run(go())
    results = [b for m in messages for b in m.content if getattr(b, "tool_use_id", None)]
    return daemon, projects, ws, asked, results


def test_relative_write_lands_in_the_chosen_root_unasked(tmp_path: Path) -> None:
    daemon, projects, _ws, asked, results = _run(
        tmp_path, [("write_file", {"path": "notes.txt", "content": "hi"})], chosen=True,
    )
    assert asked == [], asked
    assert [r.is_error for r in results] == [False], [r.content for r in results]
    assert (projects / "notes.txt").read_text() == "hi"
    assert not (daemon / "notes.txt").exists()


def test_relative_write_escaping_the_chosen_root_still_asks(tmp_path: Path) -> None:
    _daemon, _projects, _ws, asked, results = _run(
        tmp_path, [("write_file", {"path": "../deploy/escape.txt", "content": "x"})], chosen=True,
    )
    assert len(asked) == 1 and "outside workspace" in asked[0][1], asked
    assert results[0].is_error
    assert not (tmp_path / "deploy" / "escape.txt").exists()


def test_a_cwd_the_daemon_did_not_choose_keeps_345(tmp_path: Path) -> None:
    """Same folder, but not marked as the chosen root: a relative write stays unknown and asks, as before."""
    _daemon, projects, _ws, asked, results = _run(
        tmp_path, [("write_file", {"path": "notes.txt", "content": "x"})], chosen=False,
    )
    assert len(asked) == 1 and "relative path" in asked[0][1], asked
    assert results[0].is_error and not (projects / "notes.txt").exists()


def test_a_symlink_out_of_the_chosen_root_still_asks(tmp_path: Path) -> None:
    """``link/`` inside the root points outside it: the gate rules on the resolved path and asks."""
    _daemon, _projects, _ws, asked, results = _run(
        tmp_path, [("write_file", {"path": "link/escape.txt", "content": "x"})], chosen=True, link_out=True,
    )
    assert len(asked) == 1 and "outside workspace" in asked[0][1], asked
    assert results[0].is_error and not (tmp_path / "outside" / "escape.txt").exists()


def test_a_copied_context_with_another_folder_does_not_inherit_the_choice(tmp_path: Path) -> None:
    """A bot runner copies the base context with its own workspace as cwd: relative writes there still ask."""
    _daemon, _projects, _ws, asked, results = _run(
        tmp_path, [("write_file", {"path": "notes.txt", "content": "x"})], chosen=True, copy_to="bot-ws",
    )
    assert len(asked) == 1, asked
    assert results[0].is_error and not (tmp_path / "bot-ws" / "notes.txt").exists()


def test_a_session_workspace_still_wins(tmp_path: Path) -> None:
    _daemon, projects, ws, asked, results = _run(
        tmp_path, [("write_file", {"path": "notes.txt", "content": "ws"})], chosen=True, session_ws=True,
    )
    assert asked == [], asked
    assert (ws / "notes.txt").read_text() == "ws"
    assert not (projects / "notes.txt").exists()


# --------------------------------------------------------------------------- #
# AgentLoop carries the flag only with an explicit folder
# --------------------------------------------------------------------------- #

def test_agent_loop_keeps_the_root_only_when_its_folder_is_that_root(tmp_path: Path) -> None:
    provider = _Scripted([])
    other = tmp_path / "other"
    other.mkdir()
    assert AgentLoop(provider=provider, cwd=tmp_path, chosen_work_root=tmp_path)._chosen_work_root == tmp_path
    assert AgentLoop(provider=provider, cwd=None, chosen_work_root=tmp_path)._chosen_work_root is None
    assert AgentLoop(provider=provider, cwd=other, chosen_work_root=tmp_path)._chosen_work_root is None
    assert AgentLoop(provider=provider, cwd=tmp_path)._chosen_work_root is None
