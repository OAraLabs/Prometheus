"""Tests for ToolSearchTool: deferred tool loading via search/select."""

from __future__ import annotations

import json

import pytest

from prometheus.tools.base import ToolExecutionContext, ToolRegistry
from prometheus.tools.builtin.bash import BashTool
from prometheus.tools.builtin.file_read import FileReadTool
from prometheus.tools.builtin.grep import GrepTool
from prometheus.tools.tool_search import ToolSearchTool, _levenshtein


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def registry():
    reg = ToolRegistry()
    reg.register(BashTool())
    reg.register(FileReadTool())
    reg.register(GrepTool())
    return reg


@pytest.fixture
def tool(registry):
    t = ToolSearchTool()
    t.set_registry(registry)
    return t


@pytest.fixture
def ctx(tmp_path):
    return ToolExecutionContext(cwd=tmp_path)


# ---------------------------------------------------------------------------
# Levenshtein helper
# ---------------------------------------------------------------------------

def test_levenshtein_identical():
    assert _levenshtein("abc", "abc") == 0


def test_levenshtein_empty():
    assert _levenshtein("", "abc") == 3
    assert _levenshtein("abc", "") == 3


def test_levenshtein_single_edit():
    assert _levenshtein("cat", "bat") == 1


def test_levenshtein_insertion():
    assert _levenshtein("bsh", "bash") == 1


# ---------------------------------------------------------------------------
# Search by name
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_search_by_exact_name(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="bash"), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert data[0]["name"] == "bash"


@pytest.mark.asyncio
async def test_search_by_partial_name(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="grep"), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    names = [entry["name"] for entry in data]
    assert "grep" in names


# ---------------------------------------------------------------------------
# Search by description keywords
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_search_by_description(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="shell"), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    names = [entry["name"] for entry in data]
    # BashTool description contains "shell"
    assert names[0] == "bash"


@pytest.mark.asyncio
async def test_search_by_description_keyword_regex(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="regular expression"), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    names = [entry["name"] for entry in data]
    # GrepTool description contains "regular expression"
    assert names[0] == "grep"


# ---------------------------------------------------------------------------
# Fuzzy matching
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fuzzy_match_bsh_finds_bash(tool, ctx):
    """Typo 'bsh' should rank 'bash' as the best fuzzy match."""
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="bsh"), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    names = [entry["name"] for entry in data]
    assert names[0] == "bash"


@pytest.mark.asyncio
async def test_fuzzy_match_grp_finds_grep(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="grp"), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    names = [entry["name"] for entry in data]
    assert names[0] == "grep"


# ---------------------------------------------------------------------------
# Exact select
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_select_existing_tool(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(
        ToolSearchInput(query="bash", action="select"), ctx
    )
    assert not result.is_error
    data = json.loads(result.output)
    assert data["name"] == "bash"
    assert "input_schema" in data


@pytest.mark.asyncio
async def test_select_returns_full_schema(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(
        ToolSearchInput(query="grep", action="select"), ctx
    )
    assert not result.is_error
    data = json.loads(result.output)
    assert data["name"] == "grep"
    assert "description" in data
    assert "input_schema" in data
    # Verify the schema has properties from GrepToolInput
    props = data["input_schema"].get("properties", {})
    assert "pattern" in props


# ---------------------------------------------------------------------------
# Empty query returns all tool names
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_empty_query_returns_all_names(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query=""), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    names = data["tools"]
    assert sorted(names) == ["bash", "grep", "read_file"]


@pytest.mark.asyncio
async def test_whitespace_query_returns_all_names(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(ToolSearchInput(query="   "), ctx)
    assert not result.is_error
    data = json.loads(result.output)
    assert "tools" in data


# ---------------------------------------------------------------------------
# Select nonexistent tool returns helpful error
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_select_nonexistent_returns_error(tool, ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    result = await tool.execute(
        ToolSearchInput(query="nonexistent_tool", action="select"), ctx
    )
    assert result.is_error
    data = json.loads(result.output)
    assert "error" in data
    assert "nonexistent_tool" in data["error"]
    # The 5 closest names, not every tool and skill (audit 2026-10-16).
    assert "available" not in data
    assert 1 <= len(data["closest"]) <= 5


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_no_registry_returns_error(ctx):
    from prometheus.tools.tool_search import ToolSearchInput

    t = ToolSearchTool()  # no set_registry call
    result = await t.execute(ToolSearchInput(query="bash"), ctx)
    assert result.is_error
    assert "registry" in result.output.lower()


def test_is_read_only_always_true(tool):
    from prometheus.tools.tool_search import ToolSearchInput

    assert tool.is_read_only(ToolSearchInput(query="anything"))
    assert tool.is_read_only(ToolSearchInput(query="x", action="select"))


@pytest.mark.asyncio
async def test_search_results_capped_at_five(ctx):
    """Even with many tools registered, search returns at most 5."""
    from prometheus.tools.tool_search import ToolSearchInput

    reg = ToolRegistry()
    # Register more than 5 tools: reuse same types with different names
    for i in range(10):
        t = BashTool()
        t.name = f"bash_{i}"
        t.description = f"Shell variant {i}"
        reg.register(t)

    ts = ToolSearchTool()
    ts.set_registry(reg)
    result = await ts.execute(ToolSearchInput(query="bash"), ctx)
    data = json.loads(result.output)
    assert len(data) == 5


# ---------------------------------------------------------------------------
# Active-round already_loaded / deferred reporting (_ROUND_OFFERED)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_already_loaded_omitted_outside_active_round(tool, ctx):
    from prometheus.engine.agent_loop import _ROUND_OFFERED
    from prometheus.tools.tool_search import ToolSearchInput

    tok = _ROUND_OFFERED.set(None)
    try:
        sel = json.loads((await tool.execute(ToolSearchInput(query="bash", action="select"), ctx)).output)
        assert "already_loaded" not in sel
        assert "note" not in sel

        srch = json.loads((await tool.execute(ToolSearchInput(query="bash"), ctx)).output)
        assert all("already_loaded" not in entry for entry in srch)

        empty = json.loads((await tool.execute(ToolSearchInput(query=""), ctx)).output)
        assert "already_loaded" not in empty
        assert "deferred" not in empty
    finally:
        _ROUND_OFFERED.reset(tok)


@pytest.mark.asyncio
async def test_select_reports_already_loaded_for_callable_and_deferred_tools(tool, ctx):
    from prometheus.engine.agent_loop import _ROUND_OFFERED
    from prometheus.tools.tool_search import ToolSearchInput

    tok = _ROUND_OFFERED.set(frozenset({"bash", "read_file"}))
    try:
        loaded_exact = json.loads(
            (await tool.execute(ToolSearchInput(query="bash", action="select"), ctx)).output
        )
        assert loaded_exact["name"] == "bash"
        assert loaded_exact["already_loaded"] is True
        assert "callable directly" in loaded_exact["note"]
        assert "bash(...)" in loaded_exact["note"]

        # Near-miss select also marks already_loaded accurately.
        loaded_near = json.loads(
            (await tool.execute(ToolSearchInput(query="select bash", action="select"), ctx)).output
        )
        assert loaded_near["name"] == "bash"
        assert loaded_near["resolved_from"] == "select bash"
        assert loaded_near["already_loaded"] is True
        assert "callable directly" in loaded_near["note"]

        # Deferred tool is not marked already_loaded.
        deferred = json.loads(
            (await tool.execute(ToolSearchInput(query="grep", action="select"), ctx)).output
        )
        assert deferred["name"] == "grep"
        assert deferred["already_loaded"] is False
        assert "note" not in deferred
    finally:
        _ROUND_OFFERED.reset(tok)


@pytest.mark.asyncio
async def test_search_marks_already_loaded_and_excludes_loaded_from_deferred(tool, ctx):
    from prometheus.engine.agent_loop import _ROUND_OFFERED
    from prometheus.tools.tool_search import ToolSearchInput

    tok = _ROUND_OFFERED.set(frozenset({"bash", "read_file"}))
    try:
        # Non-empty search marks each tool entry.
        srch = json.loads((await tool.execute(ToolSearchInput(query="bash"), ctx)).output)
        by_name = {entry["name"]: entry for entry in srch}
        assert by_name["bash"]["already_loaded"] is True
        assert "callable directly" in by_name["bash"]["note"]
        assert by_name["grep"]["already_loaded"] is False
        assert "note" not in by_name["grep"]

        # Empty query partitions already_loaded vs deferred cleanly.
        empty = json.loads((await tool.execute(ToolSearchInput(query=""), ctx)).output)
        assert empty["tools"] == ["bash", "grep", "read_file"]
        assert empty["already_loaded"] == ["bash", "read_file"]
        assert empty["deferred"] == ["grep"]
        assert "bash" not in empty["deferred"]
        assert "read_file" not in empty["deferred"]
    finally:
        _ROUND_OFFERED.reset(tok)


@pytest.mark.asyncio
async def test_tool_search_in_agent_loop_reports_offered_vs_deferred(tmp_path):
    """Inside a real agent_loop round, tool_search reads _ROUND_OFFERED and
    marks offered tools already_loaded while leaving them out of deferred."""
    from collections.abc import AsyncIterator
    from typing import Any

    from prometheus.context.dynamic_tools import DynamicToolLoader
    from prometheus.engine.agent_loop import LoopContext, run_loop
    from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
    from prometheus.engine.usage import UsageSnapshot
    from prometheus.providers.base import (
        ApiMessageCompleteEvent,
        ApiMessageRequest,
        ModelProvider,
    )

    reg = ToolRegistry()
    reg.register(BashTool())
    reg.register(FileReadTool())
    reg.register(GrepTool())
    ts = ToolSearchTool()
    ts.set_registry(reg)
    reg.register(ts)

    loader = DynamicToolLoader(
        reg,
        deferred_config={
            "enabled": True,
            "local_catalog": "names",
            "always_loaded": ["bash", "tool_search"],
        },
    )

    class _Provider(ModelProvider):
        def __init__(self) -> None:
            self.round = 0
            self.tool_results: list[dict[str, Any]] = []

        async def stream_message(self, request: ApiMessageRequest) -> AsyncIterator[Any]:
            self.round += 1
            if self.round == 1:
                msg = ConversationMessage(
                    role="assistant",
                    content=[
                        ToolUseBlock(name="tool_search", input={"query": "bash", "action": "select"}),
                        ToolUseBlock(name="tool_search", input={"query": "", "action": "search"}),
                    ],
                )
                stop = "tool_calls"
            else:
                for m in request.messages:
                    if isinstance(m.content, list):
                        for b in m.content:
                            if getattr(b, "type", None) == "tool_result":
                                self.tool_results.append(json.loads(b.content))
                msg = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
                stop = "stop"
            yield ApiMessageCompleteEvent(
                message=msg,
                usage=UsageSnapshot(input_tokens=10, output_tokens=5),
                stop_reason=stop,
            )

    prov = _Provider()
    ctx = LoopContext(
        provider=prov,
        model="stub-model",
        system_prompt="",
        max_tokens=256,
        tool_registry=reg,
        tool_loader=loader,
        cwd=tmp_path,
    )
    async for _ in run_loop(ctx, [ConversationMessage.from_user_text("find tools")]):
        pass

    assert len(prov.tool_results) == 2
    sel_res, empty_res = prov.tool_results
    assert sel_res["name"] == "bash"
    assert sel_res["already_loaded"] is True
    assert "callable directly" in sel_res["note"]
    assert empty_res["already_loaded"] == ["bash", "tool_search"]
    assert empty_res["deferred"] == ["grep", "read_file"]
    assert "bash" not in empty_res["deferred"]
    assert "tool_search" not in empty_res["deferred"]
