"""Approval denials surface their reason and distinguish missing approvers.

Without an approval queue wired (e.g. CLI / ``--once``), ``SecurityGate.request_approval``
returns ``False`` immediately without prompting a human. Previously the loop logged
``"User denied permission for <tool>"`` and returned bare ``"Permission denied for <tool>"``,
dropping ``decision.reason`` so the model could not see *why* the call failed (for example,
passing a relative path where an absolute path inside the workspace is required).

These tests verify that:
- All approval-required calls still fail closed (no security relaxation).
- Missing-queue refusals record ``"No approver available"`` in telemetry and include
  ``decision.reason`` in the tool result, still prefixed with ``"Permission denied for <tool>"``.
- Real user denials (via ``permission_prompt`` or a wired approval queue) still record
  ``"User denied permission"`` in telemetry and include ``decision.reason`` in the tool result.
- Custom gates / wrappers that override ``request_approval`` keep running as before.
- ``write_file`` and ``edit_file`` schemas tell the model to pass absolute paths.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
from prometheus.permissions.approval_queue import ApprovalResult
from prometheus.permissions.checker import SecurityGate
from prometheus.telemetry.tracker import ToolCallTelemetry
from prometheus.tools.base import ToolRegistry
from prometheus.tools.builtin.file_edit import FileEditTool
from prometheus.tools.builtin.file_write import FileWriteTool


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(FileWriteTool())
    reg.register(FileEditTool())
    return reg


def _latest_telemetry_error_detail(db_path: Path) -> str:
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT error_detail FROM tool_calls ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row is not None, "no telemetry row recorded"
    return str(row[0] or "")


def test_no_approval_queue_surfaces_reason_and_logs_no_approver(tmp_path: Path) -> None:
    """A bare SecurityGate with _approval_queue=None fails closed with actionable reason."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db_path = tmp_path / "telemetry.db"
    gate = SecurityGate(workspace_root=[str(ws)])
    assert gate._approval_queue is None

    ctx = LoopContext(
        provider=None,
        model="stub",
        system_prompt="",
        max_tokens=256,
        tool_registry=_registry(),
        permission_checker=gate,
        telemetry=ToolCallTelemetry(db_path=db_path),
        cwd=ws,
    )
    result = asyncio.run(
        _execute_tool_call(ctx, "write_file", "t1", {"path": "notes.txt", "content": "hi"})
    )

    assert result.is_error is True
    assert not (ws / "notes.txt").exists()
    assert result.content.startswith("Permission denied for write_file")
    assert "no approver available" in result.content
    assert "relative path" in result.content
    assert "absolute path" in result.content

    detail = _latest_telemetry_error_detail(db_path)
    assert detail.startswith("No approver available for write_file:")
    assert "User denied" not in detail
    assert "relative path" in detail


def test_user_denial_via_prompt_keeps_reason_and_user_denied_telemetry(tmp_path: Path) -> None:
    """When a human/prompt actually denies, telemetry says User denied and model gets reason."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db_path = tmp_path / "telemetry.db"
    gate = SecurityGate(workspace_root=[str(ws)])
    asked: list[tuple[str, str]] = []

    async def deny(tool_name: str, reason: str, **_kw) -> bool:
        asked.append((tool_name, reason))
        return False

    ctx = LoopContext(
        provider=None,
        model="stub",
        system_prompt="",
        max_tokens=256,
        tool_registry=_registry(),
        permission_checker=gate,
        permission_prompt=deny,
        telemetry=ToolCallTelemetry(db_path=db_path),
        cwd=ws,
    )
    result = asyncio.run(
        _execute_tool_call(ctx, "write_file", "t1", {"path": "notes.txt", "content": "hi"})
    )

    assert len(asked) == 1
    assert result.is_error is True
    assert not (ws / "notes.txt").exists()
    assert result.content.startswith("Permission denied for write_file:")
    assert "relative path" in result.content
    assert "absolute path" in result.content

    detail = _latest_telemetry_error_detail(db_path)
    assert detail.startswith("User denied permission for write_file:")
    assert "relative path" in detail


def test_wired_approval_queue_denial_surfaces_reason(tmp_path: Path) -> None:
    """A wired SecurityGate._approval_queue that denies still surfaces decision.reason."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside" / "f.txt"
    outside.parent.mkdir()
    db_path = tmp_path / "telemetry.db"

    class _DenyingQueue:
        def __init__(self) -> None:
            self.asked: list[tuple[str, str]] = []

        async def request_approval(self, tool_name, reason, **_kw):  # noqa: ANN001
            self.asked.append((tool_name, reason))
            return ApprovalResult.DENIED

    gate = SecurityGate(workspace_root=[str(ws)])
    queue = _DenyingQueue()
    gate._approval_queue = queue

    ctx = LoopContext(
        provider=None,
        model="stub",
        system_prompt="",
        max_tokens=256,
        tool_registry=_registry(),
        permission_checker=gate,
        telemetry=ToolCallTelemetry(db_path=db_path),
        cwd=ws,
    )
    result = asyncio.run(
        _execute_tool_call(ctx, "write_file", "t1", {"path": str(outside), "content": "x"})
    )

    assert len(queue.asked) == 1
    assert result.is_error is True
    assert not outside.exists()
    assert result.content.startswith("Permission denied for write_file:")
    assert "outside workspace" in result.content

    detail = _latest_telemetry_error_detail(db_path)
    assert detail.startswith("User denied permission for write_file:")
    assert "outside workspace" in detail


def test_custom_gate_wrapper_overriding_request_approval_still_runs(tmp_path: Path) -> None:
    """A wrapper delegating __getattr__ to SecurityGate still gets its own request_approval called."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside" / "ok.txt"
    outside.parent.mkdir()

    class _WrapperGate:
        def __init__(self, inner: SecurityGate) -> None:
            self._inner = inner
            self.asked: list[str] = []

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        async def request_approval(self, tool_name: str, reason: str, arguments=None) -> bool:
            self.asked.append(tool_name)
            return True

    wrapper = _WrapperGate(SecurityGate(workspace_root=[str(ws)]))
    assert wrapper._approval_queue is None  # delegated via __getattr__

    ctx = LoopContext(
        provider=None,
        model="stub",
        system_prompt="",
        max_tokens=256,
        tool_registry=_registry(),
        permission_checker=wrapper,
        cwd=ws,
    )
    result = asyncio.run(
        _execute_tool_call(ctx, "write_file", "t1", {"path": str(outside), "content": "ok"})
    )

    assert wrapper.asked == ["write_file"]
    assert result.is_error is False
    assert outside.read_text() == "ok"


def test_write_and_edit_tool_schemas_advertise_absolute_paths() -> None:
    """write_file and edit_file tell the model upfront to pass absolute workspace paths."""
    for tool_cls in (FileWriteTool, FileEditTool):
        tool = tool_cls()
        assert "absolute path" in tool.description.lower(), tool.name
        schema = tool.input_model.model_json_schema()
        path_desc = schema["properties"]["path"]["description"].lower()
        assert "absolute path" in path_desc, tool.name
