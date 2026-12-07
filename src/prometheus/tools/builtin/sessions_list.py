# Provenance: pattern-inspired by openclaw/openclaw sessions-list-tool.ts
#             (concept/tool-name only; no code derived)
# Implementation: original Prometheus BaseTool wrapping the task manager

"""List active agent sessions."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class SessionsListInput(BaseModel):
    """Arguments for listing sessions."""

    status: str | None = Field(
        default=None,
        description="Filter by status: running, completed, failed. Omit for all.",
    )


class SessionsListTool(BaseTool):
    """List active agent sessions and their status."""

    name = "sessions_list"
    description = (
        "List agent sessions (background tasks) with their IDs, status, "
        "and descriptions. Use to discover running agents."
    )
    input_model = SessionsListInput
    find_me = ("list agent sessions", "show background agent sessions")

    def is_read_only(self, arguments: SessionsListInput) -> bool:
        return True

    async def execute(
        self, arguments: SessionsListInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.engine.tool_context import active_bot_id, is_bot_run_context
        from prometheus.memory.session_kind import bot_id_from_session

        tasks = get_task_manager().list_tasks(status=arguments.status)
        if is_bot_run_context():
            bid = active_bot_id()
            if bid is None:
                return ToolResult(output="No active sessions.")
            tasks = [
                t for t in tasks
                if bot_id_from_session(getattr(t, "session_id", None)) == bid
            ]
        if not tasks:
            return ToolResult(output="No active sessions.")

        lines = ["ID | Type | Status | Description"]
        lines.append("-" * 60)
        for t in tasks:
            lines.append(f"{t.id} | {t.type} | {t.status} | {t.description}")
        return ToolResult(output="\n".join(lines))
