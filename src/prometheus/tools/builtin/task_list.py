"""Tool for listing background tasks."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class TaskListToolInput(BaseModel):
    """Arguments for task listing."""

    status: str | None = Field(
        default=None,
        description="Optional status filter: running, completed, failed, killed, blocked.",
    )


class TaskListTool(BaseTool):
    """List background tasks."""

    name = "task_list"
    description = "List all background tasks, optionally filtered by status."
    input_model = TaskListToolInput
    find_me = ("list background tasks", "show running tasks")

    def is_read_only(self, arguments: TaskListToolInput) -> bool:
        del arguments
        return True

    async def execute(self, arguments: TaskListToolInput, context: ToolExecutionContext) -> ToolResult:
        del context
        from prometheus.engine.tool_context import is_bot_run_context
        from prometheus.tools.bot_memory_access import bot_task_allowed

        tasks = get_task_manager().list_tasks(status=arguments.status)  # type: ignore[arg-type]
        if is_bot_run_context():
            tasks = [t for t in tasks if bot_task_allowed(t)]
        if not tasks:
            return ToolResult(output="(no tasks)")
        lines = [
            f"{t.id}  {t.type:<20}  {t.status:<10}  {t.description}"
            for t in tasks
        ]
        return ToolResult(output="\n".join(lines))
