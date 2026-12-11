"""Tool for stopping a background task."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class TaskStopToolInput(BaseModel):
    """Arguments for stopping a task."""

    task_id: str = Field(description="Task identifier.")


class TaskStopTool(BaseTool):
    """Terminate a running background task."""

    name = "task_stop"
    description = "Stop (terminate) a background task."
    input_model = TaskStopToolInput
    find_me = ("stop a background task", "kill a running task")

    async def execute(self, arguments: TaskStopToolInput, context: ToolExecutionContext) -> ToolResult:
        del context
        from prometheus.engine.tool_context import is_bot_run_context
        from prometheus.tools.bot_memory_access import bot_task_allowed

        manager = get_task_manager()
        if is_bot_run_context():
            task_rec = manager.get_task(arguments.task_id)
            if task_rec is None or not bot_task_allowed(task_rec):
                return ToolResult(output=f"No task found with ID: {arguments.task_id}", is_error=True)
        try:
            task = await manager.stop_task(arguments.task_id)
        except ValueError as exc:
            return ToolResult(output=str(exc), is_error=True)
        return ToolResult(output=f"Stopped task {task.id} (status: {task.status})")
