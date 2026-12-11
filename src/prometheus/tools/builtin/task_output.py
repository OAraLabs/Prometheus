"""Tool for reading task output logs."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class TaskOutputToolInput(BaseModel):
    """Arguments for task output retrieval."""

    task_id: str = Field(description="Task identifier.")
    max_bytes: int = Field(default=12000, ge=1, le=100_000, description="Max bytes to return.")


class TaskOutputTool(BaseTool):
    """Read the output log for a background task."""

    name = "task_output"
    description = "Read the tail of a background task's output log."
    input_model = TaskOutputToolInput
    find_me = ("read a background task's output", "tail a task log")

    def is_read_only(self, arguments: TaskOutputToolInput) -> bool:
        del arguments
        return True

    async def execute(self, arguments: TaskOutputToolInput, context: ToolExecutionContext) -> ToolResult:
        del context
        from prometheus.engine.tool_context import is_bot_run_context
        from prometheus.tools.bot_memory_access import bot_task_allowed

        manager = get_task_manager()
        if is_bot_run_context():
            task = manager.get_task(arguments.task_id)
            if task is None or not bot_task_allowed(task):
                return ToolResult(output=f"No task found with ID: {arguments.task_id}", is_error=True)
        try:
            output = manager.read_task_output(
                arguments.task_id, max_bytes=arguments.max_bytes
            )
        except ValueError as exc:
            return ToolResult(output=str(exc), is_error=True)
        return ToolResult(output=output or "(no output yet)")
