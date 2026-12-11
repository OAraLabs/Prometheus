"""Tool for updating task metadata."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class TaskUpdateToolInput(BaseModel):
    """Arguments for task updates."""

    task_id: str = Field(description="Task identifier.")
    description: str | None = Field(default=None, description="Updated description.")
    progress: int | None = Field(default=None, ge=0, le=100, description="Progress 0-100.")
    status_note: str | None = Field(default=None, description="Short human-readable note.")


class TaskUpdateTool(BaseTool):
    """Update task description, progress, or status note."""

    name = "task_update"
    description = "Update a task's description, progress percentage, or status note."
    input_model = TaskUpdateToolInput
    find_me = ("update a task's progress", "set a task status note")

    async def execute(self, arguments: TaskUpdateToolInput, context: ToolExecutionContext) -> ToolResult:
        del context
        from prometheus.engine.tool_context import is_bot_run_context
        from prometheus.tools.bot_memory_access import bot_task_allowed

        manager = get_task_manager()
        if is_bot_run_context():
            task_rec = manager.get_task(arguments.task_id)
            if task_rec is None or not bot_task_allowed(task_rec):
                return ToolResult(output=f"No task found with ID: {arguments.task_id}", is_error=True)
        try:
            task = manager.update_task(
                arguments.task_id,
                description=arguments.description,
                progress=arguments.progress,
                status_note=arguments.status_note,
            )
        except ValueError as exc:
            return ToolResult(output=str(exc), is_error=True)
        parts = [f"Updated {task.id}"]
        if arguments.description:
            parts.append(f"description={task.description!r}")
        if arguments.progress is not None:
            parts.append(f"progress={task.metadata.get('progress', '')}%")
        if arguments.status_note:
            parts.append(f"note={task.metadata.get('status_note', '')!r}")
        return ToolResult(output=" ".join(parts))
