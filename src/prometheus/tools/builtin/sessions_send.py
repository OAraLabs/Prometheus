# Provenance: pattern-inspired by openclaw/openclaw sessions-send-tool.ts
#             (concept/tool-name only; no code derived)
# Implementation: original Prometheus BaseTool wrapping the task manager

"""Send a message to a running agent session."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class SessionsSendInput(BaseModel):
    """Arguments for sending a message to a session."""

    task_id: str = Field(description="ID of the target task/session")
    message: str = Field(description="Message to send to the session's stdin")


class SessionsSendTool(BaseTool):
    """Send a message to a running background task or agent session."""

    name = "sessions_send"
    description = (
        "Send a text message to a running agent session (by task ID). "
        "The message is written to the session's stdin."
    )
    input_model = SessionsSendInput
    find_me = ("send a message to a running agent session", "steer a background session")

    async def execute(
        self, arguments: SessionsSendInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.engine.tool_context import is_bot_run_context
        from prometheus.memory.session_kind import is_bot_session

        manager = get_task_manager()
        # v1 bot-to-bot messaging rule (WP-X.48 / B-6): a bot run may never message
        # another bot session directly (either by bot:* session id OR by a real
        # BackgroundTaskManager task_id whose owning session_id is a bot:* session).
        meta_sid = (
            context.metadata.get("session_id")
            if isinstance(getattr(context, "metadata", None), dict)
            else None
        )
        sender_is_bot = is_bot_run_context() or is_bot_session(
            meta_sid if isinstance(meta_sid, str) else None
        )
        get_task = getattr(manager, "get_task", None)
        target_task = get_task(arguments.task_id) if callable(get_task) else None
        target_sid = getattr(target_task, "session_id", None) if target_task is not None else None
        target_is_bot = is_bot_session(arguments.task_id) or (
            isinstance(target_sid, str) and is_bot_session(target_sid)
        )
        if sender_is_bot and target_is_bot:
            return ToolResult(
                output="sessions_send refused: bot-to-bot messaging is disabled in v1.",
                is_error=True,
            )
        try:
            await manager.write_to_task(arguments.task_id, arguments.message)
        except (KeyError, ValueError) as exc:
            return ToolResult(output=f"sessions_send failed: {exc}", is_error=True)
        return ToolResult(output=f"Message sent to session {arguments.task_id}.")
