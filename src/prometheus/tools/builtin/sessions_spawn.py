# Provenance: pattern-inspired by openclaw/openclaw sessions-spawn-tool.ts
#             (concept/tool-name only; no code derived)
# Implementation: original Prometheus BaseTool wrapping the task manager

"""Spawn a new agent session."""

from __future__ import annotations

from pydantic import BaseModel, Field

from prometheus.tasks.manager import get_task_manager
from prometheus.tasks.worker_route import WorkerRouteRefused, plan_spawn
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class SessionsSpawnInput(BaseModel):
    """Arguments for spawning a new session."""

    prompt: str = Field(description="Initial prompt for the new agent session")
    description: str = Field(
        default="agent session", description="Short description of the session"
    )
    # The advertised text is pinned by the parity recording; the RULE is in
    # tasks/worker_route.py: a worker runs on its conversation's model or on
    # workers.model, and any other value here is refused with that reason.
    model: str | None = Field(
        default=None, description="Model override for this session"
    )


class SessionsSpawnTool(BaseTool):
    """Spawn a new agent session as a background task."""

    name = "sessions_spawn"
    description = (
        "Create a new background agent session with the given prompt. "
        "Returns the session/task ID for tracking."
    )
    input_model = SessionsSpawnInput
    find_me = ("start a background agent session", "spawn an agent session")

    async def execute(
        self, arguments: SessionsSpawnInput, context: ToolExecutionContext
    ) -> ToolResult:
        # Bot child-run confinement (WP-X.48): out-of-process worker processes
        # do not inherit in-process BotMemoryScope, per-bot grants, or extra_critical.
        from prometheus.engine.tool_context import is_bot_run_context

        if is_bot_run_context():
            return ToolResult(
                output=(
                    "sessions_spawn refused: bot runs cannot spawn out-of-process "
                    "background workers because worker processes do not inherit bot "
                    "memory scope, per-bot grants, or extra_critical rules."
                ),
                is_error=True,
            )
        # A worker process has every tool, so a conversation whose profile limits its tools does not start one.
        from prometheus.config.profiles import spawn_refusal

        _refused = spawn_refusal("sessions_spawn", starts="worker")
        if _refused:
            return ToolResult(output=_refused, is_error=True)
        manager = get_task_manager()
        # The worker runs on this turn's route, or on the one the operator set;
        # never on one the model picked, and never on a substitute.
        try:
            plan = plan_spawn(context.metadata, requested_model=arguments.model)
        except WorkerRouteRefused as exc:
            return ToolResult(output=f"sessions_spawn refused: {exc}", is_error=True)
        # The worker reports back to the turn's own conversation (Will's
        # ruling D4); it used to record no session at all, so nothing ever did.
        from prometheus.tasks.reengage import conversation_of
        from prometheus.tools.builtin.task_create import _notify_target_from_session

        conversation = conversation_of(context.metadata)
        try:
            task = await manager.create_agent_task(
                prompt=arguments.prompt,
                description=arguments.description,
                cwd=context.cwd,
                session_id=conversation,
                notify_target=_notify_target_from_session(conversation),
                on_complete="reengage",
                route=plan.key,
                metadata=plan.record(),
                # One brief, one turn, then exit with a result (cli/worker.py).
                worker=True,
            )
        except (ValueError, RuntimeError) as exc:
            return ToolResult(output=f"sessions_spawn failed: {exc}", is_error=True)
        return ToolResult(
            output=f"Session spawned: {task.id} — {task.description}. {plan.note()}",
            metadata={"task_id": task.id, "worker_route": plan.key},
        )
