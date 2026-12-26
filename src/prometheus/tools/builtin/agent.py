# Source: OpenHarness (HKUDS/OpenHarness) tools/agent_tool.py
# License: MIT
# Modified: adapted to Prometheus's BaseTool interface, uses SubagentSpawner

"""Agent tool — spawn a subagent as a tool call."""

from __future__ import annotations


from pydantic import BaseModel, ConfigDict, Field

from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class AgentToolInput(BaseModel):
    """Arguments for the Agent tool."""

    model_config = ConfigDict(extra="allow")

    description: str = Field(description="Short description (3-5 words) of the subagent task.")
    prompt: str = Field(description="Full task prompt for the subagent.")
    subagent_type: str = Field(
        default="general-purpose",
        description="Agent type: general-purpose, explorer, planner, worker, verification.",
    )
    model: str | None = Field(default=None, description="Override model for this subagent.")


class AgentTool(BaseTool):
    """Spawn a subagent to handle a task in isolated context."""

    name = "agent"
    description = (
        "Launch a subagent to handle a complex task autonomously. "
        "The subagent runs with isolated context and returns its result."
    )
    input_model = AgentToolInput
    find_me = ("delegate a task to a sub-agent", "run a subagent on part of the work")

    async def execute(
        self,
        arguments: AgentToolInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        spawner = context.metadata.get("subagent_spawner")
        if spawner is None:
            return ToolResult(
                output="SubagentSpawner not configured — cannot spawn subagents.",
                is_error=True,
            )

        result = await spawner.spawn(
            task=arguments.prompt,
            agent_type=arguments.subagent_type,
            model=arguments.model,
            # The calling turn's conversation, which the subagent's telemetry
            # id is derived from (descriptive only) — none for an ephemeral turn.
            parent_session_id=None if context.metadata.get("ephemeral")
            else context.metadata.get("effective_session_id"),
            write_intent=getattr(arguments, "write_intent", None),
            force_respawn=bool(getattr(arguments, "force_respawn", False)),
        )

        if not result.success:
            return ToolResult(
                output=f"Subagent {result.agent_id} failed: {result.error}",
                is_error=True,
            )

        return ToolResult(
            output=result.text,
            metadata={
                "agent_id": result.agent_id,
                "agent_type": result.agent_type,
                "turns": result.turns,
            },
        )
