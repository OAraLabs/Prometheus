# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/tools/base.py
# License: MIT
# Modified: renamed imports (openharness → prometheus);
#           added to_openai_schema() for llama.cpp / OpenAI-compatible function calling;
#           added list_schemas() alias and list_schemas_for_task() for dynamic tool loading;
#           added advertised() so a tool's description and schema are built together

"""Tool abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel


@dataclass
class ToolExecutionContext:
    """Shared execution context for tool invocations."""

    cwd: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """Normalized tool execution result."""

    output: str
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseTool(ABC):
    """Base class for all Prometheus tools."""

    name: str
    description: str
    input_model: type[BaseModel]
    example_call: dict[str, Any] | None = None  # Static example for error feedback
    # M5: per-tool override for the agent loop's execution timeout. None means
    # "use LoopContext.tool_timeout_seconds". Tools that legitimately run longer
    # than the global default (e.g. a full test run) set a larger value here.
    execution_timeout_seconds: float | None = None
    # One or two plain-language requests this tool answers ("schedule a
    # recurring job"). tool_search ranks on them, so a model that describes
    # the job finds the tool (audit 2026-10-16). Never sent in the schema.
    find_me: tuple[str, ...] = ()

    @abstractmethod
    async def execute(self, arguments: BaseModel, context: ToolExecutionContext) -> ToolResult:
        """Execute the tool."""

    def requires_owner_approval(self, arguments: BaseModel) -> str | None:
        """Why this call needs the owner's own approval, whatever the mode or a remembered grant says; None if not.

        The agent loop sends such a call to the approval queue with this reason and the call's arguments, and runs it
        only if the owner says yes. A call made with no approval channel is refused.
        """
        return None

    def is_read_only(self, arguments: BaseModel) -> bool:
        """Return whether the invocation is read-only."""
        del arguments
        return False

    def advertised(self) -> tuple[str, dict[str, Any]]:
        """The description and input schema this tool is advertised with, worked out together in one call.

        One hook for both schema formats. A tool whose schema depends on who is asking (``vault_search`` and
        ``vault_read`` name the libraries the run may see) overrides it, so its description and its schema are
        built from the same inputs at the same moment and cannot disagree.
        """
        return self.description, self.input_model.model_json_schema()

    def to_api_schema(self) -> dict[str, Any]:
        """Return the tool schema in Anthropic Messages API format."""
        description, input_schema = self.advertised()
        return {
            "name": self.name,
            "description": description,
            "input_schema": input_schema,
        }

    def to_openai_schema(self) -> dict[str, Any]:
        """Return the tool schema in OpenAI function-calling format (for llama.cpp)."""
        description, parameters = self.advertised()
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": description,
                "parameters": parameters,
            },
        }


def declared_read_only(tool: BaseTool) -> bool:
    """Whether *tool* declares itself read-only for a call it knows nothing about: ``is_read_only(None)``.

    Fail closed: a tool whose answer depends on its arguments reads them off ``None`` and raises, and that is
    "not read-only". One rule for the loop's repeat detector and ``GET /api/sessions/{id}/toolsets``.
    """
    try:
        return bool(tool.is_read_only(None))  # type: ignore[arg-type]
    except Exception:
        return False


class ToolRegistry:
    """Map tool names to implementations."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance."""
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        """Remove a tool by name; True if it was present.

        #332: exists for the MCP REST lifecycle — a disabled/deleted
        server's tools must become structurally absent, not
        registered-then-hidden. Builtin registration never calls this.
        """
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> BaseTool | None:
        """Return a registered tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        """Return all registered tools."""
        return list(self._tools.values())

    def to_api_schema(self) -> list[dict[str, Any]]:
        """Return all tool schemas in Anthropic API format."""
        return [tool.to_api_schema() for tool in self._tools.values()]

    def list_schemas(self) -> list[dict[str, Any]]:
        """Alias for to_api_schema() — returns all tool schemas in Anthropic format."""
        return self.to_api_schema()

    def to_openai_schemas(self) -> list[dict[str, Any]]:
        """Return all tool schemas in OpenAI function-calling format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def schemas_for_names(self, names: list[str]) -> list[dict[str, Any]]:
        """Return tool schemas for the given tool names (preserving order)."""
        return [
            self._tools[n].to_api_schema()
            for n in names
            if n in self._tools
        ]

    def list_schemas_for_task(self, task_description: str) -> list[dict[str, Any]]:
        """Return tool schemas relevant to the given task description.

        Uses simple keyword matching against tool names and descriptions.
        Falls back to all schemas if no match is found.
        """
        words = set(task_description.lower().split())
        matched: list[BaseTool] = []
        for tool in self._tools.values():
            haystack = f"{tool.name} {tool.description}".lower()
            if any(word in haystack for word in words):
                matched.append(tool)
        if not matched:
            return self.to_api_schema()
        return [tool.to_api_schema() for tool in matched]
