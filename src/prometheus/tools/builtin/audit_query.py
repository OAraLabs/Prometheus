"""Audit Query Tool — inspect security decisions from within Prometheus.

Source: Prometheus (OAra Labs)
License: MIT
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from prometheus.permissions.audit import AuditDecision, AuditLogger
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult


class AuditQueryInput(BaseModel):
    """Arguments for the audit_query tool."""

    limit: int = Field(default=20, ge=1, le=100, description="Number of entries to return")
    decision: str = Field(
        default="all",
        description="Filter by decision type: 'allow', 'deny', or 'all'",
    )
    tool: str | None = Field(default=None, description="Filter by tool name (e.g., 'bash')")


class AuditQueryTool(BaseTool):
    """Query the permission audit log to debug blocked actions."""

    name = "audit_query"
    description = "Query recent security gate decisions. Use to debug why something was blocked."
    input_model = AuditQueryInput

    def __init__(self, audit_logger: AuditLogger) -> None:
        self._audit = audit_logger

    def is_read_only(self, arguments: AuditQueryInput) -> bool:
        return True

    async def execute(
        self,
        arguments: AuditQueryInput,
        context: ToolExecutionContext,
    ) -> ToolResult:
        # Bot isolation (WP-X.48 follow-up): the daemon's security audit log is
        # shared across the owner and every bot (no per-bot scoping on stored
        # rows or 24h stats), so bot runs must never inspect it.
        from prometheus.engine.tool_context import is_bot_run_context

        if is_bot_run_context():
            return ToolResult(
                output="audit_query refused: bots cannot inspect the daemon's security audit log.",
                is_error=True,
            )

        decision_filter = None
        if arguments.decision == "deny":
            decision_filter = AuditDecision.DENY
        elif arguments.decision == "allow":
            decision_filter = AuditDecision.ALLOW

        entries = self._audit.query_recent(
            limit=arguments.limit,
            decision=decision_filter,
            tool_name=arguments.tool,
        )

        if not entries:
            return ToolResult(output="No audit entries found.")

        lines = [f"Recent security decisions ({len(entries)}):"]
        lines.append("")

        for e in entries:
            ts = datetime.fromtimestamp(e.timestamp).strftime("%m-%d %H:%M:%S")
            icon = "ok" if e.decision == AuditDecision.ALLOW else "DENY"
            # A safety check's reason is withheld here as it is from the refused call's own result: the model asking
            # this tool would otherwise learn which spelling the check caught. The owner's audit views show it.
            if getattr(e, "safety", False):
                from prometheus.permissions.checker import SAFETY_CHECK_TEXT

                shown = SAFETY_CHECK_TEXT
            else:
                shown = e.reason
            lines.append(f"[{ts}] {icon:4} {e.decision.value:16} {e.tool_name:15} {shown}")

        # Stats summary
        stats = self._audit.stats(hours=24)
        lines.append("")
        parts = [f"{k}={v}" for k, v in sorted(stats.items())]
        lines.append(f"Last 24h: {', '.join(parts) if parts else 'no entries'}")

        return ToolResult(output="\n".join(lines))
