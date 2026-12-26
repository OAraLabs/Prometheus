"""OrchestrationMiddlewarePipeline — opt-in, run-scoped, hint-only guards and handoff compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prometheus.orchestration.config import OrchestrationConfig, load_orchestration_config
from prometheus.orchestration.guards import RunGuards
from prometheus.orchestration.handoff_compactor import HandoffEnvelopeCompactor
from prometheus.orchestration.types import HandoffEnvelope, ToolHint


class OrchestrationMiddlewarePipeline:
    """Thin coordinator of run-scoped advisory tool guards and bounded subagent handoffs."""

    def __init__(
        self,
        config: OrchestrationConfig | None = None,
        *,
        workspace_root: Path | None = None,
        guards: RunGuards | None = None,
        handoff_compactor: HandoffEnvelopeCompactor | None = None,
    ) -> None:
        self.config = config or OrchestrationConfig(enabled=False)
        self.workspace_root = workspace_root
        self.guards = guards or RunGuards(
            error_loop=self.config.error_loop,
            read_before_edit=self.config.read_before_edit,
            sleep_polling=self.config.sleep_polling,
        )
        self.handoff_compactor = handoff_compactor or HandoffEnvelopeCompactor(
            self.config.handoff_compactor,
            workspace_root=workspace_root,
        )

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def new_run_key(self) -> str:
        """Mint a fresh run-scoped key for one ``run_loop`` invocation."""
        return self.guards.new_run_key()

    def end_run(self, run_key: str) -> None:
        """Free all state held for *run_key*."""
        self.guards.end_run(run_key)

    def inspect_before_execute(
        self,
        run_key: str,
        *,
        tool_name: str,
        tool_input: dict[str, Any],
        cwd: str = "",
        decided_path: str | None = None,
    ) -> list[ToolHint]:
        """Return pre-execution advisory hints (called AFTER permission check; never blocks)."""
        if not self.config.enabled:
            return []
        return self.guards.inspect_before_execute(
            run_key,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            decided_path=decided_path,
        )

    def observe_after_execute(
        self,
        run_key: str,
        *,
        tool_name: str,
        tool_input: dict[str, Any],
        output: str,
        is_error: bool,
        cwd: str = "",
        decided_path: str | None = None,
    ) -> list[ToolHint]:
        """Update run state and return post-execution advisory hints (never blocks)."""
        if not self.config.enabled:
            return []
        return self.guards.observe_after_execute(
            run_key,
            tool_name=tool_name,
            tool_input=tool_input,
            output=output,
            is_error=is_error,
            cwd=cwd,
            decided_path=decided_path,
        )

    def compact_subagent_report(
        self,
        *,
        task_id: str,
        raw_output: str,
        status: str = "completed",
        workspace_root: Path | None = None,
    ) -> HandoffEnvelope:
        """Compact oversized subagent reports inside the workspace and clean up old files."""
        raw_text = raw_output or ""
        if not self.config.enabled:
            return HandoffEnvelope(
                status=status,
                files_changed=(),
                test_result="not_reported",
                key_findings=(),
                artifact_path=None,
                inline_text=raw_text,
                spilled=False,
                raw_chars=len(raw_text),
            )
        return self.handoff_compactor.compact(
            task_id=task_id,
            raw_output=raw_text,
            status=status,
            workspace_root=workspace_root or self.workspace_root,
        )


def make_default_orchestration_pipeline(
    config: dict[str, Any] | None = None,
    *,
    workspace_root: Path | None = None,
) -> OrchestrationMiddlewarePipeline | None:
    """Build the daemon's orchestration pipeline strictly from ``orchestration_middleware.enabled: true``.

    Returns ``None`` whenever ``orchestration_middleware.enabled`` is not explicitly ``True``.
    """
    parsed = load_orchestration_config(config)
    if not parsed.enabled:
        return None
    return OrchestrationMiddlewarePipeline(parsed, workspace_root=workspace_root)
