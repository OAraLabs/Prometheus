"""SymbioteHarvestTool — agent-facing trigger for the SYMBIOTE Harvest phase.

Source: Novel code for Prometheus GRAFT-SYMBIOTE Sprint Session A.
License: MIT

Trust level: 1 (clones a remote repo to disk and reads its files; should
be approval-gated by the calling layer — e.g. the /symbiote Telegram flow
uses ApprovalQueue.request_approval before invoking this tool).
"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel, Field

from prometheus.symbiote import get_coordinator
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

log = logging.getLogger(__name__)


class SymbioteHarvestInput(BaseModel):
    candidate: str = Field(..., description="full_name of an approved scout candidate")
    session_id: str | None = Field(
        None, description="Session to attach to (defaults to the active one)"
    )


class SymbioteHarvestTool(BaseTool):
    name = "symbiote_harvest"
    description = (
        "Clone an approved GitHub repository, scan its source, extract "
        "relevant modules. Requires Trust Level 1 approval upstream."
    )
    input_model = SymbioteHarvestInput
    find_me = ("harvest code from a GitHub repository", "clone and scan an approved repository")
    example_call = {"candidate": "owner/repo"}

    def is_read_only(self, arguments: BaseModel) -> bool:
        del arguments
        return False

    def requires_owner_approval(self, arguments: BaseModel) -> str | None:
        # The owner's own approval on every call, whatever the mode or a remembered grant says. This tool used
        # to approve the step itself (coordinator.approve_*), and with no path or command the gate auto-allowed
        # it in every mode, so text the model read could drive scout, harvest and graft to code running in the
        # daemon. A call with no approval channel (a worker, cron) is refused.
        del arguments
        return ("symbiote_harvest clones an outside repository and plans code from it: the same step /symbiote approve puts behind the owner's approval, so it runs only if the owner approves")

    async def execute(
        self,
        arguments: BaseModel,
        context: ToolExecutionContext,
    ) -> ToolResult:
        del context
        from prometheus.engine.tool_context import OWNER_APPROVED

        if not OWNER_APPROVED.get():
            # Checked here as well as in the loop: with the gate off, or called outside the agent loop, there is no
            # approval step in front of this, and the step still must not run.
            return ToolResult(
                output="Not started: a SYMBIOTE harvest needs the owner's approval, and none was given for this call.",
                is_error=True,
            )
        args = arguments
        assert isinstance(args, SymbioteHarvestInput)
        coordinator = get_coordinator()
        if coordinator is None:
            return ToolResult(
                output="SYMBIOTE is not active. Set symbiote.enabled in config.",
                is_error=True,
            )
        session_id = args.session_id
        if session_id is None:
            active = coordinator.get_status()
            if active is None:
                return ToolResult(
                    output="No active SYMBIOTE session. Run symbiote_scout first.",
                    is_error=True,
                )
            session_id = active.session_id
        try:
            session = await coordinator.approve_scout(session_id, args.candidate)
        except RuntimeError as exc:
            return ToolResult(output=str(exc), is_error=True)
        except Exception as exc:
            log.exception("SymbioteHarvestTool: harvest failed")
            return ToolResult(output=f"Harvest failed: {exc}", is_error=True)
        payload = {
            "session_id": session.session_id,
            "phase": session.phase.value,
            "harvest_report": session.harvest_report,
            "error": session.error or None,
        }
        return ToolResult(output=json.dumps(payload, indent=2, ensure_ascii=False))
