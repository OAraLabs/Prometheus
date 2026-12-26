"""OrchestrationMiddlewarePipeline — unified coordinator & subagent middleware chain."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prometheus.orchestration.circuit_breaker import LoopCircuitBreakerMiddleware
from prometheus.orchestration.config import OrchestrationConfig
from prometheus.orchestration.handoff_compactor import HandoffEnvelopeCompactor
from prometheus.orchestration.mutation_budget import FileMutationBudgetGuard
from prometheus.orchestration.notification_router import ReactiveNotificationRouter
from prometheus.orchestration.resource_lease import ResourceLeaseRegistry
from prometheus.orchestration.sampler_guard import SamplerGuard, SamplerGuardDecision
from prometheus.orchestration.shared_read_cache import SharedReadCacheMiddleware
from prometheus.orchestration.sleep_guard import ZeroSleepPollingGuard
from prometheus.orchestration.spawn_gates import (
    CapabilityTierGateMiddleware,
    SpawnDeduplicatorMiddleware,
)
from prometheus.orchestration.task_watchdog import TaskWatchdogMiddleware
from prometheus.orchestration.types import (
    HandoffEnvelope,
    PostToolAction,
    SpawnDecision,
    SpawnRequest,
    ToolCallEvent,
    ToolGateDecision,
    ToolOutcomeEvent,
)


class OrchestrationMiddlewarePipeline:
    """Composes P0 (and optional P1) orchestration middlewares cleanly onto Prometheus hooks."""

    def __init__(
        self,
        config: OrchestrationConfig | None = None,
        *,
        workspace_root: Path | None = None,
        circuit_breaker: LoopCircuitBreakerMiddleware | None = None,
        task_watchdog: TaskWatchdogMiddleware | None = None,
        handoff_compactor: HandoffEnvelopeCompactor | None = None,
        capability_tier_gate: CapabilityTierGateMiddleware | None = None,
        spawn_deduplicator: SpawnDeduplicatorMiddleware | None = None,
        zero_sleep_polling: ZeroSleepPollingGuard | None = None,
        sampler_guard: SamplerGuard | None = None,
        shared_read_cache: Any | None = None,
        file_mutation_budget: Any | None = None,
        resource_lease_registry: Any | None = None,
        notification_router: Any | None = None,
    ) -> None:
        self.config = config or OrchestrationConfig(enabled=True)
        self.workspace_root = workspace_root
        self.circuit_breaker = circuit_breaker or LoopCircuitBreakerMiddleware(
            self.config.circuit_breaker
        )
        self.task_watchdog = task_watchdog or TaskWatchdogMiddleware(self.config.task_watchdog)
        self.handoff_compactor = handoff_compactor or HandoffEnvelopeCompactor(
            self.config.handoff_compactor,
            workspace_root=workspace_root,
        )
        self.capability_tier_gate = capability_tier_gate or CapabilityTierGateMiddleware(
            self.config.capability_tier_gate
        )
        self.spawn_deduplicator = spawn_deduplicator or SpawnDeduplicatorMiddleware(
            self.config.spawn_deduplicator
        )
        self.zero_sleep_polling = zero_sleep_polling or ZeroSleepPollingGuard(
            self.config.zero_sleep_polling
        )
        self.sampler_guard = sampler_guard or SamplerGuard(self.config.sampler_guard)
        # P1 middlewares — always instantiated from config (individually togglable).
        self.shared_read_cache: SharedReadCacheMiddleware = (
            shared_read_cache
            if shared_read_cache is not None
            else SharedReadCacheMiddleware(
                self.config.shared_read_cache, workspace_root=workspace_root
            )
        )
        self.file_mutation_budget: FileMutationBudgetGuard = (
            file_mutation_budget
            if file_mutation_budget is not None
            else FileMutationBudgetGuard(self.config.file_mutation_budget)
        )
        self.resource_lease_registry: ResourceLeaseRegistry = (
            resource_lease_registry
            if resource_lease_registry is not None
            else ResourceLeaseRegistry(
                self.config.resource_lease, workspace_root=workspace_root
            )
        )
        self.notification_router: ReactiveNotificationRouter = (
            notification_router
            if notification_router is not None
            else ReactiveNotificationRouter(self.config.reactive_notifications)
        )

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def pre_spawn(
        self,
        request: SpawnRequest,
        *,
        candidate_task_id: str,
    ) -> SpawnDecision:
        """Run pre_spawn chain: Deduplicator -> CapabilityTierGate -> ReadCache -> Lease."""
        decision = SpawnDecision(
            allowed=True,
            effective_agent_type=request.agent_type,
            effective_tools=list(request.tools_subset) if request.tools_subset is not None else None,
            effective_model=request.model,
            effective_max_turns=request.max_turns,
            effective_prompt=request.system_prompt,
        )
        if not self.config.enabled:
            return decision

        # 1. Deduplicate exact / near-duplicate spawns first.
        decision = self.spawn_deduplicator.evaluate(
            request, decision, candidate_task_id=candidate_task_id
        )
        if decision.deduplicated or not decision.allowed:
            return decision

        # 2. Enforce read_only_explore default unless WriteIntentContract supplied.
        decision = self.capability_tier_gate.evaluate(request, decision)
        if not decision.allowed:
            self.spawn_deduplicator.discard(request.parent_session_id, candidate_task_id)
            return decision

        # 3. P1: Attach compact shared context manifest if SharedReadCacheMiddleware is wired.
        if self.shared_read_cache is not None:
            manifest = self.shared_read_cache.build_spawn_manifest(
                request.parent_session_id,
                named_files=request.target_files
                or (request.write_intent.target_files if request.write_intent else ()),
            )
            if manifest is not None:
                decision.shared_context_manifest = manifest

        # 4. P1: Acquire isolated port block & advisory locks if ResourceLeaseRegistry is wired.
        if self.resource_lease_registry is not None and decision.tier == "mutating_worker":
            locks = tuple(request.metadata.get("resource_locks") or ())
            lease = self.resource_lease_registry.acquire(
                worker_id=candidate_task_id,
                parent_session_id=request.parent_session_id,
                locks=locks,
            )
            if lease is None:
                self.spawn_deduplicator.discard(request.parent_session_id, candidate_task_id)
                decision.allowed = False
                decision.reason = "Resource lock contention: requested branch/PR lock is held by another worker."
                return decision
            decision.resource_lease = lease
            decision.metadata["resource_env"] = lease.env

        # 5. P1: Bind WriteIntentContract.verification_cmd into FileMutationBudgetGuard.
        if (
            self.file_mutation_budget is not None
            and decision.tier == "mutating_worker"
            and request.write_intent is not None
            and request.write_intent.verification_cmd
        ):
            self.file_mutation_budget.set_verification_cmd(
                candidate_task_id, request.write_intent.verification_cmd
            )

        return decision

    def pre_tool_call(self, event: ToolCallEvent) -> ToolGateDecision:
        """Run pre_tool_call chain: CircuitBreaker/ReadBeforeEdit -> SleepGuard -> MutationBudget -> ReadCache."""
        if not self.config.enabled:
            return ToolGateDecision(allowed=True)

        dec = self.circuit_breaker.pre_tool_call(event)
        if not dec.allowed:
            return dec

        dec = self.zero_sleep_polling.pre_tool_call(event)
        if not dec.allowed:
            return dec

        if self.file_mutation_budget is not None:
            dec = self.file_mutation_budget.pre_tool_call(event)
            if not dec.allowed:
                return dec

        if self.shared_read_cache is not None:
            dec = self.shared_read_cache.pre_tool_call(event)
            if not dec.allowed or dec.short_circuit_output is not None:
                return dec

        return ToolGateDecision(allowed=True)

    def post_tool_call(self, event: ToolOutcomeEvent) -> PostToolAction:
        """Run post_tool_call chain: CircuitBreaker -> MutationBudget -> ReadCache."""
        if not self.config.enabled:
            return PostToolAction(halt=False, status="ok")

        action = self.circuit_breaker.post_tool_call(event)
        if action.halt:
            return action

        if self.shared_read_cache is not None:
            self.shared_read_cache.post_tool_call(event)

        if self.file_mutation_budget is not None:
            budget_action = self.file_mutation_budget.post_tool_call(event)
            if budget_action.halt or budget_action.injected_note:
                return budget_action

        return action

    def post_subagent_complete(
        self,
        *,
        parent_session_id: str,
        task_id: str,
        raw_output: str,
        status: str = "completed",
        files_changed: list[str] | tuple[str, ...] | None = None,
        test_result: str | None = None,
        key_findings: list[str] | tuple[str, ...] | None = None,
        workspace_root: Path | None = None,
        cached_result_obj: Any | None = None,
    ) -> HandoffEnvelope:
        """Compact worker return envelope, update dedup cache, release leases, update watchdog."""
        envelope = self.handoff_compactor.compact(
            task_id=task_id,
            raw_output=raw_output,
            status=status,
            files_changed=files_changed,
            test_result=test_result,
            key_findings=key_findings,
            workspace_root=workspace_root or self.workspace_root,
        )
        self.spawn_deduplicator.record_result(
            parent_session_id,
            task_id,
            cached_result_obj if cached_result_obj is not None else envelope,
            success=(status == "completed"),
        )
        self.task_watchdog.complete(task_id, status=status)
        if self.resource_lease_registry is not None:
            self.resource_lease_registry.release(task_id)
        if self.notification_router is not None:
            self.notification_router.record_completion(
                task_id=task_id,
                parent_session_id=parent_session_id,
                status=status,
                summary=envelope.inline_text[:400],
                artifact_path=envelope.artifact_path,
            )
        return envelope

    def pre_model_call(
        self,
        *,
        model: str,
        p_none: float | None,
        tools: list[dict[str, Any]],
        existing_logit_bias: dict[str, float] | None = None,
    ) -> SamplerGuardDecision:
        """Evaluate System-1 P(__none__) sampler guard before dispatching an OpenAI/vLLM call."""
        if not self.config.enabled:
            return SamplerGuardDecision(
                triggered=False,
                effective_tools=list(tools),
                logit_bias=dict(existing_logit_bias) if existing_logit_bias else None,
                p_none=p_none,
            )
        return self.sampler_guard.evaluate(
            model=model,
            p_none=p_none,
            tools=tools,
            existing_logit_bias=existing_logit_bias,
        )

    def on_session_close(self, session_id: str) -> dict[str, Any]:
        """Tear down session-scoped state and auto-reap owned non-daemon tasks."""
        reaped = self.task_watchdog.on_session_close(session_id)
        self.circuit_breaker.clear_session(session_id)
        self.spawn_deduplicator.clear_session(session_id)
        if self.shared_read_cache is not None:
            self.shared_read_cache.clear_session(session_id)
        if self.file_mutation_budget is not None:
            self.file_mutation_budget.clear_session(session_id)
        if self.resource_lease_registry is not None:
            self.resource_lease_registry.release_session(session_id)
        return {"session_id": session_id, "reaped_tasks": reaped}


def make_default_orchestration_pipeline(
    config: dict[str, Any] | None = None,
    *,
    workspace_root: Path | None = None,
) -> OrchestrationMiddlewarePipeline | None:
    """Build the daemon's orchestration middleware pipeline (opt-out, ON by default).

    Set ``orchestration_middleware.enabled: false`` in ``prometheus.yaml`` to disable.
    Individual middlewares remain independently togglable under ``orchestration_middleware``.
    """
    from prometheus.orchestration.config import load_orchestration_config

    parsed = load_orchestration_config(config, default_enabled=True)
    if not parsed.enabled:
        return None
    return OrchestrationMiddlewarePipeline(parsed, workspace_root=workspace_root)
