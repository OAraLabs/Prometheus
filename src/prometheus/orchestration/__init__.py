"""Multi-agent orchestration hardening middlewares for Prometheus."""

from prometheus.orchestration.circuit_breaker import LoopCircuitBreakerMiddleware
from prometheus.orchestration.config import (
    DEFAULT_SAMPLER_GUARD_PROFILES,
    CapabilityTierGateConfig,
    FileMutationBudgetConfig,
    HandoffCompactorConfig,
    LoopCircuitBreakerConfig,
    OrchestrationConfig,
    ReactiveNotificationConfig,
    ResourceLeaseConfig,
    SamplerGuardConfig,
    SamplerGuardProfile,
    SharedReadCacheConfig,
    SpawnDeduplicatorConfig,
    TaskWatchdogConfig,
    ZeroSleepPollingConfig,
    load_orchestration_config,
)
from prometheus.orchestration.handoff_compactor import HandoffEnvelopeCompactor
from prometheus.orchestration.mutation_budget import FileMutationBudgetGuard
from prometheus.orchestration.notification_router import ReactiveNotificationRouter
from prometheus.orchestration.pipeline import (
    OrchestrationMiddlewarePipeline,
    make_default_orchestration_pipeline,
)
from prometheus.orchestration.resource_lease import ResourceLeaseRegistry
from prometheus.orchestration.sampler_guard import (
    SamplerGuard,
    SamplerGuardDecision,
    extract_p_none,
)
from prometheus.orchestration.shared_read_cache import (
    SharedReadCacheMiddleware,
    compute_git_blob_sha,
    extract_symbol_outline,
)
from prometheus.orchestration.sleep_guard import (
    ZeroSleepPollingGuard,
    detect_sleep_polling,
)
from prometheus.orchestration.spawn_gates import (
    CapabilityTierGateMiddleware,
    SpawnDeduplicatorMiddleware,
)
from prometheus.orchestration.task_watchdog import TaskWatchdogMiddleware
from prometheus.orchestration.types import (
    BatchCompletionEvent,
    ExitGateDecision,
    HandoffEnvelope,
    PostToolAction,
    ResourceLease,
    SharedReadSlice,
    SpawnDecision,
    SpawnRequest,
    StallWarning,
    TaskCompletionNotification,
    TaskLease,
    TaskReapResult,
    ToolCallEvent,
    ToolGateDecision,
    ToolOutcomeEvent,
    WriteIntentContract,
)

__all__ = [
    "BatchCompletionEvent",
    "CapabilityTierGateConfig",
    "CapabilityTierGateMiddleware",
    "DEFAULT_SAMPLER_GUARD_PROFILES",
    "ExitGateDecision",
    "FileMutationBudgetConfig",
    "FileMutationBudgetGuard",
    "HandoffCompactorConfig",
    "HandoffEnvelope",
    "HandoffEnvelopeCompactor",
    "LoopCircuitBreakerConfig",
    "LoopCircuitBreakerMiddleware",
    "OrchestrationConfig",
    "OrchestrationMiddlewarePipeline",
    "PostToolAction",
    "ReactiveNotificationConfig",
    "ReactiveNotificationRouter",
    "ResourceLease",
    "ResourceLeaseConfig",
    "ResourceLeaseRegistry",
    "SamplerGuard",
    "SamplerGuardConfig",
    "SamplerGuardDecision",
    "SamplerGuardProfile",
    "SharedReadCacheConfig",
    "SharedReadCacheMiddleware",
    "SharedReadSlice",
    "SpawnDecision",
    "SpawnDeduplicatorConfig",
    "SpawnDeduplicatorMiddleware",
    "SpawnRequest",
    "StallWarning",
    "TaskCompletionNotification",
    "TaskLease",
    "TaskReapResult",
    "TaskWatchdogConfig",
    "TaskWatchdogMiddleware",
    "ToolCallEvent",
    "ToolGateDecision",
    "ToolOutcomeEvent",
    "WriteIntentContract",
    "ZeroSleepPollingConfig",
    "ZeroSleepPollingGuard",
    "compute_git_blob_sha",
    "detect_sleep_polling",
    "extract_p_none",
    "extract_symbol_outline",
    "load_orchestration_config",
    "make_default_orchestration_pipeline",
]
