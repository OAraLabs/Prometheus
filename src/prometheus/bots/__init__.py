"""Bots: ongoing personas packaged from Prometheus's own open primitives (WP-X.48).

A Bot is NOT a second runtime. It is a declarative package over Prometheus's
single runtime and security gate (soul, toolset profile, model/plan, workspace,
memory namespace, routines, spend/turn limits, and additive-only critical rules)
that can run either:

* ``deployment: light`` — inside the shared Prometheus daemon with strict per-bot
  grant scoping, isolated memory/wiki namespaces, and Pause Everything coverage.
* ``deployment: heavy`` — as its own dedicated Prometheus instance using the exact
  same manifest schema.
"""

from __future__ import annotations

from prometheus.bots.crud import (
    BotAlreadyExistsError,
    BotConfirmationRequiredError,
    BotConfirmTokenStore,
    BotNotFoundError,
    atomic_write_0600,
    canonical_payload_digest,
    create_bot,
    delete_bot,
    detect_power_widening,
    set_bot_enabled,
    update_bot,
)
from prometheus.bots.folder_watch import (
    BotFolderWatchScheduler,
    BotWorkspacePathError,
    format_folder_trigger_prompt,
    list_bot_workspace_files,
    read_bot_workspace_file,
)
from prometheus.bots.local_queue import (
    DEFAULT_MAX_CONCURRENT_LOCAL_BG,
    LocalInferenceGate,
    get_local_inference_gate,
    is_local_bot_backend,
    reset_local_inference_gate,
)
from prometheus.bots.manifest import (
    INTERNET_FACING_ALLOWED_PROFILES,
    INTERNET_FACING_SAFE_TOOLS,
    KNOWN_MANIFEST_KEYS,
    BotExtraCritical,
    BotLimits,
    BotManifest,
    BotManifestError,
    BotMemoryNamespace,
    BotModelSpec,
    BotPlanNotAllowedError,
    BotRoutineSpec,
    BotTriggerSpec,
    BotWatchFolderSpec,
    assert_provider_matches_manifest,
    assert_provider_unattended_eligible,
    check_unattended_plan_eligibility,
    load_bot_manifest,
    parse_bot_manifest,
    resolve_bot_soul,
    serialize_manifest_yaml,
)
from prometheus.bots.runner import (
    BotRoutineScheduler,
    BotRunner,
    BotTurnExecution,
    BotTurnResult,
    build_bot_loop_context,
)
from prometheus.bots.runtime import (
    BotBudgetExceededError,
    BotMessagingRefusedError,
    BotRegistry,
    BotRunGuard,
    BotSpendLedger,
    assert_no_bot_to_bot_message,
    default_spend_ledger_path,
)
from prometheus.bots.triggers import (
    BotTriggerDispatcher,
    format_trigger_prompt,
    verify_webhook_signature,
)

__all__ = [
    "BotAlreadyExistsError",
    "BotBudgetExceededError",
    "BotConfirmTokenStore",
    "BotConfirmationRequiredError",
    "BotExtraCritical",
    "BotFolderWatchScheduler",
    "BotLimits",
    "BotManifest",
    "BotManifestError",
    "BotMemoryNamespace",
    "BotMessagingRefusedError",
    "BotModelSpec",
    "BotNotFoundError",
    "BotPlanNotAllowedError",
    "BotRegistry",
    "BotRoutineScheduler",
    "BotRoutineSpec",
    "BotRunGuard",
    "BotRunner",
    "BotSpendLedger",
    "BotTriggerDispatcher",
    "BotTriggerSpec",
    "BotTurnExecution",
    "BotTurnResult",
    "BotWatchFolderSpec",
    "BotWorkspacePathError",
    "DEFAULT_MAX_CONCURRENT_LOCAL_BG",
    "INTERNET_FACING_ALLOWED_PROFILES",
    "INTERNET_FACING_SAFE_TOOLS",
    "KNOWN_MANIFEST_KEYS",
    "LocalInferenceGate",
    "assert_no_bot_to_bot_message",
    "assert_provider_matches_manifest",
    "assert_provider_unattended_eligible",
    "atomic_write_0600",
    "build_bot_loop_context",
    "canonical_payload_digest",
    "check_unattended_plan_eligibility",
    "create_bot",
    "default_spend_ledger_path",
    "delete_bot",
    "format_folder_trigger_prompt",
    "list_bot_workspace_files",
    "read_bot_workspace_file",
    "get_local_inference_gate",
    "is_local_bot_backend",
    "reset_local_inference_gate",
    "detect_power_widening",
    "format_trigger_prompt",
    "load_bot_manifest",
    "parse_bot_manifest",
    "resolve_bot_soul",
    "serialize_manifest_yaml",
    "set_bot_enabled",
    "update_bot",
    "verify_webhook_signature",
]
