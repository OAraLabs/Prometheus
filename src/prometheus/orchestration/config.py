"""Configuration dataclasses and loader for Prometheus orchestration middleware."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LoopCircuitBreakerConfig:
    enabled: bool = True
    read_before_edit: bool = True
    max_consecutive_hard_errors: int = 2
    max_structured_output_retries: int = 3


@dataclass(frozen=True)
class TaskWatchdogConfig:
    enabled: bool = True
    idle_timeout_sec: float = 180.0
    hard_timeout_sec: float = 900.0
    reap_on_session_close: bool = True
    tick_interval_sec: float = 5.0


@dataclass(frozen=True)
class HandoffCompactorConfig:
    enabled: bool = True
    max_inline_chars: int = 4000
    spill_dir_rel: str = ".prometheus/handoffs"
    max_key_findings: int = 12


@dataclass(frozen=True)
class CapabilityTierGateConfig:
    enabled: bool = True
    default_tier: str = "read_only_explore"
    read_only_tools: tuple[str, ...] = ("read_file", "grep", "glob")
    read_only_max_turns: int = 12
    fast_tier_model: str | None = None
    # When True, a mutating spawn missing WriteIntentContract is downgraded to
    # read_only_explore. When False, it is rejected with a contract error.
    downgrade_on_missing_contract: bool = True


@dataclass(frozen=True)
class SpawnDeduplicatorConfig:
    enabled: bool = True
    ttl_sec: float = 900.0
    jaccard_threshold: float = 0.65
    cache_failures: bool = False


@dataclass(frozen=True)
class ZeroSleepPollingConfig:
    enabled: bool = True


@dataclass(frozen=True)
class SamplerGuardProfile:
    """Per-model profile for the System-1 P(__none__) logit-bias guard."""

    name: str
    model_patterns: tuple[str, ...]
    call_start_token_id: int
    none_threshold: float = 0.90
    bias_value: float = -100.0


#: Default built-in reflex-prone tool model profiles (configurable/overridable).
DEFAULT_SAMPLER_GUARD_PROFILES: tuple[SamplerGuardProfile, ...] = (
    SamplerGuardProfile(
        name="inkling-2-mini",
        model_patterns=("inkling-2-mini", "inkling_2_mini", "inkling2-mini"),
        call_start_token_id=151657,
        none_threshold=0.90,
        bias_value=-100.0,
    ),
)


@dataclass(frozen=True)
class SamplerGuardConfig:
    enabled: bool = True
    default_none_threshold: float = 0.90
    default_bias_value: float = -100.0
    profiles: tuple[SamplerGuardProfile, ...] = DEFAULT_SAMPLER_GUARD_PROFILES


@dataclass(frozen=True)
class SharedReadCacheConfig:
    enabled: bool = True
    max_entries_per_session: int = 256
    max_manifest_files: int = 24
    max_slice_chars: int = 16_000


@dataclass(frozen=True)
class FileMutationBudgetConfig:
    enabled: bool = True
    max_same_file_edits_without_verify: int = 4
    require_git_diff_stat: bool = True


@dataclass(frozen=True)
class ResourceLeaseConfig:
    enabled: bool = True
    port_base_start: int = 20000
    port_stride: int = 10
    max_slots: int = 256
    lock_dir_rel: str = ".prometheus/leases"


@dataclass(frozen=True)
class ReactiveNotificationConfig:
    enabled: bool = True
    coalesce_window_ms: int = 2000
    block_exit_while_tasks_running: bool = True


@dataclass(frozen=True)
class OrchestrationConfig:
    """Master configuration for all P0 and P1 orchestration middlewares."""

    enabled: bool = False
    circuit_breaker: LoopCircuitBreakerConfig = field(default_factory=LoopCircuitBreakerConfig)
    task_watchdog: TaskWatchdogConfig = field(default_factory=TaskWatchdogConfig)
    handoff_compactor: HandoffCompactorConfig = field(default_factory=HandoffCompactorConfig)
    capability_tier_gate: CapabilityTierGateConfig = field(default_factory=CapabilityTierGateConfig)
    spawn_deduplicator: SpawnDeduplicatorConfig = field(default_factory=SpawnDeduplicatorConfig)
    zero_sleep_polling: ZeroSleepPollingConfig = field(default_factory=ZeroSleepPollingConfig)
    sampler_guard: SamplerGuardConfig = field(default_factory=SamplerGuardConfig)
    shared_read_cache: SharedReadCacheConfig = field(default_factory=SharedReadCacheConfig)
    file_mutation_budget: FileMutationBudgetConfig = field(default_factory=FileMutationBudgetConfig)
    resource_lease: ResourceLeaseConfig = field(default_factory=ResourceLeaseConfig)
    reactive_notifications: ReactiveNotificationConfig = field(
        default_factory=ReactiveNotificationConfig
    )


def _sub(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = raw.get(key)
    return val if isinstance(val, Mapping) else {}


def _bool(raw: Mapping[str, Any], key: str, default: bool) -> bool:
    val = raw.get(key)
    return val if isinstance(val, bool) else default


def _int(raw: Mapping[str, Any], key: str, default: int, *, minimum: int = 0) -> int:
    val = raw.get(key)
    if isinstance(val, int) and not isinstance(val, bool) and val >= minimum:
        return val
    return default


def _float(raw: Mapping[str, Any], key: str, default: float, *, minimum: float = 0.0) -> float:
    val = raw.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) >= minimum:
        return float(val)
    return default


def _parse_sampler_profiles(raw_profiles: Any) -> tuple[SamplerGuardProfile, ...]:
    if not isinstance(raw_profiles, (list, tuple, Mapping)):
        return DEFAULT_SAMPLER_GUARD_PROFILES
    profiles: list[SamplerGuardProfile] = []
    if isinstance(raw_profiles, Mapping):
        items = list(raw_profiles.items())
    else:
        items = [
            (str(p.get("name", f"profile-{idx}")), p)
            for idx, p in enumerate(raw_profiles)
            if isinstance(p, Mapping)
        ]
    for name, entry in items:
        if not isinstance(entry, Mapping):
            continue
        tok = entry.get("call_start_token_id")
        if not isinstance(tok, int) or isinstance(tok, bool):
            continue
        raw_pats = entry.get("model_patterns") or (name,)
        pats: tuple[str, ...]
        if isinstance(raw_pats, str):
            pats = (raw_pats,)
        elif isinstance(raw_pats, (list, tuple)):
            pats = tuple(str(p) for p in raw_pats if str(p).strip())
        else:
            pats = (name,)
        profiles.append(
            SamplerGuardProfile(
                name=str(name),
                model_patterns=pats or (str(name),),
                call_start_token_id=tok,
                none_threshold=_float(entry, "none_threshold", 0.90, minimum=0.0),
                bias_value=_float(entry, "bias_value", -100.0, minimum=-1000.0),
            )
        )
    return tuple(profiles) if profiles else DEFAULT_SAMPLER_GUARD_PROFILES


def load_orchestration_config(
    raw_config: Mapping[str, Any] | None,
    *,
    default_enabled: bool = False,
) -> OrchestrationConfig:
    """Parse ``orchestration_middleware`` block from a Prometheus config dict."""
    if not isinstance(raw_config, Mapping):
        return OrchestrationConfig(enabled=default_enabled)
    block = raw_config.get("orchestration_middleware")
    if not isinstance(block, Mapping):
        # Allow passing the orchestration_middleware block directly.
        if "enabled" in raw_config or "circuit_breaker" in raw_config:
            block = raw_config
        else:
            return OrchestrationConfig(enabled=default_enabled)

    cb = _sub(block, "circuit_breaker")
    wd = _sub(block, "task_watchdog")
    hc = _sub(block, "handoff_compactor")
    cg = _sub(block, "capability_tier_gate")
    sd = _sub(block, "spawn_deduplicator")
    sp = _sub(block, "zero_sleep_polling")
    sg = _sub(block, "sampler_guard")
    rc = _sub(block, "shared_read_cache")
    mb = _sub(block, "file_mutation_budget")
    rl = _sub(block, "resource_lease")
    rn = _sub(block, "reactive_notifications")

    raw_ro_tools = cg.get("read_only_tools")
    ro_tools = (
        tuple(str(t) for t in raw_ro_tools if str(t).strip())
        if isinstance(raw_ro_tools, (list, tuple)) and raw_ro_tools
        else ("read_file", "grep", "glob")
    )

    return OrchestrationConfig(
        enabled=_bool(block, "enabled", default_enabled),
        circuit_breaker=LoopCircuitBreakerConfig(
            enabled=_bool(cb, "enabled", True),
            read_before_edit=_bool(cb, "read_before_edit", True),
            max_consecutive_hard_errors=_int(cb, "max_consecutive_hard_errors", 2, minimum=1),
            max_structured_output_retries=_int(
                cb, "max_structured_output_retries", 3, minimum=1
            ),
        ),
        task_watchdog=TaskWatchdogConfig(
            enabled=_bool(wd, "enabled", True),
            idle_timeout_sec=_float(wd, "idle_timeout_sec", 180.0, minimum=0.1),
            hard_timeout_sec=_float(wd, "hard_timeout_sec", 900.0, minimum=0.1),
            reap_on_session_close=_bool(wd, "reap_on_session_close", True),
            tick_interval_sec=_float(wd, "tick_interval_sec", 5.0, minimum=0.05),
        ),
        handoff_compactor=HandoffCompactorConfig(
            enabled=_bool(hc, "enabled", True),
            max_inline_chars=_int(hc, "max_inline_chars", 4000, minimum=256),
            spill_dir_rel=str(hc.get("spill_dir_rel") or ".prometheus/handoffs"),
            max_key_findings=_int(hc, "max_key_findings", 12, minimum=1),
        ),
        capability_tier_gate=CapabilityTierGateConfig(
            enabled=_bool(cg, "enabled", True),
            default_tier=str(cg.get("default_tier") or "read_only_explore"),
            read_only_tools=ro_tools,
            read_only_max_turns=_int(cg, "read_only_max_turns", 12, minimum=1),
            fast_tier_model=(
                str(cg["fast_tier_model"]).strip()
                if isinstance(cg.get("fast_tier_model"), str) and cg["fast_tier_model"].strip()
                else None
            ),
            downgrade_on_missing_contract=_bool(cg, "downgrade_on_missing_contract", True),
        ),
        spawn_deduplicator=SpawnDeduplicatorConfig(
            enabled=_bool(sd, "enabled", True),
            ttl_sec=_float(sd, "ttl_sec", 900.0, minimum=1.0),
            jaccard_threshold=_float(sd, "jaccard_threshold", 0.65, minimum=0.1),
            cache_failures=_bool(sd, "cache_failures", False),
        ),
        zero_sleep_polling=ZeroSleepPollingConfig(
            enabled=_bool(sp, "enabled", True),
        ),
        sampler_guard=SamplerGuardConfig(
            enabled=_bool(sg, "enabled", True),
            default_none_threshold=_float(sg, "default_none_threshold", 0.90, minimum=0.0),
            default_bias_value=_float(sg, "default_bias_value", -100.0, minimum=-1000.0),
            profiles=_parse_sampler_profiles(sg.get("profiles")),
        ),
        shared_read_cache=SharedReadCacheConfig(
            enabled=_bool(rc, "enabled", True),
            max_entries_per_session=_int(rc, "max_entries_per_session", 256, minimum=1),
            max_manifest_files=_int(rc, "max_manifest_files", 24, minimum=1),
            max_slice_chars=_int(rc, "max_slice_chars", 16_000, minimum=256),
        ),
        file_mutation_budget=FileMutationBudgetConfig(
            enabled=_bool(mb, "enabled", True),
            max_same_file_edits_without_verify=_int(
                mb, "max_same_file_edits_without_verify", 4, minimum=1
            ),
            require_git_diff_stat=_bool(mb, "require_git_diff_stat", True),
        ),
        resource_lease=ResourceLeaseConfig(
            enabled=_bool(rl, "enabled", True),
            port_base_start=_int(rl, "port_base_start", 20000, minimum=1024),
            port_stride=_int(rl, "port_stride", 10, minimum=1),
            max_slots=_int(rl, "max_slots", 256, minimum=1),
            lock_dir_rel=str(rl.get("lock_dir_rel") or ".prometheus/leases"),
        ),
        reactive_notifications=ReactiveNotificationConfig(
            enabled=_bool(rn, "enabled", True),
            coalesce_window_ms=_int(rn, "coalesce_window_ms", 2000, minimum=1),
            block_exit_while_tasks_running=_bool(rn, "block_exit_while_tasks_running", True),
        ),
    )
