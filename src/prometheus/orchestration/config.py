"""Configuration loader for Prometheus orchestration middleware.

Rule: ONLY ``orchestration_middleware.enabled: true`` turns the pipeline on.
A top-level ``enabled: true`` in ``prometheus.yaml`` MUST NOT activate it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ErrorLoopConfig:
    enabled: bool = True
    repeat_threshold: int = 3


@dataclass(frozen=True)
class ReadBeforeEditConfig:
    enabled: bool = True


@dataclass(frozen=True)
class SleepPollingConfig:
    enabled: bool = True


@dataclass(frozen=True)
class HandoffCompactorConfig:
    enabled: bool = True
    max_inline_chars: int = 4000
    spill_dir_rel: str = ".prometheus/handoffs"
    max_key_findings: int = 12
    max_retained_files: int = 50
    max_file_age_sec: float = 7 * 86400.0


@dataclass(frozen=True)
class OrchestrationConfig:
    """Master configuration for opt-in orchestration guards and handoff compaction."""

    enabled: bool = False
    error_loop: ErrorLoopConfig = field(default_factory=ErrorLoopConfig)
    read_before_edit: ReadBeforeEditConfig = field(default_factory=ReadBeforeEditConfig)
    sleep_polling: SleepPollingConfig = field(default_factory=SleepPollingConfig)
    handoff_compactor: HandoffCompactorConfig = field(default_factory=HandoffCompactorConfig)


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


def load_orchestration_config(raw_config: Mapping[str, Any] | None) -> OrchestrationConfig:
    """Parse ``orchestration_middleware`` strictly from *raw_config*.

    Never inspects top-level ``enabled``: only ``raw_config["orchestration_middleware"]["enabled"] is True``
    enables the pipeline.
    """
    if not isinstance(raw_config, Mapping):
        return OrchestrationConfig(enabled=False)
    block = raw_config.get("orchestration_middleware")
    if not isinstance(block, Mapping):
        return OrchestrationConfig(enabled=False)

    enabled = block.get("enabled") is True
    el = _sub(block, "error_loop")
    rbe = _sub(block, "read_before_edit")
    sp = _sub(block, "sleep_polling")
    hc = _sub(block, "handoff_compactor")

    return OrchestrationConfig(
        enabled=enabled,
        error_loop=ErrorLoopConfig(
            enabled=_bool(el, "enabled", True),
            repeat_threshold=_int(el, "repeat_threshold", 3, minimum=1),
        ),
        read_before_edit=ReadBeforeEditConfig(
            enabled=_bool(rbe, "enabled", True),
        ),
        sleep_polling=SleepPollingConfig(
            enabled=_bool(sp, "enabled", True),
        ),
        handoff_compactor=HandoffCompactorConfig(
            enabled=_bool(hc, "enabled", True),
            max_inline_chars=_int(hc, "max_inline_chars", 4000, minimum=256),
            spill_dir_rel=str(hc.get("spill_dir_rel") or ".prometheus/handoffs"),
            max_key_findings=_int(hc, "max_key_findings", 12, minimum=1),
            max_retained_files=_int(hc, "max_retained_files", 50, minimum=1),
            max_file_age_sec=_float(hc, "max_file_age_sec", 7 * 86400.0, minimum=1.0),
        ),
    )
