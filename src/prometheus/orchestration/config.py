"""Configuration loader for Prometheus orchestration middleware.

Rule: ONLY ``orchestration_middleware.enabled: true`` turns the pipeline on.
A top-level ``enabled: true`` in ``prometheus.yaml`` MUST NOT activate it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class ErrorLoopConfig:
    enabled: bool = True
    repeat_threshold: int = 2


@dataclass(frozen=True)
class ReadBeforeEditConfig:
    enabled: bool = True


DEFAULT_MAX_INLINE_TOKENS = 4000


@dataclass(frozen=True)
class HandoffCompactorConfig:
    enabled: bool = True
    #: Explicit token threshold override; ``None`` follows ``context.tool_result_max`` (4000).
    max_inline_tokens: int | None = None
    head_chars: int = 2000
    tail_chars: int = 2000
    spill_dir: str | None = None
    max_retained_files: int = 50
    max_file_age_sec: float = 7 * 86400.0


@dataclass(frozen=True)
class OrchestrationConfig:
    """Master configuration for opt-in orchestration guards and handoff compaction."""

    enabled: bool = False
    error_loop: ErrorLoopConfig = field(default_factory=ErrorLoopConfig)
    read_before_edit: ReadBeforeEditConfig = field(default_factory=ReadBeforeEditConfig)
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
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if math.isfinite(fval) and fval >= minimum:
            return fval
    return default


def _optional_int(raw: Mapping[str, Any], key: str, *, minimum: int = 0) -> int | None:
    val = raw.get(key)
    if isinstance(val, int) and not isinstance(val, bool) and val >= minimum:
        return val
    return None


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
    hc = _sub(block, "handoff_compactor")

    raw_spill = hc.get("spill_dir")
    spill_dir = str(raw_spill).strip() if isinstance(raw_spill, str) and raw_spill.strip() else None

    return OrchestrationConfig(
        enabled=enabled,
        error_loop=ErrorLoopConfig(
            enabled=_bool(el, "enabled", True),
            repeat_threshold=_int(el, "repeat_threshold", 2, minimum=1),
        ),
        read_before_edit=ReadBeforeEditConfig(
            enabled=_bool(rbe, "enabled", True),
        ),
        handoff_compactor=HandoffCompactorConfig(
            enabled=_bool(hc, "enabled", True),
            max_inline_tokens=_optional_int(hc, "max_inline_tokens", minimum=100),
            head_chars=_int(hc, "head_chars", 2000, minimum=100),
            tail_chars=_int(hc, "tail_chars", 2000, minimum=100),
            spill_dir=spill_dir,
            max_retained_files=_int(hc, "max_retained_files", 50, minimum=1),
            max_file_age_sec=_float(hc, "max_file_age_sec", 7 * 86400.0, minimum=1.0),
        ),
    )
