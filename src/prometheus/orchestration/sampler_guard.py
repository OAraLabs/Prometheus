"""System-1 P(__none__) Sampler Guard for OpenAI/vLLM tool dispatch.

When OAra Instinct routes ``P(__none__) >= 0.90`` (configurable per model
profile, e.g. ``Inkling-2-Mini``) on a reflex-prone tool model, this guard:
1. Empties the request's ``tools`` list (``tools=[]``) so no tool schemas are
   offered to the model; AND
2. Attaches a single-token ``logit_bias: {str(call_start_token_id): -100}`` to
   the OpenAI/vLLM completion payload so emitting the tool-call opener token is
   mathematically suppressed at sampling time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from prometheus.orchestration.config import SamplerGuardConfig, SamplerGuardProfile


@dataclass(frozen=True)
class SamplerGuardDecision:
    """Result of evaluating the System-1 P(__none__) sampler guard."""

    triggered: bool
    effective_tools: list[dict[str, Any]]
    logit_bias: dict[str, float] | None = None
    profile_name: str | None = None
    p_none: float | None = None
    reason: str = ""


class SamplerGuard:
    """Optional model-capability hook suppressing phantom tool calls when P(__none__) is high."""

    def __init__(self, config: SamplerGuardConfig | None = None) -> None:
        self._config = config or SamplerGuardConfig()

    @property
    def config(self) -> SamplerGuardConfig:
        return self._config

    def match_profile(self, model: str) -> SamplerGuardProfile | None:
        """Find the first configured profile matching *model* (case-insensitive substring)."""
        if not model:
            return None
        needle = model.strip().lower()
        for profile in self._config.profiles:
            for pattern in profile.model_patterns:
                pat = pattern.strip().lower()
                if pat and pat in needle:
                    return profile
        return None

    def evaluate(
        self,
        *,
        model: str,
        p_none: float | None,
        tools: list[dict[str, Any]],
        existing_logit_bias: dict[str, float] | None = None,
    ) -> SamplerGuardDecision:
        """Decide whether to strip tools and inject single-token negative logit_bias."""
        if not self._config.enabled:
            return SamplerGuardDecision(
                triggered=False,
                effective_tools=list(tools),
                logit_bias=dict(existing_logit_bias) if existing_logit_bias else None,
                p_none=p_none,
            )

        if p_none is None or isinstance(p_none, bool) or not math.isfinite(p_none):
            return SamplerGuardDecision(
                triggered=False,
                effective_tools=list(tools),
                logit_bias=dict(existing_logit_bias) if existing_logit_bias else None,
                p_none=None,
            )

        profile = self.match_profile(model)
        if profile is None:
            return SamplerGuardDecision(
                triggered=False,
                effective_tools=list(tools),
                logit_bias=dict(existing_logit_bias) if existing_logit_bias else None,
                p_none=float(p_none),
            )

        threshold = profile.none_threshold
        if float(p_none) < threshold:
            return SamplerGuardDecision(
                triggered=False,
                effective_tools=list(tools),
                logit_bias=dict(existing_logit_bias) if existing_logit_bias else None,
                profile_name=profile.name,
                p_none=float(p_none),
            )

        merged_bias: dict[str, float] = dict(existing_logit_bias) if existing_logit_bias else {}
        merged_bias[str(profile.call_start_token_id)] = float(profile.bias_value)

        return SamplerGuardDecision(
            triggered=True,
            effective_tools=[],
            logit_bias=merged_bias,
            profile_name=profile.name,
            p_none=float(p_none),
            reason=(
                f"SamplerGuard triggered for profile '{profile.name}' "
                f"(P(__none__)={p_none:.3f} >= {threshold:.2f}): "
                f"tools=[] and logit_bias[{profile.call_start_token_id}]={profile.bias_value}."
            ),
        )


def extract_p_none(pick_or_scores: Any) -> float | None:
    """Extract ``P(__none__)`` from a pillar pick, score dict, or raw float."""
    if pick_or_scores is None or isinstance(pick_or_scores, bool):
        return None
    if isinstance(pick_or_scores, (int, float)):
        val = float(pick_or_scores)
        return val if math.isfinite(val) else None
    if isinstance(pick_or_scores, dict):
        for key in ("p_none", "P(__none__)", "__none__", "none"):
            v = pick_or_scores.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                return float(v)
        # Support nested scores/probs dict.
        for container_key in ("probs", "scores", "distribution"):
            sub = pick_or_scores.get(container_key)
            if isinstance(sub, dict):
                extracted = extract_p_none(sub)
                if extracted is not None:
                    return extracted
        return None
    # Support duck-typed shadow.Pick: choice == "__none__" or "none" with confidence.
    choice = getattr(pick_or_scores, "choice", None)
    outcome = getattr(pick_or_scores, "outcome", "ok")
    conf = getattr(pick_or_scores, "confidence", None)
    if (
        outcome == "ok"
        and isinstance(choice, str)
        and choice.strip().lower() in ("__none__", "none", "tool:__none__", "tool:none")
        and isinstance(conf, (int, float))
        and not isinstance(conf, bool)
        and math.isfinite(conf)
    ):
        return float(conf)
    return None
