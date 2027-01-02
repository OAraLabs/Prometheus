"""qwen4-max is the Qwen default, priced, capped and budgeted from Alibaba's own pages (read 2026-11-23, and again
2027-01-01, when it became the default).

Model page (help/en/model-studio/qwen4-max): id ``qwen4-max``, 1,000,000 context, 131,072 output (262,144 in
thinking mode, which has its own budget), tool calls and image input supported, $1.5 / $4.5 per 1M tokens
international. The Token Plan (Personal) model list carries it too; the Coding Plan's does not. qwen3.8-max, the
default before it, is still priced and still offered.
"""

from __future__ import annotations

from prometheus.providers.output_caps import MODEL_OUTPUT_LIMITS
from prometheus.router.model_router import OVERRIDE_PRESETS, resolve_model_choices, resolve_model_target
from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS
from prometheus.telemetry.cost import price_for


def test_qwen4_max_is_the_default_and_qwen3_8_max_is_still_offered():
    from prometheus.cli.init import _CLOUD_FAST_PROVIDERS
    from prometheus.providers.registry import CLOUD_DEFAULTS

    choices = resolve_model_choices("qwen", {})
    assert choices[0] == OVERRIDE_PRESETS["qwen"]["model"] == CLOUD_DEFAULTS["qwen"]["model"] == "qwen4-max"
    assert _CLOUD_FAST_PROVIDERS["qwen"][1] == "qwen4-max"
    assert CLOUD_PROVIDER_MODELS["qwen"][0][0] == "qwen4-max"
    assert "qwen3.8-max" in choices
    assert resolve_model_target("qwen:qwen3.8-max", {})["model"] == "qwen3.8-max"


def test_qwen4_max_is_budgeted_at_its_1m_window():
    from prometheus.context.budget import KNOWN_CLOUD_WINDOWS

    assert KNOWN_CLOUD_WINDOWS["qwen4-max"] == 1_000_000


def test_the_coding_plan_keeps_its_own_models():
    from prometheus.providers.plans import plans_for

    [coding] = [p for p in plans_for("qwen") if p.id == "coding-plan"]
    assert "qwen4-max" not in coding.models


def test_qwen4_max_is_priced_and_capped():
    assert price_for("qwen4-max") == (1.50, 4.50)
    assert MODEL_OUTPUT_LIMITS["qwen4-max"].maximum == 131072


def test_setup_offers_qwen4_max():
    assert "qwen4-max" in [row[0] for row in CLOUD_PROVIDER_MODELS["qwen"]]
