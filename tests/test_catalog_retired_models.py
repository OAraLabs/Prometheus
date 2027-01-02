"""No retired model is offered or set as a default, and the catalog says what a model cannot do.

Xiaomi retires ``mimo-v2.5-pro`` and ``mimo-v2.5`` at 2026-10-21 10:00 Beijing
time with "no system replacement model": after it, a request naming either one
gets an error. ``mimo-v2.5-pro`` was the /mimo preset's model in five places
(router preset, registry default, the CLI's fast path, the setup wizard, the
shipped config) and both were offered in the picker. /mimo now points at
``mimo-v2.6-pro``, which Xiaomi's model list recommends, at the same price and
with function calling.

OpenAI documents that GPT-6 Astra takes no tool calls over Chat Completions
("tool calling requires Responses"), the API every OpenAI route here speaks.
The picker offers it, so the wizard says so where the model is chosen.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Model -> the date its vendor stops serving it.
RETIRED = {
    "mimo-v2.5-pro": "2026-10-21",
    "mimo-v2.5": "2026-10-21",
}


def _claude_not_offered() -> dict[str, str]:
    """Anthropic's retired models (already gone) and deprecated ones (with their date): neither is offered."""
    from prometheus.providers.anthropic_models import CLAUDE_RETIRED, CLAUDE_RETIRING

    return {**{m: "retired" for m in CLAUDE_RETIRED}, **CLAUDE_RETIRING}


RETIRED.update(_claude_not_offered())


def _kimi_not_offered() -> dict[str, str]:
    """Moonshot's K2 models (closed to new accounts, retiring end of December 2026) and the ones already gone."""
    from prometheus.providers.kimi_models import KIMI_RETIRED, KIMI_RETIRING

    return {**{m: "retired" for m in KIMI_RETIRED}, **KIMI_RETIRING}


RETIRED.update(_kimi_not_offered())


def _offered_and_defaults() -> dict[str, set[str]]:
    """Every model name a user can pick or gets by default, by where it is."""
    from prometheus.cli.init import _CLOUD_FAST_PROVIDERS
    from prometheus.providers.registry import CLOUD_DEFAULTS
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS

    template = yaml.safe_load((ROOT / "config" / "prometheus.yaml.default").read_text())
    return {
        "router presets": {p.get("model", "") for p in OVERRIDE_PRESETS.values()},
        "picker choices": {m for models in PRESET_MODEL_CHOICES.values() for m in models},
        "registry defaults": {d.get("model", "") for d in CLOUD_DEFAULTS.values()},
        "CLI fast path": {model for _env, model, _limit in _CLOUD_FAST_PROVIDERS.values()},
        "setup wizard": {m for models in CLOUD_PROVIDER_MODELS.values() for m, _d, _p in models},
        "shipped config": {(e or {}).get("model", "")
                           for e in (template.get("slash_commands") or {}).values()},
    }


@pytest.mark.parametrize("model", sorted(RETIRED))
def test_a_retired_model_is_neither_offered_nor_a_default(model):
    places = [where for where, names in _offered_and_defaults().items() if model in names]
    assert places == [], f"{model} (retired {RETIRED[model]}) is still in: {places}"


def test_mimo_points_at_a_current_model_with_tool_calls():
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES

    assert OVERRIDE_PRESETS["mimo"]["model"] == "mimo-v2.6-pro"
    assert PRESET_MODEL_CHOICES["mimo"][0] == "mimo-v2.6-pro"
    registry = yaml.safe_load((ROOT / "config" / "model_registry.yaml").read_text())
    assert registry["models"]["mimo"]["capabilities"]["function_calling"]["supported"] is True


def test_the_wizard_says_gpt_6_astra_cannot_call_tools():
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS

    [desc] = [d for name, d, _p in CLOUD_PROVIDER_MODELS["openai"] if name == "gpt-6-astra"]
    assert "no tool calls" in desc


def test_claude_defaults_come_from_one_place():
    """The provider, the registry and the /claude preset name the same default, and setup recommends the current
    Sonnet, all read from providers/anthropic_models.py."""
    from prometheus.cli.init import _CLOUD_FAST_PROVIDERS
    from prometheus.providers import anthropic as provider
    from prometheus.providers.anthropic_models import CLAUDE_RUNTIME_DEFAULT, CLAUDE_SETUP_DEFAULT, CLAUDE_SONNET
    from prometheus.providers.registry import CLOUD_DEFAULTS
    from prometheus.router.model_router import OVERRIDE_PRESETS, PRESET_MODEL_CHOICES

    assert provider._DEFAULT_MODEL == CLOUD_DEFAULTS["anthropic"]["model"] == CLAUDE_RUNTIME_DEFAULT
    assert OVERRIDE_PRESETS["claude"]["model"] == PRESET_MODEL_CHOICES["claude"][0] == CLAUDE_RUNTIME_DEFAULT
    assert CLAUDE_SETUP_DEFAULT == CLAUDE_SONNET == _CLOUD_FAST_PROVIDERS["anthropic"][1]


def test_the_claude_picker_offers_the_current_family_and_each_is_priced_and_capped():
    from prometheus.providers.anthropic_models import CLAUDE_CURRENT
    from prometheus.providers.output_caps import MODEL_OUTPUT_LIMITS
    from prometheus.router.model_router import PRESET_MODEL_CHOICES
    from prometheus.setup_wizard import CLOUD_PROVIDER_MODELS
    from prometheus.telemetry.cost import PRICING

    wizard = {m for m, _d, _p in CLOUD_PROVIDER_MODELS["anthropic"]}
    for model in CLAUDE_CURRENT:
        assert model in PRESET_MODEL_CHOICES["claude"]
        assert model in wizard
        assert model in PRICING
        assert MODEL_OUTPUT_LIMITS[model].maximum == 128000


def test_a_retired_claude_model_still_costs_out_for_old_usage_rows():
    from prometheus.telemetry.cost import PRICING

    for model in ("claude-sonnet-4-5", "claude-sonnet-4-5-20250929", "claude-sonnet-4-20250514",
                  "claude-opus-4-1-20250805"):
        assert model in PRICING


def test_a_migrated_config_naming_retired_sonnet_4_lands_on_the_current_sonnet():
    from prometheus.cli.migrate import OPENCLAW_MODEL_MAP

    assert OPENCLAW_MODEL_MAP["anthropic/claude-sonnet-4-20250514"] == "anthropic/claude-sonnet-5-5"
