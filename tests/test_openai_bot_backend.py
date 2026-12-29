"""A bot that says ``model.backend: openai`` runs on OpenAI.

The live provider names the service it calls through ``telemetry.cost.provider_id_of``: an ``openai`` provider at
OpenAI's own hosts reports its key card, ``gpt``. The bot check compared that name with the manifest's ``openai``,
found two different words, and refused every ``backend: openai`` bot on OpenAI itself. ``backend: gpt`` worked.

Only that one case changes: ``backend: openai`` now also accepts a live ``gpt``. Every other answer is what it was.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.bots.manifest import BotModelSpec, BotPlanNotAllowedError, assert_provider_matches_manifest
from prometheus.providers.registry import ProviderRegistry
from prometheus.router.model_router import OVERRIDE_PRESETS

OPENAI = "https://api.openai.com/v1"
ATTENDED = pytest.mark.parametrize("unattended", [False, True], ids=["attended", "unattended"])
#: OpenAI's own provider, as the daemon builds it: with its default address, and with that address written out.
ON_OPENAI = pytest.mark.parametrize("base_url", [None, OPENAI], ids=["default-address", "written-address"])
#: The other key cards and the provider each builds (claude -> anthropic, gemini, xai, deepseek, kimi, glm, ...).
OTHER_PRESETS = sorted((k, str(v["provider"])) for k, v in OVERRIDE_PRESETS.items() if v.get("provider") != "openai")


def _bot(backend: str, base_url: str | None = None) -> Any:
    return SimpleNamespace(id="helper", model=BotModelSpec(backend=backend, base_url=base_url))


def _running(provider: str, base_url: str | None = None) -> Any:
    config: dict[str, Any] = {"provider": provider, "model": "served-model", "api_key": "sk-test"}
    if base_url is not None:
        config["base_url"] = base_url
    return ProviderRegistry.create(config)


def _refused(backend: str, running: Any, *, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        assert_provider_matches_manifest(_bot(backend), running, unattended=unattended)


# ── backend: openai runs on OpenAI ─────────────────────────────────────────


@ATTENDED
@ON_OPENAI
def test_an_openai_bot_runs_on_openai(base_url: str | None, unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("openai"), _running("openai", base_url), unattended=unattended)


@pytest.mark.parametrize("spelling", ["OpenAI", " OPENAI "])
def test_the_word_openai_is_read_whatever_its_case(spelling: str) -> None:
    assert_provider_matches_manifest(_bot(spelling), _running("openai"), unattended=True)


@ATTENDED
def test_an_openai_bot_that_names_openai_s_address_runs_only_there(unattended: bool) -> None:
    running = _running("openai")
    assert_provider_matches_manifest(_bot("openai", base_url=OPENAI), running, unattended=unattended)
    with pytest.raises(BotPlanNotAllowedError, match="mismatched endpoint"):
        assert_provider_matches_manifest(_bot("openai", base_url="https://api.example.com/v1"), running,
                                         unattended=unattended)


# ── and nothing else moves ─────────────────────────────────────────────────


@ATTENDED
@ON_OPENAI
def test_a_gpt_bot_still_runs_on_openai(base_url: str | None, unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("gpt"), _running("openai", base_url), unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://gpu-box:8000/v1"])
def test_a_gpt_bot_is_still_refused_off_openai_s_hosts(url: str, unattended: bool) -> None:
    _refused("gpt", _running("openai", url), unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("provider", sorted({p for _k, p in OTHER_PRESETS} | {"openrouter"}))
def test_an_openai_bot_is_still_refused_on_other_cloud_providers(provider: str, unattended: bool) -> None:
    _refused("openai", _running(provider), unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("url", [OPENAI, "https://api.example.com/v1", "http://gpu-box:8000/v1"])
def test_an_openai_bot_is_still_refused_on_openai_compatible(url: str, unattended: bool) -> None:
    _refused("openai", _running("openai_compatible", url), unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("key,provider", OTHER_PRESETS, ids=[k for k, _p in OTHER_PRESETS])
def test_the_other_preset_names_are_unchanged(key: str, provider: str, unattended: bool) -> None:
    own = _running(provider)
    assert_provider_matches_manifest(_bot(key), own, unattended=unattended)
    assert_provider_matches_manifest(_bot(provider), own, unattended=unattended)
    _refused(key, _running("openai"), unattended=unattended)
    _refused("gpt", own, unattended=unattended)
