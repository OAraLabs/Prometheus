"""A bot that says ``model.backend: local`` runs on any of the owner's own servers, and on nothing else.

``local`` is the generic word: "my own machine, whichever engine serves it". Until this fix it matched llama.cpp
only, because llama.cpp's spellings and ``local`` share one canonical name, so a bot written for the box on the desk
was refused as soon as the main model moved to vLLM, Ollama, LM Studio, TensorFold or a home ``openai_compatible``
server. Which servers count as the owner's own is the shared rule in ``providers/locality.py``: the named engines by
name, ``openai_compatible`` only at a home address.

An engine named explicitly (``backend: vllm``, ``backend: llama_cpp``) is still a pin to that engine, and an
explicit ``model.base_url`` is still a pin to that address.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.bots.manifest import (
    BotManifest,
    BotModelSpec,
    BotPlanNotAllowedError,
    assert_provider_matches_manifest,
)
from prometheus.providers.registry import ProviderRegistry

#: Each of the owner's own engines, built the way the daemon builds its main model.
HOME_ENGINES = [
    ("llama_cpp", "http://127.0.0.1:8080"),
    ("ollama", "http://127.0.0.1:11434"),
    ("vllm", "http://127.0.0.1:8000/v1"),
    ("lm_studio", "http://127.0.0.1:1234/v1"),
    ("tensorfold", "http://gpu-box:8000/v1"),
    ("openai_compatible", "http://gpu-box:8000/v1"),
    ("openai_compatible", "http://127.0.0.1:8000/v1"),
]
HOME_IDS = [f"{p}@{u.split('//', 1)[1].split('/', 1)[0]}" for p, u in HOME_ENGINES]

ATTENDED = pytest.mark.parametrize("unattended", [False, True], ids=["attended", "unattended"])


def _bot(backend: str, base_url: str | None = None) -> Any:
    return SimpleNamespace(id="helper", model=BotModelSpec(backend=backend, base_url=base_url))


def _running(provider: str, base_url: str | None) -> Any:
    config: dict[str, Any] = {"provider": provider, "model": "served-7b"}
    if base_url is not None:
        config["base_url"] = base_url
    if not ProviderRegistry.is_cloud(provider) or provider == "openai_compatible":
        return ProviderRegistry.create(config)
    return ProviderRegistry.create({**config, "api_key": "sk-test"})


# ── backend: local runs on every engine the owner runs ─────────────────────


@ATTENDED
@pytest.mark.parametrize("provider,url", HOME_ENGINES, ids=HOME_IDS)
def test_a_local_bot_runs_on_every_home_engine(provider: str, url: str, unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("local"), _running(provider, url), unattended=unattended)


@pytest.mark.parametrize("spelling", ["local", "Local", " LOCAL "])
def test_the_word_local_is_read_whatever_its_case(spelling: str) -> None:
    assert_provider_matches_manifest(_bot(spelling), _running("vllm", "http://127.0.0.1:8000/v1"), unattended=True)


def test_a_scheduled_local_bot_builds_its_turn_on_vllm(tmp_path: Path) -> None:
    """The owner's report: the main model moved from llama.cpp to vLLM and every scheduled ``local`` bot failed."""
    from prometheus.bots.runner import build_bot_loop_context
    from prometheus.engine.agent_loop import LoopContext

    (tmp_path / "ws").mkdir()
    manifest = BotManifest(
        id="helper", name="Helper", soul="Helper soul", profile="minimal",
        model=BotModelSpec(backend="local"), workspace=tmp_path / "ws",
    )
    base = LoopContext(
        provider=_running("vllm", "http://127.0.0.1:8000/v1"),
        model="served-7b", system_prompt="owner", max_tokens=1024, cwd=tmp_path,
    )
    ctx = build_bot_loop_context(
        base, manifest, session_id=manifest.session_id("main"), effective_max_turns=4, soul_text="helper",
        unattended=True,
    )
    assert ctx.model == "served-7b"


# ── and on nothing that is not the owner's ─────────────────────────────────


@ATTENDED
@pytest.mark.parametrize("provider", ["anthropic", "openai", "openrouter"])
def test_a_local_bot_is_refused_on_a_cloud_provider(provider: str, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        assert_provider_matches_manifest(_bot("local"), _running(provider, None), unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://inference.example.net:8000/v1"])
def test_a_local_bot_is_refused_on_an_openai_compatible_server_on_the_internet(url: str, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        assert_provider_matches_manifest(_bot("local"), _running("openai_compatible", url), unattended=unattended)


@ATTENDED
def test_a_local_bot_is_refused_on_an_openai_compatible_server_with_no_known_address(unattended: bool) -> None:
    for running in (SimpleNamespace(provider_name="openai_compatible"),
                    SimpleNamespace(provider_name="openai_compatible", base_url=None)):
        with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
            assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)


@ATTENDED
def test_a_cloud_provider_pointed_at_a_home_address_is_still_not_local(unattended: bool) -> None:
    """Only ``openai_compatible`` is judged by its address; ``openai`` is a cloud provider wherever it points."""
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        assert_provider_matches_manifest(_bot("local"), _running("openai", "http://gpu-box:8000/v1"),
                                         unattended=unattended)


def test_a_local_bot_still_refuses_an_interactive_only_plan() -> None:
    """The unattended-eligibility check runs first and is not loosened by ``local``."""
    running = SimpleNamespace(provider_name="vllm", base_url="http://127.0.0.1:8000/v1", billing_mode="subscription")
    with pytest.raises(BotPlanNotAllowedError, match="subscription"):
        assert_provider_matches_manifest(_bot("local"), running, unattended=True)


def test_an_unidentified_provider_is_still_refused_unattended() -> None:
    with pytest.raises(BotPlanNotAllowedError, match="could not be identified"):
        assert_provider_matches_manifest(_bot("local"), object(), unattended=True)


# ── a named engine and a named address stay pins ───────────────────────────


@ATTENDED
@pytest.mark.parametrize("declared,provider,url", [
    ("vllm", "ollama", "http://127.0.0.1:11434"),
    ("ollama", "vllm", "http://127.0.0.1:8000/v1"),
    ("llama_cpp", "vllm", "http://127.0.0.1:8000/v1"),
    ("llama-cpp", "ollama", "http://127.0.0.1:11434"),
    ("lm_studio", "tensorfold", "http://gpu-box:8000/v1"),
    ("tensorfold", "openai_compatible", "http://gpu-box:8000/v1"),
])
def test_a_named_engine_still_refuses_another_engine(declared: str, provider: str, url: str, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        assert_provider_matches_manifest(_bot(declared), _running(provider, url), unattended=unattended)


@pytest.mark.parametrize("declared", ["llama_cpp", "llama-cpp", "llamacpp", "local"])
def test_llama_cpp_spellings_still_run_on_llama_cpp(declared: str) -> None:
    assert_provider_matches_manifest(_bot(declared), _running("llama_cpp", "http://127.0.0.1:8080"), unattended=True)


@ATTENDED
@pytest.mark.parametrize("provider,url", HOME_ENGINES, ids=HOME_IDS)
def test_a_local_bot_that_names_an_address_runs_only_there(provider: str, url: str, unattended: bool) -> None:
    running = _running(provider, url)
    assert_provider_matches_manifest(_bot("local", base_url=url), running, unattended=unattended)
    with pytest.raises(BotPlanNotAllowedError, match="mismatched endpoint"):
        assert_provider_matches_manifest(_bot("local", base_url="http://other-box:9000/v1"), running,
                                         unattended=unattended)
