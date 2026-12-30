"""A bot that says ``model.backend: local`` runs on the owner's own machine, whichever engine serves it.

``local`` is the generic word. It matched llama.cpp only, because llama.cpp's spellings and ``local`` share one
canonical name, so a bot written for the box on the desk was refused as soon as the main model moved to vLLM, Ollama,
LM Studio, TensorFold or a home ``openai_compatible`` server.

Now:

- llama.cpp keeps running at any address, as before.
- Ollama, LM Studio, vLLM, TensorFold and ``openai_compatible`` run only at a home address
  (``providers.locality.is_home_address``: this computer, the home network or the tailnet). A server with no known
  address is refused, and the refusal says to name the engine (``backend: vllm``) to run elsewhere.
- An engine named explicitly (``backend: vllm``, ``backend: llama_cpp``) is still a pin to that engine, at any
  address, and an explicit ``model.base_url`` is still a pin to that address.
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

#: The four engines that count as local by name, and the port each serves on.
NAMED_ENGINES = {"vllm": 8000, "ollama": 11434, "lm_studio": 1234, "tensorfold": 8000}
HOME_PLACES = {
    "loopback": "http://127.0.0.1:{port}/v1",
    "lan": "http://192.168.1.20:{port}/v1",
    "tailnet-ip": "http://100.64.0.9:{port}/v1",
    "ts-net": "https://gpu-box.example.ts.net:{port}/v1",
    "home-name": "http://gpu-box:{port}/v1",
}
INTERNET_PLACES = {
    "name": "https://api.example.com:{port}/v1",
    "ip": "http://8.8.8.8:{port}/v1",
}

ATTENDED = pytest.mark.parametrize("unattended", [False, True], ids=["attended", "unattended"])
ENGINE = pytest.mark.parametrize("engine", sorted(NAMED_ENGINES))
AT_HOME = pytest.mark.parametrize("place", sorted(HOME_PLACES))
ON_THE_INTERNET = pytest.mark.parametrize("place", sorted(INTERNET_PLACES))
NAME_THE_ENGINE = "name its engine"


def _bot(backend: str, base_url: str | None = None) -> Any:
    return SimpleNamespace(id="helper", model=BotModelSpec(backend=backend, base_url=base_url))


def _running(provider: str, base_url: str | None) -> Any:
    config: dict[str, Any] = {"provider": provider, "model": "served-7b"}
    if base_url is not None:
        config["base_url"] = base_url
    if not ProviderRegistry.is_cloud(provider) or provider == "openai_compatible":
        return ProviderRegistry.create(config)
    return ProviderRegistry.create({**config, "api_key": "sk-test"})


def _url(places: dict[str, str], place: str, engine: str) -> str:
    return places[place].format(port=NAMED_ENGINES.get(engine, 8000))


def _manifest(tmp_path: Path, backend: str = "local") -> BotManifest:
    (tmp_path / "ws").mkdir(exist_ok=True)
    return BotManifest(
        id="helper", name="Helper", soul="Helper soul", profile="minimal",
        model=BotModelSpec(backend=backend), workspace=tmp_path / "ws",
    )


# ── backend: local runs on every engine the owner runs at home ─────────────


@ATTENDED
@AT_HOME
@ENGINE
def test_a_local_bot_runs_on_each_engine_at_a_home_address(engine: str, place: str, unattended: bool) -> None:
    running = _running(engine, _url(HOME_PLACES, place, engine))
    assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("url", ["http://gpu-box:8000/v1", "http://127.0.0.1:8000/v1", "http://100.64.0.9:8000/v1"])
def test_a_local_bot_runs_on_an_openai_compatible_server_at_a_home_address(url: str, unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("local"), _running("openai_compatible", url), unattended=unattended)


@pytest.mark.parametrize("spelling", ["local", "Local", " LOCAL "])
def test_the_word_local_is_read_whatever_its_case(spelling: str) -> None:
    assert_provider_matches_manifest(_bot(spelling), _running("vllm", "http://127.0.0.1:8000/v1"), unattended=True)


# ── and only at home ───────────────────────────────────────────────────────


@ATTENDED
@ON_THE_INTERNET
@ENGINE
def test_a_local_bot_is_refused_on_each_engine_at_an_internet_address(engine: str, place: str, unattended: bool) -> None:
    running = _running(engine, _url(INTERNET_PLACES, place, engine))
    with pytest.raises(BotPlanNotAllowedError, match=f"{NAME_THE_ENGINE}: `backend: {engine}`"):
        assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)


@ATTENDED
@ENGINE
def test_a_local_bot_is_refused_on_each_engine_with_no_known_address(engine: str, unattended: bool) -> None:
    for running in (SimpleNamespace(provider_name=engine), SimpleNamespace(provider_name=engine, base_url=None)):
        with pytest.raises(BotPlanNotAllowedError, match="has no known address"):
            assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("url", ["https://api.example.com/v1", "http://inference.example.net:8000/v1"])
def test_a_local_bot_is_refused_on_an_openai_compatible_server_on_the_internet(url: str, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match=f"{NAME_THE_ENGINE}: `backend: openai_compatible`"):
        assert_provider_matches_manifest(_bot("local"), _running("openai_compatible", url), unattended=unattended)


@ATTENDED
def test_a_local_bot_is_refused_on_an_openai_compatible_server_with_no_known_address(unattended: bool) -> None:
    for running in (SimpleNamespace(provider_name="openai_compatible"),
                    SimpleNamespace(provider_name="openai_compatible", base_url=None)):
        with pytest.raises(BotPlanNotAllowedError, match="has no known address"):
            assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)


# ── a numeric address is judged by the address it stands for ──────────────

NUMERIC_HOME = ["http://2130706433:8000/v1", "http://0x7f000001:8000/v1", "http://3232235796:8000/v1"]
NUMERIC_NOT_HOME = [
    "http://134744072:8000/v1",
    "http://0x08080808:8000/v1",
    "http://[2002:808:808::1]:8000/v1",
    "http://[2001:0:4136:e378:8000:63bf:f7f7:f7f7]:8000/v1",
    "http://[64:ff9b:1::808:808]:8000/v1",
]


@ATTENDED
@pytest.mark.parametrize("engine", ["vllm", "openai_compatible"])
@pytest.mark.parametrize("url", NUMERIC_HOME)
def test_a_local_bot_runs_at_a_numeric_home_address(engine: str, url: str, unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("local"), _running(engine, url), unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("engine", ["vllm", "openai_compatible"])
@pytest.mark.parametrize("url", NUMERIC_NOT_HOME)
def test_a_local_bot_is_refused_at_a_numeric_address_that_is_not_home(engine: str, url: str, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match=f"{NAME_THE_ENGINE}: `backend: {engine}`"):
        assert_provider_matches_manifest(_bot("local"), _running(engine, url), unattended=unattended)


# ── where the address comes from ───────────────────────────────────────────


@ATTENDED
@pytest.mark.parametrize("url,home", [("http://127.0.0.1:8000/v1", True), ("https://api.example.com/v1", False)],
                         ids=["home", "internet"])
def test_an_address_from_base_url_env_is_the_one_judged(
    monkeypatch: pytest.MonkeyPatch, url: str, home: bool, unattended: bool,
) -> None:
    monkeypatch.setenv("TEST_LOCAL_BOT_VLLM_URL", url)
    running = ProviderRegistry.create({"provider": "vllm", "base_url_env": "TEST_LOCAL_BOT_VLLM_URL", "model": "m"})
    if home:
        assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)
    else:
        with pytest.raises(BotPlanNotAllowedError, match=NAME_THE_ENGINE):
            assert_provider_matches_manifest(_bot("local"), running, unattended=unattended)


@ATTENDED
@pytest.mark.parametrize("url,home", [("http://192.168.1.20:8000/v1", True), ("https://api.example.com/v1", False)],
                         ids=["home", "internet"])
def test_an_engine_behind_the_bot_budget_proxy_is_judged_by_its_address(
    tmp_path: Path, url: str, home: bool, unattended: bool,
) -> None:
    from prometheus.bots.runner import _BotBudgetProviderProxy
    from prometheus.bots.runtime import BotSpendLedger

    manifest = _manifest(tmp_path)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    try:
        proxied = _BotBudgetProviderProxy(_running("vllm", url), manifest=manifest, spend_ledger=ledger, run_id="r1")
        if home:
            assert_provider_matches_manifest(manifest, proxied, unattended=unattended)
        else:
            with pytest.raises(BotPlanNotAllowedError, match=NAME_THE_ENGINE):
                assert_provider_matches_manifest(manifest, proxied, unattended=unattended)
    finally:
        ledger.close()


@pytest.mark.parametrize("url,home", [("http://127.0.0.1:8000/v1", True), ("https://api.example.com/v1", False)],
                         ids=["home", "internet"])
def test_a_scheduled_local_bot_on_vllm(tmp_path: Path, url: str, home: bool) -> None:
    """The report: the main model moved from llama.cpp to vLLM and every scheduled ``local`` bot failed."""
    from prometheus.bots.runner import build_bot_loop_context
    from prometheus.engine.agent_loop import LoopContext

    manifest = _manifest(tmp_path)
    base = LoopContext(provider=_running("vllm", url), model="served-7b", system_prompt="owner", max_tokens=1024,
                       cwd=tmp_path)

    def build() -> Any:
        return build_bot_loop_context(base, manifest, session_id=manifest.session_id("main"), effective_max_turns=4,
                                      soul_text="helper", unattended=True)

    if home:
        assert build().model == "served-7b"
    else:
        with pytest.raises(BotPlanNotAllowedError, match=NAME_THE_ENGINE):
            build()


# ── llama.cpp and named engines are unchanged ──────────────────────────────


@ATTENDED
@pytest.mark.parametrize("running", [
    pytest.param(("llama_cpp", "http://127.0.0.1:8080"), id="home"),
    pytest.param(("llama_cpp", "https://api.example.com:8080"), id="internet-name"),
    pytest.param(("llama_cpp", "http://8.8.8.8:8080"), id="internet-ip"),
])
def test_llama_cpp_keeps_running_a_local_bot_at_any_address(running: tuple[str, str], unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("local"), _running(*running), unattended=unattended)


@ATTENDED
def test_llama_cpp_keeps_running_a_local_bot_with_no_known_address(unattended: bool) -> None:
    assert_provider_matches_manifest(_bot("local"), SimpleNamespace(provider_name="llama_cpp"), unattended=unattended)


@pytest.mark.parametrize("declared", ["llama_cpp", "llama-cpp", "llamacpp", "local"])
@pytest.mark.parametrize("url", ["http://127.0.0.1:8080", "https://api.example.com:8080"], ids=["home", "internet"])
def test_llama_cpp_spellings_still_run_on_llama_cpp(declared: str, url: str) -> None:
    assert_provider_matches_manifest(_bot(declared), _running("llama_cpp", url), unattended=True)


@ATTENDED
@ON_THE_INTERNET
@pytest.mark.parametrize("engine", [*sorted(NAMED_ENGINES), "openai_compatible"])
def test_a_named_engine_runs_at_any_address(engine: str, place: str, unattended: bool) -> None:
    running = _running(engine, _url(INTERNET_PLACES, place, engine))
    assert_provider_matches_manifest(_bot(engine), running, unattended=unattended)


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


@ATTENDED
@pytest.mark.parametrize("provider,url", [
    ("llama_cpp", "http://127.0.0.1:8080"), ("ollama", "http://127.0.0.1:11434"), ("vllm", "http://127.0.0.1:8000/v1"),
    ("lm_studio", "http://127.0.0.1:1234/v1"), ("tensorfold", "http://gpu-box:8000/v1"),
    ("openai_compatible", "http://gpu-box:8000/v1"),
])
def test_a_local_bot_that_names_an_address_runs_only_there(provider: str, url: str, unattended: bool) -> None:
    running = _running(provider, url)
    assert_provider_matches_manifest(_bot("local", base_url=url), running, unattended=unattended)
    with pytest.raises(BotPlanNotAllowedError, match="mismatched endpoint"):
        assert_provider_matches_manifest(_bot("local", base_url="http://other-box:9000/v1"), running,
                                         unattended=unattended)


# ── and nothing that is not the owner's ────────────────────────────────────


@ATTENDED
@pytest.mark.parametrize("provider", ["anthropic", "openai", "openrouter"])
def test_a_local_bot_is_refused_on_a_cloud_provider(provider: str, unattended: bool) -> None:
    with pytest.raises(BotPlanNotAllowedError, match="mismatched backend"):
        assert_provider_matches_manifest(_bot("local"), _running(provider, None), unattended=unattended)


@ATTENDED
def test_a_cloud_provider_pointed_at_a_home_address_is_still_not_local(unattended: bool) -> None:
    """Only the local engines count; ``openai`` is a cloud provider wherever it points."""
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
