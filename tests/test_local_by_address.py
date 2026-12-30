"""An ``openai_compatible`` server is local only at a home address.

The name says how a server talks, not where it is: the same setting reaches a box on the desk or a service on the
internet. One rule (``providers/locality.py``) answers for bots, the fallback, the prompt a turn sends, idle wiki
synthesis and GEPA (tests/test_gepa.py). Home and tailnet addresses are local; an internet address, or none, counts as
hosted. The other five local providers count as local whatever their address says.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import pytest

from prometheus.bots.runtime import is_local_backend
from prometheus.context.prompt_assembler import (
    INFRASTRUCTURE_END,
    INFRASTRUCTURE_ON_DEMAND,
    INFRASTRUCTURE_START,
    is_hosted_provider,
)
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.fallback import FallbackTarget, build_fallback_target
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import ApiMessageCompleteEvent, ModelProvider
from prometheus.providers.locality import host_of, is_home_address, is_local_provider
from prometheus.providers.registry import LOCAL_PROVIDERS, ProviderRegistry
from prometheus.sentinel.wiki_synthesizer import wiki_synthesis_refusal
from prometheus.telemetry.cost import billing_host_of

SRC = Path(__file__).resolve().parents[1] / "src" / "prometheus"

HOME = [
    "http://localhost:8000/v1",
    "http://127.0.0.1:8000/v1",
    "http://[::1]:8000/v1",
    "http://192.168.1.20:8000/v1",
    "http://10.0.0.7:8000",
    "http://gpu-box:8000/v1",
    "http://gpu-box.local:8000/v1",
    "http://gpu-box.lan:8000/v1",
    "http://GPU-BOX.home:8000/v1",
    "::1",
    "fd00::20",
    "fe80::1%en0",
    "http://fd00::20/v1",
    "http://user:word@fd00::20/v1",
    "http://user:word@gpu-box:8000/v1",
    "http://127.1:8000/v1",
    "http://0x7f.1:8000/v1",
    "http://0xbox.local:8000/v1",
    # A numeric address is judged by the address it stands for: 127.0.0.1, 127.0.0.1, 192.168.1.20.
    "http://2130706433:8000/v1",
    "http://0x7f000001:8000/v1",
    "http://3232235796:8000/v1",
]
TAILNET = [
    "http://100.64.0.9:8000/v1",
    "https://gpu-box.example.ts.net/v1",
    "fd7a:115c:a1e0::9",
]
INTERNET = [
    "https://api.example.com/v1",
    "http://api.example.com:8000/v1",
    "http://203.0.113.9.example.com/v1",
    "http://8.8.8.8:8000/v1",
    "https://localhost.example.com/v1",
    "https://ts.net.example.com/v1",
    "https://localhost@api.example.com/v1",
    "https://api\u3002example\u3002com/v1",
    "https://api\uff0eexample\uff0ecom/v1",
    "http://[2606:4700:4700::1111]:8000/v1",
    "2606:4700:4700::1111",
    "2606:4700:4700::1111/v1",
    "http://2606:4700:4700::1111/v1",
    "user@2606:4700:4700::1111",
    "http://[::ffff:8.8.8.8]:8000/v1",
    "http://[64:ff9b::808:808]:8000/v1",
    "http://[::8.8.8.8]:8000/v1",
    "https://0xhost.example.com/v1",
    "http://0x8.0x8.0x8.0x8/v1",
    # A numeric address is judged by the address it stands for: 8.8.8.8, written as one number.
    "http://134744072:8000/v1",
    "http://0x08080808:8000/v1",
    # 6to4 (for 8.8.8.8 and for 192.168.1.20), Teredo and local-use NAT64 carry an IPv4 address to wherever it is.
    "http://[2002:808:808::1]:8000/v1",
    "http://[2002:c0a8:114::1]:8000/v1",
    "http://[2001:0:4136:e378:8000:63bf:f7f7:f7f7]:8000/v1",
    "http://[64:ff9b:1::808:808]:8000/v1",
]
MISSING = ["", None, "   ", "http://", "http://[", "gpu-box:8000:1", "http://api.example.com:443:x.lan/v1", "8.8.8.8:80:80.5"]

PLACES = (
    [pytest.param(a, True, id=f"home-{a}") for a in HOME]
    + [pytest.param(a, True, id=f"tailnet-{a}") for a in TAILNET]
    + [pytest.param(a, False, id=f"internet-{a}") for a in INTERNET]
    + [pytest.param(a, False, id=f"missing-{a!r}") for a in MISSING]
)
#: One of each, for the tests that run a whole turn.
ROUTES = [
    pytest.param("http://gpu-box:8000/v1", True, id="home"),
    pytest.param("http://100.64.0.9:8000/v1", True, id="tailnet"),
    pytest.param("https://api.example.com/v1", False, id="internet"),
    pytest.param("", False, id="missing"),
]
ALWAYS_LOCAL = sorted(LOCAL_PROVIDERS - {"openai_compatible"})

PROMPT = f"# System\n\n{INFRASTRUCTURE_START}\nGPU: Example GPU 24 GB\n{INFRASTRUCTURE_END}\n\n# Rest\n"


# ── the rule ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("address,local", PLACES)
def test_an_openai_compatible_server_is_local_only_at_a_home_address(address, local):
    assert is_home_address(address) is local
    assert is_local_provider("openai_compatible", address) is local
    assert is_hosted_provider("openai_compatible", address) is not local
    # Bots ask the same rule, and keep their older spellings of the name.
    for spelling in ("openai_compatible", "openai_compat", "openai-compatible"):
        assert is_local_backend(spelling, address) is local


@pytest.mark.parametrize("written,stands_for", [
    ("134744072", "8.8.8.8"), ("0x08080808", "8.8.8.8"), ("0x8.0x8.0x8.0x8", "8.8.8.8"),
    ("2130706433", "127.0.0.1"), ("0x7f000001", "127.0.0.1"), ("017700000001", "127.0.0.1"), ("127.1", "127.0.0.1"),
    ("0x7f.1", "127.0.0.1"), ("3232235796", "192.168.1.20"), ("1681915913", "100.64.0.9"),
])
def test_a_numeric_address_is_judged_by_the_address_it_stands_for(written, stands_for):
    assert is_home_address(f"http://{written}:8000/v1") is is_home_address(f"http://{stands_for}:8000/v1")
    assert is_home_address(written) is is_home_address(stands_for)


@pytest.mark.parametrize("address", ["gpu-box", "http://gpu-box:8000/v1", "GPU-BOX", "08", "box-2130706433"])
def test_a_one_word_name_is_still_a_home_name(address):
    assert is_home_address(address) is True


@pytest.mark.parametrize("address,host", [
    ("https://user:word@API.example.com.:443/v1?x=1", "api.example.com"),
    ("api.example.com:443/v1", "api.example.com"),
    ("http://[FD00::20]:8000/v1", "fd00::20"),
    ("FD00::20", "fd00::20"),
    ("http://user:word@FD00::20/v1", "fd00::20"),
    # Not readable as an address, so nothing of it is repeated: here a "/" in the password ends the host early.
    ("http://user:w:or/d@api.example.com/v1", ""),
    ("http://[", ""), ("", ""), (None, ""),
])
def test_the_host_an_address_names(address, host):
    assert host_of(address) == host


@pytest.mark.parametrize("name", ALWAYS_LOCAL)
@pytest.mark.parametrize("address", ["http://gpu-box:8000", "https://api.example.com/v1", "", None])
def test_the_other_local_providers_do_not_depend_on_the_address(name, address):
    assert is_local_provider(name, address) is True
    assert is_hosted_provider(name, address) is False
    assert is_local_backend(name, address) is True


@pytest.mark.parametrize("name", ["anthropic", "openai", "openrouter", "stub", "", None, "something-new"])
def test_a_home_address_never_makes_another_provider_local(name):
    assert is_local_provider(name, "http://localhost:8000/v1") is False
    assert is_hosted_provider(name, "http://localhost:8000/v1") is True


# ── the main model ──────────────────────────────────────────────────────────


class _RefusedKey(Exception):
    """A provider whose key stopped working: the failure a fallback serves for."""

    class response:  # noqa: N801 — the shape httpx errors have
        status_code = 401


class _Recorder(ModelProvider):
    def __init__(self, name: str, base_url: str | None = None, error: Exception | None = None) -> None:
        self.provider_name = name
        if base_url is not None:
            self._base_url = base_url
        self.error = error
        self.requests: list = []

    async def stream_message(self, request):  # noqa: ANN001
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=[TextBlock(text="ok")]),
            usage=UsageSnapshot(input_tokens=1, output_tokens=1), stop_reason="stop",
        )


def _turn(ctx: LoopContext) -> None:
    async def go() -> None:
        async for _ in run_loop(ctx, [ConversationMessage.from_user_text("hi")], session_id="desktop:s1"):
            pass
    asyncio.run(go())


def _assert_layout(sent: str, local: bool) -> None:
    assert ("Example GPU 24 GB" in sent) is local
    assert (INFRASTRUCTURE_ON_DEMAND in sent) is not local
    assert "# Rest" in sent


@pytest.mark.parametrize("route_provider", [None, "openai_compatible"], ids=["main", "routed"])
@pytest.mark.parametrize("address,local", ROUTES)
def test_the_prompt_a_main_model_is_sent_follows_its_address(tmp_path, address, local, route_provider):
    provider = _Recorder("openai_compatible", address)
    _turn(LoopContext(provider=provider, model="m", system_prompt=PROMPT, max_tokens=64, cwd=tmp_path,
                      route_provider=route_provider).seal())
    _assert_layout(provider.requests[-1].system_prompt, local)


def test_a_provider_that_names_no_address_is_hosted(tmp_path):
    provider = _Recorder("openai_compatible")
    assert billing_host_of(provider) is None
    _turn(LoopContext(provider=provider, model="m", system_prompt=PROMPT, max_tokens=64, cwd=tmp_path).seal())
    _assert_layout(provider.requests[-1].system_prompt, False)


@pytest.mark.parametrize("address,local", ROUTES)
def test_wiki_synthesis_on_the_main_model_follows_its_address(address, local):
    why = wiki_synthesis_refusal("openai_compatible", {}, address=address)
    assert (why is None) is local
    allowed = {"wiki_synthesis_allow_hosted": True}
    assert wiki_synthesis_refusal("openai_compatible", allowed, address=address) is None
    if why is not None and address:
        assert "example.com" not in why, "the refusal is logged: it names the provider, never the address"


@pytest.mark.parametrize("name", ALWAYS_LOCAL)
def test_wiki_synthesis_still_starts_on_the_other_local_providers(name):
    assert wiki_synthesis_refusal(name, {}) is None


def test_the_daemon_gives_wiki_synthesis_the_running_providers_address():
    tree = ast.parse((SRC / "daemon.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "wiki_synthesis_refusal"]
    assert len(calls) == 1
    assert {k.arg: ast.unparse(k.value) for k in calls[0].keywords} == {"address": "billing_host_of(provider)"}


def test_every_caller_that_asks_if_a_provider_is_hosted_gives_an_address():
    """A call with the name alone would count a home ``openai_compatible`` server as hosted."""
    seen = 0
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "is_hosted_provider(" not in text:
            continue
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "is_hosted_provider":
                assert len(n.args) + len(n.keywords) == 2, f"{path.name}:{n.lineno}"
                seen += 1
    assert seen == 4, "the three in agent_loop.py and the one in wiki_synthesizer.py"


# ── the fallback ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("address,local", ROUTES)
def test_a_built_fallback_is_local_only_at_a_home_address(monkeypatch, address, local):
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    target = build_fallback_target(
        {"fallback": {"provider": "openai_compatible", "base_url": address, "model": "served-model"}})
    assert target is not None and target.is_local_backend is local


@pytest.mark.parametrize("address,local", ROUTES)
def test_a_fallback_address_from_the_environment_is_the_one_judged(monkeypatch, address, local):
    """The address the built provider calls decides, wherever it was set."""
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", address)
    target = build_fallback_target({"fallback": {"provider": "openai_compatible", "model": "served-model"}})
    assert target is not None and target.is_local_backend is local


@pytest.mark.parametrize("name", ALWAYS_LOCAL)
@pytest.mark.parametrize("address", ["http://gpu-box:8000", "https://api.example.com/v1"])
def test_the_other_local_fallbacks_stay_local(name, address):
    target = build_fallback_target({"fallback": {"provider": name, "base_url": address, "model": "served-model"}})
    assert target is not None and target.is_local_backend is True


def test_a_fallback_named_in_backends_is_judged_by_that_entrys_address():
    from prometheus.providers.backends import BackendRegistry

    for address, local in (("http://gpu-box:8000/v1", True), ("https://api.example.com/v1", False)):
        config = {
            "model": {"provider": "llama_cpp", "base_url": "http://localhost:8080",
                      "fallback": {"backend": "spare", "model": "served-model"}},
            "backends": {"spare": {"provider": "openai_compatible", "base_url": address}},
        }
        target = build_fallback_target(config["model"], registry=BackendRegistry.from_config(config))
        assert target is not None and target.is_local_backend is local


@pytest.mark.parametrize("address,local", ROUTES)
def test_the_prompt_a_fallback_is_sent_follows_its_address(tmp_path, address, local):
    """A local main model fails mid-turn: the fallback's own address decides what it is sent."""
    main = _Recorder("llama_cpp", "http://localhost:8080", error=_RefusedKey("401 Unauthorized"))
    spare = _Recorder("openai_compatible", address)
    target = FallbackTarget(model="served-model", provider_name="openai_compatible", provider=spare,
                            is_local_backend=is_local_provider("openai_compatible", address))
    _turn(LoopContext(provider=main, model="main-model", system_prompt=PROMPT, max_tokens=64, cwd=tmp_path,
                      fallback=target).seal())
    _assert_layout(main.requests[0].system_prompt, True)
    assert spare.requests, "the fallback never served: nothing was tested"
    _assert_layout(spare.requests[-1].system_prompt, local)


def test_a_created_provider_exposes_the_address_the_rule_reads():
    for address, local in (("http://gpu-box:8000/v1", True), ("https://api.example.com/v1", False)):
        provider = ProviderRegistry.create({"provider": "openai_compatible", "base_url": address, "model": "m"})
        assert is_local_provider("openai_compatible", billing_host_of(provider)) is local
