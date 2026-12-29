"""A run that moves to a ``router.fallback`` model sends it the prompt for its own route.

After repeated tool-format errors the loop serves the rest of the run from the next ``router.fallback`` entry. That
model gets what it would have been sent had the run started on it: a local one the whole prompt, a hosted one the
machine section as a pointer (unless ``anatomy.include_in_hosted_prompt``) and home paths as ``~``. Whole turns, with
the real router choosing the entry.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from prometheus.context.prompt_assembler import (
    INFRASTRUCTURE_END,
    INFRASTRUCTURE_ON_DEMAND,
    INFRASTRUCTURE_START,
)
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import ApiMessageCompleteEvent, ModelProvider
from prometheus.router.model_router import ModelRouter, RouterConfig
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult

LAYOUT = "GPU: Example GPU 24 GB"

LOCAL = ("llama_cpp", "http://localhost:8080")
HOME_SERVER = ("openai_compatible", "http://gpu-box:8000/v1")
HOSTED = ("anthropic", "https://api.example.com/v1")
INTERNET_SERVER = ("openai_compatible", "https://api.example.com/v1")


@pytest.fixture(autouse=True)
def _a_home_of_its_own(tmp_path, monkeypatch):
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _prompt() -> str:
    return ("# Environment\n- Model: main-model (provider: main)\n- Working directory: /boot\n\n"
            f"{INFRASTRUCTURE_START}\n{LAYOUT}\n{INFRASTRUCTURE_END}\n\n# Rest\nNotes: {Path.home()}/notes\n")


class _Anything(BaseModel):
    n: int = 0


class _Picky(BaseTool):
    """Refuses every call as badly formed: the error that moves a run to the next model."""

    name = "picky"
    description = "picky test tool."
    input_model = _Anything

    async def execute(self, arguments, context):  # noqa: ANN001
        return ToolResult(output="malformed arguments", is_error=True)


class _Model(ModelProvider):
    """Records every request. ``stuck``: never does anything but call the tool that refuses it."""

    def __init__(self, route: tuple[str, str], *, stuck: bool) -> None:
        self.provider_name, self._base_url = route
        self.stuck, self.requests = stuck, []

    async def stream_message(self, request):  # noqa: ANN001
        self.requests.append(request)
        n = len(self.requests)
        content = [ToolUseBlock(id=f"{self.provider_name}{n}", name="picky", input={"n": n})] if self.stuck \
            else [TextBlock(text="done")]
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=content),
            usage=UsageSnapshot(input_tokens=1, output_tokens=1), stop_reason="stop")

    @property
    def prompts(self) -> list[str]:
        return [r.system_prompt for r in self.requests]


def _router(main: _Model, chain: list[_Model]) -> ModelRouter:
    entries = [{"provider": m.provider_name, "model": f"spare-model-{i}"} for i, m in enumerate(chain, 1)]
    router = ModelRouter(RouterConfig(fallback_chain=entries), primary_provider=main, primary_adapter=None,
                         primary_model="main-model")
    router._fallback_cache = list(zip(entries, chain))
    return router


def _run(tmp_path: Path, main: _Model, *chain: _Model, **kw) -> None:
    registry = ToolRegistry()
    registry.register(_Picky())
    ctx = LoopContext(provider=main, model="main-model", system_prompt=_prompt(), max_tokens=64, cwd=tmp_path,
                      tool_registry=registry, model_router=_router(main, list(chain)), **kw).seal()

    async def go() -> None:
        async for _ in run_loop(ctx, [ConversationMessage.from_user_text("hi")], session_id="desktop:s1"):
            pass

    asyncio.run(go())
    for m in (main, *chain):
        assert m.requests, f"{m.provider_name} was never asked: nothing was tested"


def _assert_prompt_for(prompt: str, *, hosted: bool, setting: bool) -> None:
    assert (LAYOUT in prompt) is (not hosted or setting)
    assert (INFRASTRUCTURE_ON_DEMAND in prompt) is (hosted and not setting)
    assert (f"Notes: {Path.home()}/notes" in prompt) is not hosted
    assert ("Notes: ~/notes" in prompt) is hosted
    assert "# Rest" in prompt


@pytest.mark.parametrize("setting", [False, True], ids=["setting-off", "setting-on"])
@pytest.mark.parametrize("first,first_hosted,then,then_hosted", [
    pytest.param(LOCAL, False, HOSTED, True, id="local-to-hosted"),
    pytest.param(LOCAL, False, INTERNET_SERVER, True, id="local-to-internet-server"),
    pytest.param(HOSTED, True, LOCAL, False, id="hosted-to-local"),
    pytest.param(HOSTED, True, HOME_SERVER, False, id="hosted-to-home-server"),
    pytest.param(LOCAL, False, HOME_SERVER, False, id="local-to-local"),
    pytest.param(HOSTED, True, INTERNET_SERVER, True, id="hosted-to-hosted"),
])
def test_the_new_model_is_sent_the_prompt_for_its_own_route(tmp_path, first, first_hosted, then, then_hosted, setting):
    main, spare = _Model(first, stuck=True), _Model(then, stuck=False)
    _run(tmp_path, main, spare, infrastructure_in_hosted_prompt=setting)
    for prompt in main.prompts:
        _assert_prompt_for(prompt, hosted=first_hosted, setting=setting)
    for prompt in spare.prompts:
        _assert_prompt_for(prompt, hosted=then_hosted, setting=setting)


def test_it_stays_that_way_when_the_new_model_trips_too(tmp_path):
    """The breaker's own retry formats the prompt again; it must start from the new route's."""
    main, spare = _Model(LOCAL, stuck=True), _Model(HOSTED, stuck=True)
    _run(tmp_path, main, spare)
    assert len(spare.requests) > 3, "precondition: the breaker retried on the new model"
    for prompt in spare.prompts:
        _assert_prompt_for(prompt, hosted=True, setting=False)


def test_a_run_without_an_adapter_is_shaped_too(tmp_path, monkeypatch):
    monkeypatch.setattr("prometheus.router.model_router._build_adapter_for", lambda name: None)
    main, spare = _Model(LOCAL, stuck=True), _Model(HOSTED, stuck=False)
    _run(tmp_path, main, spare)
    _assert_prompt_for(spare.prompts[-1], hosted=True, setting=False)


def test_each_move_starts_from_the_whole_prompt(tmp_path):
    main = _Model(INTERNET_SERVER, stuck=True)
    chain = (_Model(HOSTED, stuck=True), _Model(LOCAL, stuck=False))
    _run(tmp_path, main, *chain)
    _assert_prompt_for(chain[0].prompts[-1], hosted=True, setting=False)
    _assert_prompt_for(chain[1].prompts[-1], hosted=False, setting=False)


@pytest.mark.parametrize("first,then,note", [
    pytest.param(LOCAL, HOSTED, True, id="local-to-hosted"), pytest.param(HOSTED, LOCAL, False, id="hosted-to-local"),
])
def test_the_new_model_is_told_which_model_it_is(tmp_path, first, then, note):
    main, spare = _Model(first, stuck=True), _Model(then, stuck=False)
    _run(tmp_path, main, spare)
    line = next(ln for ln in spare.prompts[-1].splitlines() if ln.startswith("- Model:"))
    assert line.startswith(f"- Model: spare-model-1 (provider: {then[0]})")
    assert ("separate local backend, not you" in line) is note


def test_what_this_run_changed_in_the_prompt_is_kept(tmp_path):
    """The new prompt starts from this run's text (its workspace here), not from the one built at boot."""
    workspace = tmp_path / "bound"
    workspace.mkdir()
    main, spare = _Model(LOCAL, stuck=True), _Model(HOSTED, stuck=False)
    _run(tmp_path, main, spare, workspace_resolver=lambda sid: str(workspace))
    assert f"- Working directory: {workspace.resolve()}" in spare.prompts[-1]
