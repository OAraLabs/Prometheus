"""A subagent keeps the profile of the run that started it.

The subagent's own loop resets the run profile to none. Before this, a held run (a voice device, a device held
to a custom profile) or a run whose profile limits its tools passed its tool LIST to the subagent but not the
profile itself, so inside the subagent the held-run checks and the spawn refusal (no worker process for a
limited run: a worker builds its own registry with every tool) were off.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel

from prometheus.config.profiles import RUN_PROFILE, AgentProfile, current_run_profile, spawn_refusal
from prometheus.coordinator import agent_definitions
from prometheus.coordinator.subagent import SubagentSpawner
from prometheus.engine.messages import ConversationMessage, TextBlock, ToolResultBlock, ToolUseBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.providers.base import ApiMessageCompleteEvent, ModelProvider
from prometheus.tools.base import BaseTool, ToolRegistry, ToolResult


def _spawner(tmp_path: Path, monkeypatch, seen: list) -> SubagentSpawner:
    class _In(BaseModel):
        pass

    class _Probe(BaseTool):
        name = "probe"
        description = "records the run's profile"
        input_model = _In

        def is_read_only(self, arguments):
            return True

        async def execute(self, arguments, context):
            profile = current_run_profile()
            seen.append((getattr(profile, "name", None), bool(getattr(profile, "held", False)),
                         spawn_refusal("task_create", starts="worker")))
            return ToolResult(output="ok")

    def _reply(blocks):
        return ApiMessageCompleteEvent(message=ConversationMessage(role="assistant", content=blocks),
                                       usage=UsageSnapshot(input_tokens=1, output_tokens=1), stop_reason="stop")

    class _Provider(ModelProvider):
        async def stream_message(self, request):
            if any(isinstance(b, ToolResultBlock) for b in request.messages[-1].content):
                yield _reply([TextBlock(text="done")])
            else:
                yield _reply([ToolUseBlock(id="p1", name="probe", input={})])

    monkeypatch.setitem(agent_definitions._BUILTIN_AGENTS, "prober",
                        agent_definitions.AgentDefinition(name="prober", description="p", tools=["probe"]))
    registry = ToolRegistry()
    registry.register(_Probe())
    return SubagentSpawner(_Provider(), parent_tool_registry=registry, model="m", cwd=tmp_path)


def _spawn(spawner: SubagentSpawner, profile: AgentProfile | None):
    async def run():
        tok = RUN_PROFILE.set(profile)
        try:
            return await spawner.spawn("probe", agent_type="prober")
        finally:
            RUN_PROFILE.reset(tok)

    return asyncio.run(run())


def test_a_subagent_of_a_held_run_is_held_too(tmp_path: Path, monkeypatch) -> None:
    seen: list = []
    spawner = _spawner(tmp_path, monkeypatch, seen)
    held = replace(AgentProfile(name="family"), held=True)       # a custom held profile that allows every tool

    assert _spawn(spawner, held).success
    assert _spawn(spawner, None).success                          # the owner's own run
    assert seen[0][:2] == ("family", True), seen
    assert seen[1] == (None, False, None), seen                   # owner's subagents unchanged


def test_a_subagent_keeps_a_limiting_profile_and_its_spawn_refusal(tmp_path: Path, monkeypatch) -> None:
    seen: list = []
    spawner = _spawner(tmp_path, monkeypatch, seen)

    assert _spawn(spawner, replace(AgentProfile(name="limited"), tools=["agent", "probe", "task_create"])).success
    assert _spawn(spawner, AgentProfile(name="open")).success
    assert len(seen) == 2, seen
    (limited_name, _, limited_refusal), (open_name, _, open_refusal) = seen
    assert limited_name == "limited" and limited_refusal and "worker process" in limited_refusal
    assert open_name is None and open_refusal is None             # an unlimited profile: subagents unchanged
