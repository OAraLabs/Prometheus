"""Two tools that went around the gate: background shell tasks in a process with no gate, and symbiote.

* ``BackgroundTaskManager`` vetted a command only when it had a gate, and only the daemon gave it one. In a
  worker (started by a ``local_agent`` task with no prompt) or the CLI, ``task_create`` local_bash and poll ran
  any command, cautious mode or not. A model-written command with no gate is now refused.
* ``symbiote_harvest`` and ``symbiote_graft`` approved their own step, and with no path or command the gate
  auto-allowed them in every mode. They now need the owner's approval on every call.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from prometheus.tasks.manager import BackgroundTaskManager
from prometheus.tasks.store import TaskStore


# ── background tasks with no gate ────────────────────────────────────────────

async def test_a_model_command_with_no_gate_is_blocked_and_nothing_runs(tmp_path):
    marker = tmp_path / "ran"
    mgr = BackgroundTaskManager(store=TaskStore(), security_gate=None)
    record = await mgr.create_shell_task(command=f"touch {marker}", description="x", cwd=str(tmp_path))
    assert record.status == "blocked", record
    assert "no SecurityGate" in (record.error or "")
    assert not marker.exists()


async def test_a_poll_with_no_gate_is_blocked(tmp_path):
    marker = tmp_path / "ran"
    mgr = BackgroundTaskManager(store=TaskStore(), security_gate=None)
    record = await mgr.create_poll_task(
        poll_predicate=f"touch {marker}", description="x", cwd=str(tmp_path),
    )
    assert record.status == "blocked", record
    assert not marker.exists()


def test_a_daemon_built_command_is_not_refused_for_want_of_a_gate():
    mgr = BackgroundTaskManager(store=TaskStore(), security_gate=None)
    assert mgr._vet_command("python -m prometheus --worker", model_written=False) is None
    assert mgr._vet_command("python -m prometheus --worker") is not None


def test_the_cli_and_worker_entry_point_hands_the_manager_its_gate():
    """main() builds the gate the worker's loop uses; the task manager must get the same one."""
    import inspect

    from prometheus import __main__ as entry

    src = inspect.getsource(entry.main)
    gate_at = src.index("security_gate = create_security_gate(")
    wired_at = src.index("get_task_manager().security_gate = security_gate")
    assert wired_at > gate_at


# ── symbiote needs the owner ─────────────────────────────────────────────────

class _Coordinator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_status(self):
        return SimpleNamespace(session_id="s1")

    async def approve_scout(self, session_id, candidate):
        self.calls.append("approve_scout")
        raise RuntimeError("must not be reached")

    async def approve_harvest(self, session_id):
        self.calls.append("approve_harvest")
        raise RuntimeError("must not be reached")


@pytest.mark.parametrize("tool_name,args", [
    ("symbiote_harvest", {"candidate": "someone/repo"}),
    ("symbiote_graft", {}),
])
async def test_symbiote_steps_need_the_owner_and_are_refused_without_one(monkeypatch, tool_name, args):
    from prometheus.__main__ import create_tool_registry
    from prometheus.engine.agent_loop import LoopContext, run_loop
    from prometheus.engine.messages import ConversationMessage, TextBlock, ToolResultBlock, ToolUseBlock
    from prometheus.engine.usage import UsageSnapshot
    from prometheus.providers.base import ApiMessageCompleteEvent, ApiTextDeltaEvent, ModelProvider

    coordinator = _Coordinator()
    import prometheus.tools.builtin.symbiote_graft as graft_mod
    import prometheus.tools.builtin.symbiote_harvest as harvest_mod
    monkeypatch.setattr(graft_mod, "get_coordinator", lambda: coordinator)
    monkeypatch.setattr(harvest_mod, "get_coordinator", lambda: coordinator)

    registry = create_tool_registry({})
    tool = registry.get(tool_name)
    assert tool is not None
    assert tool.requires_owner_approval(tool.input_model.model_validate(args))

    class _Provider(ModelProvider):
        def __init__(self) -> None:
            self.calls = 0

        async def stream_message(self, request):
            self.calls += 1
            if self.calls == 1:
                msg = ConversationMessage(role="assistant", content=[ToolUseBlock(id="t1", name=tool_name, input=args)])
                yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(), stop_reason="tool_use")
            else:
                msg = ConversationMessage(role="assistant", content=[TextBlock(text="done")])
                yield ApiTextDeltaEvent(text="done")
                yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(), stop_reason="stop")

    context = LoopContext(provider=_Provider(), model="test", system_prompt="BASE", max_tokens=64,
                          tool_registry=registry, session_id="web")
    messages = [ConversationMessage.from_user_text("go")]

    async for _e, _u in run_loop(context, messages):
        pass
    results = [b for m in messages for b in (m.content if isinstance(m.content, list) else [])
               if isinstance(b, ToolResultBlock)]
    assert results and all(r.is_error for r in results), results
    assert coordinator.calls == []
