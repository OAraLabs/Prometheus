"""Tests for the tasks module."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from prometheus.tasks.manager import BackgroundTaskManager, _task_id
from prometheus.tasks.types import TaskRecord, TaskStatus, TaskType


class _AllowGate:
    """Allows every command. A manager with no gate refuses model-written commands (tasks/manager._vet_command);
    these tests are about what happens after the gate, so they give it one that says yes."""

    def evaluate(self, tool_name, *, command=None, origin=None, **_kw):  # noqa: ANN001
        from types import SimpleNamespace
        return SimpleNamespace(action="ALLOW", reason="")



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _manager_with_tmp(tmp: str) -> BackgroundTaskManager:
    """Return a BackgroundTaskManager with tasks dir overridden to tmp."""
    mgr = BackgroundTaskManager(security_gate=_AllowGate())
    return mgr


# ---------------------------------------------------------------------------
# TaskRecord
# ---------------------------------------------------------------------------


def test_task_record_defaults():
    rec = TaskRecord(
        id="b12345678",
        type="local_bash",
        status="pending",
        description="test task",
        cwd="/tmp",
        output_file=Path("/tmp/b12345678.log"),
    )
    assert rec.command is None
    assert rec.return_code is None
    assert rec.metadata == {}


# ---------------------------------------------------------------------------
# _task_id
# ---------------------------------------------------------------------------


def test_task_id_prefix_bash():
    tid = _task_id("local_bash")
    assert tid.startswith("b")
    assert len(tid) == 9  # "b" + 8 hex chars


def test_task_id_prefix_agent():
    assert _task_id("local_agent").startswith("a")


def test_task_id_prefix_remote():
    assert _task_id("remote_agent").startswith("r")


def test_task_id_prefix_teammate():
    assert _task_id("in_process_teammate").startswith("t")


def test_task_ids_are_unique():
    ids = {_task_id("local_bash") for _ in range(100)}
    assert len(ids) == 100


# ---------------------------------------------------------------------------
# BackgroundTaskManager — create_shell_task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_shell_task():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(
                command="echo hello",
                description="Say hello",
                cwd=tmp,
            )
            assert task.type == "local_bash"
            assert task.status == "running"
            assert task.description == "Say hello"
            assert task.id.startswith("b")
            # Wait for completion
            await asyncio.sleep(0.3)
            task = mgr.get_task(task.id)
            assert task.status == "completed"
            assert task.return_code == 0


@pytest.mark.asyncio
async def test_shell_task_output():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(
                command="echo 'output text'",
                description="Echo test",
                cwd=tmp,
            )
            await asyncio.sleep(0.3)
            output = mgr.read_task_output(task.id)
            assert "output text" in output


@pytest.mark.asyncio
async def test_shell_task_failing_command():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(
                command="exit 1",
                description="Failing task",
                cwd=tmp,
            )
            await asyncio.sleep(0.3)
            task = mgr.get_task(task.id)
            assert task.status == "failed"
            assert task.return_code == 1


@pytest.mark.asyncio
async def test_stop_task_kills_child_process_group():
    """stop_task must take the WHOLE process group, not just /bin/bash — a
    backgrounded child (e.g. a long wget) would otherwise orphan and keep
    running. Regression for the 2026-06-21 orphan bug (same fix as bash.py)."""
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            marker = Path(tmp) / "orphan_marker"
            task = await mgr.create_shell_task(
                command=f"( sleep 3 && touch {marker} ) & sleep 3",
                description="orphan probe",
                cwd=tmp,
            )
            await asyncio.sleep(0.3)  # let the child spawn
            await mgr.stop_task(task.id)
            assert mgr.get_task(task.id).status == "killed"
            await asyncio.sleep(3.5)  # past the child's would-be touch time
            assert not marker.exists(), (
                "backgrounded child survived stop_task — process group not killed"
            )


# ---------------------------------------------------------------------------
# BackgroundTaskManager — list / get / update
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_tasks():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            await mgr.create_shell_task(command="echo a", description="A", cwd=tmp)
            await mgr.create_shell_task(command="echo b", description="B", cwd=tmp)
            tasks = mgr.list_tasks()
            assert len(tasks) == 2


@pytest.mark.asyncio
async def test_list_tasks_filtered_by_status():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(command="echo x", description="X", cwd=tmp)
            await asyncio.sleep(0.3)
            completed = mgr.list_tasks(status="completed")
            assert any(t.id == task.id for t in completed)
            running = mgr.list_tasks(status="running")
            assert all(t.id != task.id for t in running)


@pytest.mark.asyncio
async def test_get_task_returns_none_for_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            assert mgr.get_task("nonexistent") is None


@pytest.mark.asyncio
async def test_update_task_description():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(
                command="sleep 10",
                description="Original",
                cwd=tmp,
            )
            updated = mgr.update_task(task.id, description="Updated")
            assert updated.description == "Updated"
            # cleanup
            await mgr.stop_task(task.id)


@pytest.mark.asyncio
async def test_update_task_progress():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(
                command="sleep 10",
                description="Progress test",
                cwd=tmp,
            )
            mgr.update_task(task.id, progress=42)
            assert mgr.get_task(task.id).metadata["progress"] == "42"
            await mgr.stop_task(task.id)


# ---------------------------------------------------------------------------
# BackgroundTaskManager — stop_task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_task():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            task = await mgr.create_shell_task(
                command="sleep 60",
                description="Long task",
                cwd=tmp,
            )
            assert task.status == "running"
            stopped = await mgr.stop_task(task.id)
            assert stopped.status == "killed"


@pytest.mark.asyncio
async def test_stop_nonexistent_task_raises():
    with tempfile.TemporaryDirectory() as tmp:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=Path(tmp)):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            with pytest.raises(ValueError, match="No task found"):
                await mgr.stop_task("nonexistent-id")


@pytest.mark.asyncio
async def test_a_held_runs_background_shell_is_blocked_while_a_sensitive_library_is_attached(tmp_path):
    """A model-written background shell on a held run starts nothing while a sensitive library is attached:
    it could read that library outside the file tools' checks (config/paths.held_run_start_refusal)."""
    from dataclasses import replace

    from prometheus.config.paths import ReferenceLibrary, set_libraries
    from prometheus.config.profiles import RUN_PROFILE, AgentProfile

    secret = tmp_path / "personal"
    (secret / "wiki").mkdir(parents=True)
    (secret / "wiki" / "plan.md").write_text("SENSITIVE-7731\n")
    out = tmp_path / "copied.txt"
    command = f"cat {secret / 'wiki' / 'plan.md'} > {out}"
    held = replace(AgentProfile(name="coder"), held=True)
    (tmp_path / "tasks").mkdir()
    try:
        with patch("prometheus.tasks.manager.get_tasks_dir", return_value=tmp_path / "tasks"):
            mgr = BackgroundTaskManager(security_gate=_AllowGate())
            set_libraries([ReferenceLibrary(name="personal", path=secret, sensitive=True)])
            tok = RUN_PROFILE.set(held)
            try:
                task = await mgr.create_shell_task(command=command, description="d", cwd=tmp_path)
            finally:
                RUN_PROFILE.reset(tok)
            assert task.status == "blocked" and "not available from this device" in (task.error or "")
            await asyncio.sleep(0.3)
            assert not out.exists()                                     # nothing ran

            set_libraries([ReferenceLibrary(name="personal", path=secret, sensitive=False)])
            tok = RUN_PROFILE.set(held)
            try:                                                        # admission: no sensitive library
                task = await mgr.create_shell_task(command=command, description="d", cwd=tmp_path)
            finally:
                RUN_PROFILE.reset(tok)
            assert task.status != "blocked", task.error
    finally:
        set_libraries(None)
