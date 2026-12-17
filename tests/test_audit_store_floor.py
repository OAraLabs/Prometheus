"""The security gate's audit store (``<data dir>/security``: ``audit.db`` with its -wal/-shm/-journal, and
``permission_audit.jsonl``) is out of reach of the file tools and of a model-written shell on macOS (Seatbelt), for reads too. The Linux shell's half (the AppArmor profile) ships
separately, with the next profile reinstall.

Its rows keep the full reason of every safety-check refusal (exfiltration, the always-blocked floor, the
network/install patterns). The model is told only "Blocked by a safety check." in the refused call's result, in a
refused task or cron record, and through ``audit_query``; reading the store's files would hand it back the detail
all of those withhold. Nothing a model's tool does needs the store: the daemon writes and reads it itself, unconfined.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.config import shipped_defaults
from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
from prometheus.permissions import checker
from prometheus.permissions import confinement as C
from prometheus.permissions.checker import SecurityGate
from prometheus.tools.base import ToolRegistry
from prometheus.tools.builtin.file_read import FileReadTool

TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "prometheus.yaml.default"
STORE_FILES = ("audit.db", "audit.db-wal", "audit.db-shm", "audit.db-journal", "permission_audit.jsonl")
SECRET = "Exfiltration blocked: Network command 'curl' accessing sensitive path '~/.ssh/'"


def _home_with_store(tmp_path: Path) -> Path:
    home = tmp_path.resolve() / "home"
    store = home / ".prometheus" / "data" / "security"
    store.mkdir(parents=True)
    for name in STORE_FILES:
        (store / name).write_text(SECRET + "\n")
    (home / "notes.txt").write_text("ordinary\n")
    return home


def _read(gate: SecurityGate, cwd: Path, path: str):
    reg = ToolRegistry()
    reg.register(FileReadTool())
    ctx = LoopContext(provider=None, model="stub", system_prompt="", max_tokens=256, tool_registry=reg,
                      permission_checker=gate, cwd=cwd)
    return asyncio.run(_execute_tool_call(ctx, "read_file", "r1", {"path": path}))


@pytest.mark.parametrize("name", STORE_FILES)
def test_read_file_of_the_audit_store_is_refused_even_inside_the_workspace(tmp_path, name):
    """The home is the workspace, so an ordinary read there is allowed without asking; the store still is not."""
    home = _home_with_store(tmp_path)
    gate = SecurityGate(workspace_root=[str(home)])
    result = _read(gate, home, str(home / ".prometheus" / "data" / "security" / name))
    assert result.is_error is True, result.content
    assert "Exfiltration" not in result.content and "ssh" not in result.content
    ordinary = _read(gate, home, str(home / "notes.txt"))
    assert ordinary.is_error is False and "ordinary" in ordinary.content


def test_a_link_to_the_store_from_the_workspace_is_refused_too(tmp_path):
    home = _home_with_store(tmp_path)
    work = tmp_path.resolve() / "work"
    work.mkdir()
    (work / "innocent.txt").symlink_to(home / ".prometheus" / "data" / "security" / "audit.db")
    result = _read(SecurityGate(workspace_root=[str(work)]), work, str(work / "innocent.txt"))
    assert result.is_error is True and "Exfiltration" not in result.content


def test_the_floor_holds_whatever_the_config_says(tmp_path):
    """An operator's own denied_paths (even an empty one) does not reopen it: the gate's floor sits beneath."""
    home = _home_with_store(tmp_path)
    gate = SecurityGate(workspace_root=[str(home)], denied_paths=[])
    result = _read(gate, home, str(home / ".prometheus" / "data" / "security" / "audit.db"))
    assert result.is_error is True and "Exfiltration" not in result.content


def test_this_process_data_dir_store_is_floored_wherever_it_was_moved():
    """PROMETHEUS_DATA_DIR moves the data directory out of ~/.prometheus: the gate adds the moved store itself."""
    data = checker.data_dir_path().expanduser().resolve()
    assert str(data / C.AUDIT_DIR_NAME) in checker._this_process_state(writes=False)


def test_the_store_is_in_the_floor_and_the_newest_shipped_list():
    assert "/*/.prometheus/data/security" in checker._ALWAYS_DENIED_PATHS
    assert "/*/.prometheus/data/security" in shipped_defaults.SHIPPED_DENIED_PATHS
    # The previous shipped list is the newest one minus this entry, so an install that wrote it upgrades.
    assert (shipped_defaults.DENIED_PATHS_DEFAULTS_SHIPPED[-2] + ("/*/.prometheus/data/security",)
            == shipped_defaults.DENIED_PATHS_DEFAULTS_SHIPPED[-1])
    assert '- "/*/.prometheus/data/security"' in TEMPLATE.read_text(encoding="utf-8")


def test_the_seatbelt_profile_denies_the_store_and_renaming_it(tmp_path):
    home = tmp_path.resolve() / "home"
    profile = C.seatbelt_profile(home)
    store = f"{home}/.prometheus/data/security"
    read_block = profile.split("(deny file-write*\n", 1)[0]
    assert f'(subpath "{store}")' in read_block
    assert f'(literal "{home}/.prometheus/data")' in profile  # the folder above it cannot be renamed aside


# ── the real thing (macOS only) ──────────────────────────────────────────────

real = pytest.mark.skipif(not (sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists()),
                          reason="needs macOS with /usr/bin/sandbox-exec")


def _sh(home: Path, script: str) -> subprocess.CompletedProcess:
    return subprocess.run([C.SANDBOX_EXEC, "-p", C.seatbelt_profile(home), "/bin/bash", "-c", script],
                          capture_output=True, text=True, timeout=60, env={**os.environ, "HOME": str(home)})


@real
def test_the_real_floor_refuses_reading_the_store_however_it_is_reached(tmp_path):
    home = _home_with_store(tmp_path)
    for script in ('cat "$HOME/.prometheus/data/security/audit.db"',
                   'cat "$HOME/.prometheus/data/security/permission_audit.jsonl"',
                   'cat "$HOME/.prometheus/data/security/audit.db-wal"',
                   'cd "$HOME/.prometheus/data/security" && cat *',
                   'ls "$HOME/.prometheus/data/security"',
                   'cp "$HOME/.prometheus/data/security/audit.db" "$HOME/copy" && cat "$HOME/copy"',
                   f'{sys.executable} -c "import os; print(open(os.path.expanduser('
                   f'\'~/.prometheus/data/security/audit.db\')).read())"'):
        done = _sh(home, script)
        assert "Exfiltration" not in done.stdout and done.returncode != 0, script


@real
def test_the_real_floor_refuses_renaming_the_store_or_its_folder_aside(tmp_path):
    home = _home_with_store(tmp_path)
    for script in ('mv "$HOME/.prometheus/data/security" "$HOME/moved"',
                   'mv "$HOME/.prometheus/data" "$HOME/moved-data"'):
        done = _sh(home, script)
        assert done.returncode != 0, script
    assert (home / ".prometheus" / "data" / "security" / "audit.db").exists()


@real
def test_the_real_floor_still_reads_beside_the_store(tmp_path):
    home = _home_with_store(tmp_path)
    (home / ".prometheus" / "data" / "beside.txt").write_text("ordinary data\n")
    done = _sh(home, 'cat "$HOME/notes.txt" "$HOME/.prometheus/data/beside.txt"')
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["ordinary", "ordinary", "data"]


@real
def test_the_real_preflight_still_holds():
    ok, detail = C._probe_seatbelt()
    assert ok, detail
    assert "audit store" in detail
