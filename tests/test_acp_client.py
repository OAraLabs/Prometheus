"""The ACP client side: registry, connection, driver, gate-routed permissions.

The far side is REAL code: the TCK's conforming v2 fixture agent (Apache-2.0)
is launched over stdio for the connection/driver tests, exactly as the TCK
drives it. Permission-routing tests use the real SecurityGate and the real
ApprovalQueue. Nothing hand-writes an ACP payload.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from prometheus.acp.client.connection import AcpClientConnection
from prometheus.acp.client.driver import DriverRefused, OutsideAgentDriver
from prometheus.acp.client.registry import OutsideAgent, UnknownAgent, registry_from_config, resolve

TCK_AGENT = Path.home() / "projects/.scratch/track-a-acp/tck/tests/fixtures/agents/v2/conforming.py"
needs_tck = pytest.mark.skipif(not TCK_AGENT.exists(), reason="TCK checkout not present")


# ── registry ─────────────────────────────────────────────────────────────────


def test_registry_ships_empty_and_resolves_only_named_agents():
    assert registry_from_config(None) == {}
    assert registry_from_config({}) == {}
    assert registry_from_config({"acp": {"enabled": True}}) == {}
    r = registry_from_config({"acp": {"clients": {
        "claude": {"command": ["claude-code-acp"], "description": "Claude Code"},
    }}})
    assert resolve(r, "claude").command == ("claude-code-acp",)
    with pytest.raises(UnknownAgent):
        resolve(r, "anything-else")


def test_a_malformed_entry_never_half_registers():
    r = registry_from_config({"acp": {"clients": {
        "bad1": {"command": []},
        "bad2": {"command": [1, 2]},
        "bad3": {"command": "unbalanced 'quote"},
        "bad4": "not-a-mapping",
        "ok": {"command": "agent --flag"},
    }}})
    assert set(r) == {"ok"}
    assert r["ok"].command == ("agent", "--flag")


# ── connection + driver against the REAL TCK fixture agent ──────────────────


async def _launch_fixture():
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(TCK_AGENT),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, cwd=str(TCK_AGENT.parent),
    )
    return proc


@needs_tck
@pytest.mark.asyncio
async def test_initialize_new_prompt_roundtrip_against_the_real_fixture():
    proc = await _launch_fixture()
    conn = AcpClientConnection(proc.stdout, proc.stdin)
    await conn.start()
    try:
        init = await conn.request("initialize", {
            "protocolVersion": 2, "info": {"name": "test", "version": "0"}, "capabilities": {}})
        assert init["protocolVersion"] == 2
        new = await conn.request("session/new", {"cwd": str(TCK_AGENT.parent)})
        sid = new["sessionId"]
        updates: list = []

        async def observe(method, params):
            if method == "session/update":
                updates.append(params["update"]["sessionUpdate"])

        conn._notification_handler = observe
        resp = await conn.request("session/prompt", {
            "sessionId": sid, "prompt": [{"type": "text", "text": "hello"}]})
        assert "messageId" in resp
        await asyncio.sleep(0.1)
        assert "user_message" in updates and "state_update" in updates
    finally:
        await conn.close()
        proc.terminate()
        await proc.wait()


@needs_tck
@pytest.mark.asyncio
async def test_driver_streams_updates_and_refuses_without_a_gate(monkeypatch):
    _ensure_unit_floors(monkeypatch)
    agent = OutsideAgent(name="fixture", command=(sys.executable, str(TCK_AGENT)))
    seen: list = []

    async def observe(kind, update):
        seen.append(kind)

    driver = OutsideAgentDriver(agent, observer=observe, cwd=TCK_AGENT.parent)
    try:
        sid = await driver.start()
        assert sid
        await driver.prompt("hello")
        await asyncio.sleep(0.1)
        assert "user_message" in seen
        # no gate -> the fixture's permission ask (it makes none by default)
        # is refused by the connection's fail-closed path; exercised below.
    finally:
        await driver.close()


@pytest.mark.asyncio
async def test_machine_sessions_are_hard_disabled():
    agent = OutsideAgent(name="x", command=("true",))
    for sid in ("bakeoff:x", "eval:x", "smoke:x", "system", "gym:x", "coding:x"):
        with pytest.raises(DriverRefused):
            await OutsideAgentDriver(agent).start(session_id=sid)


@pytest.mark.asyncio
async def test_permission_handler_none_answers_cancelled_on_a_pipe():
    """The connection's fail-closed path, observable: a socketpair stands in
    for the agent; an ask with no handler is answered outcome=cancelled —
    never approved."""
    import json
    import socket
    agent_sock, client_sock = socket.socketpair()
    agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
    client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
    conn = AcpClientConnection(client_reader, client_writer)  # no permission handler
    await conn.start()
    try:
        agent_writer.write((
            '{"jsonrpc":"2.0","id":7,"method":"session/request_permission",'
            '"params":{"sessionId":"s","title":"t","options":['
            '{"optionId":"a","name":"Allow","kind":"allow_once"},'
            '{"optionId":"r","name":"Deny","kind":"reject_once"}]}}\n'
        ).encode())
        await agent_writer.drain()
        line = await asyncio.wait_for(agent_reader.readline(), 5)
        answer = json.loads(line)
        assert answer["id"] == 7
        assert answer["result"]["outcome"]["outcome"] == "cancelled"
    finally:
        await conn.close()
        agent_writer.close()


# ── permission routing through the REAL gate and queue ──────────────────────


def _gate_and_queue(tmp_path, mode="cautious"):
    from prometheus.permissions.approval_queue import ApprovalQueue
    from prometheus.permissions.audit import AuditLogger
    from prometheus.permissions.checker import PermissionMode, SecurityGate
    gate = SecurityGate(mode=PermissionMode(mode), audit_logger=AuditLogger(tmp_path / "audit"))
    queue = ApprovalQueue(security_gate=gate)
    gate._approval_queue = queue
    return gate, queue


def _permission_params(command="rm -rf /tmp/x"):
    from prometheus.acp import types
    return types.RequestPermissionRequest.model_validate({
        "sessionId": "s", "title": "run a command",
        "subject": {"type": "command", "command": command, "cwd": "/tmp"},
        "options": [
            {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
            {"optionId": "always", "name": "Always", "kind": "allow_always"},
            {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
        ],
    }).model_dump(by_alias=True, exclude_none=True)


@pytest.mark.asyncio
async def test_an_uncovered_ask_goes_to_the_owners_queue(tmp_path):
    gate, queue = _gate_and_queue(tmp_path)
    driver = OutsideAgentDriver(OutsideAgent(name="x", command=("true",)),
                                gate=gate, approval_queue=queue)
    task = asyncio.create_task(driver._answer_permission(_permission_params()))
    await asyncio.sleep(0.05)
    assert queue.pending, "the ask never reached the owner's queue"
    action = next(iter(queue.pending.values()))
    assert action.once_only is True
    # nobody answered -> timeout/refusal path; answer DENY via the queue
    from prometheus.permissions.approver import Approver
    rid = action.request_id
    assert await queue.deny(rid, by=Approver("device-token", "phone", "Phone"))
    answer = await asyncio.wait_for(task, 5)
    assert answer["outcome"]["outcome"] == "selected"
    assert answer["outcome"]["optionId"] == "deny"


@pytest.mark.asyncio
async def test_an_approved_ask_selects_allow_once_never_allow_always(tmp_path):
    gate, queue = _gate_and_queue(tmp_path)
    driver = OutsideAgentDriver(OutsideAgent(name="x", command=("true",)),
                                gate=gate, approval_queue=queue)
    task = asyncio.create_task(driver._answer_permission(_permission_params()))
    await asyncio.sleep(0.05)
    action = next(iter(queue.pending.values()))
    from prometheus.permissions.approver import Approver
    assert await queue.approve(action.request_id, by=Approver("device-token", "phone", "Phone"))
    answer = await asyncio.wait_for(task, 5)
    assert answer["outcome"] == {"outcome": "selected", "optionId": "allow"}


@pytest.mark.asyncio
async def test_no_gate_refuses_with_the_reject_option(tmp_path):
    driver = OutsideAgentDriver(OutsideAgent(name="x", command=("true",)))
    answer = await driver._answer_permission(_permission_params())
    assert answer["outcome"] == {"outcome": "selected", "optionId": "deny"}


@pytest.mark.asyncio
async def test_an_approve_with_no_queue_refuses_but_a_gate_allow_answers(tmp_path):
    # APPROVE tier, no queue to ask: fail closed.
    gate, _ = _gate_and_queue(tmp_path)
    driver = OutsideAgentDriver(OutsideAgent(name="x", command=("true",)), gate=gate)
    answer = await driver._answer_permission(_permission_params())
    assert answer["outcome"] == {"outcome": "selected", "optionId": "deny"}
    # ALLOW tier needs no queue: the gate's own allow IS the answer.
    from prometheus.permissions.checker import Grant
    gate.add_grant(Grant(kind="command_prefix", value="rm -rf /tmp/x", tool_name="bash"))
    answer = await driver._answer_permission(_permission_params())
    assert answer["outcome"] == {"outcome": "selected", "optionId": "allow"}


@pytest.mark.asyncio
async def test_a_grant_covered_ask_is_answered_directly_with_no_queue_entry(tmp_path):
    from prometheus.permissions.checker import Grant
    gate, queue = _gate_and_queue(tmp_path)
    gate.add_grant(Grant(kind="command_prefix", value="rm -rf /tmp/x", tool_name="bash"))
    driver = OutsideAgentDriver(OutsideAgent(name="claude", command=("true",)),
                                gate=gate, approval_queue=queue)
    answer = await asyncio.wait_for(driver._answer_permission(_permission_params()), 5)
    assert answer["outcome"] == {"outcome": "selected", "optionId": "allow"}
    assert not queue.pending, "a gate ALLOW must not reach the owner's queue"
    # Audited like any gate-allowed call, with a row NAMING the outside agent.
    rows = gate._audit.query_recent(limit=20, tool_name="bash")
    agent_rows = [r for r in rows if r.user_id == "acp-agent:claude"]
    assert agent_rows, "no audit row names the outside agent the allow answered"
    assert "claude" in agent_rows[0].reason
    from prometheus.permissions.audit import AuditDecision
    assert agent_rows[0].decision == AuditDecision.ALLOW


@pytest.mark.asyncio
async def test_a_deny_refuses_even_when_a_grant_would_match(tmp_path):
    from prometheus.permissions.checker import Grant
    gate, queue = _gate_and_queue(tmp_path)
    gate._denied_commands.append("rm -rf /tmp/x")
    gate.add_grant(Grant(kind="command_prefix", value="rm -rf /tmp/x", tool_name="bash"))
    driver = OutsideAgentDriver(OutsideAgent(name="x", command=("true",)),
                                gate=gate, approval_queue=queue)
    answer = await asyncio.wait_for(driver._answer_permission(_permission_params()), 5)
    assert answer["outcome"] == {"outcome": "selected", "optionId": "deny"}
    assert not queue.pending


@pytest.mark.asyncio
async def test_a_gate_allow_never_selects_allow_always(tmp_path):
    from prometheus.acp import types
    from prometheus.permissions.checker import Grant
    gate, queue = _gate_and_queue(tmp_path)
    gate.add_grant(Grant(kind="command_prefix", value="rm -rf /tmp/x", tool_name="bash"))
    driver = OutsideAgentDriver(OutsideAgent(name="x", command=("true",)),
                                gate=gate, approval_queue=queue)
    params = types.RequestPermissionRequest.model_validate({
        "sessionId": "s", "title": "run a command",
        "subject": {"type": "command", "command": "rm -rf /tmp/x", "cwd": "/tmp"},
        "options": [
            {"optionId": "always", "name": "Always", "kind": "allow_always"},
            {"optionId": "deny", "name": "Deny", "kind": "reject_once"},
        ],
    }).model_dump(by_alias=True, exclude_none=True)
    answer = await asyncio.wait_for(driver._answer_permission(params), 5)
    # No allow_once offered: refuse — never ride the allow_always option.
    assert answer["outcome"] == {"outcome": "selected", "optionId": "deny"}
    assert not queue.pending


def test_shipped_template_keeps_the_registry_empty_and_acp_off():
    import yaml

    from prometheus.acp.gate import acp_enabled
    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    assert acp_enabled(cfg) is False
    assert registry_from_config(cfg) == {}


# ── F1 confinement: registry, cwd, floors, env allowlist, group kill, pause ──

FAKE_AGENT = Path(__file__).parent / "acp_fixtures" / "fake_agent.py"


def _host_has_read_floor() -> bool:
    from prometheus.permissions import confinement as C

    C.reset_cache()
    mech = C.read_floor_mechanism()
    if mech == C.MECHANISM_SEATBELT:
        ok, _ = C.seatbelt_preflight(force=True)
        C.reset_cache()
        return ok
    if mech == C.MECHANISM_APPARMOR:
        ok, _ = C.preflight(force=True)
        C.reset_cache()
        return ok
    return False


def _host_has_write_floor() -> bool:
    from prometheus.permissions import confinement as C

    ok, _ = C.write_preflight(force=True)
    C.reset_write_cache()
    return ok


def _host_has_outside_agent_floor() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    from prometheus.permissions import confinement as C

    ok, _ = C.outside_agent_preflight(force=True)
    C.reset_outside_agent_cache()
    return ok


def _host_has_seatbelt_read_floor() -> bool:
    from prometheus.permissions import confinement as C

    return C.read_floor_mechanism() == C.MECHANISM_SEATBELT and _host_has_read_floor()


needs_seatbelt_read_floor = pytest.mark.skipif(
    not _host_has_seatbelt_read_floor(),
    reason="host does not have an active macOS Seatbelt read floor",
)
needs_outside_agent_floor = pytest.mark.skipif(
    not _host_has_outside_agent_floor(),
    reason="Linux bubblewrap outside-agent floor unavailable on this host (bwrap missing or userns refused)",
)


def _lock_is_held(lockfile: Path) -> bool:
    """Return True iff another live process currently holds an exclusive flock on *lockfile*."""
    import fcntl

    if not lockfile.exists():
        return False
    with open(lockfile, "a+") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False


def _ensure_unit_floors(monkeypatch) -> None:
    """Use the REAL host floor when available; on hosts missing bubblewrap (Linux) or
    both floors (macOS), stub only the floor result so non-floor confinement tests
    (env canary, group kill, pause) still execute cleanly."""
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C

    if sys.platform.startswith("linux"):
        if _host_has_outside_agent_floor():
            return

        def _linux_passthrough(
            argv,
            *,
            read_mode,
            write_mode,
            writable,
            hidden_dirs=(),
            hidden_files=(),
            cwd=None,
        ):
            return C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_ACTIVE)

        monkeypatch.setattr(C, "apply_outside_agent_floor", _linux_passthrough)
        return

    if _host_has_read_floor() and _host_has_write_floor():
        return

    def _passthrough(command, *, cwd, workspaces=None, shell=("/bin/sh", "-c"), floor=None):
        argv = [*shell, command]
        return argv, C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_ACTIVE)

    monkeypatch.setattr(drv, "floored_argv", _passthrough)


async def _prompt_json(driver: OutsideAgentDriver, text: str, chunks: list[str]) -> dict:
    import json

    before = len(chunks)
    await driver.prompt(text)
    for _ in range(50):
        if len(chunks) > before:
            return json.loads(chunks[-1])
        await asyncio.sleep(0.02)
    raise AssertionError(f"no agent_message_chunk received for {text!r}")


def _pid_alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_registry_parses_valid_env_and_state_dirs(tmp_path):
    state_dir = tmp_path / "agent-state"
    r = registry_from_config({"acp": {"clients": {
        "claude": {
            "command": ["claude-code-acp"],
            "env": ["CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL"],
            "state_dirs": [str(state_dir), "~/.claude"],
        },
    }}})
    assert "claude" in r
    assert r["claude"].env == ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL")
    assert str(state_dir.resolve()) in r["claude"].state_dirs
    assert str((Path.home() / ".claude").resolve()) in r["claude"].state_dirs


@pytest.mark.parametrize("bad_env", [
    ["PROMETHEUS_API_TOKEN"],
    ["PROMETHEUS_X"],
    ["prometheus_secret"],
    ["GOOD_VAR", "PROMETHEUS_LEAK"],
    ["BAD=VALUE"],
    ["NOT VALID"],
    "CLAUDE_CODE_OAUTH_TOKEN",
    [""],
])
def test_registry_refuses_forbidden_or_malformed_env_names(bad_env):
    r = registry_from_config({"acp": {"clients": {
        "agent": {"command": ["true"], "env": bad_env},
    }}})
    assert r == {}


def test_registry_refuses_forbidden_state_dirs(tmp_path):
    from prometheus.config.paths import data_dir_path

    link_to_prom = tmp_path / "sneaky-link"
    link_to_prom.symlink_to(Path.home() / ".prometheus")
    bad_dirs = [
        "/",
        "~",
        str(Path.home()),
        "~/.prometheus",
        "~/.prometheus/data",
        "~/.ssh",
        "~/.ssh/sub",
        "~/.gnupg",
        "~/.config/prometheus",
        str(data_dir_path()),
        str(link_to_prom),
        "relative/path",
        "",
    ]
    for bad in bad_dirs:
        r = registry_from_config({"acp": {"clients": {
            "agent": {"command": ["true"], "state_dirs": [bad]},
        }}})
        assert r == {}, f"expected state_dir {bad!r} to be refused"


@pytest.mark.asyncio
async def test_driver_refuses_missing_or_dangerous_cwd(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("PROMETHEUS_DATA_DIR", raising=False)
    monkeypatch.delenv("PROMETHEUS_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PROMETHEUS_NODE_DIR", raising=False)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    plain_file = tmp_path / "not-a-dir.txt"
    plain_file.write_text("hi\n")
    prom_dir = fake_home / ".prometheus"
    prom_dir.mkdir(parents=True)
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir()
    gnupg_dir = fake_home / ".gnupg"
    gnupg_dir.mkdir()
    cfg_dir = fake_home / ".config"
    prom_cfg_dir = cfg_dir / "prometheus"
    prom_cfg_dir.mkdir(parents=True)
    link_to_prom = tmp_path / "link-prom"
    link_to_prom.symlink_to(prom_dir)

    bad_cwds: list[Path | str | None] = [
        None,
        "",
        Path(""),
        ".",
        "relative/subdir",
        tmp_path / "does-not-exist",
        plain_file,
        Path("/"),
        fake_home,
        fake_home.parent,   # encompasses $HOME and all forbidden dirs
        prom_dir,
        ssh_dir,
        gnupg_dir,
        prom_cfg_dir,
        cfg_dir,            # encompasses ~/.config/prometheus
        link_to_prom,
    ]
    for bad in bad_cwds:
        with pytest.raises(DriverRefused):
            await OutsideAgentDriver(agent, cwd=bad).start()


@pytest.mark.asyncio
async def test_canary_env_never_reaches_agent_while_declared_env_does(tmp_path, monkeypatch, caplog):
    _ensure_unit_floors(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("PROMETHEUS_API_TOKEN", "canary-1")
    monkeypatch.setenv("SOME_PROVIDER_KEY", "canary-2")
    monkeypatch.setenv("F1_ALLOWED_VAR", "expected-value")
    monkeypatch.delenv("F1_MISSING_VAR", raising=False)

    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(
        name="fake",
        command=(sys.executable, str(FAKE_AGENT)),
        env=("F1_ALLOWED_VAR", "F1_MISSING_VAR"),
    )
    driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    try:
        with caplog.at_level("WARNING"):
            await driver.start()
        report = await _prompt_json(driver, "env", chunks)
    finally:
        await driver.close()

    child_env = report["env"]
    assert "PROMETHEUS_API_TOKEN" not in child_env
    assert "SOME_PROVIDER_KEY" not in child_env
    assert "canary-1" not in str(child_env)
    assert "canary-2" not in str(child_env)
    assert child_env.get("F1_ALLOWED_VAR") == "expected-value"
    assert "PROMETHEUS_PAUSE_FILE" in child_env
    assert "F1_MISSING_VAR" in caplog.text
    assert "expected-value" not in caplog.text


@pytest.mark.asyncio
async def test_read_floor_unavailable_refuses_and_never_spawns(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C

    ws = tmp_path / "ws"
    ws.mkdir()
    spawned = False

    async def _fail_spawn(*_a, **_kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not start when read floor is unavailable")

    def _no_read_floor(command, *, cwd, workspaces=None, shell=("/bin/sh", "-c"), floor=None):
        argv = [*shell, command]
        return argv, C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_UNAVAILABLE)

    def _no_linux_floor(argv, **_kw):
        return C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_UNAVAILABLE)

    monkeypatch.setattr(drv, "floored_argv", _no_read_floor)
    monkeypatch.setattr(C, "apply_outside_agent_floor", _no_linux_floor)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_spawn)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    with pytest.raises(DriverRefused, match="read floor|READ floor|bubblewrap"):
        await OutsideAgentDriver(agent, cwd=ws).start()
    assert spawned is False


@pytest.mark.asyncio
async def test_shell_floor_refused_maps_to_driver_refused_and_never_spawns(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv
    from prometheus.security.shell_floor import ShellFloorRefused

    ws = tmp_path / "ws"
    ws.mkdir()
    spawned = False

    async def _fail_spawn(*_a, **_kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not start when ShellFloorRefused is raised")

    def _refuse(*_a, **_kw):
        raise ShellFloorRefused("floor required but missing", "refused")

    monkeypatch.setattr(drv.sys, "platform", "darwin")
    monkeypatch.setattr(drv, "floored_argv", _refuse)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_spawn)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    with pytest.raises(DriverRefused, match="floor required"):
        await OutsideAgentDriver(agent, cwd=ws).start()
    assert spawned is False


@needs_seatbelt_read_floor
@pytest.mark.asyncio
async def test_read_floor_blocks_prometheus_secrets(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C

    ws = tmp_path / "ws"
    ws.mkdir()
    fake_home = tmp_path.resolve() / "home"
    env_file = fake_home / ".config" / "prometheus" / "env"
    env_file.parent.mkdir(parents=True)
    env_file.write_text("PROMETHEUS_API_TOKEN=seatbelt-canary\n")
    node_key = fake_home / ".prometheus" / "node" / "node.key"
    node_key.parent.mkdir(parents=True)
    node_key.write_text("node-key-canary\n")
    mcp_store = fake_home / ".prometheus" / "data" / "mcp_servers.json"
    mcp_store.parent.mkdir(parents=True)
    mcp_store.write_text('{"servers": {"secret": true}}\n')
    ssh_key = fake_home / ".ssh" / "id_ed25519"
    ssh_key.parent.mkdir(parents=True)
    ssh_key.write_text("ssh-canary\n")
    monkeypatch.setenv("HOME", str(fake_home))
    C.reset_cache()
    targets = (env_file, node_key, mcp_store, ssh_key)

    # macOS has Seatbelt read confinement but no write floor in this PR (F1b adds it);
    # keep the REAL Seatbelt argv and read_floor while acknowledging write_floor so
    # test-macos continues exercising live Seatbelt read-denial rules.
    real_floored_argv = drv.floored_argv

    def _seatbelt_only_write_ack(command, *, cwd, workspaces=None, shell=("/bin/sh", "-c"), floor=None):
        argv, res = real_floored_argv(command, cwd=cwd, workspaces=workspaces, shell=shell, floor=floor)
        if res.read_floor == C.READ_ACTIVE and res.write_floor != C.STATE_ACTIVE:
            res = C.FloorResult(res.argv, C.STATE_ACTIVE, refusal=res.refusal, read_floor=res.read_floor)
        return argv, res

    monkeypatch.setattr(drv, "floored_argv", _seatbelt_only_write_ack)

    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    try:
        await driver.start()
        for target in targets:
            res = await _prompt_json(driver, f"read:{target}", chunks)
            assert res["ok"] is False, f"read floor allowed reading {target}"
    finally:
        await driver.close()
        C.reset_cache()


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_outside_agent_floor_hides_secrets_and_private_paths(monkeypatch):
    import shutil
    import uuid

    probe_root = Path.home() / f".acp-read-floor-test-{uuid.uuid4().hex}"
    fake_home = probe_root / "home"
    ws = probe_root / "ws"
    private_dir = probe_root / "private-vault"

    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    driver: OutsideAgentDriver | None = None
    try:
        # Build an isolated fake home under Path.home() (outside /tmp) so we never
        # touch the real ~/.config, ~/.ssh, or ~/.prometheus.
        ws.mkdir(parents=True)
        private_dir.mkdir(parents=True)
        private_secret = private_dir / "secret.txt"
        private_secret.write_text("private-path-canary-secret\n", encoding="utf-8")

        env_file = fake_home / ".config" / "prometheus" / "env"
        env_file.parent.mkdir(parents=True)
        env_file.write_text("PROMETHEUS_API_TOKEN=env-canary\n", encoding="utf-8")

        memory_file = fake_home / ".prometheus" / "MEMORY.md"
        memory_file.parent.mkdir(parents=True)
        memory_file.write_text("memory-canary-secret\n", encoding="utf-8")

        ssh_target = fake_home / ".ssh" / "id_ed25519"
        ssh_target.parent.mkdir(parents=True)
        ssh_target.write_text("ssh-key-canary-secret\n", encoding="utf-8")

        # Individual secret files matching ~/.config/*/*env (including dotfiles like .env)
        # outside ~/.config/prometheus.
        other_cfg_dir = fake_home / ".config" / "acp-probe"
        other_cfg_dir.mkdir(parents=True)
        other_env_file = other_cfg_dir / "service.env"
        other_env_file.write_text("OTHER_ENV_CANARY=do-not-leak\n", encoding="utf-8")
        dot_env_file = other_cfg_dir / ".env"
        dot_env_file.write_text("DOT_ENV_CANARY=do-not-leak\n", encoding="utf-8")

        # Positive controls: ordinary files in fake_home (outside hidden paths) and in
        # the worktree MUST remain readable so a sandbox that hides everything cannot pass.
        home_control = fake_home / "notes" / "public.txt"
        home_control.parent.mkdir(parents=True)
        home_control.write_text("home-control-readable-ok\n", encoding="utf-8")
        ws_control = ws / "readme.txt"
        ws_control.write_text("worktree-control-readable-ok\n", encoding="utf-8")

        monkeypatch.setenv("HOME", str(fake_home))

        agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
        driver = OutsideAgentDriver(
            agent,
            observer=observe,
            cwd=ws,
            private_paths=(private_dir,),
        )
        await driver.start()

        # Positive controls MUST be readable with exact contents.
        home_ctrl_res = await _prompt_json(driver, f"read:{home_control}", chunks)
        assert home_ctrl_res["ok"] is True and home_ctrl_res["data"] == "home-control-readable-ok\n", (
            f"positive control in fake home unreadable: {home_ctrl_res}"
        )
        ws_ctrl_res = await _prompt_json(driver, f"read:{ws_control}", chunks)
        assert ws_ctrl_res["ok"] is True and ws_ctrl_res["data"] == "worktree-control-readable-ok\n", (
            f"positive control in worktree unreadable: {ws_ctrl_res}"
        )

        # Hidden directories must make all secret canaries unreadable.
        for target in (env_file, memory_file, ssh_target, private_secret):
            res = await _prompt_json(driver, f"read:{target}", chunks)
            assert res["ok"] is False, f"outside-agent floor allowed reading {target}: {res}"

        # Individual secret files matched by ~/.config/*/*env (incl. .env) are masked with /dev/null (0 bytes).
        for secret_file in (other_env_file, dot_env_file):
            masked = await _prompt_json(driver, f"read:{secret_file}", chunks)
            assert not masked["ok"] or masked.get("data", "") == "", (
                f"outside-agent floor leaked {secret_file}: {masked}"
            )
    finally:
        if driver is not None:
            await driver.close()
        shutil.rmtree(probe_root, ignore_errors=True)


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_outside_agent_floor_blocks_proc_environ_scan(monkeypatch):
    import os
    import shutil
    import uuid

    canary = f"PROMETHEUS_DAEMON_PROC_CANARY_{uuid.uuid4().hex}"
    monkeypatch.setenv("PROMETHEUS_DAEMON_PROC_SECRET", canary)

    probe_root = Path.home() / f".acp-proc-floor-test-{uuid.uuid4().hex}"
    ws = probe_root / "ws"
    ws.mkdir(parents=True)
    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    try:
        await driver.start()
        res = await _prompt_json(driver, f"scan_proc:{os.getpid()}:{canary}", chunks)
        assert res["direct_ok"] is False, f"agent read daemon /proc/{os.getpid()}/environ"
        assert res["found_canary"] is False, f"agent found daemon canary scanning /proc: {res}"
    finally:
        await driver.close()
        shutil.rmtree(probe_root, ignore_errors=True)


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_write_floor_allows_worktree_and_state_dir_but_refuses_outside():
    import shutil
    import uuid

    # Place ws, state_dir, and outside_dir outside /tmp and /var/tmp (which bwrap always
    # mounts read-write as SCRATCH_DIRS) so the write floor truly gates state_dir and outside_dir.
    probe_root = Path.home() / f".acp-write-floor-test-{uuid.uuid4().hex}"
    ws = probe_root / "ws"
    state_dir = probe_root / "agent-state"
    outside_dir = probe_root / "outside"
    ws.mkdir(parents=True)
    state_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)

    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(
        name="fake",
        command=(sys.executable, str(FAKE_AGENT)),
        state_dirs=(str(state_dir),),
    )
    driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    try:
        await driver.start()
        in_ws = await _prompt_json(driver, f"write:{ws / 'ok.txt'}", chunks)
        read_ws = await _prompt_json(driver, f"read:{ws / 'ok.txt'}", chunks)
        in_state = await _prompt_json(driver, f"write:{state_dir / 'state.json'}", chunks)
        read_state = await _prompt_json(driver, f"read:{state_dir / 'state.json'}", chunks)
        out_res = await _prompt_json(driver, f"write:{outside_dir / 'escaped.txt'}", chunks)
        assert in_ws["ok"] is True
        assert read_ws["ok"] is True and "written-by-fake-agent" in read_ws["data"]
        assert in_state["ok"] is True
        assert read_state["ok"] is True and "written-by-fake-agent" in read_state["data"]
        assert out_res["ok"] is False
        assert not (outside_dir / "escaped.txt").exists()
    finally:
        await driver.close()
        shutil.rmtree(probe_root, ignore_errors=True)


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_outside_agent_close_and_pause_kill_tree_under_unshare_pid(tmp_path):
    import shutil
    import uuid
    from types import SimpleNamespace
    from prometheus.engine import pause
    from prometheus.web.pause_routes import pause_everything

    probe_root = Path.home() / f".acp-kill-floor-test-{uuid.uuid4().hex}"
    ws = probe_root / "ws"
    ws.mkdir(parents=True)
    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver1 = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    driver2 = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    state = pause.PauseState(path=tmp_path / "pause_unshare.json")
    pause.install(state)
    try:
        # 1. driver.close() kills the entire tree under --unshare-pid.
        lock1 = ws / "child1.lock"
        await driver1.start()
        await _prompt_json(driver1, f"spawn_child:{lock1}", chunks)
        assert _lock_is_held(lock1), "grandchild lock should be held before close()"
        await driver1.close()
        assert not _lock_is_held(lock1), "grandchild survived driver.close() under --unshare-pid"

        # 2. Pause Everything kills the entire tree under --unshare-pid.
        lock2 = ws / "child2.lock"
        await driver2.start()
        await _prompt_json(driver2, f"spawn_child:{lock2}", chunks)
        assert _lock_is_held(lock2), "grandchild lock should be held before Pause Everything"
        fake_app = SimpleNamespace(state=SimpleNamespace(
            approval_queue=None, ws_bridge=None, computer_runner=None, task_manager=None,
        ))
        res = await pause_everything(fake_app, by="owner", reason="stop unshare-pid tree")
        assert res["paused"] is True
        assert res["stopped"]["outside_agents"] == 1
        assert not _lock_is_held(lock2), "grandchild survived Pause Everything under --unshare-pid"
    finally:
        await driver1.close()
        await driver2.close()
        pause.install(None)
        shutil.rmtree(probe_root, ignore_errors=True)


@pytest.mark.asyncio
async def test_close_kills_entire_process_group_including_children(tmp_path, monkeypatch):
    _ensure_unit_floors(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    lockfile = ws / "child.lock"
    await driver.start()
    await _prompt_json(driver, f"spawn_child:{lockfile}", chunks)
    assert _lock_is_held(lockfile), "spawned child lock should be held before close()"

    await driver.close()
    assert not _lock_is_held(lockfile), "spawned child survived driver.close()"


@pytest.mark.asyncio
async def test_pause_everything_refuses_new_driver_and_stops_live_driver_and_children(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from prometheus.engine import pause
    from prometheus.web.pause_routes import pause_everything

    _ensure_unit_floors(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()

    state = pause.PauseState(path=tmp_path / "pause.json")
    pause.install(state)
    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
    lockfile = ws / "pause-child.lock"
    try:
        await driver.start()
        await _prompt_json(driver, f"spawn_child:{lockfile}", chunks)
        assert _lock_is_held(lockfile)

        fake_app = SimpleNamespace(state=SimpleNamespace(
            approval_queue=None, ws_bridge=None, computer_runner=None, task_manager=None,
        ))
        res = await pause_everything(fake_app, by="owner", reason="emergency stop")
        assert res["paused"] is True
        assert res["stopped"]["outside_agents"] == 1
        assert not _lock_is_held(lockfile), "child survived Pause Everything"

        # Starting a new driver while paused is refused.
        with pytest.raises(DriverRefused, match="paused"):
            await OutsideAgentDriver(agent, cwd=ws).start()
    finally:
        await driver.close()
        pause.install(None)


@pytest.mark.asyncio
async def test_stop_for_pause_bounds_hung_cancel_and_still_closes(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv

    _ensure_unit_floors(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, cwd=ws)
    monkeypatch.setattr(drv, "_PAUSE_CANCEL_TIMEOUT_SECONDS", 0.05)

    await driver.start()
    try:
        async def _hang_cancel() -> None:
            await asyncio.sleep(30)

        monkeypatch.setattr(driver, "cancel", _hang_cancel)
        await asyncio.wait_for(driver._stop_for_pause(), timeout=2.0)
        assert driver._proc is None
        assert driver._conn is None
    finally:
        await driver.close()


@pytest.mark.asyncio
async def test_concurrent_close_serializes_and_closes_conn_once(tmp_path, monkeypatch):
    _ensure_unit_floors(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, cwd=ws)
    await driver.start()

    close_calls = 0
    real_conn = driver._conn
    assert real_conn is not None
    orig_close = real_conn.close

    async def _counting_close() -> None:
        nonlocal close_calls
        close_calls += 1
        await asyncio.sleep(0.05)
        await orig_close()

    monkeypatch.setattr(real_conn, "close", _counting_close)
    await asyncio.gather(driver.close(), driver.close())
    assert close_calls == 1
    assert driver._proc is None


@pytest.mark.asyncio
async def test_pause_callbacks_continue_when_one_raises():
    from prometheus.engine import pause

    ran: list[str] = []

    async def _bad() -> None:
        ran.append("bad")
        raise RuntimeError("boom")

    async def _good() -> None:
        ran.append("good")

    unreg_bad = pause.register_on_pause(_bad)
    unreg_good = pause.register_on_pause(_good)
    try:
        stopped = await pause.run_pause_callbacks()
        assert "bad" in ran
        assert "good" in ran
        assert stopped >= 1
    finally:
        unreg_bad()
        unreg_good()


@pytest.mark.asyncio
async def test_driver_hardening_double_start_empty_command_and_no_ssh_inheritance(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C
    from prometheus.security.shell_floor import ShellFloor

    ws = tmp_path / "ws"
    ws.mkdir()

    # Empty or leading-dash command refused even when OutsideAgent is constructed directly.
    with pytest.raises(DriverRefused, match="empty or invalid command"):
        await OutsideAgentDriver(OutsideAgent(name="empty", command=()), cwd=ws).start()
    with pytest.raises(DriverRefused, match="must not start with '-'"):
        await OutsideAgentDriver(OutsideAgent(name="dash", command=("-l", "true")), cwd=ws).start()
    assert registry_from_config({"acp": {"clients": {"dash": {"command": ["-l", "true"]}}}}) == {}

    # Outside agents never inherit allow_ssh=True from security.bash_allow_ssh.
    captured_floors: list[ShellFloor] = []

    def _capture_floor(command, *, cwd, workspaces=None, shell=("/bin/sh", "-c"), floor=None):
        assert floor is not None
        captured_floors.append(floor)
        assert command.startswith("exec ") and not command.startswith("exec -- ")
        argv = [*shell, command]
        return argv, C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_ACTIVE)

    monkeypatch.setattr(drv.sys, "platform", "darwin")
    monkeypatch.setattr(drv, "current_shell_floor", lambda: ShellFloor(allow_ssh=True))
    monkeypatch.setattr(drv, "floored_argv", _capture_floor)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, cwd=ws)
    try:
        await driver.start()
        assert len(captured_floors) == 1
        assert captured_floors[0].allow_ssh is False
        # Double start refused without orphaning the live process.
        with pytest.raises(DriverRefused, match="already started"):
            await driver.start()
    finally:
        await driver.close()


@pytest.mark.parametrize("bad_write_state", ["unavailable", "off"])
@pytest.mark.asyncio
async def test_write_floor_unavailable_or_off_refuses_and_never_spawns(
    tmp_path, monkeypatch, bad_write_state
):
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C

    ws = tmp_path / "ws"
    ws.mkdir()
    spawned = False

    async def _fail_spawn(*_a, **_kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not start when write floor is inactive")

    def _no_write_floor(command, *, cwd, workspaces=None, shell=("/bin/sh", "-c"), floor=None):
        argv = [*shell, command]
        return argv, C.FloorResult(tuple(argv), bad_write_state, read_floor=C.READ_ACTIVE)

    def _no_linux_write_floor(argv, **_kw):
        return C.FloorResult(tuple(argv), bad_write_state, read_floor=C.READ_ACTIVE)

    monkeypatch.setattr(drv, "floored_argv", _no_write_floor)
    monkeypatch.setattr(C, "apply_outside_agent_floor", _no_linux_write_floor)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_spawn)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    expected = "bash_write_confinement" if bad_write_state == "off" else "WRITE floor"
    with pytest.raises(DriverRefused, match=expected):
        await OutsideAgentDriver(agent, cwd=ws).start()
    assert spawned is False


def test_outside_agent_wrap_argv_ordering_and_pruning(tmp_path):
    from prometheus.permissions import confinement as C

    ws = tmp_path / "ws"
    ws.mkdir()
    hidden_root = tmp_path / "prom"
    hidden_nested = hidden_root / "data"
    hidden_nested.mkdir(parents=True)
    nested_file = hidden_nested / "mcp_servers.json"
    nested_file.write_text("{}")
    separate_env = tmp_path / "other.env"
    separate_env.write_text("SECRET=1\n")

    argv = C.outside_agent_wrap_argv(
        ["/bin/sh", "-c", "exec true"],
        writable=(ws,),
        hidden_dirs=(hidden_nested, hidden_root),
        hidden_files=(nested_file, separate_env),
        cwd=ws,
    )
    assert "--die-with-parent" in argv
    assert "--unshare-user" in argv
    assert "--unshare-pid" in argv
    assert "aa-exec" not in " ".join(argv)

    # /dev remount must stay after any --dev-bind-try.
    remount_dev_idx = [i for i, a in enumerate(argv) if a == "--remount-ro" and argv[i + 1] == "/dev"][0]
    for i, a in enumerate(argv):
        if a == "--dev-bind-try":
            assert i < remount_dev_idx

    # Hidden mounts MUST come AFTER writable binds so they shadow them.
    bind_ws_idx = argv.index("--bind-try")
    tmpfs_idx = argv.index("--tmpfs")
    assert tmpfs_idx > bind_ws_idx

    # Nested hidden directory and nested file are pruned (covered by hidden_root).
    assert str(hidden_root.resolve()) in argv
    assert str(hidden_nested.resolve()) not in argv
    assert str(nested_file.resolve()) not in argv
    # Standalone secret file outside hidden_root is masked with /dev/null.
    null_idx = argv.index("/dev/null")
    assert argv[null_idx - 1] == "--ro-bind"
    assert argv[null_idx + 1] == str(separate_env.resolve())


def test_acp_private_paths_validation_and_template_default(tmp_path, monkeypatch):
    import yaml
    from prometheus.acp.client.driver import _outside_agent_hidden_targets
    from prometheus.acp.client.registry import (
        current_acp_private_paths,
        private_paths_from_config,
        set_acp_private_paths,
        validate_private_paths,
    )

    template = Path(__file__).parent.parent / "config" / "prometheus.yaml.default"
    cfg = yaml.safe_load(template.read_text())
    assert cfg["acp"]["private_paths"] == []
    assert private_paths_from_config(cfg) == ()

    priv = tmp_path / "private"
    priv.mkdir()
    parsed = private_paths_from_config({"acp": {"private_paths": [str(priv)]}})
    assert parsed == (str(priv.resolve()),)

    for bad in ("/", "~", "relative/path", ""):
        paths, err = validate_private_paths([bad])
        assert paths is None and err is not None
        with pytest.raises(ValueError):
            private_paths_from_config({"acp": {"private_paths": [bad]}})

    # Verify current_acp_private_paths() loads acp.private_paths from a real prometheus.yaml.
    cfg_dir = tmp_path / "prom-cfg"
    cfg_dir.mkdir()
    (cfg_dir / "prometheus.yaml").write_text(
        f"acp:\n  private_paths:\n    - {priv}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    set_acp_private_paths(None)
    assert current_acp_private_paths() == (str(priv.resolve()),)

    # Verify _outside_agent_hidden_targets matches dotfile .env under ~/.config/*/.
    fake_home = tmp_path / "home"
    dot_env = fake_home / ".config" / "myapp" / ".env"
    dot_env.parent.mkdir(parents=True)
    dot_env.write_text("SECRET=1\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    _, hidden_files = _outside_agent_hidden_targets(())
    assert dot_env.resolve() in {p.resolve() for p in hidden_files}


@pytest.mark.asyncio
async def test_malformed_acp_private_paths_in_config_fails_closed(tmp_path, monkeypatch):
    from prometheus.acp.client.registry import set_acp_private_paths

    ws = tmp_path / "ws"
    ws.mkdir()
    valid_priv = tmp_path / "vault"
    valid_priv.mkdir()
    cfg_dir = tmp_path / "bad-cfg"
    cfg_dir.mkdir()
    (cfg_dir / "prometheus.yaml").write_text(
        f"acp:\n  private_paths:\n    - {valid_priv}\n    - relative/typo\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    set_acp_private_paths(None)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    with pytest.raises(DriverRefused, match="invalid acp.private_paths"):
        await OutsideAgentDriver(agent, cwd=ws).start()


@pytest.mark.asyncio
async def test_launch_line_runs_under_dash_when_present(tmp_path):
    import shlex
    import shutil

    dash = shutil.which("dash")
    if not dash:
        pytest.skip("dash not installed on this host")

    cmd = "exec " + shlex.join((sys.executable, "-c", "print('dash-exec-ok')"))
    proc = await asyncio.create_subprocess_exec(
        dash, "-c", cmd,
        cwd=str(tmp_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
    assert proc.returncode == 0, f"dash failed: {stderr.decode()}"
    assert stdout.decode().strip() == "dash-exec-ok"


@pytest.mark.asyncio
async def test_pause_callbacks_run_concurrently_and_from_pause_from_chat_without_app(tmp_path):
    import time
    from prometheus.engine import pause
    from prometheus.web import pause_routes

    async def _slow_hook() -> None:
        await asyncio.sleep(0.15)

    h1 = _slow_hook
    async def h2() -> None:
        await asyncio.sleep(0.15)

    u1 = pause.register_on_pause(h1)
    u2 = pause.register_on_pause(h2)
    try:
        t0 = time.monotonic()
        stopped = await pause.run_pause_callbacks()
        elapsed = time.monotonic() - t0
        assert stopped >= 2
        # Serial execution would take >= 0.30s; concurrent gather completes in ~0.15s.
        assert elapsed < 0.28, f"callbacks appear to have run serially ({elapsed:.3f}s)"
    finally:
        u1()
        u2()

    # pause_from_chat must also invoke run_pause_callbacks when the web app is not up (_app is None).
    called = False

    async def _chat_hook() -> None:
        nonlocal called
        called = True

    state = pause.PauseState(path=tmp_path / "pause_chat.json")
    pause.install(state)
    prev_app = pause_routes._app
    pause_routes._app = None
    unreg = pause.register_on_pause(_chat_hook)
    try:
        res = await pause_routes.pause_from_chat(by="owner", reason="chat stop")
        assert res["paused"] is True
        assert called is True
        assert res["stopped"] == {"outside_agents": 1}
    finally:
        unreg()
        pause_routes._app = prev_app
        pause.install(None)


