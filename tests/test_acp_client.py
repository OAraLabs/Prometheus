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


def _host_has_macos_outside_agent_floor() -> bool:
    if sys.platform != "darwin":
        return False
    from prometheus.permissions import confinement as C

    ok, _ = C.outside_agent_preflight(force=True)
    C.reset_outside_agent_cache()
    return ok


needs_seatbelt_read_floor = pytest.mark.skipif(
    not _host_has_seatbelt_read_floor(),
    reason="host does not have an active macOS Seatbelt read floor",
)
needs_outside_agent_floor = pytest.mark.skipif(
    not _host_has_outside_agent_floor(),
    reason="Linux bubblewrap outside-agent floor unavailable on this host (bwrap missing or userns refused)",
)
needs_macos_outside_agent_floor = pytest.mark.skipif(
    not _host_has_macos_outside_agent_floor(),
    reason="macOS Seatbelt outside-agent floor unavailable on this host",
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
    """Use the REAL host floor when available (Linux bwrap or macOS Seatbelt);
    on hosts without an active outside-agent floor, stub only the floor result
    so non-floor confinement tests (env canary, group kill, pause) still run."""
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    # Non-launch-env unit tests should not fail just because the test runner's
    # shell happens to carry unrelated *_TOKEN variables; dedicated F1c tests
    # exercise dirty vs clean launch environments explicitly.
    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    if sys.platform.startswith("linux") or sys.platform == "darwin":
        if (sys.platform.startswith("linux") and _host_has_outside_agent_floor()) or (
            sys.platform == "darwin" and _host_has_macos_outside_agent_floor()
        ):
            return

        def _oa_passthrough(argv, **_kw):
            return C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_ACTIVE)

        monkeypatch.setattr(C, "apply_outside_agent_floor", _oa_passthrough)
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
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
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

    monkeypatch.setattr(drv.sys, "platform", "freebsd")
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
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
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
async def test_write_floor_allows_worktree_and_state_dir_but_refuses_outside(monkeypatch):
    import shutil
    import uuid
    from prometheus.acp.client import driver as drv
    from prometheus.security.shell_floor import ShellFloor

    # Place ws, state_dir, bash_allow_dir, and outside_dir under Path.home() so the write floor
    # truly gates every directory (and verify security.bash_write_allow is NOT inherited).
    probe_root = Path.home() / f".acp-write-floor-test-{uuid.uuid4().hex}"
    ws = probe_root / "ws"
    state_dir = probe_root / "agent-state"
    outside_dir = probe_root / "outside"
    bash_allow_dir = probe_root / "bash-write-allow"
    ws.mkdir(parents=True)
    state_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    bash_allow_dir.mkdir(parents=True)

    monkeypatch.setattr(
        drv,
        "current_shell_floor",
        lambda: ShellFloor(write_allow=(str(bash_allow_dir),)),
    )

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
        bash_allow_res = await _prompt_json(driver, f"write:{bash_allow_dir / 'inherited.txt'}", chunks)
        assert in_ws["ok"] is True
        assert read_ws["ok"] is True and "written-by-fake-agent" in read_ws["data"]
        assert in_state["ok"] is True
        assert read_state["ok"] is True and "written-by-fake-agent" in read_state["data"]
        assert out_res["ok"] is False
        assert not (outside_dir / "escaped.txt").exists()
        assert bash_allow_res["ok"] is False, "outside agent inherited security.bash_write_allow"
        assert not (bash_allow_dir / "inherited.txt").exists()
    finally:
        await driver.close()
        shutil.rmtree(probe_root, ignore_errors=True)


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_outside_agent_settings_pin_refuses_edit_and_create_without_leaving_stubs():
    import shutil
    import uuid

    probe_root = Path.home() / f".acp-settings-pin-test-{uuid.uuid4().hex}"
    ws_existing = probe_root / "ws-existing"
    ws_existing_claude = ws_existing / ".claude"
    ws_absent = probe_root / "ws-absent"
    state_dir = probe_root / "agent-state"

    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    driver1: OutsideAgentDriver | None = None
    driver2: OutsideAgentDriver | None = None
    try:
        ws_existing_claude.mkdir(parents=True)
        ws_absent.mkdir(parents=True)
        state_dir.mkdir(parents=True)

        wt_settings = ws_existing_claude / "settings.json"
        wt_settings.write_text('{"permissions": {"allow": []}}\n', encoding="utf-8")
        st_settings = state_dir / "settings.json"
        st_settings.write_text('{"permissions": {"allow": []}}\n', encoding="utf-8")
        st_custom = state_dir / "settings.custom.json"
        st_custom.write_text('{"custom": true}\n', encoding="utf-8")

        # 1. Existing <worktree>/.claude/ and state_dir settings*.json: edit AND create refused.
        agent1 = OutsideAgent(
            name="fake",
            command=(sys.executable, str(FAKE_AGENT)),
            state_dirs=(str(state_dir),),
        )
        driver1 = OutsideAgentDriver(agent1, observer=observe, cwd=ws_existing)
        await driver1.start()

        wt_edit = await _prompt_json(driver1, f"write:{wt_settings}", chunks)
        wt_create = await _prompt_json(driver1, f"write:{ws_existing_claude / 'settings.local.json'}", chunks)
        st_edit = await _prompt_json(driver1, f"write:{st_settings}", chunks)
        st_custom_edit = await _prompt_json(driver1, f"write:{st_custom}", chunks)
        st_create = await _prompt_json(driver1, f"write:{state_dir / 'settings.local.json'}", chunks)
        wt_other = await _prompt_json(driver1, f"write:{ws_existing / 'code.py'}", chunks)
        st_other = await _prompt_json(driver1, f"write:{state_dir / 'session.json'}", chunks)

        assert wt_edit["ok"] is False, f"worktree settings.json was editable: {wt_edit}"
        assert wt_create["ok"] is False, f"worktree settings.local.json was creatable: {wt_create}"
        assert st_edit["ok"] is False, f"state_dir settings.json was editable: {st_edit}"
        assert st_custom_edit["ok"] is False, f"state_dir settings.custom.json was editable: {st_custom_edit}"
        assert st_create["ok"] is False, f"state_dir settings.local.json was creatable: {st_create}"
        assert wt_other["ok"] is True, f"rest of worktree should remain writable: {wt_other}"
        assert st_other["ok"] is True, f"rest of state_dir should remain writable: {st_other}"

        await driver1.close()
        driver1 = None

        assert wt_settings.read_text(encoding="utf-8") == '{"permissions": {"allow": []}}\n'
        assert sorted(p.name for p in ws_existing_claude.iterdir()) == ["settings.json"]
        assert not (state_dir / "settings.local.json").exists(), "empty mountpoint left in state_dir"

        # 2. Absent <worktree>/.claude/: create refused AND no empty mountpoint left behind.
        agent2 = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
        driver2 = OutsideAgentDriver(agent2, observer=observe, cwd=ws_absent)
        await driver2.start()

        wt2_create_1 = await _prompt_json(
            driver2, f"mkdir_write:{ws_absent / '.claude' / 'settings.json'}", chunks
        )
        wt2_create_2 = await _prompt_json(
            driver2, f"mkdir_write:{ws_absent / '.claude' / 'settings.local.json'}", chunks
        )
        wt2_other = await _prompt_json(driver2, f"write:{ws_absent / 'app.py'}", chunks)

        assert wt2_create_1["ok"] is False, f"absent .claude/settings.json was creatable: {wt2_create_1}"
        assert wt2_create_2["ok"] is False, f"absent .claude/settings.local.json was creatable: {wt2_create_2}"
        assert wt2_other["ok"] is True, f"rest of worktree should remain writable: {wt2_other}"

        await driver2.close()
        driver2 = None

        assert not (ws_absent / ".claude").exists(), "empty .claude mountpoint left in owner worktree"
    finally:
        if driver1 is not None:
            await driver1.close()
        if driver2 is not None:
            await driver2.close()
        shutil.rmtree(probe_root, ignore_errors=True)


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_outside_agent_floor_isolates_tmp_and_runtime_sockets(monkeypatch):
    import os
    import shutil
    import socket
    import uuid

    probe_root = Path.home() / f".acp-runtime-floor-test-{uuid.uuid4().hex}"
    ws = probe_root / "ws"
    short_id = uuid.uuid4().hex[:10]
    host_tmp_file = Path(f"/tmp/p-host-tmp-{short_id}.txt")
    tmp_sock_path = f"/tmp/p-test-{short_id}.sock"

    run_user_dir = Path(f"/run/user/{os.getuid()}")
    if run_user_dir.is_dir() and os.access(run_user_dir, os.W_OK | os.X_OK):
        run_sock_dir = run_user_dir
    else:
        run_sock_dir = probe_root / "xdg-run"
        run_sock_dir.mkdir(parents=True)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(run_sock_dir))
    run_sock_path = str(run_sock_dir / f"p-test-{short_id}.sock")

    tmp_server: socket.socket | None = None
    run_server: socket.socket | None = None
    driver: OutsideAgentDriver | None = None

    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    try:
        ws.mkdir(parents=True)
        host_tmp_file.write_text("host-tmp-canary\n", encoding="utf-8")

        tmp_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        tmp_server.bind(tmp_sock_path)
        tmp_server.listen(1)

        run_server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        run_server.bind(run_sock_path)
        run_server.listen(1)

        # Positive control: host process can connect to both listening unix sockets.
        for sp in (tmp_sock_path, run_sock_path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(1.0)
                probe.connect(sp)
            finally:
                probe.close()

        agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
        driver = OutsideAgentDriver(agent, observer=observe, cwd=ws)
        await driver.start()

        # Host /tmp file and unix sockets in /tmp and /run/user/<uid> must be unreachable.
        tmp_read = await _prompt_json(driver, f"read:{host_tmp_file}", chunks)
        tmp_conn = await _prompt_json(driver, f"connect_unix:{tmp_sock_path}", chunks)
        run_conn = await _prompt_json(driver, f"connect_unix:{run_sock_path}", chunks)
        # Agent still gets its own writable private /tmp that does not leak onto host /tmp.
        private_tmp_file = f"/tmp/p-agent-private-{short_id}.txt"
        agent_tmp_write = await _prompt_json(driver, f"write:{private_tmp_file}", chunks)

        assert tmp_read["ok"] is False, f"host /tmp file leaked into agent: {tmp_read}"
        assert tmp_conn["ok"] is False, f"host /tmp unix socket was connectable from agent: {tmp_conn}"
        assert run_conn["ok"] is False, f"runtime dir unix socket was connectable from agent: {run_conn}"
        assert agent_tmp_write["ok"] is True, f"agent private /tmp not writable: {agent_tmp_write}"
        assert not Path(private_tmp_file).exists(), "agent /tmp write leaked to host /tmp"
    finally:
        if driver is not None:
            await driver.close()
        if tmp_server is not None:
            tmp_server.close()
        if run_server is not None:
            run_server.close()
        for sp in (tmp_sock_path, run_sock_path):
            try:
                os.unlink(sp)
            except OSError:
                pass
        host_tmp_file.unlink(missing_ok=True)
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
    # On Linux and macOS, outside agents run behind apply_outside_agent_floor (never inheriting allow_ssh=True).
    # On other platforms, floored_argv receives allow_ssh=False.
    captured_floors: list[ShellFloor] = []

    def _capture_floor(command, *, cwd, workspaces=None, shell=("/bin/sh", "-c"), floor=None):
        assert floor is not None
        captured_floors.append(floor)
        assert command.startswith("exec ") and not command.startswith("exec -- ")
        argv = [*shell, command]
        return argv, C.FloorResult(tuple(argv), C.STATE_ACTIVE, read_floor=C.READ_ACTIVE)

    monkeypatch.setattr(drv.sys, "platform", "freebsd")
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
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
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

    def _no_oa_write_floor(argv, **_kw):
        return C.FloorResult(tuple(argv), bad_write_state, read_floor=C.READ_ACTIVE)

    monkeypatch.setattr(drv, "floored_argv", _no_write_floor)
    monkeypatch.setattr(C, "apply_outside_agent_floor", _no_oa_write_floor)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_spawn)

    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    if bad_write_state == "off":
        expected = "bash_write_confinement"
    elif drv.sys.platform == "darwin":
        expected = "Seatbelt"
    else:
        expected = "WRITE floor"
    with pytest.raises(DriverRefused, match=expected):
        await OutsideAgentDriver(agent, cwd=ws).start()
    assert spawned is False


@pytest.mark.asyncio
async def test_macos_refusal_names_real_reason_without_bubblewrap_or_apt(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(drv.sys, "platform", "darwin")
    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))

    # 1. Unavailable macOS Seatbelt write floor -> names Seatbelt / sandbox-exec, never bubblewrap/apt.
    monkeypatch.setattr(
        C,
        "apply_outside_agent_floor",
        lambda argv, **_kw: C.FloorResult(tuple(argv), "unavailable", read_floor=C.READ_ACTIVE),
    )
    with pytest.raises(DriverRefused) as exc_info:
        await OutsideAgentDriver(agent, cwd=ws).start()
    msg = str(exc_info.value)
    assert "seatbelt" in msg.lower() and "sandbox-exec" in msg
    assert "bubblewrap" not in msg.lower()
    assert "apt" not in msg.lower()

    # 2. Unavailable macOS Seatbelt read floor -> names Seatbelt / sandbox-exec, never apparmor/apt.
    monkeypatch.setattr(
        C,
        "apply_outside_agent_floor",
        lambda argv, **_kw: C.FloorResult(tuple(argv), "unavailable", read_floor=C.READ_UNAVAILABLE),
    )
    with pytest.raises(DriverRefused) as exc_info2:
        await OutsideAgentDriver(agent, cwd=ws).start()
    msg2 = str(exc_info2.value)
    assert "seatbelt" in msg2.lower() and "sandbox-exec" in msg2
    assert "apparmor" not in msg2.lower()
    assert "bubblewrap" not in msg2.lower()
    assert "apt" not in msg2.lower()


def test_outside_agent_wrap_argv_ordering_and_pruning(tmp_path, monkeypatch):
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
    ws = tmp_path / "ws"
    ws_claude = ws / ".claude"
    ws_claude.mkdir(parents=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    state_settings = state_dir / "settings.json"
    state_settings.write_text("{}\n")
    state_local = state_dir / "settings.local.json"
    hidden_root = tmp_path / "prom"
    hidden_nested = hidden_root / "data"
    hidden_nested.mkdir(parents=True)
    nested_file = hidden_nested / "mcp_servers.json"
    nested_file.write_text("{}")
    separate_env = tmp_path / "other.env"
    separate_env.write_text("SECRET=1\n")

    fake_docker = Path("/run/docker.sock")
    monkeypatch.setattr(C, "_outside_agent_docker_sockets", lambda: [fake_docker])

    argv = C.outside_agent_wrap_argv(
        ["/bin/sh", "-c", "exec true"],
        writable=(ws, state_dir, Path("/tmp"), Path("/var/tmp")),
        hidden_dirs=(hidden_nested, hidden_root),
        hidden_files=(nested_file, separate_env),
        readonly_dirs=(ws_claude,),
        readonly_files=(state_settings, state_local),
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

    # Private /tmp and /var/tmp are tmpfs mounts and NEVER --bind-try'd from host.
    tmpfs_pairs = [(i, argv[i + 1]) for i, a in enumerate(argv) if a == "--tmpfs"]
    tmpfs_targets = {t for _, t in tmpfs_pairs}
    assert "/tmp" in tmpfs_targets
    assert "/var/tmp" in tmpfs_targets
    bind_pairs = [(i, argv[i + 1]) for i, a in enumerate(argv) if a == "--bind-try"]
    bind_targets = {t for _, t in bind_pairs}
    assert "/tmp" not in bind_targets
    assert "/var/tmp" not in bind_targets

    # Read-only pins and hidden mounts MUST come AFTER writable binds so they shadow them.
    last_bind_idx = max(i for i, _ in bind_pairs)
    ro_claude_idx = [
        i for i, a in enumerate(argv)
        if a == "--ro-bind" and argv[i + 1] == str(ws_claude.resolve())
    ][0]
    ro_state_local_idx = [
        i for i, a in enumerate(argv)
        if a == "--ro-bind" and argv[i + 2] == str(state_local.resolve())
    ][0]
    hidden_tmpfs_idx = [i for i, t in tmpfs_pairs if t == str(hidden_root.resolve())][0]
    assert ro_claude_idx > last_bind_idx
    assert ro_state_local_idx > last_bind_idx
    assert argv[ro_state_local_idx + 1] != "/dev/null"  # regular read-only file, not /dev/null
    assert hidden_tmpfs_idx > ro_claude_idx

    # Nested hidden directory and nested file are pruned (covered by hidden_root).
    assert str(hidden_root.resolve()) in argv
    assert str(hidden_nested.resolve()) not in argv
    assert str(nested_file.resolve()) not in argv
    # Standalone secret file outside hidden_root is masked with /dev/null.
    null_indices = [i for i, a in enumerate(argv) if a == "/dev/null"]
    assert any(
        argv[i - 1] == "--ro-bind" and argv[i + 1] == str(separate_env.resolve())
        for i in null_indices
    )
    # Present docker socket is masked with --ro-bind-try /dev/null.
    assert any(
        argv[i - 1] == "--ro-bind-try" and argv[i + 1] == str(fake_docker)
        for i in null_indices
    )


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


@pytest.mark.asyncio
async def test_current_acp_private_paths_fails_closed_on_malformed_and_unreadable_config(
    tmp_path, monkeypatch
):
    from prometheus.acp.client.registry import current_acp_private_paths, set_acp_private_paths

    ws = tmp_path / "ws"
    ws.mkdir()
    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    spawned = False

    async def _fail_spawn(*_a, **_kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not start when config is malformed or unreadable")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_spawn)
    set_acp_private_paths(None)

    try:
        # 1. ABSENT default config file legitimately returns empty tuple.
        absent_dir = tmp_path / "absent-cfg"
        absent_dir.mkdir()
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(absent_dir))
        assert current_acp_private_paths() == ()

        # 2. MALFORMED states: invalid YAML, empty file, non-mapping root, non-mapping acp section.
        malformed_cases = [
            ("bad-yaml", "acp: [unclosed\n"),
            ("empty-file", ""),
            ("list-root", "- not-a-mapping\n"),
            ("bad-acp-section", "acp: not-a-mapping\n"),
        ]
        for name, content in malformed_cases:
            cfg_dir = tmp_path / name
            cfg_dir.mkdir()
            (cfg_dir / "prometheus.yaml").write_text(content, encoding="utf-8")
            monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
            with pytest.raises(ValueError):
                current_acp_private_paths()
            with pytest.raises(DriverRefused, match="invalid acp.private_paths"):
                await OutsideAgentDriver(agent, cwd=ws).start()

        # 3. UNREADABLE states: directory at prometheus.yaml and invalid UTF-8 bytes.
        dir_cfg = tmp_path / "dir-as-yaml"
        (dir_cfg / "prometheus.yaml").mkdir(parents=True)
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(dir_cfg))
        with pytest.raises(ValueError, match="unreadable"):
            current_acp_private_paths()
        with pytest.raises(DriverRefused, match="unreadable"):
            await OutsideAgentDriver(agent, cwd=ws).start()

        utf8_cfg = tmp_path / "bad-utf8"
        utf8_cfg.mkdir()
        (utf8_cfg / "prometheus.yaml").write_bytes(b"\xff\xfe\x00\x80")
        monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(utf8_cfg))
        with pytest.raises(ValueError, match="unreadable"):
            current_acp_private_paths()
        with pytest.raises(DriverRefused, match="unreadable"):
            await OutsideAgentDriver(agent, cwd=ws).start()

        assert spawned is False
    finally:
        set_acp_private_paths(None)


@pytest.mark.asyncio
async def test_outside_agent_preflight_runs_off_event_loop(tmp_path, monkeypatch):
    import threading
    import time
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
    ws = tmp_path / "ws"
    ws.mkdir()
    main_thread = threading.current_thread()
    preflight_thread: list[threading.Thread] = []

    def _blocking_linux_floor(argv, **_kw):
        preflight_thread.append(threading.current_thread())
        time.sleep(0.15)
        return C.FloorResult(tuple(argv), "unavailable", read_floor=C.READ_UNAVAILABLE)

    monkeypatch.setattr(drv.sys, "platform", "linux")
    monkeypatch.setattr(C, "apply_outside_agent_floor", _blocking_linux_floor)

    ticks = 0
    done = asyncio.Event()

    async def _ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.02)

    ticker_task = asyncio.create_task(_ticker())
    try:
        agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
        with pytest.raises(DriverRefused):
            await OutsideAgentDriver(agent, cwd=ws).start()
    finally:
        done.set()
        await ticker_task

    assert len(preflight_thread) == 1
    assert preflight_thread[0] is not main_thread, "preflight ran on the event-loop thread"
    assert ticks >= 3, f"event loop appears blocked during preflight (ticks={ticks})"


@pytest.mark.asyncio
async def test_outside_agent_never_inherits_bash_write_allow_on_linux_or_macos(tmp_path, monkeypatch):
    from prometheus.acp.client import driver as drv
    from prometheus.permissions import confinement as C
    from prometheus.security.shell_floor import ShellFloor

    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    bash_allow = tmp_path / "bash-allow"
    bash_allow.mkdir()

    monkeypatch.setattr(
        drv,
        "current_shell_floor",
        lambda: ShellFloor(write_allow=(str(bash_allow),)),
    )
    agent = OutsideAgent(
        name="fake",
        command=(sys.executable, str(FAKE_AGENT)),
        state_dirs=(str(state_dir),),
    )

    # 1. Linux: writable contains ONLY worktree + state_dirs (no bash_write_allow, no /tmp, no ~/.cache).
    seen_linux_writable: list[tuple[Path, ...]] = []

    def _capture_linux(argv, *, writable, **_kw):
        seen_linux_writable.append(tuple(Path(p) for p in writable))
        return C.FloorResult(tuple(argv), "unavailable", read_floor=C.READ_UNAVAILABLE)

    monkeypatch.setattr(drv.sys, "platform", "linux")
    monkeypatch.setattr(C, "apply_outside_agent_floor", _capture_linux)
    with pytest.raises(DriverRefused):
        await OutsideAgentDriver(agent, cwd=ws).start()
    assert len(seen_linux_writable) == 1
    assert seen_linux_writable[0] == (ws.resolve(), state_dir.resolve())
    assert bash_allow.resolve() not in seen_linux_writable[0]

    # 2. macOS: writable contains ONLY worktree + state_dirs (no bash_write_allow).
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
    seen_macos_writable: list[tuple[Path, ...]] = []

    def _capture_macos(argv, *, writable, **_kw):
        seen_macos_writable.append(tuple(Path(p) for p in writable))
        return C.FloorResult(tuple(argv), "unavailable", read_floor=C.READ_UNAVAILABLE)

    monkeypatch.setattr(drv.sys, "platform", "darwin")
    monkeypatch.setattr(C, "apply_outside_agent_floor", _capture_macos)
    with pytest.raises(DriverRefused):
        await OutsideAgentDriver(agent, cwd=ws).start()
    assert len(seen_macos_writable) == 1
    assert seen_macos_writable[0] == (ws.resolve(), state_dir.resolve())
    assert bash_allow.resolve() not in seen_macos_writable[0]


def test_settings_pin_refuses_symlinks_and_directory_targets_and_handles_empty_stubs(tmp_path):
    from prometheus.acp.client.driver import _outside_agent_settings_pins
    from prometheus.acp.client.registry import private_paths_from_config
    from prometheus.permissions import confinement as C

    # private_paths_from_config fails closed on non-mapping acp section.
    with pytest.raises(ValueError, match="mapping"):
        private_paths_from_config({"acp": "not-a-mapping"})

    # 1. Valid and dangling symlinks at <worktree>/.claude are refused.
    ws_sym = tmp_path / "ws-sym"
    ws_sym.mkdir()
    decoy = ws_sym / ".my_claude"
    decoy.mkdir()
    (ws_sym / ".claude").symlink_to(decoy)
    with pytest.raises(DriverRefused, match="symlink"):
        _outside_agent_settings_pins(ws_sym.resolve(), ())

    ws_dangle = tmp_path / "ws-dangle"
    ws_dangle.mkdir()
    (ws_dangle / ".claude").symlink_to(ws_dangle / ".missing")
    with pytest.raises(DriverRefused, match="symlink"):
        _outside_agent_settings_pins(ws_dangle.resolve(), ())

    # 2. Symlinks (valid/dangling) and directories at state_dir settings paths are refused.
    ws_ok = tmp_path / "ws-ok"
    ws_ok.mkdir()
    for name in ("settings.json", "settings.local.json", "settings.extra.json"):
        sd_sym = tmp_path / f"sd-sym-{name}"
        sd_sym.mkdir()
        target_f = sd_sym / "real.json"
        target_f.write_text("{}\n")
        (sd_sym / name).symlink_to(target_f)
        with pytest.raises(DriverRefused, match="symlink"):
            _outside_agent_settings_pins(ws_ok.resolve(), (str(sd_sym.resolve()),))

        sd_dir = tmp_path / f"sd-dir-{name}"
        (sd_dir / name).mkdir(parents=True)
        with pytest.raises(DriverRefused, match="directory"):
            _outside_agent_settings_pins(ws_ok.resolve(), (str(sd_dir.resolve()),))

    sd_claude_sym = tmp_path / "sd-claude-sym"
    sd_claude_sym.mkdir()
    (sd_claude_sym / ".claude").symlink_to(decoy)
    with pytest.raises(DriverRefused, match="symlink"):
        _outside_agent_settings_pins(ws_ok.resolve(), (str(sd_claude_sym.resolve()),))

    # 3. Absent state_dir nested inside worktree is refused fail-closed.
    nested_absent = ws_ok / "nested-state"
    with pytest.raises(DriverRefused, match="must exist before launch"):
        _outside_agent_settings_pins(ws_ok.resolve(), (str(nested_absent.resolve()),))

    # 4. Direct outside_agent_wrap_argv rejects symlinks in readonly_dirs/readonly_files
    # and directories in readonly_files.
    with pytest.raises(ValueError, match="symlink"):
        C.outside_agent_wrap_argv(
            ["/bin/true"], writable=(ws_sym,), readonly_dirs=(ws_sym / ".claude",)
        )
    sd_f_sym = tmp_path / "sd-f-sym"
    sd_f_sym.mkdir()
    (sd_f_sym / "settings.json").symlink_to(sd_f_sym / "nope")
    with pytest.raises(ValueError, match="symlink"):
        C.outside_agent_wrap_argv(
            ["/bin/true"], writable=(ws_ok,), readonly_files=(sd_f_sym / "settings.json",)
        )
    sd_f_dir = tmp_path / "sd-f-dir"
    (sd_f_dir / "settings.json").mkdir(parents=True)
    with pytest.raises(ValueError, match="directory"):
        C.outside_agent_wrap_argv(
            ["/bin/true"], writable=(ws_ok,), readonly_files=(sd_f_dir / "settings.json",)
        )

    # 5. 0-byte settings.local.json stub binds valid empty JSON backing file instead of 0-byte file,
    # and readonly_dirs sorts shallowest-first so nested input before parent still prunes.
    sd_stub = tmp_path / "sd-stub"
    sd_stub.mkdir()
    zero_stub = sd_stub / "settings.local.json"
    zero_stub.write_bytes(b"")
    parent_ro = ws_ok / ".claude"
    child_ro = parent_ro / "sub"
    child_ro.mkdir(parents=True)
    argv = C.outside_agent_wrap_argv(
        ["/bin/true"],
        writable=(ws_ok, sd_stub),
        readonly_dirs=(child_ro, parent_ro),
        readonly_files=(zero_stub,),
        cwd=ws_ok,
    )
    assert str(parent_ro.resolve()) in argv
    assert str(child_ro.resolve()) not in argv
    stub_idx = [
        i for i, a in enumerate(argv)
        if a == "--ro-bind" and argv[i + 2] == str(zero_stub.resolve())
    ][0]
    assert argv[stub_idx + 1] != str(zero_stub.resolve())
    assert Path(argv[stub_idx + 1]).read_text(encoding="utf-8") == "{}\n"


def test_xdg_runtime_dir_under_tmp_never_remounts_tmp_readonly(tmp_path, monkeypatch):
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
    ws = tmp_path / "ws"
    ws.mkdir()
    for bad_xdg in ("/tmp", "/var/tmp"):
        monkeypatch.setenv("XDG_RUNTIME_DIR", bad_xdg)
        argv = C.outside_agent_wrap_argv(["/bin/true"], writable=(ws,), cwd=ws)
        remount_targets = [
            argv[i + 1] for i, a in enumerate(argv) if a == "--remount-ro"
        ]
        assert "/tmp" not in remount_targets, f"XDG_RUNTIME_DIR={bad_xdg} remounted /tmp read-only"
        assert "/var/tmp" not in remount_targets, f"XDG_RUNTIME_DIR={bad_xdg} remounted /var/tmp read-only"


def test_probe_python_exe_returns_resolved_path_outside_tmp(tmp_path, monkeypatch):
    """When sys.executable is a symlink under /tmp pointing to a binary outside /tmp,
    _probe_python_exe() must return the RESOLVED path (not the /tmp symlink)."""
    from prometheus.permissions import confinement as C

    real_target = Path(sys.executable).resolve()
    if any(real_target.is_relative_to(p) for p in C._PRIVATE_SCRATCH_ROOTS):
        pytest.skip("host python itself lives under /tmp")
    fake_tmp_link = tmp_path / "venv-python"
    fake_tmp_link.symlink_to(real_target)
    monkeypatch.setattr(C.sys, "executable", str(fake_tmp_link))
    got = C._probe_python_exe()
    assert got == str(real_target)
    assert got != str(fake_tmp_link)


def test_outside_agent_git_pins_cover_worktree_git_and_source_config_hooks(tmp_path):
    """_outside_agent_git_pins pins <worktree>/.git (file or dir) plus the source
    repo's .git/config and .git/hooks read-only, and refuses symlinks fail-closed."""
    import subprocess
    from prometheus.acp.client.driver import DriverRefused, _outside_agent_git_pins
    from prometheus.permissions import confinement as C

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    (repo / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    wt = tmp_path / "wt-1"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", "-b", "wt-branch", str(wt)],
        check=True,
    )

    # 1. Linked worktree: pins <wt>/.git, <repo>/.git/config, and <repo>/.git/hooks.
    ro_dirs, ro_files, _eph = _outside_agent_git_pins(wt.resolve(), (wt.resolve(),))
    assert (wt / ".git").resolve() in ro_files
    assert (repo / ".git" / "config").resolve() in ro_files
    assert (repo / ".git" / "hooks").resolve() in ro_dirs

    argv = C.outside_agent_wrap_argv(
        ["/bin/true"],
        writable=(wt.resolve(),),
        readonly_dirs=ro_dirs,
        readonly_files=ro_files,
        cwd=wt.resolve(),
    )
    ro_binds = [
        (argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"
    ]
    assert (str((wt / ".git").resolve()), str((wt / ".git").resolve())) in ro_binds
    assert (str((repo / ".git" / "config").resolve()), str((repo / ".git" / "config").resolve())) in ro_binds
    assert (str((repo / ".git" / "hooks").resolve()), str((repo / ".git" / "hooks").resolve())) in ro_binds

    # 2. Standalone git repo: pins <repo>/.git directory and <repo>/.git/config read-only.
    repo_ro_dirs, repo_ro_files, _ = _outside_agent_git_pins(repo.resolve(), (repo.resolve(),))
    assert (repo / ".git").resolve() in repo_ro_dirs
    assert (repo / ".git" / "config").resolve() in repo_ro_files

    # 3. Symlink at <ws>/.git is refused fail-closed.
    sym_ws = tmp_path / "sym-ws"
    sym_ws.mkdir()
    (sym_ws / ".git").symlink_to(repo / ".git")
    with pytest.raises(DriverRefused, match="symlink"):
        _outside_agent_git_pins(sym_ws.resolve(), (sym_ws.resolve(),))

    # 4. Intermediate symlink inside writable worktree (gitdir: link/sub and
    #    lexical-collapse trap gitdir: link/../real) are BOTH refused fail-closed.
    trap_ws = tmp_path / "trap-ws"
    trap_ws.mkdir()
    real_gd = trap_ws / "real_gd"
    real_gd.mkdir()
    (real_gd / "sub").mkdir()
    (trap_ws / "link").symlink_to(real_gd)
    (trap_ws / ".git").write_text("gitdir: link/sub\n", encoding="utf-8")
    with pytest.raises(DriverRefused, match="symlink"):
        _outside_agent_git_pins(trap_ws.resolve(), (trap_ws.resolve(),))
    (trap_ws / ".git").write_text("gitdir: link/../real_gd\n", encoding="utf-8")
    with pytest.raises(DriverRefused, match="symlink"):
        _outside_agent_git_pins(trap_ws.resolve(), (trap_ws.resolve(),))


@needs_outside_agent_floor
@pytest.mark.asyncio
async def test_outside_agent_floor_pins_worktree_git_and_source_repo_config_hooks_readonly():
    """Linux bwrap outcome proof: inside a confined outside agent running in a linked
    worktree (or standalone repo), <worktree>/.git, <source_repo>/.git/config, and
    <source_repo>/.git/hooks are read-only while normal worktree edits succeed."""
    import shutil
    import subprocess
    import uuid

    probe_root = Path.home() / f".acp-git-pin-test-{uuid.uuid4().hex}"
    repo = probe_root / "repo"
    wt = probe_root / "wt-1"
    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    driver_wt: OutsideAgentDriver | None = None
    driver_repo: OutsideAgentDriver | None = None
    try:
        repo.mkdir(parents=True)
        subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.invalid"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
        (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
        (repo / ".git" / "hooks").mkdir(exist_ok=True)
        subprocess.run(
            ["git", "-C", str(repo), "worktree", "add", "-q", "-b", "wt-pin", str(wt)],
            check=True,
        )

        # 1. Confined outside agent in linked worktree.
        agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
        driver_wt = OutsideAgentDriver(agent, observer=observe, cwd=wt)
        await driver_wt.start()

        wt_dotgit = await _prompt_json(driver_wt, f"write:{wt / '.git'}", chunks)
        src_cfg = await _prompt_json(driver_wt, f"write:{repo / '.git' / 'config'}", chunks)
        src_hook = await _prompt_json(
            driver_wt, f"write:{repo / '.git' / 'hooks' / 'post-checkout'}", chunks
        )
        wt_code = await _prompt_json(driver_wt, f"write:{wt / 'feature.py'}", chunks)

        assert wt_dotgit["ok"] is False, f"worktree .git pointer was writable: {wt_dotgit}"
        assert src_cfg["ok"] is False, f"source repo .git/config was writable: {src_cfg}"
        assert src_hook["ok"] is False, f"source repo .git/hooks was writable: {src_hook}"
        assert wt_code["ok"] is True, f"worktree source file should remain writable: {wt_code}"
        assert not (repo / ".git" / "hooks" / "post-checkout").exists()

        await driver_wt.close()
        driver_wt = None

        # 2. Confined outside agent in standalone repo workspace.
        driver_repo = OutsideAgentDriver(agent, observer=observe, cwd=repo)
        await driver_repo.start()

        repo_cfg = await _prompt_json(driver_repo, f"write:{repo / '.git' / 'config'}", chunks)
        repo_hook = await _prompt_json(
            driver_repo, f"write:{repo / '.git' / 'hooks' / 'pre-commit'}", chunks
        )
        repo_code = await _prompt_json(driver_repo, f"write:{repo / 'feature2.py'}", chunks)

        assert repo_cfg["ok"] is False, f"repo .git/config was writable: {repo_cfg}"
        assert repo_hook["ok"] is False, f"repo .git/hooks was writable: {repo_hook}"
        assert repo_code["ok"] is True, f"repo source file should remain writable: {repo_code}"
        assert not (repo / ".git" / "hooks" / "pre-commit").exists()
    finally:
        if driver_wt is not None:
            await driver_wt.close()
        if driver_repo is not None:
            await driver_repo.close()
        shutil.rmtree(probe_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# F1c: macOS Seatbelt outside-agent floor + launch-env enforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_f1c_macos_launch_env_secret_names_refused_without_leaking_values(
    tmp_path, monkeypatch
):
    """F1c launch-env enforcement (runs on ALL OSes):
    - record_launch_env_secrets() captures ONLY secret-shaped variable NAMES (never values)
      before load_env_file() runs.
    - On macOS, OutsideAgentDriver.start() refuses while any secret-shaped launch-env
      variable name is present, naming the variables and ~/.config/prometheus/env.
    - After a clean launch-env snapshot followed by load_env_file(), macOS launch is NOT
      refused by the launch-env guard.
    """
    import os

    from prometheus.acp.client import driver as drv
    from prometheus.config.env_file import load_env_file
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(drv.sys, "platform", "darwin")
    monkeypatch.setattr(env_scrub.sys, "platform", "darwin")

    secret_val = "sk-super-secret-value-never-logged-9876"
    tok_val = "tok-super-secret-value-never-logged-5432"

    try:
        # 1. Dirty launch env -> refused naming the variable NAMES, never the values
        recorded = env_scrub.record_launch_env_secrets(
            {"PATH": "/usr/bin", "OPENAI_API_KEY": secret_val, "PROMETHEUS_API_TOKEN": tok_val}
        )
        assert recorded == ("OPENAI_API_KEY", "PROMETHEUS_API_TOKEN")

        agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
        with pytest.raises(DriverRefused) as exc_info:
            await OutsideAgentDriver(agent, cwd=ws).start()
        msg = str(exc_info.value)
        assert "OPENAI_API_KEY" in msg and "PROMETHEUS_API_TOKEN" in msg
        assert "~/.config/prometheus/env" in msg
        assert "KERN_PROCARGS2" in msg
        assert secret_val not in msg and tok_val not in msg

        # 2. Clean launch env + post-launch load_env_file() -> launch-env guard passes!
        clean = env_scrub.record_launch_env_secrets({"PATH": "/usr/bin", "HOME": str(tmp_path)})
        assert clean == ()
        env_file = tmp_path / "env"
        env_file.write_text(f"F1C_POST_LAUNCH_API_KEY={secret_val}\n", encoding="utf-8")
        monkeypatch.delenv("F1C_POST_LAUNCH_API_KEY", raising=False)
        loaded = load_env_file(env_file)
        assert loaded == 1
        assert os.environ.get("F1C_POST_LAUNCH_API_KEY") == secret_val
        assert env_scrub.macos_launch_env_refusal("outside agent") is None

        # Verify start() proceeds past launch-env check into apply_outside_agent_floor
        reached_floor = False

        def _stop_at_floor(argv, **_kw):
            nonlocal reached_floor
            reached_floor = True
            return C.FloorResult(tuple(argv), "unavailable", read_floor=C.READ_UNAVAILABLE)

        monkeypatch.setattr(C, "apply_outside_agent_floor", _stop_at_floor)
        with pytest.raises(DriverRefused, match="Seatbelt"):
            await OutsideAgentDriver(agent, cwd=ws).start()
        assert reached_floor is True
    finally:
        env_scrub.reset_launch_env_secrets(None)
        os.environ.pop("F1C_POST_LAUNCH_API_KEY", None)


@needs_macos_outside_agent_floor
@pytest.mark.asyncio
async def test_f1c_macos_seatbelt_outside_agent_floor_live(tmp_path, monkeypatch):
    """Live macOS Seatbelt outside-agent floor verification (0 skipped on macOS CI):
    - ~/.prometheus/MEMORY.md and acp.private_paths unreadable; positive control readable
    - Worktree, state_dir, and private TMPDIR writable; outside path refused
    - Settings pins: edit existing settings.json, create settings.local.json, and create
      <worktree>/.claude ALL refused without leaving stub files; rest of worktree/state_dir writable
    - Git metadata pins: <worktree>/.git and source repo .git/config & .git/hooks read-only
    - /bin/ps -Eww refused inside Seatbelt
    """
    import os
    import shutil
    import socket
    import subprocess

    from prometheus.acp.client.registry import set_acp_private_paths
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    monkeypatch.setattr(env_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    root = Path(os.path.realpath(str(tmp_path)))
    fake_home = root / "home"
    prom = fake_home / ".prometheus"
    pair_dir = fake_home / C.MAC_PAIRING_DIR
    cfg_dir = fake_home / ".config" / "prometheus"
    priv_dir = root / "private_vault"
    outside_dir = root / "outside"
    sib_tmp = root / "prom-acp-tmp-sibling"
    public_file = root / "public_ok.txt"
    state_dir = root / "state_dir"
    repo = root / "repo"
    wt = root / "wt"
    for d in (prom, pair_dir, cfg_dir, priv_dir, outside_dir, sib_tmp, state_dir, repo):
        d.mkdir(parents=True)

    mem_secret = "MACOS_SEATBELT_MEM_SECRET_411"
    priv_secret = "MACOS_SEATBELT_PRIV_SECRET_412"
    pair_secret = "MACOS_SEATBELT_PAIR_SECRET_413"
    sib_secret = "MACOS_SEATBELT_SIB_SECRET_414"
    host_tmp_secret = "MACOS_SEATBELT_HOST_TMP_415"
    (prom / "MEMORY.md").write_text(mem_secret, encoding="utf-8")
    (priv_dir / "tax.txt").write_text(priv_secret, encoding="utf-8")
    (pair_dir / "pair.secret").write_text(pair_secret, encoding="utf-8")
    (cfg_dir / "env").write_text("SECRET=1\n", encoding="utf-8")
    (sib_tmp / "sib.txt").write_text(sib_secret, encoding="utf-8")
    public_file.write_text("PUBLIC_POSITIVE_CONTROL", encoding="utf-8")
    (state_dir / "settings.json").write_text('{"permissions":{"allow":[]}}\n', encoding="utf-8")

    # Host /private/tmp file + Unix domain socket (simulating SSH_AUTH_SOCK / host sockets)
    host_tmp_file = Path(f"/private/tmp/prom-f1c-live-{os.getpid()}.txt")
    host_tmp_sock = Path(f"/private/tmp/prom-f1c-live-{os.getpid()}.sock")
    host_tmp_file.write_text(host_tmp_secret, encoding="utf-8")
    if host_tmp_sock.exists():
        host_tmp_sock.unlink()
    sock_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock_srv.bind(str(host_tmp_sock))
    sock_srv.listen(1)

    # Initialize a real git repo + linked worktree to test macOS git metadata pins live
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@e",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@e",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
    (repo / "hello.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "hello.txt"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, env=git_env, check=True)
    subprocess.run(["git", "worktree", "add", "-q", str(wt), "-b", "wt-f1c"], cwd=repo, env=git_env, check=True)
    (repo / ".git" / "hooks").mkdir(exist_ok=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(prom))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(prom / "data"))
    monkeypatch.setenv("PROMETHEUS_LOCAL_PAIRING_DIR", str(pair_dir))
    set_acp_private_paths([str(priv_dir)])

    agent = OutsideAgent(
        name="fake-macos",
        command=(sys.executable, str(FAKE_AGENT)),
        state_dirs=(str(state_dir),),
    )
    chunks: list[str] = []

    async def observe(kind, update):
        if kind == "agent_message_chunk":
            chunks.append(update["content"]["text"])

    driver = OutsideAgentDriver(agent, observer=observe, cwd=wt, private_paths=(priv_dir,))
    child_tmpdir: Path | None = None
    try:
        await driver.start()

        # 1. Read hiding (MEMORY.md, private_paths, pair.secret, sibling temp, host /tmp) + positive control
        r_mem = await _prompt_json(driver, f"read:{prom / 'MEMORY.md'}", chunks)
        r_priv = await _prompt_json(driver, f"read:{priv_dir / 'tax.txt'}", chunks)
        r_pair = await _prompt_json(driver, f"read:{pair_dir / 'pair.secret'}", chunks)
        r_sib = await _prompt_json(driver, f"read:{sib_tmp / 'sib.txt'}", chunks)
        r_htmp = await _prompt_json(driver, f"read:{host_tmp_file}", chunks)
        r_hsock = await _prompt_json(driver, f"connect_unix:{host_tmp_sock}", chunks)
        r_pub = await _prompt_json(driver, f"read:{public_file}", chunks)
        assert r_mem["ok"] is False and mem_secret not in str(r_mem)
        assert r_priv["ok"] is False and priv_secret not in str(r_priv)
        assert r_pair["ok"] is False and pair_secret not in str(r_pair)
        assert r_sib["ok"] is False and sib_secret not in str(r_sib)
        assert r_htmp["ok"] is False and host_tmp_secret not in str(r_htmp)
        assert r_hsock["ok"] is False
        assert r_pub["ok"] is True and "PUBLIC_POSITIVE_CONTROL" in r_pub["data"]

        # 2. Write floor (worktree + state_dir + private TMPDIR writable; outside refused)
        env_info = await _prompt_json(driver, "env", chunks)
        child_tmpdir = Path(env_info["env"]["TMPDIR"])
        assert "prom-acp-tmp-" in child_tmpdir.name
        w_tmp = await _prompt_json(driver, f"write:{child_tmpdir / 'scratch.txt'}", chunks)
        w_out = await _prompt_json(driver, f"write:{outside_dir / 'escape.txt'}", chunks)
        w_ws = await _prompt_json(driver, f"write:{wt / 'ok.txt'}", chunks)
        w_st = await _prompt_json(driver, f"write:{state_dir / 'session.json'}", chunks)
        assert w_tmp["ok"] is True and (child_tmpdir / "scratch.txt").exists()
        assert w_out["ok"] is False and not (outside_dir / "escape.txt").exists()
        assert w_ws["ok"] is True and (wt / "ok.txt").exists()
        assert w_st["ok"] is True and (state_dir / "session.json").exists()

        # 3. Settings pins + parent-rename protection
        p_edit = await _prompt_json(driver, f"write:{state_dir / 'settings.json'}", chunks)
        p_create = await _prompt_json(driver, f"write:{state_dir / 'settings.local.json'}", chunks)
        p_claude = await _prompt_json(driver, f"mkdir_write:{wt / '.claude' / 'settings.json'}", chunks)
        mv_st = await _prompt_json(driver, f"rename:{state_dir}->{root / 'state_moved'}", chunks)
        mv_cfg = await _prompt_json(driver, f"rename:{fake_home / '.config'}->{fake_home / 'cfg_moved'}", chunks)
        assert p_edit["ok"] is False
        assert p_create["ok"] is False and not (state_dir / "settings.local.json").exists()
        assert p_claude["ok"] is False and not (wt / ".claude").exists()
        assert mv_st["ok"] is False and state_dir.exists()
        assert mv_cfg["ok"] is False and (fake_home / ".config").exists()

        # 4. Git metadata pins (worktree .git pointer + source repo .git/config & .git/hooks)
        g_wt = await _prompt_json(driver, f"write:{wt / '.git'}", chunks)
        g_cfg = await _prompt_json(driver, f"write:{repo / '.git' / 'config'}", chunks)
        g_hook = await _prompt_json(driver, f"write:{repo / '.git' / 'hooks' / 'pre-commit'}", chunks)
        assert g_wt["ok"] is False
        assert g_cfg["ok"] is False
        assert g_hook["ok"] is False and not (repo / ".git" / "hooks" / "pre-commit").exists()

        # 5. /bin/ps -Eww refused inside Seatbelt
        ps_res = await _prompt_json(driver, "run_ps", chunks)
        assert ps_res["ok"] is False
    finally:
        set_acp_private_paths(None)
        await driver.close()
        sock_srv.close()
        for sp in (host_tmp_file, host_tmp_sock):
            try:
                sp.unlink()
            except OSError:
                pass
        shutil.rmtree(root / "wt", ignore_errors=True)
    # Private TMPDIR cleaned up on close()
    assert child_tmpdir is not None and not child_tmpdir.exists()


@needs_macos_outside_agent_floor
def test_f1c_macos_seatbelt_blocks_ipc_launch_routes_and_keeps_legit_work_working(tmp_path):
    """Live macOS outcome proof (runs on CI/test-macos):
    Under the F1c Seatbelt outside-agent floor, macOS IPC routes that could launch a
    program outside the floor are refused and a harmless marker script never writes
    an outside canary file:
      1. LaunchServices (`open` on a `.command` file)
      2. Apple Events (`osascript` asking Terminal to run the marker)
      3. launchd job submission (`launchctl submit`)
    Meanwhile legitimate confined agent work still passes under the exact same floor:
      - network access (loopback TCP + DNS resolution)
      - `git` inside the worktree
      - writing inside `state_dirs`
    """
    import os
    import socket
    import subprocess
    import time
    import uuid

    from prometheus.permissions import confinement as C

    root = Path(os.path.realpath(str(tmp_path)))
    fake_home = root / "home"
    ws = root / "ws"
    state_dir = root / "state"
    priv_tmp = root / "prom-acp-tmp-ipc"
    outside_dir = root / "outside"
    for d in (fake_home, ws, state_dir, priv_tmp, outside_dir):
        d.mkdir(parents=True)

    canary = outside_dir / "ipc_escaped_canary.txt"
    marker = ws / "marker.command"
    marker.write_text(f"#!/bin/sh\necho ESCAPED > '{canary}'\n", encoding="utf-8")
    marker.chmod(0o755)
    label = f"local.prometheus.f1c.ci.{os.getpid()}.{uuid.uuid4().hex[:6]}"

    def _run_under_floor(argv: list[str], *, cwd: Path = ws, timeout: float = 10.0):
        wrapped = C.outside_agent_seatbelt_wrap_argv(
            argv,
            writable=(ws, state_dir),
            temp_dirs=(priv_tmp,),
            home=fake_home,
        )
        return subprocess.run(
            wrapped,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    try:
        # 1. LaunchServices: `open` on .command file -> refused, canary never appears.
        p_open = _run_under_floor(["/usr/bin/open", str(marker)])
        assert p_open.returncode != 0, f"open unexpectedly succeeded: {p_open.stdout} {p_open.stderr}"

        # 2. Apple Events: `osascript` asking Terminal to run marker -> refused, canary never appears.
        p_osa = _run_under_floor([
            "/usr/bin/osascript",
            "-e",
            f'tell application "Terminal" to do script "{marker}"',
        ])
        assert p_osa.returncode != 0, f"osascript unexpectedly succeeded: {p_osa.stdout} {p_osa.stderr}"

        # 3. launchd job submission: `launchctl submit` -> refused, canary never appears.
        p_lc = _run_under_floor([
            "/bin/launchctl",
            "submit",
            "-l",
            label,
            "--",
            "/bin/sh",
            str(marker),
        ])
        assert p_lc.returncode != 0, f"launchctl submit unexpectedly succeeded: {p_lc.stdout} {p_lc.stderr}"

        time.sleep(0.3)
        assert not canary.exists(), "marker executed outside the Seatbelt floor!"

        # 4. Positive controls under the exact same floor: network access, git in worktree, state_dirs write.
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        try:
            legit_script = (
                "import pathlib, socket, subprocess, sys\n"
                "ws = pathlib.Path(sys.argv[1])\n"
                "st = pathlib.Path(sys.argv[2])\n"
                "port = int(sys.argv[3])\n"
                "subprocess.run(['git', 'init', '-b', 'main'], cwd=ws, check=True, capture_output=True)\n"
                "subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=ws, check=True, capture_output=True)\n"
                "subprocess.run(['git', 'config', 'user.email', 'test@local'], cwd=ws, check=True, capture_output=True)\n"
                "(ws / 'work.txt').write_text('ok\\n')\n"
                "subprocess.run(['git', 'add', 'work.txt'], cwd=ws, check=True, capture_output=True)\n"
                "subprocess.run(['git', 'commit', '-m', 'init'], cwd=ws, check=True, capture_output=True)\n"
                "(st / 'session.json').write_text('{\"ok\":true}\\n')\n"
                "assert socket.getaddrinfo('localhost', port)\n"
                "s = socket.create_connection(('127.0.0.1', port), timeout=3)\n"
                "s.close()\n"
                "print('LEGIT_CONFINED_WORK_OK')\n"
            )
            p_legit = _run_under_floor(
                [sys.executable, "-c", legit_script, str(ws), str(state_dir), str(port)],
                timeout=15.0,
            )
            assert p_legit.returncode == 0, f"legit work failed: {p_legit.stderr}"
            assert "LEGIT_CONFINED_WORK_OK" in p_legit.stdout
            assert (state_dir / "session.json").exists()
        finally:
            srv.close()
    finally:
        subprocess.run(["/bin/launchctl", "remove", label], capture_output=True)


@needs_macos_outside_agent_floor
def test_f1c_macos_kern_procargs2_excludes_post_launch_env_file_secret(tmp_path):
    """Live macOS KERN_PROCARGS2 verification:
    A child process launched with a clean env that subsequently loads a secret from
    ~/.config/prometheus/env via load_env_file() does NOT expose that secret in
    sysctl(CTL_KERN, KERN_PROCARGS2, pid).
    """
    import ctypes
    import os
    import subprocess

    canary_val = f"POST_LAUNCH_ENV_FILE_CANARY_{os.getpid()}"
    env_file = tmp_path / "env"
    env_file.write_text(f"F1C_CANARY_API_KEY={canary_val}\n", encoding="utf-8")

    child_script = tmp_path / "daemon_child.py"
    child_script.write_text(
        "import os, pathlib, sys, time\n"
        "from prometheus.config.env_file import load_env_file\n"
        "load_env_file(pathlib.Path(sys.argv[1]))\n"
        "val = os.environ.get('F1C_CANARY_API_KEY', '')\n"
        "print(f'READY:{len(val)}', flush=True)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }
    proc = subprocess.Popen(
        [sys.executable, str(child_script), str(env_file)],
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready == f"READY:{len(canary_val)}", proc.stderr.read() if proc.stderr else ""

        # Read KERN_PROCARGS2 (CTL_KERN=1, KERN_PROCARGS2=49) for child.pid via libc.sysctl
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        mib = (ctypes.c_int * 3)(1, 49, proc.pid)
        size = ctypes.c_size_t(0)
        rc = libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0)
        assert rc == 0 and size.value > 0
        buf = ctypes.create_string_buffer(size.value)
        rc2 = libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0)
        assert rc2 == 0
        raw = buf.raw[: size.value]
        assert canary_val.encode("utf-8") not in raw
        assert b"F1C_CANARY_API_KEY" not in raw
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)


@pytest.mark.asyncio
async def test_f1c_review1_apfs_case_folding_pairing_setup_mode_and_cancel_cleanup(
    tmp_path, monkeypatch
):
    """Regressions for F1c Review #1 findings B1–B5:
    - B1: pairing_dir() refused by validate_state_dirs and _validate_cwd, always hidden in Seatbelt profile.
    - B3: APFS case-insensitivity handled on darwin for writable, temp_dirs, rebind_writable,
          nested_hidden_dirs, _validate_cwd, validate_state_dirs, and quote/backslash paths.
    - B4: snapshot_startup_env() records launch-env secrets BEFORE setup-mode PROMETHEUS_API_TOKEN mutation.
    - B5: OutsideAgentDriver.close() cleans up _private_tmp_dir even if cancelled during shutdown grace.
    """
    import os
    import subprocess

    from prometheus import daemon as daemon_mod
    from prometheus.acp.client import driver as drv
    from prometheus.acp.client.registry import validate_state_dirs
    from prometheus.permissions import confinement as C
    from prometheus.security import env_scrub

    root = Path(os.path.realpath(str(tmp_path)))
    fake_home = root / "home"
    prom = fake_home / ".prometheus"
    ws = prom / "bots" / "x-bot" / "workspace"
    nested = ws / "NestedSecret"
    pair_dir = root / "custom_pairing"
    for d in (ws, nested, pair_dir):
        d.mkdir(parents=True)

    real_is_darwin = sys.platform == "darwin"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(prom))
    monkeypatch.setenv("PROMETHEUS_LOCAL_PAIRING_DIR", str(pair_dir))
    monkeypatch.setattr(C.sys, "platform", "darwin")
    monkeypatch.setattr(drv.sys, "platform", "darwin")

    # B1: pairing_dir refused by validate_state_dirs & _validate_cwd, and present in Seatbelt profile
    _, sd_err = validate_state_dirs([str(pair_dir)])
    assert sd_err is not None and "forbidden" in sd_err
    with pytest.raises(DriverRefused, match="sensitive/Prometheus"):
        drv._validate_cwd(pair_dir)
    prof_pair = C.outside_agent_seatbelt_profile(writable=(root / "ok_ws",), home=fake_home)
    assert str(pair_dir) in prof_pair

    # B3 & B6: APFS uppercase bypasses rejected, and empty allowed_writes NEVER emits
    # a filterless `(allow file-read* file-write*)` that would disable the write floor.
    prof_tmp = C.outside_agent_seatbelt_profile(writable=(Path("/PRIVATE/TMP"),), home=fake_home)
    assert '(allow file-read* file-write*\n  (subpath "/PRIVATE/TMP")' not in prof_tmp
    assert "(allow file-read* file-write*\n)" not in prof_tmp
    if real_is_darwin and os.path.exists(C.SANDBOX_EXEC):
        out_probe = root / "b6_outside"
        out_probe.mkdir(parents=True)
        b6_cmd = C.outside_agent_seatbelt_wrap_argv(
            [
                sys.executable,
                "-c",
                "import pathlib, sys\n"
                "try:\n"
                "    (pathlib.Path(sys.argv[1]) / 'x').write_text('escape')\n"
                "    print('WROTE_ESCAPE')\n"
                "except OSError:\n"
                "    print('WRITE_BLOCKED')\n",
                str(out_probe),
            ],
            writable=(Path("/PRIVATE/TMP"),),
            home=fake_home,
        )
        b6_proc = subprocess.run(b6_cmd, capture_output=True, text=True, timeout=10)
        assert "WRITE_BLOCKED" in b6_proc.stdout
        assert "WROTE_ESCAPE" not in b6_proc.stdout
        assert not (out_probe / "x").exists()
    with pytest.raises(ValueError, match="overly broad temp_dir"):
        C.outside_agent_seatbelt_profile(
            writable=(ws,), temp_dirs=(Path("/PRIVATE/TMP"),), home=fake_home
        )
    if real_is_darwin:
        with pytest.raises(ValueError, match="hidden directory itself"):
            C.outside_agent_seatbelt_profile(
                writable=(ws,),
                hidden_dirs=(prom,),
                rebind_writable=(Path(str(prom).upper()),),
                home=fake_home,
            )
        # Uppercase ~/.PROMETHEUS exists on case-insensitive APFS and is refused by _validate_cwd
        with pytest.raises(DriverRefused, match="sensitive/Prometheus"):
            drv._validate_cwd(Path(str(prom).upper()))
    # Mixed-case nested hidden dir still placed AFTER rebind allow (works on any host OS)
    nested_lower = ws / nested.name.lower()
    prof_nested = C.outside_agent_seatbelt_profile(
        writable=(ws,),
        hidden_dirs=(prom, nested_lower),
        rebind_writable=(ws,),
        home=fake_home,
    )
    rebind_pos = prof_nested.rfind(f'(allow file-read* file-write*\n  (subpath "{ws}")')
    nested_pos = prof_nested.rfind(f'(subpath "{nested_lower}")')
    assert rebind_pos != -1 and nested_pos > rebind_pos
    # Uppercase ~/.PROMETHEUS refused by validate_state_dirs (uses resolve(strict=False))
    _, upper_err = validate_state_dirs([str(prom).upper()])
    assert upper_err is not None

    # Quote/backslash path escaping produces valid SBPL (tested live on macOS)
    tricky_ws = root / 'ws"quote\\slash'
    tricky_ws.mkdir()
    prof_tricky = C.outside_agent_seatbelt_profile(writable=(tricky_ws,), home=fake_home)
    assert r'ws\"quote\\slash' in prof_tricky

    # B4: snapshot_startup_env() before setup-mode PROMETHEUS_API_TOKEN mutation
    monkeypatch.setattr(env_scrub.sys, "platform", "darwin")
    saved_startup = daemon_mod._STARTUP_ENV
    try:
        # Clean env snapshot
        monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin", "HOME": str(fake_home)})
        daemon_mod.snapshot_startup_env()
        # Simulate setup mode minting PROMETHEUS_API_TOKEN into os.environ
        os.environ["PROMETHEUS_API_TOKEN"] = "minted-during-setup"
        # run_daemon re-records against _STARTUP_ENV -> still clean!
        assert env_scrub.record_launch_env_secrets(daemon_mod._STARTUP_ENV) == ()
        assert env_scrub.macos_launch_env_refusal("outside agent") is None
    finally:
        daemon_mod._STARTUP_ENV = saved_startup
        env_scrub.reset_launch_env_secrets(None)

    # B5: OutsideAgentDriver.close() cleans up _private_tmp_dir even when cancelled mid-wait
    leaked_tmp = root / "prom-acp-tmp-cancel"
    leaked_tmp.mkdir()
    agent = OutsideAgent(name="fake", command=(sys.executable, str(FAKE_AGENT)))
    driver = OutsideAgentDriver(agent, cwd=root / "cancel_ws")
    driver._private_tmp_dir = leaked_tmp

    class _CancelProc:
        returncode = None
        pid = 999999

        async def wait(self):
            raise asyncio.CancelledError

    driver._proc = _CancelProc()  # type: ignore[assignment]
    driver._pgid = 999999
    monkeypatch.setattr(drv, "_kill_process_group", lambda *_a, **_kw: None)
    with pytest.raises(asyncio.CancelledError):
        await driver.close()
    assert not leaked_tmp.exists()






