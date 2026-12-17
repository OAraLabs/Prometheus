"""The model-run shell cannot reach a local service that runs commands as the owner (2026-12-15).

On a Mac with Remote Login on, ``ssh localhost '<command>'`` runs the command as the owner outside every floor if
the shell can authenticate: through an ssh agent (launchd hands every process its socket) or, with
``security.bash_allow_ssh`` on, a readable key that is authorized for this account. So: the agents' handles leave
every model-run child's environment, every agent socket is refused by path, localhost:22 is refused, and with
``bash_allow_ssh`` the keys that log in to this account stay read-denied (Seatbelt cannot name the Mac's other
addresses). Also here: every Seatbelt path rule is emitted for its resolved path, so a linked ``~/.ssh`` is held.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.permissions import confinement as C
from prometheus.security.env_scrub import AGENT_HANDLE_NAMES, scrubbed_env

MAC = sys.platform == "darwin"
live = pytest.mark.skipif(not MAC or not os.path.exists(C.SANDBOX_EXEC), reason="Seatbelt is macOS")


# --- the environment -------------------------------------------------------------------------------------------

def test_scrub_drops_the_agent_handles_even_when_asked_to_keep_them():
    base = {"PATH": "/usr/bin", "HOME": "/h", "SSH_AUTH_SOCK": "/private/tmp/x/Listeners", "SSH_AGENT_PID": "7",
            "GPG_AGENT_INFO": "/h/.gnupg/S.gpg-agent:0:1"}
    env = scrubbed_env(base, extra_keep=AGENT_HANDLE_NAMES)
    assert env == {"PATH": "/usr/bin", "HOME": "/h"}


def test_model_shell_env_has_no_agent(monkeypatch):
    from prometheus.security.shell_floor import model_shell_env

    monkeypatch.setenv("SSH_AUTH_SOCK", "/private/tmp/com.apple.launchd.x/Listeners")
    monkeypatch.setenv("SSH_AGENT_PID", "1")
    env = model_shell_env()
    assert not set(AGENT_HANDLE_NAMES) & set(env)


def test_task_child_env_has_no_agent(monkeypatch, tmp_path):
    from prometheus.tasks.child_env import task_child_env

    monkeypatch.setenv("SSH_AUTH_SOCK", "/private/tmp/com.apple.launchd.x/Listeners")
    env = task_child_env(config_path=str(tmp_path / "absent.yaml"))
    assert "SSH_AUTH_SOCK" not in env


# --- the profile text ------------------------------------------------------------------------------------------

def _home(tmp_path: Path) -> Path:
    home = (tmp_path / "h").resolve()
    (home / ".ssh").mkdir(parents=True)
    return home


@pytest.mark.parametrize("allow_ssh", [False, True])
def test_profile_refuses_every_agent_socket_and_local_sshd(tmp_path, monkeypatch, allow_ssh):
    home = _home(tmp_path)
    monkeypatch.setenv("SSH_AUTH_SOCK", "/private/tmp/custom-agent/sock")
    (home / ".ssh" / "config").write_text('Host *\n  IdentityAgent "~/agents/one.sock"\n'
                                          "Host x\n  IdentityAgent %d/agents/two.sock\n"
                                          "Host y\n  IdentityAgent $OTHER\nHost z\n  IdentityAgent none\n")
    (home / ".ssh" / "config.d").mkdir()
    (home / ".ssh" / "config.d" / "w").write_text("IdentityAgent /private/tmp/three.sock\n")
    profile = C.seatbelt_profile(home, allow_ssh=allow_ssh)
    assert '(deny network-outbound (remote ip "localhost:22"))' in profile
    assert '(remote unix-socket (regex #"^/private/tmp/com\\.apple\\.launchd\\.[^/]+/Listeners$"))' in profile
    assert f'(remote unix-socket (subpath "{home}/.gnupg"))' in profile
    for sock in ("/private/tmp/custom-agent/sock", f"{home}/agents/one.sock", f"{home}/agents/two.sock",
                 "/private/tmp/three.sock", f"{home}/.1password/agent.sock",
                 f"{home}/Library/Group Containers/2BUA8C4S2C.com.1password/t/agent.sock",
                 f"{home}/Library/Containers/com.maxgoedjen.Secretive.SecretAgent/Data/socket.ssh"):
        assert f'(remote unix-socket (literal "{sock}"))' in profile, sock
    assert "$OTHER" not in profile


def test_outside_agent_profile_refuses_the_agent_sockets_and_local_sshd(tmp_path):
    home = _home(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    profile = C.outside_agent_seatbelt_profile(writable=(ws,), home=home)
    assert '(deny network-outbound (remote ip "localhost:22"))' in profile
    assert "com\\.apple\\.launchd" in profile
    assert f"{home}/.1password/agent.sock" in profile


def test_self_login_keys_are_the_authorized_ones(tmp_path):
    home = _home(tmp_path)
    ssh = home / ".ssh"
    (ssh / "authorized_keys").write_text('# c\nfrom="10.0.0.1",no-pty ssh-ed25519 AAAASELF me@mac\n'
                                         "ecdsa-sha2-nistp256 AAAAECDSA other\n")
    for name, blob in (("id_self", "AAAASELF"), ("id_github", "AAAAGH"), ("id_ec", "AAAAECDSA")):
        (ssh / name).write_text("k\n")
        (ssh / f"{name}.pub").write_text(f"ssh-ed25519 {blob} c\n")
    assert sorted(C.self_login_keys(home)) == [str(ssh / "id_ec"), str(ssh / "id_self")]
    assert f'(literal "{ssh}/id_self")' in C.seatbelt_profile(home, allow_ssh=True)
    assert f'(literal "{ssh}/id_github")' not in C.seatbelt_profile(home, allow_ssh=True)


def test_no_authorized_keys_means_no_self_login_keys(tmp_path):
    home = _home(tmp_path)
    (home / ".ssh" / "id_x.pub").write_text("ssh-ed25519 AAAA c\n")
    assert C.self_login_keys(home) == []


def test_a_linked_protected_folder_is_denied_at_its_target_too(tmp_path):
    home = (tmp_path / "h").resolve()
    (home / "dots" / "ssh").mkdir(parents=True)
    (home / "dots" / "gnupg").mkdir()
    (home / ".ssh").symlink_to(home / "dots" / "ssh")
    (home / ".gnupg").symlink_to(home / "dots" / "gnupg")
    profile = C.seatbelt_profile(home)
    for target in ("dots/ssh", "dots/gnupg"):
        assert f'(subpath "{home}/{target}")' in profile
        assert f'(literal "{home}/{target}")' in profile  # held against rename
    assert f'(literal "{home}/dots")' in profile
    with_ssh = C.seatbelt_profile(home, allow_ssh=True)
    assert f'(literal "{home}/dots/ssh/config")' in with_ssh
    assert f'(subpath "{home}/dots/ssh/config.d")' in with_ssh


def test_a_linked_config_folder_keeps_the_env_rule(tmp_path):
    home = (tmp_path / "h").resolve()
    (home / "dots" / "config").mkdir(parents=True)
    (home / ".config").symlink_to(home / "dots" / "config")
    profile = C.seatbelt_profile(home)
    assert f'(require-all (subpath "{home}/dots/config") (regex #"/[^/]+/[^/]*env$"))' in profile
    assert f'(subpath "{home}/dots/config/prometheus")' in profile


def test_a_home_without_links_gets_no_extra_rules(tmp_path):
    home = _home(tmp_path)
    assert C._spellings(str(home / ".ssh")) == [str(home / ".ssh")]


# --- live ------------------------------------------------------------------------------------------------------

def _sb(profile: str, *argv: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([C.SANDBOX_EXEC, "-p", profile, *argv], capture_output=True, text=True, timeout=30,
                          env=env)


def _connect(profile: str, target: str) -> int:
    """0 if the sandbox refused, 1 if it connected or failed otherwise."""
    return _sb(profile, sys.executable, "-I", "-S", "-c", C._CONNECT_CHECK, target).returncode


@live
def test_live_the_probe_holds_in_both_modes():
    for allow_ssh in (False, True):
        ok, detail = C._probe_seatbelt(allow_ssh)
        assert ok, detail
        assert "the ssh and gpg agents and this Mac's own sshd refused, a linked ~/.ssh held" in detail


@live
@pytest.mark.parametrize(("layer", "allow_ssh", "rc"), [
    ("sshd", False, 67), ("agents", False, 68), ("spellings", False, 71), ("spellings", True, 72),
    ("self_keys", True, 73), ("socket_writes", False, 74),
])
def test_live_the_probe_catches_each_missing_layer(monkeypatch, layer, allow_ssh, rc):
    if layer == "sshd":
        monkeypatch.setattr(C, "SEATBELT_ESCAPE_DENIES", C.seatbelt_escape_denies(sshd=False))
    elif layer == "agents":
        monkeypatch.setattr(C, "_agent_socket_rules", lambda home: [])
    elif layer == "spellings":
        monkeypatch.setattr(C, "_spellings", lambda path: [path])
    elif layer == "socket_writes":
        # The connect rules alone (the first version of this fix): renaming the socket got past them.
        full = C._agent_socket_rules
        monkeypatch.setattr(C, "_agent_socket_rules", lambda home: full(home)[:full(home).index("(deny file-write*")])
    else:
        monkeypatch.setattr(C, "self_login_keys", lambda home=None: [])
    ok, detail = C._probe_seatbelt(allow_ssh)
    assert not ok
    # 72: with the resolved spellings gone, writing ~/.ssh/config THROUGH the link already lands (65 says it).
    want = {67: "own sshd", 68: "launchd's ssh-agent", 71: "link's target", 72: "~/.ssh/config stayed writable",
            73: "logs in to this account", 74: "could be moved"}[rc]
    assert want in detail, detail


@live
def test_live_other_loopback_ports_still_connect(tmp_path):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        code = ("import socket, sys; s = socket.socket(); s.settimeout(3); "
                f"s.connect(('127.0.0.1', {port})); print('connected')")
        out = _sb(C.seatbelt_profile(_home(tmp_path)), sys.executable, "-I", "-S", "-c", code)
        assert out.returncode == 0 and "connected" in out.stdout, out.stderr
    finally:
        listener.close()


@live
def test_live_localhost_22_is_refused_by_the_sandbox(tmp_path):
    assert _connect(C.seatbelt_profile(_home(tmp_path)), "tcp") == 0


@live
def test_live_a_launchd_named_socket_is_refused_and_another_is_not(tmp_path):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="com.apple.launchd.ptest-", dir="/private/tmp") as ld, \
            tempfile.TemporaryDirectory(prefix="pt-", dir="/private/tmp") as other:
        socks = [os.path.join(ld, "Listeners"), os.path.join(other, "s")]
        listeners = []
        for path in socks:
            s = socket.socket(socket.AF_UNIX)
            s.bind(path)
            s.listen(1)
            listeners.append(s)
        try:
            profile = C.seatbelt_profile(_home(tmp_path))
            assert _connect(profile, socks[0]) == 0
            assert _connect(profile, socks[1]) == 1  # connected: an ordinary socket is not refused
        finally:
            for s in listeners:
                s.close()


@live
def test_live_a_linked_ssh_folder_is_unreadable_through_either_path(tmp_path):
    home = (tmp_path / "h").resolve()
    (home / "dots" / "ssh").mkdir(parents=True)
    (home / ".ssh").symlink_to(home / "dots" / "ssh")
    (home / "dots" / "ssh" / "id_x").write_text("k\n")
    profile = C.seatbelt_profile(home)
    for path in (home / ".ssh" / "id_x", home / "dots" / "ssh" / "id_x"):
        assert _sb(profile, "/bin/cat", str(path)).returncode != 0, path
    assert _sb(profile, "/bin/mv", str(home / "dots"), str(home / "moved")).returncode != 0
    assert (home / "dots" / "ssh" / "id_x").exists()


@live
def test_live_an_agent_socket_cannot_be_renamed_out_of_its_rule(tmp_path):
    """Review #1 round 5, F1: ``mv Listeners x`` then a connect to ``x`` reached the agent. Now the move is refused,
    for the socket and its folder, and the socket stays refused where it is."""
    import tempfile

    home = _home(tmp_path)
    with tempfile.TemporaryDirectory(prefix="com.apple.launchd.ptest-", dir="/private/tmp") as ld, \
            tempfile.TemporaryDirectory(prefix="pt-", dir="/private/tmp") as other:
        agent = os.path.join(ld, "Listeners")
        ident = os.path.join(other, "a.sock")
        (home / ".ssh" / "config").write_text(f"IdentityAgent {ident}\n")
        listeners = []
        for path in (agent, ident):
            s = socket.socket(socket.AF_UNIX)
            s.bind(path)
            s.listen(1)
            listeners.append(s)
        try:
            profile = C.seatbelt_profile(home)
            for sock in (agent, ident):
                assert _sb(profile, "/bin/mv", sock, sock + ".x").returncode != 0, sock
                assert _sb(profile, "/bin/mv", os.path.dirname(sock), os.path.dirname(sock) + ".x").returncode != 0
                assert os.path.exists(sock) and not os.path.exists(sock + ".x")
                assert _connect(profile, sock) == 0
        finally:
            for s in listeners:
                s.close()
