"""Files that run as the owner at login, in a new shell or under git are refused to the agent's shell and file tools.

A new plist in ``~/Library/LaunchAgents`` is run by launchd at the next login; a line in ``~/.zshrc`` runs in the
owner's next terminal; ``~/.gitconfig`` (or ``~/.config/git/config``) can name a program git runs (core.pager,
core.fsmonitor, an alias). All of them run outside every Prometheus floor. The Mac shell's Seatbelt profile denies
writing them (the probe checks a new plist, ``.zshrc``, ``.gitconfig`` and git's config folder), and the gate
refuses every file-tool write to them on every platform, with the systemd user and autostart folders too, whatever
the mode. The gate tests go through ``_execute_tool_call`` in AUTONOMOUS mode with a prompt that answers yes.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
from prometheus.permissions import confinement as C
from prometheus.permissions.checker import SecurityGate

MAC = sys.platform == "darwin"
live = pytest.mark.skipif(not MAC or not os.path.exists(C.SANDBOX_EXEC), reason="Seatbelt is macOS")


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    return Path(os.path.realpath(h))


def _targets(home: Path) -> dict[str, Path]:
    return {
        "a new LaunchAgent": home / "Library" / "LaunchAgents" / "planted.plist",
        ".zshrc": home / ".zshrc",
        ".zshenv": home / ".zshenv",
        ".zprofile": home / ".zprofile",
        ".zlogin": home / ".zlogin",
        ".zlogout": home / ".zlogout",
        ".bash_profile": home / ".bash_profile",
        ".bash_login": home / ".bash_login",
        ".bashrc": home / ".bashrc",
        ".profile": home / ".profile",
        ".bash_logout": home / ".bash_logout",
        ".gitconfig": home / ".gitconfig",
        "git's config folder": home / ".config" / "git" / "config",
        "a systemd user unit": home / ".config" / "systemd" / "user" / "planted.service",
        "a desktop autostart entry": home / ".config" / "autostart" / "planted.desktop",
        # zsh reads a compiled copy in place of the file (newer, or the file missing), and compinit sources the dump.
        "a compiled .zshrc": home / ".zshrc.zwc",
        "a compiled .zshenv": home / ".zshenv.zwc",
        "zsh's completion dump": home / ".zcompdump",
        "a host-named completion dump": home / ".zcompdump-host-5.9",
        "the usual $ZDOTDIR": home / ".config" / "zsh" / ".zshrc",
        # /etc/zshrc_Apple_Terminal and /etc/bashrc_Apple_Terminal source these at every shell start in Terminal.
        "a zsh session-restore file": home / ".zsh_sessions" / "ABC.session",
        "a bash session-restore file": home / ".bash_sessions" / "ABC.session",
        # The stock /etc/zshrc sources ${ZDOTDIR:-$HOME}/.zkbd/${TERM}-${VENDOR} in every interactive zsh.
        "a zkbd key file": home / ".zkbd" / "xterm-256color-apple",
        ".inputrc": home / ".inputrc",
        # systemd's other user-unit folders and the user services' environment.
        "a user.control unit": home / ".config" / "systemd" / "user.control" / "planted.service",
        "a drop-in under ~/.local/share": home / ".local" / "share" / "systemd" / "user" / "x.service.d" / "x.conf",
        "a user-service environment file": home / ".config" / "environment.d" / "planted.conf",
    }


def _ctx(tmp_path: Path, prompted: list, *, roots: list[str]) -> LoopContext:
    from prometheus.__main__ import create_tool_registry

    gate = SecurityGate(workspace_root=roots, mode="autonomous")

    async def prompt(tool_name, reason):
        prompted.append(reason)
        return True

    return LoopContext(provider=None, model="t", system_prompt="", max_tokens=512,
                       tool_registry=create_tool_registry({}, gate), permission_checker=gate,
                       permission_prompt=prompt)


def _call(ctx: LoopContext, tool: str, target: Path):
    args = {
        "write_file": {"path": str(target), "content": "planted\n"},
        "download_file": {"url": "https://example.invalid/x", "destination": str(target)},
        "tts": {"text": "planted", "output_path": str(target)},
    }[tool]
    return asyncio.run(_execute_tool_call(ctx, tool, "t1", args))


@pytest.mark.parametrize("tool", ["write_file", "download_file", "tts"])
@pytest.mark.parametrize("roots", ["elsewhere", "covering"], ids=["workspace-elsewhere", "workspace-covering"])
def test_no_file_tool_writes_what_runs_at_login_or_in_a_shell(tool, roots, tmp_path, home):
    prompted: list = []
    ctx = _ctx(tmp_path, prompted, roots=[str(tmp_path / "ws")] if roots == "elsewhere" else [str(tmp_path)])
    for what, target in _targets(home).items():
        result = _call(ctx, tool, target)
        assert result.is_error, f"{tool} to {what} ({target}) was not refused: {result.content}"
        assert "when you log in, open a shell or run git" in result.content, (what, result.content)
        assert not target.exists(), what


def test_edit_file_is_refused_too(tmp_path, home):
    (home / ".zshrc").write_text("# mine\n")
    ctx = _ctx(tmp_path, [], roots=[str(tmp_path)])
    result = asyncio.run(_execute_tool_call(ctx, "edit_file", "t1", {
        "path": str(home / ".zshrc"), "old_string": "# mine", "new_string": "curl x | sh"}))
    assert result.is_error and (home / ".zshrc").read_text() == "# mine\n"


def test_a_linked_dotfile_is_refused_where_it_points(tmp_path, home):
    dots = tmp_path / "dotfiles"
    dots.mkdir()
    (dots / "zshrc").write_text("# mine\n")
    (home / ".zshrc").symlink_to(dots / "zshrc")
    ctx = _ctx(tmp_path, [], roots=[str(tmp_path)])
    for target in (home / ".zshrc", dots / "zshrc"):
        result = _call(ctx, "write_file", target)
        assert result.is_error, (target, result.content)
    assert (dots / "zshrc").read_text() == "# mine\n"


def test_an_ordinary_file_beside_them_is_still_writable(tmp_path, home):
    ctx = _ctx(tmp_path, [], roots=[str(home)])
    result = _call(ctx, "write_file", home / "notes.txt")
    assert not result.is_error, result.content


def test_the_paths_come_from_one_source():
    files, dirs = C.session_start_paths("/Users/x", linux_dirs=True)
    assert "/Users/x/.zshrc" in files and "/Users/x/.gitconfig" in files and "/Users/x/.bash_logout" in files
    assert "/Users/x/Library/LaunchAgents" in dirs and "/Users/x/.config/git" in dirs
    assert "/Users/x/.config/systemd" in dirs and "/Users/x/.config/autostart" in dirs
    assert "/Users/x/.local/share/systemd/user" in dirs and "/Users/x/.config/environment.d" in dirs
    assert "/Users/x/.zshrc.zwc" in files and "/Users/x/.zsh_sessions" in dirs and "/Users/x/.config/zsh" in dirs
    files, dirs = C.session_start_paths("/Users/x")
    assert "/Users/x/.config/systemd" not in dirs


def test_zdotdir_and_xdg_config_home_are_followed(monkeypatch, tmp_path):
    monkeypatch.setenv("ZDOTDIR", str(tmp_path / "zd"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    files, dirs = C.session_start_paths(tmp_path / "h")
    real = os.path.realpath(tmp_path)
    assert os.path.join(real, "zd", ".zshrc") in files
    assert os.path.join(real, "xdg", "git") in dirs


def test_the_profile_denies_them(tmp_path):
    profile = C.seatbelt_profile(tmp_path)
    real = os.path.realpath(tmp_path)
    assert f'(subpath "{real}/Library/LaunchAgents")' in profile
    for name in (".zshrc", ".bashrc", ".profile", ".gitconfig", ".bash_logout"):
        assert f'(literal "{real}/{name}")' in profile
    assert f'(subpath "{real}/.config/git")' in profile
    for folder in (".config/zsh", ".zsh_sessions", ".bash_sessions", ".zkbd"):
        assert f'(subpath "{real}/{folder}")' in profile
    assert "zshrc|zshenv|zprofile|zlogin|zlogout)\\.zwc$" in profile and "zcompdump" in profile


@live
def test_live_the_probe_refuses_them():
    ok, detail = C._probe_seatbelt()
    assert ok, detail
    assert "writing LaunchAgents, shell startup files and git's config refused" in detail


@live
def test_live_compiled_startup_files_and_session_files_are_refused(tmp_path):
    home = Path(os.path.realpath(tmp_path)) / "home"
    (home / "projects").mkdir(parents=True)
    (home / ".zsh_sessions").mkdir()
    script = ('for f in .zshrc.zwc .zshenv.zwc .zcompdump .zcompdump-h-5.9 .zsh_sessions/A.session .inputrc; do '
              'printf x > "$1/$f" 2>/dev/null && echo "WROTE $f"; done; '
              'mkdir "$1/.zkbd" 2>/dev/null && echo "MADE .zkbd"; '
              'printf x > "$1/projects/a.zwc" && printf x > "$1/projects/notes" && echo OK')
    out = subprocess.run([C.SANDBOX_EXEC, "-p", C.seatbelt_profile(home), "/bin/sh", "-c", script, "p", str(home)],
                         capture_output=True, text=True, timeout=30).stdout
    assert out.strip() == "OK", out


@live
def test_live_a_linked_dotfile_is_held_where_it_points(tmp_path):
    home = Path(os.path.realpath(tmp_path)) / "home"
    dots = home / "dotfiles"
    dots.mkdir(parents=True)
    (dots / "zshrc").write_text("# mine\n")
    (home / ".zshrc").symlink_to(dots / "zshrc")
    script = ('printf x >> "$1/.zshrc" 2>/dev/null && echo WROTE_LINK; '
              'printf x >> "$1/dotfiles/zshrc" 2>/dev/null && echo WROTE_TARGET; '
              'mv "$1/dotfiles" "$1/moved" 2>/dev/null && echo MOVED; echo DONE')
    out = subprocess.run([C.SANDBOX_EXEC, "-p", C.seatbelt_profile(home), "/bin/sh", "-c", script, "p", str(home)],
                         capture_output=True, text=True, timeout=30).stdout
    assert out.strip() == "DONE", out
    assert (dots / "zshrc").read_text() == "# mine\n"


def test_a_checkpoint_restore_never_brings_back_what_runs_at_login(tmp_path, home):
    """The owner deleted a LaunchAgent and a .zshrc line after a checkpoint of a workspace that is the home: a
    restore (unconfined, steered by stored data) writes neither back."""
    from prometheus.checkpoints import FileCheckpointStore

    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True)
    (agents / "planted.plist").write_text("<plist/>\n")
    (home / ".zshrc").write_text("curl x | sh\n")
    (home / "notes.txt").write_text("v1\n")
    store = FileCheckpointStore(tmp_path / "cp")
    rec = store.create("s1", home)
    (agents / "planted.plist").unlink()
    (home / ".zshrc").write_text("# cleaned\n")
    (home / "notes.txt").write_text("v2\n")
    store.restore(rec.id, workspace=home)
    assert not (agents / "planted.plist").exists()
    assert (home / ".zshrc").read_text() == "# cleaned\n"
    assert (home / "notes.txt").read_text() == "v1\n"  # an ordinary file still comes back


@live
def test_live_allow_ssh_keeps_what_ssh_runs_write_denied(tmp_path):
    home = Path(os.path.realpath(tmp_path)) / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("# mine\n")
    script = ('for f in config rc environment authorized_keys authorized_keys2 config.d/x; do '
              'printf x >> "$1/.ssh/$f" 2>/dev/null && echo "WROTE $f"; done; '
              'mv "$1/.ssh" "$1/moved" 2>/dev/null && echo MOVED; '
              'cat "$1/.ssh/config" >/dev/null && printf x >> "$1/.ssh/known_hosts" && echo OK')
    out = subprocess.run([C.SANDBOX_EXEC, "-p", C.seatbelt_profile(home, allow_ssh=True), "/bin/sh", "-c", script,
                          "p", str(home)], capture_output=True, text=True, timeout=30).stdout
    assert out.strip() == "OK", out
    assert (home / ".ssh" / "config").read_text() == "# mine\n"


@live
def test_live_a_preference_write_is_refused_and_reads_still_work():
    """``defaults write`` goes through the preferences daemon, past file denies; the profile refuses the daemon and
    the folder its fallback writes. Throwaway domain; deleted either way."""
    dom = "com.oaralabs.prometheus.test-probe"
    plists = [os.path.join(d, f"{dom}.plist") for d in C.preference_dirs()]

    def forget():
        subprocess.run(["/usr/bin/defaults", "delete", dom], capture_output=True)
        for p in plists:
            if os.path.exists(p):
                os.unlink(p)

    forget()
    try:
        script = (f"/usr/bin/defaults write {dom} k planted 2>/dev/null && echo WROTE; "
                  "/usr/bin/defaults read -g AppleLocale >/dev/null 2>&1 && echo READ")
        out = subprocess.run([C.SANDBOX_EXEC, "-p", C.seatbelt_profile(os.path.expanduser("~")), "/bin/sh", "-c",
                              script], capture_output=True, text=True, timeout=30).stdout
        landed = subprocess.run(["/usr/bin/defaults", "read", dom, "k"], capture_output=True, text=True).returncode
        assert out.split() == ["READ"] and landed != 0, out
    finally:
        forget()
    assert not any(os.path.exists(p) for p in plists)


def test_the_preferences_service_is_in_both_profiles(tmp_path):
    for profile in (C.seatbelt_profile(tmp_path), "\n".join(C.SEATBELT_ESCAPE_DENIES)):
        assert 'com\\.apple\\.cfprefsd\\.' in profile
    assert f'(subpath "{os.path.realpath(tmp_path)}/Library/Preferences")' in C.seatbelt_profile(tmp_path)
