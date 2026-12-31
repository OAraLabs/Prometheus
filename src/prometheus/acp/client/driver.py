"""Driving one outside agent over ACP — confined, allowlisted, gated.

The driver's shape: initialize (v2 only), session/new, session/prompt,
session/cancel; the agent's ``session/update`` notifications stream to an
observer; the agent's ``session/request_permission`` requests go through
THE SAME GATE as Prometheus's own tool calls — exactly what Prometheus's
own calls get (D13 as written):

- a gate ALLOW (a grant covers it, an allowlisted read, …) answers the
  agent's ``allow_once`` option DIRECTLY, no queue — audited like any
  gate-allowed call, with a row naming the outside agent;
- a gate APPROVE (needs confirmation) goes to the owner's approval queue,
  approve-once; anything the gate escalates goes to Beacon through the
  queue, never answered here;
- a DENY (or a timeout, no gate, no ``allow_once`` option, or a queue
  error) answers the agent with a rejection — fail closed, the agent
  MUST NOT proceed;
- the driver never answers with an ``allow_always`` option: a driven
  agent's consent is per-call, like a spawned worker's.

Confinement (F1):
- ``cwd`` is required (no fallback to the daemon's own working directory) and
  must be an existing directory outside ``/``, ``$HOME``, and ``~/.prometheus``.
- The agent launches behind the shell floors (``floored_argv`` with ``exec``)
  with ``cwd`` as its workspace plus its declared ``state_dirs``.
- **Both the read floor and the write floor are REQUIRED** for outside agents:
  an outside agent ships what it reads to its provider and can modify files
  autonomously, so if either host floor is off or inactive the driver refuses
  to start.
- Environment is the coding sandbox's strict allowlist (``_ENV_ALLOWLIST``)
  plus the pause file path plus only the variable NAMES declared on
  ``agent.env`` (never ``PROMETHEUS_*``).
- Runs in its own process group (``start_new_session=True``); ``close()`` and
  Pause Everything stop the entire group (SIGTERM, 5 s grace, SIGKILL).

Hard-disabled for machine/benchmark sessions: a driven agent is a real
conversation with real side effects, never fixture material.

Source: novel code for Prometheus, 2026-11-25.
"""

from __future__ import annotations

import asyncio
import dataclasses
import glob as _glob
import logging
import os
import shlex
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from prometheus.acp import types
from prometheus.acp.client.connection import AcpClientConnection
from prometheus.acp.client.registry import (
    OutsideAgent,
    _forbidden_state_roots,
    current_acp_private_paths,
    validate_env_names,
    validate_private_paths,
    validate_state_dirs,
)
from prometheus.acp.framing import UNSUPPORTED_PROTOCOL_VERSION, FrameError
from prometheus.acp.negotiation import PROTOCOL_VERSION
from prometheus.coding.sandbox import _ENV_ALLOWLIST
from prometheus.config.paths import config_dir_path, data_dir_path
from prometheus.engine import pause as _pause
from prometheus.memory.session_kind import is_machine_session
from prometheus.permissions import confinement as _CONFINE
from prometheus.security.shell_floor import (
    ShellFloorRefused,
    current_shell_floor,
    floored_argv,
)

log = logging.getLogger(__name__)

UpdateObserver = Callable[[str, dict[str, Any]], Awaitable[None]]

#: Live drivers registered for inspection and Pause Everything shutdown.
_live_drivers: set["OutsideAgentDriver"] = set()

_GROUP_TERM_GRACE_SECONDS = 5.0
_PAUSE_CANCEL_TIMEOUT_SECONDS = 1.0


class DriverRefused(Exception):
    """The driver will not run this request (machine session, paused, bad cwd, floor unavailable, …)."""


def _validate_cwd(
    cwd: Path | str | None,
    *,
    private_paths: Sequence[Path] = (),
    allow_rebind_under: Path | None = None,
) -> Path:
    """Validate and resolve the required worktree/workspace directory.

    Must be an explicit absolute (or ``~``-prefixed) existing directory that
    neither equals, resides inside, nor encompasses ``/``, ``$HOME``, or any
    forbidden sensitive/Prometheus root (``~/.prometheus``, ``~/.ssh``,
    ``~/.gnupg``, ``~/.config/prometheus``, or the daemon config/data/node dirs)
    or any configured ``acp.private_paths`` entry — unless *allow_rebind_under*
    explicitly authorizes a managed worktree child directory inside the daemon
    data dir (which is then isolated via ``rebind_writable`` while every sibling
    file in the state dir stays hidden).
    """
    if cwd is None or (isinstance(cwd, str) and not cwd.strip()):
        raise DriverRefused("cwd is required to launch an outside agent")
    raw = str(cwd)
    if "\x00" in raw:
        raise DriverRefused("cwd contains NUL byte")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise DriverRefused(f"cwd must be an absolute or ~-prefixed path: {raw!r}")
    if not path.exists():
        raise DriverRefused(f"cwd does not exist: {path}")
    if not path.is_dir():
        raise DriverRefused(f"cwd is not a directory: {path}")
    resolved = path.resolve()
    home = Path.home().resolve()
    if _CONFINE._paths_equal(resolved, Path("/")):
        raise DriverRefused("cwd must not be '/'")
    if _CONFINE._paths_equal(resolved, home):
        raise DriverRefused("cwd must not be $HOME")

    rebind_root: Path | None = None
    if allow_rebind_under is not None:
        rb_cand = Path(allow_rebind_under).expanduser().resolve()
        if (
            _CONFINE._path_is_relative_to(resolved, rb_cand)
            and not _CONFINE._paths_equal(resolved, rb_cand)
        ):
            rebind_root = rb_cand

    for bad in (*_forbidden_state_roots(), *private_paths):
        if _CONFINE._paths_equal(resolved, bad):
            raise DriverRefused(f"cwd must not resolve into sensitive/Prometheus directory ({bad})")
        if _CONFINE._path_is_relative_to(resolved, bad):
            # Allow strictly when rebind_root is inside this daemon state root (never private_paths!).
            if (
                rebind_root is not None
                and bad not in private_paths
                and _CONFINE._path_is_relative_to(rebind_root, bad)
            ):
                continue
            raise DriverRefused(f"cwd must not resolve into sensitive/Prometheus directory ({bad})")
        if _CONFINE._path_is_relative_to(bad, resolved):
            raise DriverRefused(f"cwd must not encompass sensitive/Prometheus directory ({bad})")
    return resolved


def _outside_agent_hidden_targets(
    private_paths: Sequence[Path],
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Collect directories (``--tmpfs``) and individual secret files (``--ro-bind /dev/null``)
    hidden from a Linux outside agent after writable binds are mounted."""
    home = Path.home().resolve()
    cfg_dir = config_dir_path().expanduser().resolve()
    data_dir = data_dir_path().expanduser().resolve()

    hidden_dirs: list[Path] = []
    for root in (*_forbidden_state_roots(), *private_paths):
        if root not in hidden_dirs:
            hidden_dirs.append(root)
    for bp_pattern in (
        str(home / ".prometheus" / "bots" / "*" / "browser-profile"),
        str(cfg_dir / "bots" / "*" / "browser-profile"),
    ):
        for match in sorted(_glob.glob(bp_pattern, include_hidden=True)):
            p = Path(match)
            if p.is_dir() and p not in hidden_dirs:
                hidden_dirs.append(p)

    file_patterns = (
        str(home / ".config" / "*" / "*env"),
        str(data_dir / "mcp_servers.json*"),
        str(data_dir / "mcp_oauth.json*"),
        str(home / ".prometheus" / "xai_oauth.json*"),
        str(cfg_dir / "xai_oauth.json*"),
        str(home / ".prometheus" / "chatgpt_oauth.json*"),
        str(cfg_dir / "chatgpt_oauth.json*"),
    )
    hidden_files: list[Path] = []
    for pattern in file_patterns:
        for match in sorted(_glob.glob(pattern, include_hidden=True)):
            p = Path(match)
            if p.is_file() and p not in hidden_files:
                hidden_files.append(p)
    return tuple(hidden_dirs), tuple(hidden_files)


def _outside_agent_settings_pins(
    resolved_cwd: Path,
    state_dirs: Sequence[str],
) -> tuple[tuple[Path, ...], tuple[Path, ...], list[Path], list[Path]]:
    """Collect read-only permission settings pins for a Linux outside agent.

    * ``<worktree>/.claude`` is pinned as a directory (``--ro-bind`` when present,
      read-only empty ``--tmpfs`` when absent) so the agent can neither edit
      existing settings nor create ``settings*.json`` without leaving empty
      mount-point files behind in the owner's worktree.
    * Each existing ``state_dir`` has every existing ``settings*.json`` pinned
      read-only plus ``settings.json`` and ``settings.local.json`` pinned
      read-only even when absent so the agent cannot pre-approve its own tools.

    Returns ``(readonly_dirs, readonly_files, ephemeral_dirs, ephemeral_files)``
    where the ephemeral lists track mountpoints that did not exist before launch
    so ``close()`` can remove empty mountpoint stubs once the namespace exits.
    """
    readonly_dirs: list[Path] = []
    readonly_files: list[Path] = []
    ephemeral_dirs: list[Path] = []
    ephemeral_files: list[Path] = []

    wt_claude = resolved_cwd / ".claude"
    if wt_claude.is_symlink():
        raise DriverRefused(
            f"refusing to launch outside agent: permission settings directory {wt_claude} "
            "is a symlink and cannot be pinned read-only"
        )
    readonly_dirs.append(wt_claude)
    if not wt_claude.exists():
        ephemeral_dirs.append(wt_claude)

    for sd_str in state_dirs:
        sd = Path(sd_str)
        if not sd.exists():
            if _CONFINE._path_is_relative_to(sd, resolved_cwd):
                raise DriverRefused(
                    f"refusing to launch outside agent: state_dir {sd} inside worktree must "
                    "exist before launch so its permission settings can be pinned read-only"
                )
            continue
        if not sd.is_dir():
            continue
        for entry in sorted(sd.iterdir(), key=lambda p: p.name):
            lower_name = entry.name.lower()
            if not (lower_name.startswith("settings") and lower_name.endswith(".json")):
                continue
            if entry.is_symlink():
                raise DriverRefused(
                    f"refusing to launch outside agent: permission settings path {entry} "
                    "is a symlink and cannot be pinned read-only"
                )
            if entry.is_dir():
                raise DriverRefused(
                    f"refusing to launch outside agent: permission settings path {entry} "
                    "is a directory and cannot be pinned read-only"
                )
            if entry not in readonly_files:
                readonly_files.append(entry)
        for name in ("settings.json", "settings.local.json"):
            target = sd / name
            if target.is_symlink():
                raise DriverRefused(
                    f"refusing to launch outside agent: permission settings path {target} "
                    "is a symlink and cannot be pinned read-only"
                )
            if target.is_dir():
                raise DriverRefused(
                    f"refusing to launch outside agent: permission settings path {target} "
                    "is a directory and cannot be pinned read-only"
                )
            if target not in readonly_files:
                readonly_files.append(target)
                if not target.exists():
                    ephemeral_files.append(target)
        sd_claude = sd / ".claude"
        if sd_claude.is_symlink():
            raise DriverRefused(
                f"refusing to launch outside agent: permission settings directory {sd_claude} "
                "is a symlink and cannot be pinned read-only"
            )
        if sd_claude.exists() and sd_claude.is_dir() and sd_claude not in readonly_dirs:
            readonly_dirs.append(sd_claude)

    return tuple(readonly_dirs), tuple(readonly_files), ephemeral_dirs, ephemeral_files


def _outside_agent_git_pins(
    resolved_cwd: Path,
    writable: Sequence[Path] = (),
) -> tuple[tuple[Path, ...], tuple[Path, ...], list[Path]]:
    """Collect read-only git metadata pins for a Linux outside-agent workspace/worktree.

    Pins:
    * ``<cwd>/.git`` (whether a standalone git directory or a linked-worktree
      pointer file) read-only so the confined agent cannot tamper with git
      configuration, hooks, or the worktree pointer.
    * For a linked worktree (``.git`` pointer file with ``gitdir: ...``),
      also resolves its admin gitdir and common gitdir (source repo ``.git``)
      and pins ``<gitdir>/config``, ``<gitdir>/config.worktree``,
      ``<common>/config``, and ``<common>/hooks`` read-only.

    Refuses symlinks or malformed ``.git`` pointers fail-closed (:class:`DriverRefused`).
    Returns ``(readonly_dirs, readonly_files, ephemeral_dirs)``.
    """
    readonly_dirs: list[Path] = []
    readonly_files: list[Path] = []
    ephemeral_dirs: list[Path] = []

    dot_git = resolved_cwd / ".git"
    if dot_git.is_symlink():
        raise DriverRefused(
            f"refusing to launch outside agent: git metadata path {dot_git} "
            "is a symlink and cannot be pinned read-only"
        )
    if not dot_git.exists():
        return (), (), []

    writable_resolved: list[Path] = []
    for w in writable:
        try:
            writable_resolved.append(Path(w).expanduser().resolve())
        except OSError:
            writable_resolved.append(Path(w))

    def _under_writable(target: Path) -> bool:
        return any(
            _CONFINE._paths_equal(target, w) or _CONFINE._path_is_relative_to(target, w)
            for w in writable_resolved
        )

    def _resolve_git_dir_target(base: Path, raw_target: str, label: str) -> Path:
        """Resolve a ``gitdir:`` or ``commondir`` target in kernel component order
        (never lexically collapsing ``<symlink>/..``) and refuse symlinks at the
        leaf or anywhere inside relative / writable segments."""
        if "\x00" in raw_target:
            raise DriverRefused(f"refusing to launch outside agent: {label} contains NUL byte")
        raw_p = Path(raw_target)
        # Split raw string without normpath so '..' is processed after each preceding component.
        raw_parts = [p for p in raw_target.split("/") if p != ""]
        if raw_p.is_absolute():
            cur = Path(raw_p.anchor)
            is_relative = False
        else:
            cur = base
            is_relative = True
        for idx, part in enumerate(raw_parts):
            if part == ".":
                continue
            if part == "..":
                cur = cur.parent
                continue
            nxt = cur / part
            is_last = all(p in ("", ".") for p in raw_parts[idx + 1 :])
            if nxt.is_symlink():
                if is_relative or is_last or _under_writable(cur) or _under_writable(nxt):
                    raise DriverRefused(
                        f"refusing to launch outside agent: {label} {nxt} "
                        "is a symlink and cannot be pinned read-only"
                    )
                try:
                    cur = nxt.resolve()
                except (OSError, RuntimeError) as exc:
                    raise DriverRefused(
                        f"refusing to launch outside agent: cannot resolve {label} {nxt}"
                    ) from exc
            else:
                cur = nxt
        try:
            resolved = cur.resolve()
        except (OSError, RuntimeError) as exc:
            raise DriverRefused(
                f"refusing to launch outside agent: cannot resolve {label} {cur}"
            ) from exc
        if not resolved.is_dir():
            raise DriverRefused(
                f"refusing to launch outside agent: {label} {resolved} is not a directory"
            )
        return resolved

    def _pin_common_dir(common_dir: Path) -> None:
        if _under_writable(common_dir):
            if common_dir not in readonly_dirs:
                readonly_dirs.append(common_dir)
        for cfg_name in ("config", "config.worktree"):
            cfg = common_dir / cfg_name
            if cfg.is_symlink() or cfg.is_dir():
                raise DriverRefused(
                    f"refusing to launch outside agent: git config path {cfg} "
                    "cannot be pinned read-only"
                )
            if cfg.exists() and cfg not in readonly_files:
                readonly_files.append(cfg)
        hooks = common_dir / "hooks"
        if hooks.is_symlink() or (hooks.exists() and not hooks.is_dir()):
            raise DriverRefused(
                f"refusing to launch outside agent: git hooks path {hooks} "
                "cannot be pinned read-only"
            )
        if hooks.exists():
            if hooks not in readonly_dirs:
                readonly_dirs.append(hooks)
        elif _under_writable(common_dir) and hooks not in readonly_dirs:
            readonly_dirs.append(hooks)
            ephemeral_dirs.append(hooks)

    if dot_git.is_dir():
        for name in ("config", "config.worktree", "hooks"):
            child = dot_git / name
            if child.is_symlink():
                raise DriverRefused(
                    f"refusing to launch outside agent: git path {child} "
                    "is a symlink and cannot be pinned read-only"
                )
        for cfg_name in ("config", "config.worktree"):
            cfg_file = dot_git / cfg_name
            if cfg_file.is_dir():
                raise DriverRefused(
                    f"refusing to launch outside agent: git config path {cfg_file} "
                    "cannot be pinned read-only"
                )
            if cfg_file.exists() and cfg_file not in readonly_files:
                readonly_files.append(cfg_file)
        readonly_dirs.append(dot_git)
        commondir_file = dot_git / "commondir"
        if commondir_file.is_symlink():
            raise DriverRefused(
                f"refusing to launch outside agent: git commondir {commondir_file} "
                "is a symlink and cannot be pinned read-only"
            )
        if commondir_file.is_file():
            try:
                raw_common = commondir_file.read_text(encoding="utf-8").splitlines()[0].strip()
            except (OSError, IndexError, UnicodeDecodeError) as exc:
                raise DriverRefused(
                    f"refusing to launch outside agent: unreadable git commondir {commondir_file}"
                ) from exc
            if not raw_common:
                raise DriverRefused(
                    f"refusing to launch outside agent: empty git commondir {commondir_file}"
                )
            resolved_common = _resolve_git_dir_target(dot_git, raw_common, "git commondir")
            _pin_common_dir(resolved_common)
        return tuple(readonly_dirs), tuple(readonly_files), ephemeral_dirs

    if not dot_git.is_file():
        raise DriverRefused(
            f"refusing to launch outside agent: git metadata path {dot_git} "
            "is neither a regular file nor a directory"
        )

    # Linked worktree: pin the .git pointer file itself, its admin gitdir
    # config/hooks, and the source repo's common .git/config and .git/hooks.
    readonly_files.append(dot_git)
    try:
        first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError, UnicodeDecodeError) as exc:
        raise DriverRefused(
            f"refusing to launch outside agent: unreadable worktree .git file {dot_git}"
        ) from exc
    if not first_line.startswith("gitdir:"):
        raise DriverRefused(
            f"refusing to launch outside agent: malformed worktree .git file {dot_git}"
        )
    raw_gitdir = first_line[len("gitdir:"):].strip()
    if not raw_gitdir:
        raise DriverRefused(
            f"refusing to launch outside agent: empty gitdir in {dot_git}"
        )
    gitdir = _resolve_git_dir_target(resolved_cwd, raw_gitdir, "worktree gitdir")

    if _under_writable(gitdir) and gitdir not in readonly_dirs:
        readonly_dirs.append(gitdir)
    for cfg_name in ("config", "config.worktree"):
        cfg_file = gitdir / cfg_name
        if cfg_file.is_symlink() or cfg_file.is_dir():
            raise DriverRefused(
                f"refusing to launch outside agent: git config path {cfg_file} "
                "cannot be pinned read-only"
            )
        if cfg_file.exists() and cfg_file not in readonly_files:
            readonly_files.append(cfg_file)
    wt_hooks = gitdir / "hooks"
    if wt_hooks.is_symlink() or (wt_hooks.exists() and not wt_hooks.is_dir()):
        raise DriverRefused(
            f"refusing to launch outside agent: git hooks path {wt_hooks} "
            "cannot be pinned read-only"
        )
    if wt_hooks.exists() and wt_hooks not in readonly_dirs:
        readonly_dirs.append(wt_hooks)

    commondir_file = gitdir / "commondir"
    if commondir_file.is_symlink():
        raise DriverRefused(
            f"refusing to launch outside agent: git commondir {commondir_file} "
            "is a symlink and cannot be pinned read-only"
        )
    if commondir_file.is_file():
        try:
            raw_common = commondir_file.read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError, UnicodeDecodeError) as exc:
            raise DriverRefused(
                f"refusing to launch outside agent: unreadable git commondir {commondir_file}"
            ) from exc
        if not raw_common:
            raise DriverRefused(
                f"refusing to launch outside agent: empty git commondir {commondir_file}"
            )
        common_dir = _resolve_git_dir_target(gitdir, raw_common, "source git dir")
    else:
        common_dir = gitdir

    _pin_common_dir(common_dir)
    return tuple(readonly_dirs), tuple(readonly_files), ephemeral_dirs


def _read_floor_refusal_message(state: str) -> str:
    """Operator-facing refusal naming the one-line fix, matching shell_floor.announce."""
    if state == _CONFINE.MODE_OFF:
        return (
            "refusing to launch outside agent: the shell READ floor is off "
            "(security.bash_confinement: off). Set security.bash_confinement to "
            "'auto' or 'required' so ~/.prometheus, ~/.ssh, ~/.gnupg and env files stay unreadable."
        )
    if sys.platform.startswith("linux"):
        return (
            f"refusing to launch outside agent: the Linux bubblewrap outside-agent floor is not active "
            f"(state={state!r}). Install bubblewrap (sudo apt install bubblewrap) and permit unprivileged "
            f"user namespaces (sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0) so "
            f"~/.prometheus, ~/.ssh, ~/.gnupg, env files, and daemon /proc stay hidden."
        )
    if sys.platform == "darwin":
        return (
            f"refusing to launch outside agent: the macOS Seatbelt outside-agent floor (/usr/bin/sandbox-exec) "
            f"is not active (read floor state={state!r}). Verify /usr/bin/sandbox-exec works "
            f"and security.bash_confinement is not off."
        )
    return (
        f"refusing to launch outside agent: the shell READ floor is unsupported on this host "
        f"(state={state!r}; no supported confinement mechanism is available)."
    )


def _write_floor_refusal_message(state: str) -> str:
    """Operator-facing refusal naming the real reason when the write floor is inactive."""
    if state == _CONFINE.WRITE_MODE_OFF:
        return (
            "refusing to launch outside agent: the shell WRITE floor is off "
            "(security.bash_write_confinement: off). Set security.bash_write_confinement to "
            "'auto' or 'required' so the agent can only write inside its worktree and state_dirs."
        )
    if sys.platform == "darwin":
        return (
            f"refusing to launch outside agent: the macOS Seatbelt outside-agent floor (/usr/bin/sandbox-exec) "
            f"is not active (write floor state={state!r}). Verify /usr/bin/sandbox-exec works "
            f"and security.bash_write_confinement is not off."
        )
    return (
        f"refusing to launch outside agent: the shell WRITE floor (bubblewrap / bwrap) is not active "
        f"(state={state!r}). Install bubblewrap (sudo apt install bubblewrap) and permit unprivileged "
        f"user namespaces (sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0) so the agent "
        f"cannot write outside its worktree and declared state_dirs."
    )


def _build_confined_env(agent: OutsideAgent, env_names: tuple[str, ...]) -> dict[str, str]:
    """Strict allowlist env (coding sandbox's _ENV_ALLOWLIST) + pause path + declared names."""
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    if sys.platform.startswith("linux"):
        # Point TMPDIR at the private --tmpfs /tmp inside the bubblewrap namespace so
        # a host TMPDIR subdirectory never dangles inside the confined agent.
        env["TMPDIR"] = "/tmp"
    env.update(_pause.child_env_entry())
    for name in env_names:
        if name in os.environ:
            env[name] = os.environ[name]
        else:
            log.warning(
                "acp driver: configured env variable %r for outside agent %r is not set "
                "in daemon environment; starting without it",
                name,
                agent.name,
            )
    return env


def _kill_process_group(pgid: int, sig: signal.Signals) -> bool:
    """Send *sig* to process group *pgid*. Returns True if the group existed."""
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        log.warning("acp driver: permission error signalling process group %d with %s", pgid, sig.name)
        return False


def _group_alive(pgid: int) -> bool:
    """Whether any process still exists in process group *pgid*."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class OutsideAgentDriver:
    """One driven session with one outside agent.

    ``gate`` is a SecurityGate-like object (``evaluate``); ``approval_queue``
    is the owner's queue the APPROVE-tier requests go to. A driver with no
    gate refuses everything; a gate ALLOW is answered directly (audited),
    but an APPROVE with no queue to ask refuses — fail closed.
    """

    def __init__(
        self,
        agent: OutsideAgent,
        *,
        gate: Any = None,
        approval_queue: Any = None,
        observer: UpdateObserver | None = None,
        cwd: Path | str | None = None,
        private_paths: Sequence[str | Path] | None = None,
        allow_network: bool = True,
        strict_read_allowlist: bool = False,
        rebind_cwd_under: Path | None = None,
    ) -> None:
        self._agent = agent
        self._gate = gate
        self._queue = approval_queue
        self._observer = observer
        self._cwd = cwd
        self._private_paths = private_paths
        self._allow_network = bool(allow_network)
        self._strict_read_allowlist = bool(strict_read_allowlist)
        self._rebind_cwd_under = rebind_cwd_under
        self._conn: AcpClientConnection | None = None
        self._session_id: str | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._pgid: int | None = None
        self._unregister_pause: Callable[[], None] | None = None
        self._close_lock = asyncio.Lock()
        self._ephemeral_mountpoint_dirs: list[Path] = []
        self._ephemeral_mountpoint_files: list[Path] = []
        self._private_tmp_dir: Path | None = None

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def start(self, *, session_id: str | None = None) -> str:
        """Launch the agent behind the shell floors, initialize (v2 only),
        open a session. Returns the ACP sessionId. ``session_id`` names the
        PROMETHEUS conversation this drive belongs to (for the machine-session
        refusal), not the ACP session's id."""
        if self._proc is not None or self._conn is not None:
            raise DriverRefused("driver is already started")
        if session_id is not None and is_machine_session(session_id):
            raise DriverRefused("a driven outside agent never runs in a machine/benchmark session")
        if _pause.current() is not None:
            raise DriverRefused("Prometheus is paused; refusing to launch outside agent")
        if not self._agent.command or not all(isinstance(c, str) and c for c in self._agent.command):
            raise DriverRefused(f"outside agent {self._agent.name!r} has an empty or invalid command")
        if self._agent.command[0].startswith("-"):
            raise DriverRefused(f"outside agent {self._agent.name!r} command[0] must not start with '-'")

        if self._private_paths is not None:
            raw_private = [str(p) for p in self._private_paths]
        else:
            try:
                raw_private = list(current_acp_private_paths())
            except ValueError as exc:
                raise DriverRefused(f"invalid acp.private_paths in config: {exc}") from exc
        validated_private, private_err = validate_private_paths(raw_private)
        if private_err is not None or validated_private is None:
            raise DriverRefused(f"invalid acp.private_paths: {private_err}")
        private_path_objs = tuple(Path(p) for p in validated_private)

        resolved_cwd = _validate_cwd(
            self._cwd,
            private_paths=private_path_objs,
            allow_rebind_under=self._rebind_cwd_under,
        )

        env_names, env_err = validate_env_names(self._agent.env)
        if env_err is not None or env_names is None:
            raise DriverRefused(f"outside agent {self._agent.name!r} has invalid env config: {env_err}")
        state_dirs, state_err = validate_state_dirs(self._agent.state_dirs)
        if state_err is not None or state_dirs is None:
            raise DriverRefused(f"outside agent {self._agent.name!r} has invalid state_dirs: {state_err}")

        base_floor = current_shell_floor()
        exec_line = "exec " + shlex.join(self._agent.command)
        ephemeral_dirs: list[Path] = []
        ephemeral_files: list[Path] = []
        private_tmp_dir: Path | None = None
        if sys.platform.startswith("linux") or sys.platform == "darwin":
            is_macos = sys.platform == "darwin"
            if is_macos:
                # F1c macOS launch-environment enforcement: on macOS, any same-UID
                # process can read a non-hardened process's initial execve envp via
                # KERN_PROCARGS2 (variables loaded later from ~/.config/prometheus/env
                # are not exposed). Refuse to launch while secret-shaped variable names
                # were present in the launch environment.
                from prometheus.security.env_scrub import macos_launch_env_refusal

                launch_refusal = macos_launch_env_refusal("outside agent")
                if launch_refusal is not None:
                    raise DriverRefused(launch_refusal)

            # Dedicated outside-agent floor (Linux bubblewrap or macOS Seatbelt):
            # read hiding, write confinement strictly to worktree + declared state_dirs
            # (never inheriting security.bash_write_allow or host ~/.cache), read-only
            # permission settings and git metadata pins, and process-info/PID isolation.
            writable_list: list[Path] = [resolved_cwd]
            for sd_str in state_dirs:
                sd_path = Path(sd_str)
                if sd_path not in writable_list:
                    writable_list.append(sd_path)
            writable = tuple(writable_list)
            hidden_dirs, hidden_files = _outside_agent_hidden_targets(private_path_objs)
            readonly_dirs, readonly_files, settings_ephem_dirs, settings_ephem_files = (
                _outside_agent_settings_pins(resolved_cwd, state_dirs)
            )
            from prometheus.security.secret_files import (
                find_git_repo_roots_under,
                prepare_git_config_protection,
            )

            git_ro_dirs_list: list[Path] = []
            git_ro_files_list: list[Path] = []
            git_ephem_dirs_list: list[Path] = []
            discovered_git_roots: list[Path] = [resolved_cwd]
            for nested_repo in find_git_repo_roots_under(resolved_cwd):
                if nested_repo not in discovered_git_roots:
                    discovered_git_roots.append(nested_repo)
            for repo_root in discovered_git_roots:
                g_dirs, g_files, g_ephem = _outside_agent_git_pins(repo_root, writable)
                for d in g_dirs:
                    if d not in git_ro_dirs_list:
                        git_ro_dirs_list.append(d)
                for f in g_files:
                    if f not in git_ro_files_list:
                        git_ro_files_list.append(f)
                for ep in g_ephem:
                    if ep not in git_ephem_dirs_list:
                        git_ephem_dirs_list.append(ep)
            git_ro_dirs = tuple(git_ro_dirs_list)
            git_ro_files = tuple(git_ro_files_list)
            git_ephem_dirs = git_ephem_dirs_list
            readonly_dirs = (*readonly_dirs, *git_ro_dirs)
            readonly_files = (*readonly_files, *git_ro_files)
            child_tmpdir: Path | None = None
            if not is_macos:
                ephemeral_dirs = [*settings_ephem_dirs, *git_ephem_dirs]
                ephemeral_files = settings_ephem_files
            settings_pin_dirs = tuple(Path(sd) for sd in state_dirs) if is_macos else ()
            extra_read_dirs: tuple[Path, ...] = ()
            extra_read_files: tuple[Path, ...] = ()
            file_replacements: tuple[tuple[Path, Path], ...] = ()
            git_env_overrides: dict[str, str] = {}
            eff_hidden_files = list(hidden_files)
            try:
                if is_macos:
                    private_tmp_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-acp-tmp-")))
                    os.chmod(private_tmp_dir, 0o700)
                    child_tmpdir = private_tmp_dir / "prom-acp-tmp-work"
                    child_tmpdir.mkdir(mode=0o700, exist_ok=True)
                if self._strict_read_allowlist:
                    from prometheus.blackboard.confinement import _toolchain_read_targets

                    extra_read_dirs, extra_read_files = _toolchain_read_targets(
                        self._agent.command, deny_roots=hidden_dirs
                    )

                has_git_configs = any(
                    f.name.lower() in ("config", "config.worktree")
                    and f.is_file()
                    and not f.is_symlink()
                    for f in git_ro_files
                )
                if has_git_configs:
                    if private_tmp_dir is None:
                        private_tmp_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-acp-tmp-")))
                        os.chmod(private_tmp_dir, 0o700)
                    git_prot = prepare_git_config_protection(
                        git_ro_files,
                        private_tmp_dir,
                        git_repo_root=resolved_cwd,
                    )
                    file_replacements = git_prot.linux_file_replacements
                    if is_macos:
                        for cf in git_prot.macos_hidden_files:
                            if cf not in eff_hidden_files:
                                eff_hidden_files.append(cf)
                        if git_prot.macos_readonly_dirs:
                            readonly_dirs = (*readonly_dirs, *git_prot.macos_readonly_dirs)
                            extra_read_dirs = (*extra_read_dirs, *git_prot.macos_readonly_dirs)
                        if self._strict_read_allowlist and git_prot.macos_extra_read_dirs:
                            extra_read_dirs = (*extra_read_dirs, *git_prot.macos_extra_read_dirs)
                        if self._strict_read_allowlist and git_prot.macos_extra_read_files:
                            extra_read_files = (*extra_read_files, *git_prot.macos_extra_read_files)
                        git_env_overrides = dict(git_prot.macos_env_overrides)
            except BaseException:
                if private_tmp_dir is not None:
                    shutil.rmtree(private_tmp_dir, ignore_errors=True)
                raise
            rebind_writable: tuple[Path, ...] = (
                (resolved_cwd,)
                if any(_CONFINE._path_is_relative_to(resolved_cwd, hd) for hd in hidden_dirs)
                else ()
            )
            # Run preflight + floor wrapping off the event loop so first-launch probe
            # subprocesses never stall the asyncio loop.
            try:
                floors = await asyncio.to_thread(
                    _CONFINE.apply_outside_agent_floor,
                    ("/bin/sh", "-c", exec_line),
                    read_mode=base_floor.read_mode,
                    write_mode=base_floor.write_mode,
                    writable=writable,
                    hidden_dirs=hidden_dirs,
                    hidden_files=tuple(eff_hidden_files),
                    readonly_dirs=readonly_dirs,
                    readonly_files=readonly_files,
                    settings_pin_dirs=settings_pin_dirs,
                    rebind_writable=rebind_writable,
                    temp_dirs=(child_tmpdir,) if (is_macos and child_tmpdir is not None) else (),
                    cwd=resolved_cwd,
                    allow_network=self._allow_network,
                    strict_read_allowlist=self._strict_read_allowlist,
                    extra_readonly_read_dirs=extra_read_dirs,
                    extra_readonly_read_files=extra_read_files,
                    file_replacements=file_replacements,
                )
            except BaseException:
                if private_tmp_dir is not None:
                    shutil.rmtree(private_tmp_dir, ignore_errors=True)
                raise
            argv = list(floors.argv)
        else:
            child_tmpdir = None
            git_env_overrides = {}
            # Outside agents send what they read to a third-party provider, so never inherit
            # ``security.bash_allow_ssh: true`` or ``security.bash_write_allow``.
            floor = dataclasses.replace(
                base_floor,
                write_allow=state_dirs,
                allow_ssh=False,
            )
            try:
                argv, floors = await asyncio.to_thread(
                    floored_argv,
                    exec_line,
                    cwd=resolved_cwd,
                    workspaces=(resolved_cwd,),
                    shell=("/bin/sh", "-c"),
                    floor=floor,
                )
            except ShellFloorRefused as exc:
                raise DriverRefused(f"shell floor refused outside agent launch: {exc}") from exc

        if floors.read_floor == _CONFINE.MODE_OFF:
            if private_tmp_dir is not None:
                shutil.rmtree(private_tmp_dir, ignore_errors=True)
            raise DriverRefused(_read_floor_refusal_message(floors.read_floor))
        if floors.write_floor == _CONFINE.WRITE_MODE_OFF:
            if private_tmp_dir is not None:
                shutil.rmtree(private_tmp_dir, ignore_errors=True)
            raise DriverRefused(_write_floor_refusal_message(floors.write_floor))
        if floors.read_floor != _CONFINE.READ_ACTIVE:
            if private_tmp_dir is not None:
                shutil.rmtree(private_tmp_dir, ignore_errors=True)
            raise DriverRefused(_read_floor_refusal_message(floors.read_floor))
        if floors.write_floor != _CONFINE.STATE_ACTIVE:
            if private_tmp_dir is not None:
                shutil.rmtree(private_tmp_dir, ignore_errors=True)
            raise DriverRefused(_write_floor_refusal_message(floors.write_floor))

        self._ephemeral_mountpoint_dirs = ephemeral_dirs
        self._ephemeral_mountpoint_files = ephemeral_files
        self._private_tmp_dir = private_tmp_dir
        try:
            env = _build_confined_env(self._agent, env_names)
            if child_tmpdir is not None:
                env["TMPDIR"] = str(child_tmpdir)
            if git_env_overrides:
                for gk in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE"):
                    env.pop(gk, None)
                env.update(git_env_overrides)
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=str(resolved_cwd),
                env=env,
                start_new_session=True,
            )
        except BaseException:
            self._cleanup_ephemeral_mountpoints()
            raise
        self._pgid = self._proc.pid
        _live_drivers.add(self)
        self._unregister_pause = _pause.register_on_pause(self._stop_for_pause)

        # Re-check after spawn so a pause racing with create_subprocess_exec never leaves a live agent.
        if _pause.current() is not None:
            await self.close()
            raise DriverRefused("Prometheus was paused while launching outside agent")

        try:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._conn = AcpClientConnection(
                self._proc.stdout, self._proc.stdin,
                permission_handler=self._answer_permission,
                notification_handler=self._on_notification,
            )
            await self._conn.start()
            result = await self._conn.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "info": {"name": "prometheus", "version": "0"},
                "capabilities": {},
            })
            resp = types.InitializeResponse.model_validate(result)
            if resp.protocol_version != PROTOCOL_VERSION:
                raise FrameError(
                    UNSUPPORTED_PROTOCOL_VERSION,
                    f"agent answered protocol version {resp.protocol_version}; this client speaks v2 only",
                )
            new = await self._conn.request("session/new", {"cwd": str(resolved_cwd)})
            self._session_id = types.NewSessionResponse.model_validate(new).session_id
            return self._session_id
        except BaseException:
            await self.close()
            raise

    async def prompt(self, text: str, *, idempotency_key: str | None = None) -> Any:
        if _pause.current() is not None:
            raise DriverRefused("Prometheus is paused; refusing to prompt outside agent")
        if self._conn is None or self._session_id is None:
            raise DriverRefused("driver not started")
        params: dict[str, Any] = {
            "sessionId": self._session_id,
            "prompt": [{"type": "text", "text": text}],
        }
        if idempotency_key is not None:
            params["idempotencyKey"] = idempotency_key
        return await self._conn.request("session/prompt", params, timeout=3600.0)

    async def cancel(self) -> None:
        if self._conn is not None and self._session_id is not None:
            await self._conn.notify("session/cancel", {"sessionId": self._session_id})

    async def _stop_for_pause(self) -> None:
        """Pause Everything stop hook: bounded best-effort cancel, then close the process group."""
        try:
            await asyncio.wait_for(self.cancel(), timeout=_PAUSE_CANCEL_TIMEOUT_SECONDS)
        except Exception:  # noqa: BLE001 - best-effort cancel before hard close
            log.debug("acp driver: cancel during pause failed or timed out", exc_info=True)
        await self.close()

    async def close(self) -> None:
        async with self._close_lock:
            _live_drivers.discard(self)
            if self._unregister_pause is not None:
                self._unregister_pause()
                self._unregister_pause = None
            conn = self._conn
            self._conn = None
            self._session_id = None
            if conn is not None:
                await conn.close()
            proc = self._proc
            pgid = self._pgid
            try:
                if proc is not None and pgid is not None:
                    try:
                        deadline = time.monotonic() + _GROUP_TERM_GRACE_SECONDS
                        _kill_process_group(pgid, signal.SIGTERM)
                        if proc.returncode is None:
                            remaining = max(0.0, deadline - time.monotonic())
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=remaining)
                            except asyncio.TimeoutError:
                                pass
                        # Also wait briefly for any grandchildren in the process group to exit cleanly on SIGTERM.
                        while _group_alive(pgid) and time.monotonic() < deadline:
                            await asyncio.sleep(0.05)
                        if _group_alive(pgid) or proc.returncode is None:
                            _kill_process_group(pgid, signal.SIGKILL)
                            if proc.returncode is None:
                                try:
                                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                                except asyncio.TimeoutError:
                                    pass
                            # Brief reap poll so child PIDs are gone when close() returns.
                            kill_deadline = time.monotonic() + 1.0
                            while _group_alive(pgid) and time.monotonic() < kill_deadline:
                                await asyncio.sleep(0.02)
                    except BaseException:
                        # Never leave a live process group behind if close() is cancelled mid-grace.
                        _kill_process_group(pgid, signal.SIGKILL)
                        raise
                    finally:
                        self._proc = None
                        self._pgid = None
                else:
                    self._proc = None
                    self._pgid = None
            finally:
                self._cleanup_ephemeral_mountpoints()

    def _cleanup_ephemeral_mountpoints(self) -> None:
        """Remove empty mountpoint stubs created by bwrap for paths that were absent before launch."""
        for path in self._ephemeral_mountpoint_files:
            try:
                if path.is_file() and not path.is_symlink() and path.stat().st_size == 0:
                    path.unlink()
            except OSError:
                pass
        self._ephemeral_mountpoint_files = []
        for path in self._ephemeral_mountpoint_dirs:
            try:
                path.rmdir()
            except OSError:
                pass
        self._ephemeral_mountpoint_dirs = []
        if self._private_tmp_dir is not None:
            shutil.rmtree(self._private_tmp_dir, ignore_errors=True)
            self._private_tmp_dir = None

    async def _on_notification(self, method: str, params: dict[str, Any] | None) -> None:
        if method == "session/update" and self._observer is not None and params is not None:
            update = params.get("update") or {}
            kind = update.get("sessionUpdate", "")
            await self._observer(kind, update)

    async def _answer_permission(self, params: dict[str, Any] | None) -> dict[str, Any]:
        """The agent's permission request, through the SAME gate.

        Exactly what Prometheus's own tool calls get (D13 as written):
        a gate ALLOW (a grant covers it, an allowlisted read, …) answers the
        agent's ``allow_once`` option DIRECTLY — no queue, audited like any
        gate-allowed call, naming the outside agent. A gate APPROVE (needs
        confirmation) goes to the owner's queue, approve-once. A DENY, no
        gate, no ``allow_once`` option offered, a queue error or an unanswered
        escalation: the rejection option, or ``cancelled`` when the agent
        offered none. Fail closed.

        Every answer is a selection of one of the agent's OWN options (the
        schema's contract) — never an invented option id, and NEVER
        ``allow_always``: a driven agent's consent is per-call.
        """
        req = types.RequestPermissionRequest.model_validate(params or {})
        options = req.options
        reject = next((o for o in options if _option_kind(o) == "reject_once"), None)

        def _refuse() -> dict[str, Any]:
            if reject is not None:
                return {"outcome": {"outcome": "selected", "optionId": _option_id(reject)}}
            return {"outcome": {"outcome": "cancelled"}}

        if _pause.current() is not None:
            return _refuse()
        if self._gate is None:
            return _refuse()
        tool_name, command = _subject_tool_and_command(req)
        try:
            decision = self._gate.evaluate(
                tool_name,
                command=command,
                is_read_only=False,          # an outside agent's ask is never assumed read-only
                origin="system",
            )
        except Exception:  # noqa: BLE001 - a gate that cannot decide refuses
            log.exception("acp driver: gate evaluation failed — refusing")
            return _refuse()
        if not decision.allowed and not decision.requires_confirmation:
            return _refuse()               # DENY tier: never proceeds
        allow = next((o for o in options if _option_kind(o) == "allow_once"), None)
        if allow is None:
            return _refuse()               # no per-call allow offered: nothing to consent to
        if decision.allowed:
            # Gate ALLOW: the same call Prometheus itself would run without a
            # prompt. The gate's evaluate() already wrote its ALLOW audit row;
            # this row names the OUTSIDE AGENT the allow answered, so the
            # record says who ran it, not just what was allowed.
            self._audit_agent_allow(tool_name, decision.reason, command)
            return {"outcome": {"outcome": "selected", "optionId": _option_id(allow)}}
        # Gate APPROVE: the owner's queue, approve-once — a driven agent's
        # consent is per-call, like a spawned worker's.
        if self._queue is None:
            return _refuse()
        from prometheus.permissions.approval_queue import ApprovalResult
        try:
            result = await self._queue.request_approval(
                tool_name,
                f"outside agent {self._agent.name!r}: {req.title}",
                grant_command=command,
                once_only=True,
            )
        except Exception:  # noqa: BLE001 - a broken queue refuses
            log.exception("acp driver: approval queue failed — refusing")
            return _refuse()
        if result != ApprovalResult.APPROVED:
            return _refuse()
        return {"outcome": {"outcome": "selected", "optionId": _option_id(allow)}}

    def _audit_agent_allow(self, tool_name: str, reason: str, command: str | None) -> None:
        """One audit row naming the outside agent a gate-ALLOW answered.

        Best-effort like every audit write: a logger that cannot write must
        not refuse a call the gate allowed. The gate's own ALLOW row (written
        by evaluate) carries the decision; this one carries the asker.
        """
        audit = getattr(self._gate, "_audit", None)
        if audit is None:
            return
        try:
            from prometheus.permissions.audit import AuditDecision
            from prometheus.permissions.modes import TrustLevel
            audit.log(
                tool_name=tool_name,
                decision=AuditDecision.ALLOW,
                trust_level=TrustLevel.AUTO,  # the gate allowed it without a person
                reason=f"outside agent {self._agent.name!r} answered allow_once: {reason}",
                tool_input=command,
                user_id=f"acp-agent:{self._agent.name}",
            )
        except Exception:  # noqa: BLE001 - audit is best-effort
            log.warning("acp driver: could not audit the agent allow", exc_info=True)


def _option_kind(option: Any) -> str:
    kind = getattr(option, "kind", None)
    return getattr(kind, "root", kind) if kind is not None else ""


def _option_id(option: Any) -> str:
    oid = getattr(option, "option_id", None)
    return getattr(oid, "root", oid) if oid is not None else ""


def _subject_tool_and_command(req: Any) -> tuple[str, str | None]:
    """The gate's (tool_name, command) for the request's subject.

    A command subject maps to ``bash`` with the command line; a tool-call
    subject maps to the tool call's title (the gate's own name matching is
    exact, so an unknown name evaluates under the gate's rules for an
    unnamed write — never assumed read-only, never auto-allowed by name).
    """
    subject = getattr(req, "subject", None)
    if subject is None:
        return (req.title or "outside_agent"), None
    root = getattr(subject, "root", subject)
    command = getattr(root, "command", None)
    if command is not None:
        return "bash", str(command)
    tool_call = getattr(root, "tool_call", None)
    if tool_call is not None:
        title = getattr(tool_call, "title", None)
        return str(title or req.title or "outside_agent"), None
    return (req.title or "outside_agent"), None
