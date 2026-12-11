# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/tools/bash_tool.py
# License: MIT
# Modified: renamed imports (openharness → prometheus);
#           added workspace_root locking (refuses commands outside allowed dir);
#           added configurable timeout (default 30s);
#           added output truncation (default 10000 chars)

"""Shell command execution tool."""

from __future__ import annotations

import asyncio
import logging
import os
import resource
import shutil
import signal
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from prometheus.permissions import confinement as _CONFINE
from prometheus.security.env_scrub import scrubbed_env as _scrubbed_env
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 30
_DEFAULT_MAX_OUTPUT = 10_000


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _bot_bash_hidden_targets() -> tuple[tuple[Path, ...], tuple[Path, ...], tuple[Path, ...]]:
    """Collect ``(hidden_dirs, hidden_files, private_paths)`` for bot bash confinement on Linux.

    Hides ``~/.prometheus`` and all owner state roots (config, data, node,
    pairing, wiki, Brain Vault, credentials) plus configured ``acp.private_paths``.
    """
    from prometheus.acp.client.driver import _outside_agent_hidden_targets
    from prometheus.acp.client.registry import current_acp_private_paths, validate_private_paths
    from prometheus.config.paths import get_vault_root, get_wiki_root

    raw_private = list(current_acp_private_paths())
    validated, err = validate_private_paths(raw_private)
    if err is not None or validated is None:
        raise ValueError(err or "invalid acp.private_paths")
    private_objs = tuple(Path(p).expanduser().resolve() for p in validated)
    hidden_dirs, hidden_files = _outside_agent_hidden_targets(private_objs)
    extra_dirs = list(hidden_dirs)
    for getter in (get_wiki_root, get_vault_root):
        try:
            root = getter()
            if root is not None:
                resolved = Path(root).expanduser().resolve()
                if resolved not in extra_dirs:
                    extra_dirs.append(resolved)
        except Exception:
            continue
    prom_dir = (Path.home() / ".prometheus").resolve()
    if prom_dir not in extra_dirs:
        extra_dirs.append(prom_dir)
    return tuple(extra_dirs), hidden_files, private_objs


class BashToolInput(BaseModel):
    """Arguments for the bash tool."""

    command: str = Field(description="Shell command to execute")
    cwd: str | None = Field(default=None, description="Working directory override")
    timeout_seconds: int = Field(
        default=_DEFAULT_TIMEOUT, ge=1, le=600,
        description=(
            "Seconds before the command is killed. Raise it for a known-slow "
            "command rather than retrying after a timeout."
        ),
    )


class BashTool(BaseTool):
    """Execute a shell command with stdout/stderr capture.

    Optionally locked to a workspace_root: commands whose resolved cwd falls
    outside the workspace are refused before execution.
    """

    name = "bash"
    description = (
        "Run a short shell command in the local repository. For work that "
        "outlives this turn (long builds, downloads, file watches) use "
        "task_create instead of 'nohup … &' — a backgrounded Bash job is killed "
        "at the timeout and left untracked."
    )
    input_model = BashToolInput
    find_me = ("run a shell command", "execute a terminal command")
    example_call = {"command": "ls -la"}

    def __init__(
        self,
        workspace: str | Path | None = None,
        max_output: int = _DEFAULT_MAX_OUTPUT,
        max_file_bytes: int | None = None,
        max_procs: int | None = None,
        confinement: str = "off",
        confinement_profile: str = _CONFINE.PROFILE,
        write_confinement: str = _CONFINE.WRITE_MODE_AUTO,
        write_allow: Sequence[str | Path] = (),
        allow_ssh: bool = False,
    ) -> None:
        # Multi-root, mirroring SecurityGate: security.workspace_root may be
        # a list. A single root did not survive contact on a real box.
        if not workspace:
            self._workspaces: tuple[Path, ...] = ()
        elif isinstance(workspace, (str, Path)):
            self._workspaces = (Path(workspace).expanduser().resolve(),)
        else:
            self._workspaces = tuple(
                Path(w).expanduser().resolve() for w in workspace if w)
        self._workspace = self._workspaces[0] if self._workspaces else None
        self._max_output = max_output
        self._max_file_bytes = max_file_bytes
        self._max_procs = max_procs
        self._confinement = _CONFINE.normalise_mode(confinement)
        self._confinement_profile = confinement_profile
        # security.bash_allow_ssh: the read floor lets ~/.ssh through (Seatbelt); the master key stays out.
        self._allow_ssh = _CONFINE.normalise_allow_ssh(allow_ssh)
        # The write floor's boundary IS the workspace lock, one level down:
        # the lock decides where a command may start, the floor decides where
        # its writes may land. With no workspace root there is no boundary to
        # enforce, so the floor has nothing to do — the same "no roots
        # configured = no confinement" rule SecurityGate applies.
        self._write_confinement = _CONFINE.normalise_write_mode(write_confinement)
        self._write_allow = write_allow
        self._writable = (
            _CONFINE.writable_roots(self._workspaces, write_allow)
            if self._workspaces else ()
        )

    async def execute(self, arguments: BashToolInput, context: ToolExecutionContext) -> ToolResult:
        from prometheus.engine.tool_context import (
            active_bot_memory_scope,
            is_bot_run_context,
        )

        from prometheus.config.paths import held_run_shell_refusal

        held_refusal = held_run_shell_refusal()
        if held_refusal is not None:
            return ToolResult(output=f"Refused: {held_refusal}", is_error=True,
                              metadata={"write_floor": "refused", "read_floor": "refused"})

        bot_run = is_bot_run_context()
        cwd = Path(arguments.cwd).expanduser().resolve() if arguments.cwd else context.cwd.resolve()

        bot_tmp_dir: Path | None = None
        if bot_run:
            if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
                return ToolResult(
                    output=(
                        f"Refused: bash is disabled for bots on unsupported platform {sys.platform!r} "
                        "(outside-agent confinement requires Linux bwrap or macOS Seatbelt)."
                    ),
                    is_error=True,
                    metadata={"write_floor": "refused", "read_floor": "refused"},
                )
            if sys.platform == "darwin":
                from prometheus.security.env_scrub import macos_launch_env_refusal

                launch_refusal = macos_launch_env_refusal("bot bash")
                if launch_refusal is not None:
                    return ToolResult(
                        output=f"Refused: {launch_refusal}",
                        is_error=True,
                        metadata={"write_floor": "refused", "read_floor": "refused"},
                    )
            scope = active_bot_memory_scope()
            bot_ws = scope.safe_workspace_root() if scope is not None else None
            if bot_ws is None or not bot_ws.is_dir():
                return ToolResult(
                    output=(
                        "Refused: bot bash requires a validated bot workspace "
                        "for outside-agent confinement (fail-closed)."
                    ),
                    is_error=True,
                    metadata={"write_floor": "refused", "read_floor": "refused"},
                )
            if not _is_under(cwd, bot_ws):
                if not arguments.cwd:
                    cwd = bot_ws
                else:
                    return ToolResult(
                        output=(
                            f"Workspace lock violation: {cwd} is outside "
                            f"bot workspace {bot_ws}"
                        ),
                        is_error=True,
                        metadata={"write_floor": "refused", "read_floor": "refused"},
                    )
            try:
                hidden_dirs, hidden_files, private_paths = _bot_bash_hidden_targets()
            except Exception as exc:
                return ToolResult(
                    output=f"Refused: could not resolve bot bash confinement paths: {exc}",
                    is_error=True,
                    metadata={"write_floor": "refused", "read_floor": "refused"},
                )
            for priv in private_paths:
                if (
                    _CONFINE._paths_equal(bot_ws, priv)
                    or _CONFINE._path_is_relative_to(bot_ws, priv)
                    or _CONFINE._path_is_relative_to(priv, bot_ws)
                ):
                    return ToolResult(
                        output=(
                            f"Refused: bot workspace {bot_ws} overlaps private path {priv}"
                        ),
                        is_error=True,
                        metadata={"write_floor": "refused", "read_floor": "refused"},
                    )
            argv = ["/bin/bash", "-lc", arguments.command]
            is_macos = sys.platform == "darwin"
            bot_child_tmpdir: Path | None = None
            git_ro_dirs: list[Path] = []
            git_ro_files: list[Path] = []
            git_ephem_dirs: list[Path] = []
            extra_read_dirs: list[Path] = []
            try:
                if is_macos:
                    bot_tmp_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-bot-tmp-")))
                    os.chmod(bot_tmp_dir, 0o700)
                    bot_child_tmpdir = bot_tmp_dir / "prom-bot-tmp-work"
                    bot_child_tmpdir.mkdir(mode=0o700, exist_ok=True)
                from prometheus.acp.client.driver import DriverRefused, _outside_agent_git_pins
                from prometheus.security.secret_files import (
                    find_git_repo_roots_under,
                    prepare_git_config_protection,
                )

                active_git_root: Path | None = None
                discovered_git_roots: list[Path] = []
                cur = cwd
                while True:
                    if (cur / ".git").exists() or (cur / ".git").is_symlink():
                        active_git_root = cur
                        discovered_git_roots.append(cur)
                        break
                    if cur == bot_ws or cur == cur.parent or not _is_under(cur.parent, bot_ws):
                        break
                    cur = cur.parent
                for nested_repo in find_git_repo_roots_under(bot_ws):
                    if nested_repo not in discovered_git_roots:
                        discovered_git_roots.append(nested_repo)

                for repo_root in discovered_git_roots:
                    try:
                        g_dirs, g_files, g_ephem = _outside_agent_git_pins(repo_root, (bot_ws,))
                    except DriverRefused as exc:
                        return ToolResult(
                            output=f"Refused: bot bash git confinement rejected repository {repo_root}: {exc}",
                            is_error=True,
                            metadata={"write_floor": "refused", "read_floor": "refused"},
                        )
                    for d in g_dirs:
                        if d not in git_ro_dirs:
                            git_ro_dirs.append(d)
                    for f in g_files:
                        if f not in git_ro_files:
                            git_ro_files.append(f)
                    for ep in g_ephem:
                        if ep not in git_ephem_dirs:
                            git_ephem_dirs.append(ep)

                file_replacements: tuple[tuple[Path, Path], ...] = ()
                eff_hidden_files = list(hidden_files)
                git_env_overrides: dict[str, str] = {}
                has_git_configs = any(
                    f.name.lower() in ("config", "config.worktree")
                    and f.is_file()
                    and not f.is_symlink()
                    for f in git_ro_files
                )
                if has_git_configs:
                    if bot_tmp_dir is None:
                        bot_tmp_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-bot-tmp-")))
                        os.chmod(bot_tmp_dir, 0o700)
                    git_prot = prepare_git_config_protection(
                        git_ro_files,
                        bot_tmp_dir,
                        git_repo_root=active_git_root,
                    )
                    file_replacements = git_prot.linux_file_replacements
                    if is_macos:
                        for cf in git_prot.macos_hidden_files:
                            if cf not in eff_hidden_files:
                                eff_hidden_files.append(cf)
                        for rd in git_prot.macos_readonly_dirs:
                            if rd not in git_ro_dirs:
                                git_ro_dirs.append(rd)
                            if rd not in extra_read_dirs:
                                extra_read_dirs.append(rd)
                        git_env_overrides = dict(git_prot.macos_env_overrides)

                try:
                    floored = await asyncio.to_thread(
                        _CONFINE.apply_outside_agent_floor,
                        argv,
                        read_mode=_CONFINE.MODE_REQUIRED,
                        write_mode=_CONFINE.WRITE_MODE_REQUIRED,
                        writable=(bot_ws,),
                        hidden_dirs=hidden_dirs,
                        hidden_files=tuple(eff_hidden_files),
                        readonly_dirs=tuple(git_ro_dirs),
                        readonly_files=tuple(git_ro_files),
                        rebind_writable=(bot_ws,),
                        temp_dirs=(bot_child_tmpdir,) if (is_macos and bot_child_tmpdir is not None) else (),
                        cwd=cwd,
                        extra_readonly_read_dirs=tuple(extra_read_dirs),
                        file_replacements=file_replacements,
                    )
                except ValueError as exc:
                    return ToolResult(
                        output=f"Refused: bot bash confinement rejected mount configuration: {exc}",
                        is_error=True,
                        metadata={"write_floor": "refused", "read_floor": "refused"},
                    )
                if (
                    floored.read_floor != _CONFINE.READ_ACTIVE
                    or floored.write_floor != _CONFINE.STATE_ACTIVE
                    or not floored.argv
                ):
                    floor_label = "macOS Seatbelt" if is_macos else "Linux bwrap"
                    return ToolResult(
                        output=(
                            f"Refused: bot bash requires the {floor_label} outside-agent "
                            f"confinement floor (read_floor={floored.read_floor}, "
                            f"write_floor={floored.write_floor})."
                        ),
                        is_error=True,
                        metadata={"write_floor": floored.write_floor,
                                  "read_floor": floored.read_floor},
                    )
                argv = list(floored.argv)
                write_floor = floored.write_floor
                read_floor = floored.read_floor
                # Strip agent sockets in bot runs so macOS SSH_AUTH_SOCK / GPG_AGENT_INFO
                # are never exposed to confined bot shells.
                child_env = _scrubbed_env()
                child_env.pop("SSH_AUTH_SOCK", None)
                child_env.pop("GPG_AGENT_INFO", None)
                if bot_child_tmpdir is not None:
                    child_env["TMPDIR"] = str(bot_child_tmpdir)
                if git_env_overrides:
                    for gk in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE"):
                        child_env.pop(gk, None)
                    child_env.update(git_env_overrides)
                return await self._run_subprocess(
                    argv,
                    cwd=cwd,
                    env=child_env,
                    timeout_seconds=arguments.timeout_seconds,
                    write_floor=write_floor,
                    read_floor=read_floor,
                )
            finally:
                if not is_macos:
                    for ep in git_ephem_dirs:
                        try:
                            if ep.is_dir() and not any(ep.iterdir()):
                                ep.rmdir()
                        except OSError:
                            pass
                if bot_tmp_dir is not None:
                    shutil.rmtree(bot_tmp_dir, ignore_errors=True)
        else:
            # Item W: a session with a workspace of its own carries it in the
            # execution context, and for that call it REPLACES the configured
            # roots — the lock and the write floor both follow the session.
            session_roots = tuple(
                Path(r).expanduser().resolve()
                for r in (context.metadata.get("workspace_roots") or ())
            )
            workspaces = session_roots or self._workspaces
            primary = workspaces[0] if workspaces else None
            writable = (
                _CONFINE.writable_roots(workspaces, self._write_allow)
                if session_roots else self._writable
            )

            if workspaces:
                if any(_is_under(cwd, root) for root in workspaces):
                    pass
                else:
                    if not arguments.cwd:
                        # No explicit cwd requested — fall back to workspace root
                        # instead of blocking (daemon often runs from repo dir)
                        cwd = primary
                    else:
                        return ToolResult(
                            output=(
                                f"Workspace lock violation: {cwd} is outside "
                                f"allowed workspace {primary}"
                            ),
                            is_error=True,
                        )

            # start_new_session=True puts the shell in its own process group, so the
            # ENTIRE pipeline (e.g. ``find … | grep …``) can be killed as a unit. A
            # bare process.kill() only signals /bin/bash; its children get reparented
            # to init and keep running — that is how a timed-out ``find`` orphaned
            # itself and thrashed the disk for minutes after the turn moved on.
            argv = ["/bin/bash", "-lc", arguments.command]

            # The READ floor (AppArmor) and the WRITE floor (bubblewrap), below
            # the tool layer: the permission gate cannot see the paths inside a
            # command string, so this is the only place a bash call can be stopped
            # from reading a private key or writing outside the workspace. The
            # composition and its failure policy live in confinement.apply_floors,
            # shared with every other door that runs a model-written command
            # (background tasks, poll predicates, cron jobs, coding runs). The
            # read floor REFUSES when required and unavailable; the write floor
            # has three modes because bubblewrap does not exist everywhere.
            floored = _CONFINE.apply_floors(
                argv,
                read_mode=self._confinement,
                write_mode=self._write_confinement,
                writable=writable,
                cwd=cwd,
                profile=self._confinement_profile,
                allow_ssh=self._allow_ssh,
            )
            if floored.refusal is not None:
                return ToolResult(
                    output=floored.refusal,
                    is_error=True,
                    metadata={"write_floor": floored.write_floor,
                              "read_floor": floored.read_floor},
                )
            argv = list(floored.argv)
            write_floor = floored.write_floor
            # Per call, so a shell that ran WITHOUT the read floor ("auto" on a
            # host where the profile did not verify) says so where it ran.
            read_floor = floored.read_floor

        # Strip secret-shaped variables before the child inherits the daemon's
        # environment. Without this, ``env`` / ``printenv`` / ``echo
        # $PROMETHEUS_API_TOKEN`` — routine debugging moves for a model — put the
        # Bearer token, the gateway tokens and every provider key into the tool
        # result, hence into model context, the outbound reply, the durable
        # session store and the LCM history. At user origin the exfiltration
        # detector is skipped entirely, so this was one ``curl -d "$(env)"`` from
        # leaving the box. The README already claims tool sandboxes do this; only
        # the coding sandbox did. See security/env_scrub.py for what stays (PATH,
        # HOME, LANG, the PROMETHEUS_*_DIR paths, gh's keyring auth) and the
        # honest limits (it does not guard secrets ON DISK — that is the
        # denied-path floor's job).
        return await self._run_subprocess(
            argv,
            cwd=cwd,
            env=_scrubbed_env(),
            timeout_seconds=arguments.timeout_seconds,
            write_floor=write_floor,
            read_floor=read_floor,
        )

    async def _run_subprocess(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_seconds: int,
        write_floor: str,
        read_floor: str,
    ) -> ToolResult:
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            preexec_fn=self._rlimit_preexec(),
        )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError:
            await self._kill_process_group(process)
            return ToolResult(
                output=f"Command timed out after {timeout_seconds} seconds",
                is_error=True,
                metadata={"write_floor": write_floor, "read_floor": read_floor},
            )
        except asyncio.CancelledError:
            # The agent loop wraps tool.execute() in its own (longer) timeout;
            # when THAT fires it cancels us instead of raising TimeoutError here.
            # Without this handler the subprocess and its children would keep
            # running after the turn was abandoned (the original freeze: an
            # orphaned ``find`` still scanning $HOME). Kill the whole group,
            # then let the cancellation propagate.
            await self._kill_process_group(process)
            raise

        parts = []
        if stdout:
            parts.append(stdout.decode("utf-8", errors="replace").rstrip())
        if stderr:
            parts.append(stderr.decode("utf-8", errors="replace").rstrip())

        text = "\n".join(part for part in parts if part).strip()
        if not text:
            text = "(no output)"

        if len(text) > self._max_output:
            text = f"{text[:self._max_output]}\n...[truncated]..."

        return ToolResult(
            output=text,
            is_error=process.returncode != 0,
            metadata={
                "returncode": process.returncode,
                "write_floor": write_floor,
                "read_floor": read_floor,
                "refused_by": _refused_by(process.returncode, text, write_floor),
            },
        )

    def _rlimit_preexec(self):
        """Resource limits, set in the PARENT before exec.

        NOT injected as ``ulimit`` into the command string, for two reasons.
        The string is the agent's to edit. And a soft-only limit is undone by
        ``ulimit -S -f unlimited``, which succeeds — measured. Setting both
        soft and hard here means the child can only ever lower them.
        """
        limits: list[tuple[int, int]] = []
        if self._max_file_bytes:
            limits.append((resource.RLIMIT_FSIZE, int(self._max_file_bytes)))
        if self._max_procs:
            limits.append((resource.RLIMIT_NPROC, int(self._max_procs)))
        if not limits:
            return None

        def _apply() -> None:  # pragma: no cover — runs post-fork
            for which, value in limits:
                try:
                    resource.setrlimit(which, (value, value))
                except (ValueError, OSError):
                    pass  # a limit we cannot lower must not kill the call

        return _apply

    @staticmethod
    async def _kill_process_group(process: asyncio.subprocess.Process) -> None:
        """SIGKILL the shell's whole process group, then reap it.

        The shell is launched with ``start_new_session=True`` so it leads its own
        group; killing the group takes the entire pipeline (``find``, ``grep``,
        …) with it rather than leaving orphans. Best-effort and idempotent: the
        process or group may already be gone.
        """
        if process.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # Already dead, or we couldn't address the group — fall back to
            # signalling the shell directly so we don't leak it.
            try:
                process.kill()
            except ProcessLookupError:
                pass
        try:
            await process.wait()
        except Exception:  # noqa: BLE001 — reaping must never raise
            pass


def _refused_by(returncode: int | None, text: str, write_floor: str) -> str | None:
    """Which gate refused this call — ``None`` when nothing did.

    ``write_floor`` reports that the floor was IN FORCE, which is true of
    every call including the successes, so it cannot answer "was this
    refused, and by what". This can.

    ⚠ REPORTING ONLY. It is derived from the shell's own message, because a
    shell reports errno as text and there is nothing else to read. Nothing may
    ever gate on it: a control built on matching a message is the mechanism
    this whole boundary is designed not to be. Unknown stays ``None`` rather
    than guessing.
    """
    if not returncode:
        return None
    if write_floor == "active" and "Read-only file system" in text:
        return "write_floor"
    if "Permission denied" in text or "Operation not permitted" in text:
        return "posix"
    return None
