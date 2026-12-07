"""Confinement helpers for Blackboard workers (native & ACP) and the Blackboard pillar process.

Enforces two load-bearing security boundaries before Blackboard workers or the
pillar process are launched:
1. **Blackboard workers (native and outside ACP):**
   - Native Blackboard workers launch ONLY when the kernel write floor is verified
     active (fail closed if off or unavailable).
   - Every Blackboard worker gets a **read-only `.git`** (worktree `.git` pointer
     or directory + source repo `.git/config` and `.git/hooks`), reusing the exact
     `_outside_agent_git_pins` machinery from `acp/client/driver.py` across every
     writable root.
2. **Blackboard pillar subprocess (`BlackboardPillarLauncher`):**
   - Runs under the outside-agent confinement floor (Linux `bwrap` / macOS F1c
     Seatbelt + macOS launch-env secret-name enforcement).
   - **Repositories are strictly read-only** (not in `writable`), `~/.prometheus`
     and all host secret roots + `acp.private_paths` are hidden.
   - Its ONLY writable directory is its own private `0700` scratch directory
     (`prom-acp-tmp-bbp-*`), where the revocable D22 pillar token is delivered
     via a `0600` file (`pillar.token`) — never on `argv` and never in `os.environ`.
   - Stops the entire process group and wipes the token file on `close()`, restart,
     and Pause Everything.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from prometheus.blackboard.board import BlackboardError
from prometheus.permissions.confinement import (
    MODE_REQUIRED,
    READ_ACTIVE,
    STATE_ACTIVE,
    WRITE_MODE_REQUIRED,
    apply_outside_agent_floor,
    outside_agent_preflight,
)
from prometheus.security.env_scrub import macos_launch_env_refusal

log = logging.getLogger(__name__)

_FORBIDDEN_EXTRA_ENV_EXACT = frozenset({
    "TMPDIR",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "PROMETHEUS_API_TOKEN",
    "PROMETHEUS_API_TOKEN_FILE",
    "PROMETHEUS_BLACKBOARD_TOKEN",
    "PROMETHEUS_BLACKBOARD_TOKEN_FILE",
})


class BlackboardConfinementRefused(BlackboardError):
    """Raised when a Blackboard worker or pillar cannot be launched under its required floor."""


def _wipe_and_unlink(path: Path) -> None:
    """Best-effort zero-fill (without following symlinks) and unconditional unlink."""
    try:
        flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            st = os.fstat(fd)
            size = max(st.st_size, 64)
            os.write(fd, b"\x00" * size)
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _sanitize_extra_env(
    extra_env: dict[str, str] | None,
    *,
    forbidden_values: Sequence[str] = (),
) -> dict[str, str]:
    if not extra_env:
        return {}
    clean: dict[str, str] = {}
    for raw_k, raw_v in extra_env.items():
        if not isinstance(raw_k, str) or not raw_k or "\x00" in raw_k:
            raise BlackboardConfinementRefused(f"invalid environment variable name: {raw_k!r}")
        if not isinstance(raw_v, str) or "\x00" in raw_v:
            raise BlackboardConfinementRefused(f"invalid environment value for {raw_k!r}")
        upper = raw_k.upper()
        if (
            upper in _FORBIDDEN_EXTRA_ENV_EXACT
            or upper.startswith("DYLD_")
            or upper.startswith("PROMETHEUS_API_")
            or (upper.startswith("PROMETHEUS_") and "TOKEN" in upper)
        ):
            raise BlackboardConfinementRefused(
                f"refusing forbidden environment variable {raw_k!r} in confined launch"
            )
        for secret_val in forbidden_values:
            if secret_val and secret_val in raw_v:
                raise BlackboardConfinementRefused(
                    f"refusing to pass token value in environment variable {raw_k!r}"
                )
        clean[raw_k] = raw_v
    return clean


@dataclass(slots=True)
class ConfinedLaunchSpec:
    """Wrapped argv, minimal env, and cleanup hook for a confined worker or pillar."""

    argv: tuple[str, ...]
    env: dict[str, str]
    scratch_dir: Path | None
    readonly_dirs: tuple[Path, ...]
    readonly_files: tuple[Path, ...]
    token_file: Path | None = None
    _ephemeral_dirs: tuple[Path, ...] = ()

    def cleanup(self) -> None:
        if self.token_file is not None:
            _wipe_and_unlink(self.token_file)
        if self.scratch_dir is not None:
            shutil.rmtree(self.scratch_dir, ignore_errors=True)
        for ep in self._ephemeral_dirs:
            try:
                if ep.is_dir() and not any(ep.iterdir()):
                    ep.rmdir()
            except OSError:
                pass


def _minimal_env(
    *,
    tmpdir: str,
    extra: dict[str, str] | None = None,
    locked: dict[str, str] | None = None,
) -> dict[str, str]:
    from prometheus.acp.client.driver import _ENV_ALLOWLIST

    env = {k: v for k, v in os.environ.items() if k in _ENV_ALLOWLIST}
    if extra:
        env.update(extra)
    # Apply locked variables (TMPDIR, PROMETHEUS_BLACKBOARD_TOKEN_FILE) LAST so
    # extra_env can never override them.
    env["TMPDIR"] = tmpdir
    if locked:
        env.update(locked)
    return env


def _require_floor_available(context_label: str) -> None:
    if sys.platform == "darwin":
        launch_refusal = macos_launch_env_refusal(context_label)
        if launch_refusal:
            raise BlackboardConfinementRefused(launch_refusal)
    ok, detail = outside_agent_preflight()
    if not ok:
        raise BlackboardConfinementRefused(
            f"refusing to launch {context_label}: required write/read confinement floor is unavailable ({detail})"
        )


def _collect_hidden_targets() -> tuple[tuple[Path, ...], tuple[Path, ...], tuple[Path, ...]]:
    from prometheus.acp.client.driver import (
        _outside_agent_hidden_targets,
        current_acp_private_paths,
        validate_private_paths,
    )

    try:
        raw_private = list(current_acp_private_paths())
    except Exception as exc:  # noqa: BLE001
        raise BlackboardConfinementRefused(f"invalid acp.private_paths in config: {exc}") from exc
    validated_private, err = validate_private_paths(raw_private)
    if err or validated_private is None:
        raise BlackboardConfinementRefused(f"invalid acp.private_paths: {err or 'invalid value'}")
    private_objs = tuple(Path(p) for p in validated_private)
    hidden_dirs, hidden_files = _outside_agent_hidden_targets(private_objs)
    return private_objs, hidden_dirs, hidden_files


def _find_parent_git_root(path: Path) -> Path | None:
    for parent in path.parents:
        if (parent / ".git").exists():
            return parent
    return None


def prepare_blackboard_worker_floor(
    argv: Sequence[str],
    *,
    worktree: str | Path,
    extra_writable: Sequence[Path] = (),
    extra_env: dict[str, str] | None = None,
) -> ConfinedLaunchSpec:
    """Wrap a Blackboard worker (native or ACP) in the write floor with read-only ``.git``.

    Fails closed (:class:`BlackboardConfinementRefused`) if the write floor is
    unavailable, if macOS launch-env secrets are present, if ``worktree`` is not
    a git repository/worktree root, or if ``.git`` is a symlink / malformed pointer.
    """
    if not argv or not all(isinstance(a, str) and a and "\x00" not in a for a in argv):
        raise BlackboardConfinementRefused("worker argv must be a non-empty sequence of strings")

    sanitized_extra = _sanitize_extra_env(extra_env)
    _require_floor_available("blackboard worker")
    private_objs, hidden_dirs, hidden_files = _collect_hidden_targets()

    from prometheus.acp.client.driver import _outside_agent_git_pins, _validate_cwd

    try:
        resolved_wt = _validate_cwd(worktree, private_paths=private_objs)
    except Exception as exc:  # noqa: BLE001
        raise BlackboardConfinementRefused(str(exc)) from exc

    if not (resolved_wt / ".git").exists():
        raise BlackboardConfinementRefused(
            f"blackboard worker worktree must be a git repository or worktree root with .git: {resolved_wt}"
        )

    writable_paths: list[Path] = [resolved_wt]
    for ew in extra_writable:
        try:
            resolved_ew = _validate_cwd(ew, private_paths=private_objs)
        except Exception as exc:  # noqa: BLE001
            raise BlackboardConfinementRefused(f"invalid extra_writable path {ew!r}: {exc}") from exc
        if not (resolved_ew / ".git").exists():
            parent_git = _find_parent_git_root(resolved_ew)
            if parent_git is not None and parent_git not in writable_paths:
                raise BlackboardConfinementRefused(
                    f"extra_writable {resolved_ew} is a subdirectory of git repo {parent_git}; "
                    "refusing to expose a nested path without pinning its git root"
                )
        if resolved_ew not in writable_paths:
            writable_paths.append(resolved_ew)

    # Pin <root>/.git AND source repo .git/config + .git/hooks read-only for EVERY
    # writable root that contains a .git entry (all workers).
    ro_dirs_merged: list[Path] = []
    ro_files_merged: list[Path] = []
    ephemeral_merged: list[Path] = []
    writable_tuple = tuple(writable_paths)
    try:
        for wpath in writable_paths:
            if not (wpath / ".git").exists():
                continue
            g_dirs, g_files, g_ephem = _outside_agent_git_pins(wpath, writable=writable_tuple)
            for d in g_dirs:
                if d not in ro_dirs_merged:
                    ro_dirs_merged.append(d)
            for f in g_files:
                if f not in ro_files_merged:
                    ro_files_merged.append(f)
            for ep in g_ephem:
                if ep not in ephemeral_merged:
                    ephemeral_merged.append(ep)
    except Exception as exc:  # noqa: BLE001 - wrap DriverRefused cleanly
        for ep in ephemeral_merged:
            try:
                if ep.is_dir() and not any(ep.iterdir()):
                    ep.rmdir()
            except OSError:
                pass
        raise BlackboardConfinementRefused(str(exc)) from exc

    git_ro_dirs = tuple(ro_dirs_merged)
    git_ro_files = tuple(ro_files_merged)

    is_macos = sys.platform == "darwin"
    scratch: Path | None = None
    if is_macos:
        scratch = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-bot-tmp-bbw-")))
        os.chmod(scratch, 0o700)
    try:
        floor = apply_outside_agent_floor(
            argv,
            read_mode=MODE_REQUIRED,
            write_mode=WRITE_MODE_REQUIRED,
            writable=writable_tuple,
            hidden_dirs=hidden_dirs,
            hidden_files=hidden_files,
            readonly_dirs=git_ro_dirs,
            readonly_files=git_ro_files,
            temp_dirs=(scratch,) if scratch is not None else (),
            cwd=resolved_wt,
        )
        if floor.write_floor != STATE_ACTIVE or floor.read_floor != READ_ACTIVE or not floor.argv:
            raise BlackboardConfinementRefused(
                f"blackboard worker confinement floor did not activate "
                f"(read={floor.read_floor}, write={floor.write_floor})"
            )
    except BaseException:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        for ep in ephemeral_merged:
            try:
                if ep.is_dir() and not any(ep.iterdir()):
                    ep.rmdir()
            except OSError:
                pass
        raise

    return ConfinedLaunchSpec(
        argv=floor.argv,
        env=_minimal_env(
            tmpdir=str(scratch) if scratch is not None else "/tmp",
            extra=sanitized_extra,
        ),
        scratch_dir=scratch,
        readonly_dirs=git_ro_dirs,
        readonly_files=git_ro_files,
        _ephemeral_dirs=tuple(ephemeral_merged) if not is_macos else (),
    )


def prepare_blackboard_pillar_floor(
    argv: Sequence[str],
    *,
    pillar_token: str,
    readonly_dirs: Sequence[str | Path] = (),
    extra_env: dict[str, str] | None = None,
) -> ConfinedLaunchSpec:
    """Wrap the Blackboard pillar subprocess in the outside-agent floor (repos read-only,
    ``~/.prometheus`` hidden, D22 token delivered via a ``0600`` file in its own scratch dir).

    NEVER passes the token on ``argv`` or in ``os.environ``.
    """
    if not argv or not all(isinstance(a, str) and a and "\x00" not in a for a in argv):
        raise BlackboardConfinementRefused("pillar argv must be a non-empty sequence of strings")
    clean_token = (pillar_token or "").strip()
    if not clean_token or "\n" in clean_token or "\r" in clean_token or "\x00" in clean_token:
        raise BlackboardConfinementRefused("a valid single-line D22 pillar_token is required")
    if any(clean_token in arg for arg in argv):
        raise BlackboardConfinementRefused(
            "refusing to pass pillar token on argv; use PROMETHEUS_BLACKBOARD_TOKEN_FILE"
        )
    sanitized_extra = _sanitize_extra_env(extra_env, forbidden_values=(clean_token,))

    _require_floor_available("blackboard pillar")
    private_objs, hidden_dirs, hidden_files = _collect_hidden_targets()

    from prometheus.acp.client.driver import _validate_cwd

    ro_dir_list: list[Path] = []
    for raw_ro in readonly_dirs:
        try:
            resolved_ro = _validate_cwd(raw_ro, private_paths=private_objs)
        except Exception as exc:  # noqa: BLE001
            raise BlackboardConfinementRefused(f"invalid readonly_dir {raw_ro!r}: {exc}") from exc
        if resolved_ro not in ro_dir_list:
            ro_dir_list.append(resolved_ro)
    ro_dirs_tuple = tuple(ro_dir_list)

    scratch = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-acp-tmp-bbp-")))
    os.chmod(scratch, 0o700)
    token_file = scratch / "pillar.token"
    try:
        fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(clean_token + "\n")

        # ONLY scratch is writable: every git repo on disk is strictly READ-ONLY,
        # and ~/.prometheus + all secret roots are hidden.
        floor = apply_outside_agent_floor(
            argv,
            read_mode=MODE_REQUIRED,
            write_mode=WRITE_MODE_REQUIRED,
            writable=(scratch,),
            hidden_dirs=hidden_dirs,
            hidden_files=hidden_files,
            readonly_dirs=ro_dirs_tuple,
            readonly_files=(token_file,),
            temp_dirs=(scratch,) if sys.platform == "darwin" else (),
            cwd=scratch,
        )
        if floor.write_floor != STATE_ACTIVE or floor.read_floor != READ_ACTIVE or not floor.argv:
            raise BlackboardConfinementRefused(
                f"blackboard pillar confinement floor did not activate "
                f"(read={floor.read_floor}, write={floor.write_floor})"
            )
    except BaseException:
        _wipe_and_unlink(token_file)
        shutil.rmtree(scratch, ignore_errors=True)
        raise

    # Never place the token value in env or argv; pass only the 0600 file path
    # as a locked env var AFTER merging extra_env.
    return ConfinedLaunchSpec(
        argv=floor.argv,
        env=_minimal_env(
            tmpdir=str(scratch),
            extra=sanitized_extra,
            locked={"PROMETHEUS_BLACKBOARD_TOKEN_FILE": str(token_file)},
        ),
        scratch_dir=scratch,
        readonly_dirs=ro_dirs_tuple,
        readonly_files=(token_file,),
        token_file=token_file,
    )


class BlackboardPillarLauncher:
    """Lifecycle manager for a confined local Blackboard pillar subprocess.

    Launches via :func:`prepare_blackboard_pillar_floor`, registers with
    ``prometheus.engine.pause.register_on_pause``, and terminates the entire
    process group + wipes the ``0600`` token file on ``close()``, restart, or Pause.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        pillar_token: str,
        readonly_dirs: Sequence[str | Path] = (),
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self._command = tuple(command)
        self._pillar_token = pillar_token
        self._readonly_dirs = tuple(readonly_dirs)
        self._extra_env = dict(extra_env) if extra_env else None
        self._spec: ConfinedLaunchSpec | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._unreg_pause: Callable[[], None] | None = None

    @property
    def spec(self) -> ConfinedLaunchSpec | None:
        return self._spec

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        return self._proc

    def start(self) -> subprocess.Popen[bytes]:
        from prometheus.engine import pause as _pause

        if _pause.current() is not None:
            raise BlackboardConfinementRefused(
                "paused: refusing to launch Blackboard pillar while Pause Everything is active"
            )
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        # Clean up any exited prior run's pipes, pause callback, 0600 token file, and scratch dir
        # before creating a new ConfinedLaunchSpec (prevents restart leaks).
        if self._proc is not None or self._spec is not None or self._unreg_pause is not None:
            self.close()

        spec = prepare_blackboard_pillar_floor(
            self._command,
            pillar_token=self._pillar_token,
            readonly_dirs=self._readonly_dirs,
            extra_env=self._extra_env,
        )
        self._spec = spec
        try:
            proc = subprocess.Popen(
                list(spec.argv),
                cwd=str(spec.scratch_dir),
                env=spec.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except BaseException:
            spec.cleanup()
            self._spec = None
            raise

        self._proc = proc
        try:
            async def _on_pause() -> None:
                self.close()

            self._unreg_pause = _pause.register_on_pause(_on_pause)
        except Exception:  # noqa: BLE001
            log.warning("failed to register BlackboardPillarLauncher pause hook", exc_info=True)
        return proc

    def close(self) -> None:
        if self._unreg_pause is not None:
            self._unreg_pause()
            self._unreg_pause = None
        proc = self._proc
        self._proc = None
        if proc is not None:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if proc.returncode is None:
                # proc was launched with start_new_session=True, so pgid == proc.pid.
                # Signal the process group BEFORE reaping so surviving grandchildren
                # are also terminated without any PID-reuse race.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    if proc.returncode is None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                if proc.returncode is None:
                    try:
                        proc.wait(timeout=1.5)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
        spec = self._spec
        self._spec = None
        if spec is not None:
            spec.cleanup()


__all__ = [
    "BlackboardConfinementRefused",
    "BlackboardPillarLauncher",
    "ConfinedLaunchSpec",
    "prepare_blackboard_pillar_floor",
    "prepare_blackboard_worker_floor",
]
