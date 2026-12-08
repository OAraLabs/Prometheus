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

import asyncio
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+)@")
_GIT_SECRET_LINE_RE = re.compile(r"^\s*(extraheader|password|token)\s*=", re.IGNORECASE)


def _collect_hidden_targets(
    extra_private_paths: Sequence[str | Path] = (),
) -> tuple[tuple[Path, ...], tuple[Path, ...], tuple[Path, ...]]:
    from prometheus.acp.client.driver import (
        _outside_agent_hidden_targets,
        current_acp_private_paths,
        validate_private_paths,
    )

    try:
        raw_private = list(current_acp_private_paths())
    except Exception as exc:  # noqa: BLE001
        raise BlackboardConfinementRefused(f"invalid acp.private_paths in config: {exc}") from exc
    for ep in extra_private_paths:
        s = str(ep).strip()
        if s and s not in raw_private:
            raw_private.append(s)
    validated_private, err = validate_private_paths(raw_private)
    if err or validated_private is None:
        raise BlackboardConfinementRefused(f"invalid acp.private_paths: {err or 'invalid value'}")
    private_objs = tuple(Path(p) for p in validated_private)
    hidden_dirs, hidden_files = _outside_agent_hidden_targets(private_objs)
    return private_objs, hidden_dirs, hidden_files


def _symlink_hops(path: Path) -> list[Path]:
    """Return all intermediate symlink paths traversed when resolving *path*."""
    out: list[Path] = []
    cur = path
    seen: set[str] = set()
    for _ in range(16):
        s = str(cur)
        if s in seen:
            break
        seen.add(s)
        acc = Path(cur.anchor) if cur.is_absolute() else Path(".")
        jumped = False
        parts = cur.parts[1:] if cur.is_absolute() else cur.parts
        for part in parts:
            acc = acc / part
            if acc.is_symlink():
                if acc not in out:
                    out.append(acc)
                try:
                    target = os.readlink(acc)
                except OSError:
                    return out
                rest = cur.relative_to(acc)
                nxt = (acc.parent / target) if not os.path.isabs(target) else Path(target)
                cur = nxt / rest if str(rest) != "." else nxt
                jumped = True
                break
        if not jumped:
            break
    return out


def _toolchain_read_targets(
    argv: Sequence[str],
    *,
    deny_roots: Sequence[Path] = (),
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Collect minimal read-only toolchain dirs & files needed to execute *argv*.

    Never allows ``/``, ``$HOME``, ``/Users``, ``/tmp``, ``source_repo``,
    ``worktree_base_dir``, or any hidden directory.
    """
    home_res = Path.home().resolve()
    blocked_exact = {
        Path("/"),
        home_res,
        Path("/Users"),
        Path("/Volumes"),
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var/tmp"),
        Path("/private/var/tmp"),
    }
    deny_resolved: list[Path] = []
    for dr in deny_roots:
        try:
            deny_resolved.append(Path(dr).expanduser().resolve())
        except OSError:
            pass

    def _safe_dir(p: Path) -> bool:
        try:
            res = p.expanduser().resolve()
        except OSError:
            return False
        if not res.is_dir() or res in blocked_exact:
            return False
        for dr in deny_resolved:
            if res == dr or res.is_relative_to(dr) or dr.is_relative_to(res):
                return False
        return True

    read_dirs: list[Path] = []
    read_files: list[Path] = []

    def _add_dir(p: Path) -> None:
        if _safe_dir(p):
            res = p.expanduser().resolve()
            if res not in read_dirs:
                read_dirs.append(res)

    def _add_file(p: Path) -> None:
        try:
            res = p.expanduser().resolve()
        except OSError:
            return
        if not res.is_file():
            return
        for dr in deny_resolved:
            if res == dr or res.is_relative_to(dr):
                return
        if res not in read_files:
            read_files.append(res)
        for hop in _symlink_hops(p):
            if hop not in read_files:
                read_files.append(hop)

    # Include active Python prefix/base_prefix (e.g. .venv and uv-managed CPython)
    # so both venv-launched workers and acceptance commands can import stdlib/packages
    # WITHOUT exposing the enclosing repo or $HOME.
    for py_root in (sys.prefix, sys.base_prefix):
        if py_root:
            _add_dir(Path(py_root))
    for py_exe in (sys.executable,):
        if py_exe:
            for hop in _symlink_hops(Path(py_exe)):
                if hop not in read_files:
                    read_files.append(hop)

    if argv:
        exe_raw = argv[0]
        exe_found = exe_raw if os.path.isabs(exe_raw) else shutil.which(exe_raw)
        if exe_found:
            exe_p = Path(exe_found)
            _add_file(exe_p)
            # If exe lives in a dedicated toolchain bin dir (e.g. <venv>/bin/tool),
            # expose its toolchain prefix (<venv>) only if it passes _safe_dir.
            if exe_p.parent.name == "bin":
                _add_dir(exe_p.parent.parent)
                try:
                    real_exe = exe_p.resolve()
                    if real_exe.parent.name == "bin":
                        _add_dir(real_exe.parent.parent)
                except OSError:
                    pass
        # Allow any explicit script file path passed on argv (file only, never parent dir).
        for arg in argv[1:]:
            if not arg or arg.startswith("-") or "\n" in arg or len(arg) > 512:
                continue
            cand = Path(arg)
            if cand.is_absolute() and cand.exists() and cand.is_file():
                _add_file(cand)

    return tuple(read_dirs), tuple(read_files)


def _sanitize_git_config_text(raw: str) -> str:
    """Strip URL userinfo credentials and auth header lines from a git config file."""
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        if _GIT_SECRET_LINE_RE.match(line):
            continue
        cleaned_lines.append(_URL_USERINFO_RE.sub(r"\1", line))
    return "\n".join(cleaned_lines) + ("\n" if cleaned_lines else "")


def _build_sanitized_git_config_replacements(
    git_ro_files: Sequence[Path],
    scratch_dir: Path,
) -> tuple[tuple[tuple[Path, Path], ...], tuple[Path, ...]]:
    """For each pinned ``.git/config`` file, prepare a userinfo-stripped replacement.

    Returns ``(file_replacements_for_linux, hidden_config_files_for_macos)``.
    On Linux ``bwrap`` binds the sanitized read-only copy over ``.git/config``.
    On macOS Seatbelt (which has no file bind-mounts), ``.git/config`` is added
    to ``hidden_files`` so credentials in remote URLs or headers are never readable.
    """
    replacements: list[tuple[Path, Path]] = []
    hidden_on_macos: list[Path] = []
    idx = 0
    for fpath in git_ro_files:
        if fpath.name not in ("config", "config.worktree"):
            continue
        if not fpath.is_file():
            continue
        hidden_on_macos.append(fpath)
        if sys.platform != "darwin":
            try:
                raw = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            sanitized = _sanitize_git_config_text(raw)
            out_path = scratch_dir / f"git_config_sanitized_{idx}"
            idx += 1
            fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(sanitized)
            replacements.append((out_path, fpath))
    return tuple(replacements), tuple(hidden_on_macos)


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
    extra_private_paths: Sequence[str | Path] = (),
    source_repo: Path | None = None,
    worktree_base_dir: Path | None = None,
    allow_network: bool = False,
    strict_read_allowlist: bool = True,
) -> ConfinedLaunchSpec:
    """Wrap a Blackboard worker (native or acceptance) in a deny-by-default confinement floor.

    Enforces:
    - Required write floor (writable ONLY inside *worktree* + private scratch).
    - Read-only ``.git`` pins (with ``.git/config`` sanitized on Linux and hidden on macOS).
    - Deny-by-default reads (``strict_read_allowlist=True``): worker sees ONLY its own
      worktree, OS/toolchain roots, and pinned gitdir — NEVER owner checkout, sibling repos,
      sibling worktrees, ``$HOME``, or ``handoffs.restricted_paths``.
    - Network OFF by default (``allow_network=False`` -> Linux ``--unshare-net`` / macOS
      ``(deny network*)``); enabled ONLY when a mission explicitly opts in.
    """
    if not argv or not all(isinstance(a, str) and a and "\x00" not in a for a in argv):
        raise BlackboardConfinementRefused("worker argv must be a non-empty sequence of strings")

    sanitized_extra = _sanitize_extra_env(extra_env)
    _require_floor_available("blackboard worker")
    private_objs, hidden_dirs, hidden_files = _collect_hidden_targets(
        extra_private_paths=extra_private_paths,
    )

    from prometheus.acp.client.driver import _outside_agent_git_pins, _validate_cwd
    from prometheus.permissions.confinement import _path_is_relative_to

    try:
        resolved_wt = _validate_cwd(
            worktree,
            private_paths=private_objs,
            allow_rebind_under=worktree_base_dir,
        )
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
    scratch = Path(os.path.realpath(tempfile.mkdtemp(prefix="prom-bot-tmp-bbw-")))
    os.chmod(scratch, 0o700)
    try:
        file_replacements, macos_hidden_git_configs = _build_sanitized_git_config_replacements(
            git_ro_files, scratch
        )
        eff_hidden_files = list(hidden_files)
        if is_macos:
            for cfg_f in macos_hidden_git_configs:
                if cfg_f not in eff_hidden_files:
                    eff_hidden_files.append(cfg_f)

        deny_roots: list[Path] = [*hidden_dirs]
        if source_repo is not None:
            deny_roots.append(Path(source_repo))
        if worktree_base_dir is not None:
            deny_roots.append(Path(worktree_base_dir))
        extra_read_dirs, extra_read_files = (
            _toolchain_read_targets(argv, deny_roots=deny_roots)
            if strict_read_allowlist
            else ((), ())
        )

        rebind_writable: tuple[Path, ...] = (
            (resolved_wt,)
            if any(_path_is_relative_to(resolved_wt, hd) for hd in hidden_dirs)
            else ()
        )

        floor = apply_outside_agent_floor(
            argv,
            read_mode=MODE_REQUIRED,
            write_mode=WRITE_MODE_REQUIRED,
            writable=writable_tuple,
            hidden_dirs=hidden_dirs,
            hidden_files=tuple(eff_hidden_files),
            readonly_dirs=git_ro_dirs,
            readonly_files=git_ro_files,
            rebind_writable=rebind_writable,
            temp_dirs=(scratch,) if is_macos else (),
            cwd=resolved_wt,
            allow_network=allow_network,
            strict_read_allowlist=strict_read_allowlist,
            extra_readonly_read_dirs=extra_read_dirs,
            extra_readonly_read_files=extra_read_files,
            file_replacements=file_replacements,
        )
        if floor.write_floor != STATE_ACTIVE or floor.read_floor != READ_ACTIVE or not floor.argv:
            raise BlackboardConfinementRefused(
                f"blackboard worker confinement floor did not activate "
                f"(read={floor.read_floor}, write={floor.write_floor})"
            )
    except BaseException:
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
            tmpdir=str(scratch) if is_macos else "/tmp",
            extra=sanitized_extra,
            locked={
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": "/dev/null",
            },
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


def _group_alive(pgid: int) -> bool:
    """True if at least one process in *pgid* still exists (including detached grandchildren)."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _kill_pgid_sync(pgid: int, proc: subprocess.Popen[bytes] | None) -> None:
    """Terminate an entire process group (leader + grandchildren) BEFORE reaping *proc*."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except OSError:
                pass
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and _group_alive(pgid):
        if proc is not None and proc.returncode is None:
            try:
                proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(0.05)
    if _group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        kill_deadline = time.monotonic() + 1.5
        while time.monotonic() < kill_deadline and _group_alive(pgid):
            time.sleep(0.05)
    if proc is not None and proc.returncode is None:
        try:
            proc.wait(timeout=1.5)
        except (OSError, subprocess.TimeoutExpired):
            pass


class BlackboardPillarLauncher:
    """Lifecycle manager for a confined local Blackboard pillar subprocess.

    Production path (``device_store=...``):
    - Self-mints a revocable D22 ``pillar:blackboard`` credential inside ``start()``
      (never displayed, never returned, never logged).
    - Delivers the token strictly via a ``0600`` file in its own ``0700`` scratch dir
      (``PROMETHEUS_BLACKBOARD_TOKEN_FILE``) under :func:`prepare_blackboard_pillar_floor`.
    - Revokes the D22 credential in ``device_store``, kills the entire process group
      (including detached grandchildren before reaping), and zero-fills + unlinks the
      ``0600`` token file on ``close()``, ``restart()``, launch failure, daemon shutdown,
      crashed-process cleanup, and Pause Everything.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        pillar_token: str | None = None,
        device_store: Any | None = None,
        pillar_name: str = "blackboard-pillar",
        readonly_dirs: Sequence[str | Path] = (),
        extra_env: dict[str, str] | None = None,
        on_audit: Callable[[str, dict[str, Any]], None] | None = None,
        capture_output: bool | None = None,
    ) -> None:
        cmd_tuple = tuple(command)
        if not cmd_tuple or not all(isinstance(a, str) and a and "\x00" not in a for a in cmd_tuple):
            raise BlackboardConfinementRefused("pillar command must be a non-empty sequence of strings")
        if cmd_tuple[0].startswith("-"):
            raise BlackboardConfinementRefused("pillar command[0] must not start with '-'")
        if device_store is not None and pillar_token is not None:
            raise BlackboardConfinementRefused(
                "pass either device_store (self-minting) or pillar_token, not both"
            )
        if device_store is None and (pillar_token is None or not pillar_token.strip()):
            raise BlackboardConfinementRefused(
                "BlackboardPillarLauncher requires device_store (self-minting) or pillar_token"
            )
        clean_name = (pillar_name or "").strip()
        if not clean_name or len(clean_name) > 80:
            raise BlackboardConfinementRefused("pillar_name must be 1-80 characters")

        self._command = cmd_tuple
        self._pillar_token = pillar_token
        self._device_store = device_store
        self._pillar_name = clean_name
        self._readonly_dirs = tuple(readonly_dirs)
        self._extra_env = dict(extra_env) if extra_env else None
        self._on_audit = on_audit
        # Managed daemon pillars (device_store != None) default to DEVNULL so an unread
        # stdout/stderr pipe can never fill the 64 KiB OS buffer and deadlock the pillar.
        self._capture_output = (
            bool(capture_output) if capture_output is not None else (device_store is None)
        )
        self._spec: ConfinedLaunchSpec | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._pgid: int | None = None
        self._unreg_pause: Callable[[], None] | None = None
        self._minted_pillar_id: str | None = None
        self._started_at: float | None = None
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()
        self._managed_pillar_ids: set[str] = set()
        self._watcher: threading.Thread | None = None

    @property
    def spec(self) -> ConfinedLaunchSpec | None:
        return self._spec

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        return self._proc

    @property
    def pillar_id(self) -> str | None:
        with self._lock:
            return self._minted_pillar_id

    @property
    def pillar_name(self) -> str:
        return self._pillar_name

    def owns_pillar_id(self, pillar_id: str | None) -> bool:
        """True if *pillar_id* was minted by this managed launcher instance."""
        if not pillar_id:
            return False
        with self._lock:
            return pillar_id in self._managed_pillar_ids

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict[str, Any]:
        """Return safe status metadata (NEVER includes any token or token file path).

        If the pillar process exited unexpectedly, ensures cleanup/revocation has completed.
        """
        from prometheus.engine import pause as _pause

        with self._lock:
            dead_proc = self._proc if (self._proc is not None and self._proc.poll() is not None) else None
        if dead_proc is not None:
            self.close(reason="process_exited", _expected_proc=dead_proc)

        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "running": running,
                "pid": self._proc.pid if (running and self._proc is not None) else None,
                "pillar_id": self._minted_pillar_id if running else None,
                "pillar_name": self._pillar_name,
                "started_at": self._started_at if running else None,
                "paused": _pause.current() is not None,
            }

    def _emit_audit(self, event: str, detail: dict[str, Any]) -> None:
        if self._on_audit is None:
            return
        try:
            self._on_audit(event, detail)
        except Exception:  # noqa: BLE001
            log.debug("BlackboardPillarLauncher audit hook failed", exc_info=True)

    def _revoke_minted_credential(self, *, reason: str, actor: str | None = None) -> None:
        with self._lock:
            pid = self._minted_pillar_id
            self._minted_pillar_id = None
        if pid is None or self._device_store is None:
            return
        try:
            self._device_store.revoke(pid)
        except Exception:  # noqa: BLE001
            log.warning("failed to revoke Blackboard pillar credential %s", pid, exc_info=True)
        detail: dict[str, Any] = {
            "pillar_id": pid,
            "pillar_name": self._pillar_name,
            "reason": reason,
        }
        if actor:
            detail["actor_override"] = actor
        self._emit_audit("pillar_credential_revoked", detail)

    def _watch_process(self, proc: subprocess.Popen[bytes]) -> None:
        """Block on *proc.wait()* and immediately revoke + wipe + sweep grandchildren on exit."""
        try:
            proc.wait()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.close(reason="process_exited", actor="daemon:watcher", _expected_proc=proc)
        except Exception:  # noqa: BLE001
            log.debug("BlackboardPillarLauncher crash watcher cleanup failed", exc_info=True)

    def start(self) -> subprocess.Popen[bytes]:
        from prometheus.engine import pause as _pause

        if _pause.current() is not None:
            raise BlackboardConfinementRefused(
                "paused: refusing to launch Blackboard pillar while Pause Everything is active"
            )
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc
            needs_cleanup = (
                self._proc is not None
                or self._pgid is not None
                or self._spec is not None
                or self._unreg_pause is not None
                or self._minted_pillar_id is not None
            )
        if needs_cleanup:
            self.close(reason="restart_cleanup")

        token_for_launch: str
        if self._device_store is not None:
            minted = self._device_store.mint(self._pillar_name, "pillar:blackboard")
            minted_id = str(minted["id"])
            with self._lock:
                self._minted_pillar_id = minted_id
                self._managed_pillar_ids.add(minted_id)
            token_for_launch = str(minted["token"])
            self._emit_audit(
                "pillar_credential_minted",
                {
                    "pillar_id": minted_id,
                    "pillar_name": self._pillar_name,
                    "self_minted": True,
                },
            )
        else:
            assert self._pillar_token is not None
            token_for_launch = self._pillar_token

        try:
            spec = prepare_blackboard_pillar_floor(
                self._command,
                pillar_token=token_for_launch,
                readonly_dirs=self._readonly_dirs,
                extra_env=self._extra_env,
            )
        except BaseException:
            self._revoke_minted_credential(reason="launch_preflight_failed")
            raise

        with self._lock:
            self._spec = spec
        try:
            stdio_target = subprocess.PIPE if self._capture_output else subprocess.DEVNULL
            proc = subprocess.Popen(
                list(spec.argv),
                cwd=str(spec.scratch_dir),
                env=spec.env,
                stdin=subprocess.DEVNULL,
                stdout=stdio_target,
                stderr=stdio_target,
                start_new_session=True,
            )
        except BaseException:
            spec.cleanup()
            with self._lock:
                self._spec = None
            self._revoke_minted_credential(reason="spawn_failed")
            raise

        with self._lock:
            self._proc = proc
            self._pgid = proc.pid
            self._started_at = time.time()
        try:
            async def _on_pause() -> None:
                # Revoke token immediately on the event loop, then offload blocking group wait.
                self._revoke_minted_credential(reason="pause_everything", actor="pause_everything")
                await asyncio.to_thread(self.close, reason="pause_everything", actor="pause_everything")

            unreg = _pause.register_on_pause(_on_pause)
            with self._lock:
                self._unreg_pause = unreg
        except BaseException as exc:
            self.close(reason="pause_hook_failed")
            raise BlackboardConfinementRefused(
                f"failed to register Pause Everything hook for Blackboard pillar: {exc}"
            ) from exc

        # Post-spawn pause re-check (closes TOCTOU window if Pause fired during Popen).
        if _pause.current() is not None:
            self.close(reason="pause_race")
            raise BlackboardConfinementRefused(
                "paused: Pause Everything engaged while launching Blackboard pillar"
            )

        # Start immediate crash watcher so an unexpected exit revokes the D22 credential,
        # kills any detached grandchildren, and deletes pillar.token without waiting for status().
        watcher = threading.Thread(
            target=self._watch_process,
            args=(proc,),
            name=f"bb-pillar-watch-{proc.pid}",
            daemon=True,
        )
        with self._lock:
            self._watcher = watcher
        watcher.start()
        return proc

    def restart(self) -> subprocess.Popen[bytes]:
        """Stop the pillar, revoke its prior D22 token, and launch fresh with a new token."""
        self.close(reason="restart")
        return self.start()

    def close(
        self,
        *,
        reason: str = "stop",
        actor: str | None = None,
        _expected_proc: subprocess.Popen[bytes] | None = None,
    ) -> None:
        # Serialize full teardown (revoke -> kill pgid -> wipe token file) so concurrent
        # watcher + explicit close() never return before pillar.token is wiped on disk.
        with self._close_lock:
            with self._lock:
                if _expected_proc is not None and self._proc is not _expected_proc:
                    return
                unreg = self._unreg_pause
                self._unreg_pause = None
                proc = self._proc
                pgid = self._pgid
                spec = self._spec
                self._proc = None
                self._pgid = None
                self._started_at = None
                self._spec = None

            if unreg is not None:
                try:
                    unreg()
                except Exception:  # noqa: BLE001
                    pass
            # Revoke the D22 credential FIRST so any in-flight HTTP call is immediately rejected 401.
            self._revoke_minted_credential(reason=reason, actor=actor)
            if pgid is not None:
                _kill_pgid_sync(pgid, proc)
            elif proc is not None and proc.returncode is None:
                _kill_pgid_sync(proc.pid, proc)
            if proc is not None:
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
            if spec is not None:
                spec.cleanup()


__all__ = [
    "BlackboardConfinementRefused",
    "BlackboardPillarLauncher",
    "ConfinedLaunchSpec",
    "prepare_blackboard_pillar_floor",
    "prepare_blackboard_worker_floor",
]
