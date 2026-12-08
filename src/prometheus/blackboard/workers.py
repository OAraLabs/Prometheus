"""Wired Blackboard worker launchers (native confined workers + outside ACP workers).

Connects :meth:`BlackboardManager.start_run` to real isolated worktree execution
(off by default — requires ``blackboard.workers.enabled: true``):

1. **Off-by-default kill switch (B1):** Neither native nor ACP workers launch unless
   ``blackboard.workers.enabled`` is literally ``True``.
2. **Worktree isolation (`#1013`):** Every worker runs in its own managed run worktree
   checked out at ``refs/heads/bb/<mission>/<item>/<agent>`` under ``WorktreeManager``
   caps, recording the branch's ``expected_old_oid`` for CAS advance.
3. **Required write floor & read-only ``.git``:**
   - Native workers wrap their command through :func:`prepare_blackboard_worker_floor`
     (write floor REQUIRED, ``.git`` + source ``.git/config`` + ``.git/hooks`` read-only).
   - Outside ACP workers run through :class:`OutsideAgentDriver` (Linux ``bwrap`` /
     macOS F1c Seatbelt + read-only ``.git`` + ``acp.private_paths`` +
     ``handoffs.restricted_paths``) AFTER ``BlackboardManager.start_run`` verifies
     the roadmap pin, mission ``allowed_acp_agents``, and ``#1015`` folder-bound egress.
4. **Grandchild-safe stop-before-git invariant (B2):** Every worker's process group
   (leader + any detached grandchildren) is terminated and verified dead via
   ``_group_alive(pgid)`` BEFORE reaping and BEFORE any daemon-side git runs.
5. **Hardened CAS finalization (B3):** Verifies bidirectional ``validated_worktree_gitdir``,
   refuses staged gitlinks (``160000``), ``.gitmodules``, and escaping symlinks (``120000``),
   advances ``refs/heads/bb/<mission>/<item>/<agent>`` with CAS ``old_oid``, and records
   the 40-hex commit SHA.
6. **Honest daemon-run acceptance (B4 / D4):** Never stamps ``branch-green`` from a
   worker's exit code or hardcoded ``0``; after stopping the worker and verifying the
   roadmap pin, runs the pinned roadmap item's actual ``acceptance`` command inside a
   fresh confined sandbox and records its real exit code.
7. **Cancellation, escalation & Pause Everything (B5):** Stops live workers on
   ``cancel_run``, ``escalate``, shutdown, and Pause Everything; never commits or
   advances a cancelled/escalated/paused run; serializes finalize vs worktree disposal.
"""

from __future__ import annotations

import asyncio
import logging
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from prometheus.blackboard.board import BlackboardError
from prometheus.blackboard.confinement import (
    BlackboardConfinementRefused,
    ConfinedLaunchSpec,
    _group_alive,
    prepare_blackboard_worker_floor,
)
from prometheus.blackboard.manager import ActiveMissionRun, BlackboardPolicyError
from prometheus.coding.acceptance import read_roadmap_item
from prometheus.coding.worktrees import (
    WorktreeCapExceeded,
    WorktreeManager,
    validated_worktree_gitdir,
)
from prometheus.engine import pause as _pause
from prometheus.security.git_hardened import (
    HardenedGitError,
    run_hardened_git,
    validate_confined_git_repo,
)

log = logging.getLogger(__name__)

_MAX_WORKER_OUTPUT_BYTES: int = 2 * 1024 * 1024  # 2 MiB hard output cap (NB4)
_DEFAULT_WORKER_TIMEOUT_SECONDS: float = 1800.0
_DEFAULT_ACCEPTANCE_TIMEOUT_SECONDS: float = 300.0
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_WORKER_BRANCH_RE = re.compile(
    r"^bb/[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)


def blackboard_workers_enabled(config: Mapping[str, Any] | None) -> bool:
    """True iff ``blackboard.workers.enabled`` is literally ``True`` (off by default)."""
    if not isinstance(config, Mapping):
        return False
    bb = config.get("blackboard")
    if not isinstance(bb, Mapping):
        return False
    workers = bb.get("workers")
    return isinstance(workers, Mapping) and workers.get("enabled", False) is True


def _native_worker_command(config: Mapping[str, Any] | None) -> tuple[str, ...] | None:
    """Return validated ``blackboard.native_worker.command`` argv, or ``None`` if unset."""
    if not isinstance(config, Mapping):
        return None
    bb = config.get("blackboard")
    if not isinstance(bb, Mapping):
        return None
    nw = bb.get("native_worker")
    if not isinstance(nw, Mapping):
        return None
    raw = nw.get("command")
    if raw is None or raw == []:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise BlackboardConfinementRefused("blackboard.native_worker.command must be a list of strings")
    cmd = tuple(raw)
    if not cmd or not all(isinstance(a, str) and a and "\x00" not in a for a in cmd):
        raise BlackboardConfinementRefused("blackboard.native_worker.command must contain non-empty strings")
    if cmd[0].startswith("-"):
        raise BlackboardConfinementRefused("blackboard.native_worker.command[0] must not start with '-'")
    return cmd


def _native_worker_timeout(config: Mapping[str, Any] | None) -> float:
    if not isinstance(config, Mapping):
        return _DEFAULT_WORKER_TIMEOUT_SECONDS
    bb = config.get("blackboard")
    nw = bb.get("native_worker") if isinstance(bb, Mapping) else None
    raw = nw.get("timeout_seconds") if isinstance(nw, Mapping) else None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return _DEFAULT_WORKER_TIMEOUT_SECONDS


async def _read_bounded_stream(
    stream: asyncio.StreamReader | None,
    *,
    max_bytes: int = _MAX_WORKER_OUTPUT_BYTES,
) -> bytes:
    """Read *stream* to EOF while capping retained bytes to prevent OOM DoS."""
    if stream is None:
        return b""
    chunks: list[bytes] = []
    kept = 0
    truncated = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        if kept < max_bytes:
            take = chunk[: max_bytes - kept]
            chunks.append(take)
            kept += len(take)
            if len(take) < len(chunk):
                truncated = True
        else:
            truncated = True
    out = b"".join(chunks)
    if truncated:
        out += b"\n[output truncated]\n"
    return out


async def _teardown_async_process_group(
    proc: asyncio.subprocess.Process | None,
    pgid: int | None,
    *,
    grace_seconds: float = 1.0,
) -> int:
    """Guarantee an entire process group (leader + grandchildren) is dead BEFORE reaping.

    Shielded from caller cancellation internally so daemon-side git never runs while
    any worker process or detached grandchild is still alive (B2).
    """
    if proc is None and pgid is None:
        return -1
    eff_pgid = pgid if pgid is not None else (proc.pid if proc is not None else None)

    async def _do_teardown() -> int:
        if eff_pgid is not None and _group_alive(eff_pgid):
            try:
                os.killpg(eff_pgid, signal.SIGTERM)
            except OSError:
                if proc is not None and proc.returncode is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
            deadline = time.monotonic() + grace_seconds
            while time.monotonic() < deadline and _group_alive(eff_pgid):
                await asyncio.sleep(0.05)
            if _group_alive(eff_pgid):
                try:
                    os.killpg(eff_pgid, signal.SIGKILL)
                except OSError:
                    if proc is not None and proc.returncode is None:
                        try:
                            proc.kill()
                        except ProcessLookupError:
                            pass
                kill_deadline = time.monotonic() + 1.5
                while time.monotonic() < kill_deadline and _group_alive(eff_pgid):
                    await asyncio.sleep(0.05)
        if proc is not None:
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            return int(proc.returncode if proc.returncode is not None else -1)
        return 0

    task = asyncio.create_task(_do_teardown())
    was_cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            was_cancelled = True
            continue
    code = task.result()
    if was_cancelled:
        raise asyncio.CancelledError
    return code


async def _run_confined_subprocess(
    spec: ConfinedLaunchSpec,
    *,
    cwd: Path,
    stdin_text: str | None = None,
    timeout_seconds: float = _DEFAULT_ACCEPTANCE_TIMEOUT_SECONDS,
) -> tuple[int, str]:
    """Run one confined subprocess with bounded output, timeout, and grandchild-safe teardown."""
    proc = await asyncio.create_subprocess_exec(
        *spec.argv,
        cwd=str(cwd),
        env=spec.env,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    pgid = proc.pid
    output_bytes = b""
    timed_out = False
    reader_task = asyncio.create_task(_read_bounded_stream(proc.stdout))
    try:
        if stdin_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text.encode("utf-8"))
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except Exception:  # noqa: BLE001
                    pass

        try:
            # Wait for the leader process to exit (polling proc.returncode rather than
            # awaiting proc.wait(), because asyncio's proc.wait() also waits for stdout/stderr
            # pipe EOF and would hang if a detached grandchild inherits the pipe!) (B2).
            deadline = time.monotonic() + timeout_seconds
            while proc.returncode is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                await asyncio.sleep(min(0.05, remaining))
        except asyncio.TimeoutError:
            timed_out = True
    finally:
        # ALWAYS sweep the entire process group (killing any detached grandchildren even when
        # the leader already exited 0) BEFORE collecting output or running daemon-side git (B2).
        exit_code = await _teardown_async_process_group(proc, pgid)
        try:
            output_bytes = await asyncio.wait_for(reader_task, timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
            reader_task.cancel()
            try:
                await reader_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    text = output_bytes.decode("utf-8", errors="replace")
    if timed_out:
        return 124, (text + "\n[process timed out]").strip()
    return exit_code, text


def _worktree_holder_pids(worktree_path: Path) -> list[int]:
    """Return PIDs (excluding current process) holding any open file or cwd inside *worktree_path*."""
    resolved = str(worktree_path.resolve())
    lsof_bin = shutil.which("lsof") or "/usr/sbin/lsof"
    if not os.path.exists(lsof_bin):
        return []
    try:
        proc = subprocess.run(
            [lsof_bin, "-n", "-P", "-F", "p", "+D", resolved],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BlackboardError(f"failed to verify worktree has no surviving processes via lsof: {exc}") from exc
    # lsof exits 1 with empty stdout when no process holds any file under +D.
    if proc.returncode not in (0, 1):
        raise BlackboardError(
            f"lsof worktree survivor check failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    my_pid = os.getpid()
    pids: list[int] = []
    for line in proc.stdout.splitlines():
        if line.startswith("p") and line[1:].isdigit():
            pid = int(line[1:])
            if pid != my_pid and pid not in pids:
                pids.append(pid)
    return pids


def _assert_no_process_holding_worktree(worktree_path: Path) -> None:
    """On macOS (no PID namespace), verify no escaped/setsid process still holds *worktree_path*.

    If any surviving PID is detected after process-group teardown, kill those survivors
    and fail closed by raising :class:`BlackboardError` before any daemon-side git runs.
    """
    if sys.platform != "darwin":
        return
    survivors = _worktree_holder_pids(worktree_path)
    if not survivors:
        return
    for pid in survivors:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    raise BlackboardError(
        f"refusing to finalize worktree {worktree_path}: surviving process(es) {survivors} "
        "escaped process-group teardown and still held the worktree"
    )


def _inspect_staged_entries_safe(
    *,
    source_repo: Path,
    worktree_path: Path,
    wt_git_dir: Path,
) -> None:
    """Refuse staged gitlinks (160000), .gitmodules, or escaping symlinks (120000) (B3).

    Always inspects the **staged git blob** (``git cat-file blob <new_oid>``),
    NEVER ``os.readlink`` on the live worktree, eliminating index-vs-worktree TOCTOU.
    """
    diff = run_hardened_git(
        source_repo,
        "diff",
        "--cached",
        "--raw",
        "--no-abbrev",
        "-z",
        git_dir=wt_git_dir,
        work_tree=worktree_path,
    )
    if diff.returncode != 0:
        raise BlackboardError(f"failed to inspect staged worker changes: {diff.stderr.strip()}")
    tokens = diff.stdout.split("\x00")
    i = 0
    while i < len(tokens):
        meta = tokens[i]
        if not meta:
            i += 1
            continue
        if not meta.startswith(":"):
            raise BlackboardError(f"unexpected git diff --raw metadata token: {meta!r}")
        parts = meta[1:].split(" ")
        if len(parts) < 5 or i + 1 >= len(tokens):
            raise BlackboardError(f"malformed git diff --raw entry: {meta!r}")
        new_mode = parts[1]
        new_oid = parts[3]
        status = parts[4]
        path_str = tokens[i + 1]
        i += 2
        if status.startswith(("R", "C")):
            if i >= len(tokens):
                raise BlackboardError(f"truncated rename/copy path in git diff --raw entry: {meta!r}")
            path_str = tokens[i]
            i += 1
        if status == "D":
            continue
        if new_mode == "160000":
            raise BlackboardError(f"refusing staged gitlink/submodule entry: {path_str!r}")
        if Path(path_str).name.lower() == ".gitmodules" or path_str.lower() == ".gitmodules":
            raise BlackboardError("refusing staged .gitmodules file from worker")
        if new_mode == "120000":
            if not _HEX40_RE.fullmatch(new_oid):
                raise BlackboardError(f"unexpected non-40-hex staged symlink blob OID {new_oid!r} for {path_str!r}")
            blob = run_hardened_git(
                source_repo,
                "cat-file",
                "blob",
                new_oid,
                git_dir=wt_git_dir,
            )
            if blob.returncode != 0:
                raise BlackboardError(
                    f"failed to read staged symlink blob {new_oid} for {path_str!r}: {blob.stderr.strip()}"
                )
            raw_target = blob.stdout
            if not raw_target or "\x00" in raw_target:
                raise BlackboardError(f"refusing empty or NUL-containing staged symlink {path_str!r}")
            if raw_target.startswith("/") or os.path.isabs(raw_target):
                raise BlackboardError(f"refusing staged absolute symlink {path_str!r} -> {raw_target!r}")
            # Purely lexical containment check against the worktree root (immune to swapped worktree files).
            parent_rel = posixpath.dirname(path_str)
            joined = posixpath.join(parent_rel, raw_target) if parent_rel else raw_target
            normalized = posixpath.normpath(joined)
            if (
                normalized == ".."
                or normalized.startswith("../")
                or normalized.startswith("/")
            ):
                raise BlackboardError(
                    f"refusing staged symlink escaping worktree: {path_str!r} -> {raw_target!r}"
                )


def _check_no_ignored_files(
    *,
    source_repo: Path,
    worktree_path: Path,
    wt_git_dir: Path,
) -> str:
    """Inspect worktree status including ignored files; refuse if any ignored file exists."""
    st = run_hardened_git(
        source_repo,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--ignored=matching",
        "--ignore-submodules=none",
        git_dir=wt_git_dir,
        work_tree=worktree_path,
    )
    if st.returncode != 0:
        raise BlackboardError(f"failed to inspect worker worktree status: {st.stderr.strip()}")
    ignored = [line[3:] for line in st.stdout.splitlines() if line.startswith("!! ")]
    if ignored:
        sample = ", ".join(ignored[:5])
        raise BlackboardError(
            f"refusing worker output with ignored/uncommitted file(s) in worktree: {sample}"
        )
    return st.stdout


def _finalize_worktree_to_branch(
    *,
    source_repo: Path,
    worktree_path: Path,
    branch: str,
    expected_old_oid: str,
    mission_id: str,
    item_id: str,
    acting_agent: str,
) -> str:
    """Commit verified worker edits via ``run_hardened_git`` and CAS-advance *branch* (B3).

    MUST ONLY BE CALLED AFTER the worker's process group (including grandchildren) is dead.
    Returns the 40-hex ``commit_sha``.
    """
    if not _WORKER_BRANCH_RE.fullmatch(branch) or branch.endswith("/integrate"):
        raise BlackboardError(f"refusing to advance invalid worker branch: {branch!r}")
    if not branch.startswith(f"bb/{mission_id}/{item_id}/"):
        raise BlackboardError(
            f"worker branch {branch!r} does not match mission={mission_id!r} item={item_id!r}"
        )
    if not _HEX40_RE.fullmatch(expected_old_oid):
        raise BlackboardError(f"invalid expected_old_oid for CAS branch update: {expected_old_oid!r}")

    # macOS stop-before-git guarantee: verify zero escaped processes still hold the worktree.
    _assert_no_process_holding_worktree(worktree_path)

    wt_git_dir = validated_worktree_gitdir(source_repo, worktree_path)
    if wt_git_dir is None:
        raise BlackboardError(f"worker worktree failed bidirectional gitdir verification: {worktree_path}")

    branch_ref = f"refs/heads/{branch}"
    # Never advance a ref that is currently checked out as HEAD in the owner's repo
    # (update-ref would leave the owner's working tree stale).
    head_sym = run_hardened_git(source_repo, "symbolic-ref", "--quiet", "HEAD")
    if head_sym.returncode == 0 and head_sym.stdout.strip() == branch_ref:
        raise BlackboardError(
            f"refusing to advance branch {branch!r}: it is currently checked out in the owner repository"
        )

    status_out = _check_no_ignored_files(
        source_repo=source_repo,
        worktree_path=worktree_path,
        wt_git_dir=wt_git_dir,
    )
    if status_out.strip():
        add = run_hardened_git(
            source_repo,
            "-c",
            "core.attributesFile=/dev/null",
            "add",
            "-A",
            git_dir=wt_git_dir,
            work_tree=worktree_path,
        )
        if add.returncode != 0:
            raise BlackboardError(f"failed to stage worker changes: {add.stderr.strip()}")
        # Re-check after staging (in case a worker-committed .gitignore hid files from git add -A).
        _check_no_ignored_files(
            source_repo=source_repo,
            worktree_path=worktree_path,
            wt_git_dir=wt_git_dir,
        )
        _inspect_staged_entries_safe(
            source_repo=source_repo,
            worktree_path=worktree_path,
            wt_git_dir=wt_git_dir,
        )
        has_staged = run_hardened_git(
            source_repo,
            "diff",
            "--cached",
            "--quiet",
            git_dir=wt_git_dir,
            work_tree=worktree_path,
        )
        if has_staged.returncode == 1:
            commit = run_hardened_git(
                source_repo,
                "-c",
                "core.attributesFile=/dev/null",
                "-c",
                "user.name=Prometheus Blackboard Worker",
                "-c",
                "user.email=blackboard-worker@prometheus.local",
                "commit",
                "--no-verify",
                "-m",
                f"blackboard({item_id}): worker output from {acting_agent}",
                git_dir=wt_git_dir,
                work_tree=worktree_path,
            )
            if commit.returncode != 0:
                raise BlackboardError(f"failed to commit worker changes: {commit.stderr.strip()}")

    rev_head = run_hardened_git(
        source_repo,
        "rev-parse",
        "--verify",
        "HEAD",
        git_dir=wt_git_dir,
        work_tree=worktree_path,
    )
    if rev_head.returncode != 0:
        raise BlackboardError(f"failed to resolve worker HEAD: {rev_head.stderr.strip()}")
    commit_sha = rev_head.stdout.strip()
    if not _HEX40_RE.fullmatch(commit_sha):
        raise BlackboardError(f"unexpected non-40-hex commit SHA: {commit_sha!r}")

    # CAS update-ref with expected_old_oid so concurrent runs / tampering cannot clobber the branch.
    upd = run_hardened_git(source_repo, "update-ref", branch_ref, commit_sha, expected_old_oid)
    if upd.returncode != 0:
        raise BlackboardError(f"CAS update-ref failed for worker branch {branch}: {upd.stderr.strip()}")
    return commit_sha


class BlackboardWorkerService:
    """Manages confined native & outside ACP Blackboard worker runs."""

    def __init__(
        self,
        *,
        config_provider: Callable[[], Mapping[str, Any]],
        worktree_base_dir: Path | None = None,
        gate: Any | None = None,
        approval_queue: Any | None = None,
        manager_provider: Callable[[], Any | None] | None = None,
        acp_driver_factory: Callable[..., Any] | None = None,
        native_runner_factory: Callable[[ActiveMissionRun, Path, str], Awaitable[tuple[int, str]]] | None = None,
    ) -> None:
        self._config_provider = config_provider
        self._worktree_base_dir = Path(worktree_base_dir) if worktree_base_dir else None
        self._gate = gate
        self._approval_queue = approval_queue
        self._manager_provider = manager_provider
        self._acp_driver_factory = acp_driver_factory
        self._native_runner_factory = native_runner_factory
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._closers: dict[str, Callable[[], Awaitable[None]]] = {}
        self._unreg_pause: Callable[[], None] | None = None

    def _sync_pause_hook(self) -> None:
        has_active = bool(self._tasks or self._closers)
        if has_active and self._unreg_pause is None:
            self._unreg_pause = _pause.register_on_pause(self.close_all)
        elif not has_active and self._unreg_pause is not None:
            self._unreg_pause()
            self._unreg_pause = None

    def _worktree_base_for(self, source_repo: Path) -> Path:
        if self._worktree_base_dir is not None:
            return self._worktree_base_dir
        return source_repo.parent / ".prometheus-blackboard-worktrees"

    def _merged_private_paths(self, config: Mapping[str, Any]) -> tuple[str, ...] | None:
        from prometheus.acp.client.registry import current_acp_private_paths

        raw_hcfg = config.get("handoffs")
        if raw_hcfg is not None and not isinstance(raw_hcfg, Mapping):
            raise BlackboardConfinementRefused("handoffs section in config must be a mapping")
        hcfg = raw_hcfg if isinstance(raw_hcfg, Mapping) else {}
        raw_rpaths = hcfg.get("restricted_paths")
        if raw_rpaths is None or raw_rpaths == []:
            return None
        if isinstance(raw_rpaths, (str, bytes)) or not isinstance(raw_rpaths, (list, tuple)):
            raise BlackboardConfinementRefused(
                "handoffs.restricted_paths must be a list of non-empty path strings"
            )
        if not all(isinstance(p, str) and p.strip() for p in raw_rpaths):
            raise BlackboardConfinementRefused(
                "handoffs.restricted_paths entries must be non-empty path strings"
            )
        restricted = tuple(p.strip() for p in raw_rpaths)
        try:
            base_private = current_acp_private_paths()
        except ValueError as exc:
            raise BlackboardConfinementRefused(f"invalid acp.private_paths in config: {exc}") from exc
        return (*base_private, *restricted)

    def _create_worker_worktree(
        self, active: ActiveMissionRun
    ) -> tuple[Path, WorktreeManager, Path, str]:
        try:
            source_repo = validate_confined_git_repo(active.repo)
        except HardenedGitError as exc:
            raise BlackboardError(f"invalid git repository for worker run: {exc}") from exc

        branch_ref = f"refs/heads/{active.branch}"
        rev = run_hardened_git(source_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", branch_ref)
        if rev.returncode != 0:
            raise BlackboardError(f"worker branch ref not found: {active.branch!r}")
        expected_old_oid = rev.stdout.strip()
        if not _HEX40_RE.fullmatch(expected_old_oid):
            raise BlackboardError(f"unexpected branch tip OID for {active.branch!r}: {expected_old_oid!r}")

        wt_mgr = WorktreeManager(source_repo, self._worktree_base_for(source_repo))
        try:
            wt_rec = wt_mgr.create(
                kind="run",
                owner_id=active.run_id,
                name=f"bb-{active.run_id}",
                branch=None,
                start_point=expected_old_oid,
            )
        except WorktreeCapExceeded as exc:
            raise BlackboardError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise BlackboardError(f"failed to create blackboard worker worktree: {exc}") from exc
        wt_path = Path(wt_rec.path)
        active.worktree_path = str(wt_path)
        return source_repo, wt_mgr, wt_path, expected_old_oid

    async def _run_confined_branch_acceptance(
        self,
        *,
        source_repo: Path,
        commit_sha: str,
        mission_id: str,
        item_id: str,
        expected_roadmap_sha256: str,
        board_ref: str,
        allow_network: bool = False,
    ) -> tuple[int, str]:
        """Run the pinned roadmap item's actual ``acceptance`` command inside a fresh confined floor
        on a **brand-new detached checkout** of the exact committed ``commit_sha`` (B4 / Review #2 #2)."""
        if not _HEX40_RE.fullmatch(commit_sha):
            raise BlackboardError(f"refusing acceptance on non-40-hex commit SHA: {commit_sha!r}")
        item = read_roadmap_item(
            source_repo,
            mission=mission_id,
            item_id=item_id,
            board_ref=board_ref,
            expected_roadmap_sha256=expected_roadmap_sha256,
        )
        acceptance = item.get("acceptance")
        if isinstance(acceptance, dict):
            raw_cmd = acceptance.get("command")
        elif isinstance(acceptance, str):
            raw_cmd = acceptance
        else:
            raw_cmd = None
        acc_cmd = raw_cmd.strip() if isinstance(raw_cmd, str) else ""
        if not acc_cmd:
            raise BlackboardError(f"roadmap item {item_id!r} has an empty acceptance command")

        cfg = self._config_provider() or {}
        wt_base = self._worktree_base_for(source_repo)
        wt_base.mkdir(parents=True, exist_ok=True)
        clean_parent = Path(os.path.realpath(tempfile.mkdtemp(prefix="bb-acc-", dir=str(wt_base))))
        os.chmod(clean_parent, 0o700)
        clean_wt = clean_parent / "tree"

        def _checkout_clean() -> None:
            res = run_hardened_git(
                source_repo, "worktree", "add", "--detach", str(clean_wt), commit_sha
            )
            if res.returncode != 0:
                raise BlackboardError(
                    f"failed to create clean detached acceptance checkout of {commit_sha}: {res.stderr.strip()}"
                )

        def _cleanup_clean() -> None:
            try:
                run_hardened_git(source_repo, "worktree", "remove", "--force", str(clean_wt))
            except Exception:  # noqa: BLE001
                pass
            shutil.rmtree(clean_parent, ignore_errors=True)
            try:
                run_hardened_git(source_repo, "worktree", "prune")
            except Exception:  # noqa: BLE001
                pass

        await asyncio.to_thread(_checkout_clean)
        acc_spec: ConfinedLaunchSpec | None = None
        try:
            acc_spec = prepare_blackboard_worker_floor(
                ["/bin/sh", "-c", acc_cmd],
                worktree=clean_wt,
                extra_private_paths=self._merged_private_paths(cfg) or (),
                source_repo=source_repo,
                worktree_base_dir=wt_base,
                allow_network=allow_network,
                strict_read_allowlist=True,
            )
            return await _run_confined_subprocess(
                acc_spec,
                cwd=clean_wt,
                stdin_text=None,
                timeout_seconds=_DEFAULT_ACCEPTANCE_TIMEOUT_SECONDS,
            )
        finally:
            if acc_spec is not None:
                acc_spec.cleanup()
            await asyncio.to_thread(_cleanup_clean)

    async def _finalize_and_complete(
        self,
        *,
        active: ActiveMissionRun,
        source_repo: Path,
        wt_path: Path,
        expected_old_oid: str,
        finalize_lock: asyncio.Lock,
    ) -> None:
        mgr = self._manager_provider() if self._manager_provider is not None else None
        if mgr is None:
            return
        async with finalize_lock:
            # B5: Never commit/advance a cancelled, escalated, or paused run.
            if _pause.current() is not None or active.run_id not in getattr(mgr, "_active_runs", {}):
                return
            pin = await mgr._verify_pin_or_escalate(
                repo=source_repo,
                mission_id=active.mission_id,
                item_id=active.item_id,
                action="complete_run",
                actor=active.acting_agent,
            )
            if _pause.current() is not None or active.run_id not in getattr(mgr, "_active_runs", {}):
                return
            commit_sha = await asyncio.to_thread(
                _finalize_worktree_to_branch,
                source_repo=source_repo,
                worktree_path=wt_path,
                branch=active.branch,
                expected_old_oid=expected_old_oid,
                mission_id=active.mission_id,
                item_id=active.item_id,
                acting_agent=active.acting_agent,
            )
            if _pause.current() is not None or active.run_id not in getattr(mgr, "_active_runs", {}):
                return
            # B4 / D4 / Review #2 #2: Always run the pinned roadmap item's REAL acceptance command
            # in a fresh confined sandbox on a clean detached checkout of exact commit_sha.
            acc_exit, acc_output = await self._run_confined_branch_acceptance(
                source_repo=source_repo,
                commit_sha=commit_sha,
                mission_id=active.mission_id,
                item_id=active.item_id,
                expected_roadmap_sha256=pin.roadmap_sha256,
                board_ref=getattr(mgr, "_board_ref", "refs/blackboard"),
                allow_network=pin.allow_network,
            )
            if _pause.current() is not None or active.run_id not in getattr(mgr, "_active_runs", {}):
                return
            mgr.complete_run(
                run_id=active.run_id,
                tree_sha=commit_sha,
                exit_code=acc_exit,
                output=acc_output,
                source="daemon-run",
            )

    async def launch_native(self, active: ActiveMissionRun, task_md: str) -> dict[str, Any]:
        """Launch a confined native Blackboard worker in an isolated worktree (write floor + read-only ``.git``)."""
        if _pause.current() is not None:
            raise BlackboardError("paused: refusing to launch native worker while Pause Everything is active")

        cfg = self._config_provider() or {}
        # B1: hard off-by-default kill switch unless blackboard.workers.enabled is literally True.
        if not blackboard_workers_enabled(cfg):
            return {"wired": False, "status": "claim_only"}

        cmd = _native_worker_command(cfg)
        if cmd is None and self._native_runner_factory is None:
            raise BlackboardConfinementRefused(
                "blackboard.workers.enabled is true but blackboard.native_worker.command is not configured"
            )

        source_repo, wt_mgr, wt_path, expected_old_oid = await asyncio.to_thread(
            self._create_worker_worktree, active
        )
        spec: ConfinedLaunchSpec | None = None
        if cmd is not None:
            try:
                spec = prepare_blackboard_worker_floor(
                    cmd,
                    worktree=wt_path,
                    extra_env={
                        "PROMETHEUS_BLACKBOARD_MISSION": active.mission_id,
                        "PROMETHEUS_BLACKBOARD_ITEM": active.item_id,
                        "PROMETHEUS_BLACKBOARD_RUN_ID": active.run_id,
                    },
                    extra_private_paths=self._merged_private_paths(cfg) or (),
                    source_repo=source_repo,
                    worktree_base_dir=self._worktree_base_for(source_repo),
                    allow_network=active.allow_network,
                    strict_read_allowlist=True,
                )
            except BaseException:
                await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
                raise

        if _pause.current() is not None:
            if spec is not None:
                spec.cleanup()
            await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
            raise BlackboardError("paused: daemon paused before native worker started")

        finalize_lock = asyncio.Lock()
        disposed = False
        timeout_s = _native_worker_timeout(cfg)

        async def _stop_and_dispose() -> None:
            nonlocal disposed
            async with finalize_lock:
                if spec is not None:
                    spec.cleanup()
                if not disposed:
                    disposed = True
                    try:
                        await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
                    except Exception:  # noqa: BLE001
                        log.debug("native worker worktree disposal failed for %s", active.run_id, exc_info=True)

        async def _run_native() -> None:
            try:
                if self._native_runner_factory is not None:
                    worker_exit, _worker_out = await self._native_runner_factory(active, wt_path, task_md)
                else:
                    assert spec is not None
                    worker_exit, _worker_out = await _run_confined_subprocess(
                        spec,
                        cwd=wt_path,
                        stdin_text=task_md,
                        timeout_seconds=timeout_s,
                    )
                # B4: a crashing / failing worker process must fail the run, never record acceptance.
                if worker_exit != 0:
                    log.warning(
                        "blackboard native worker %s exited with non-zero code %d",
                        active.run_id,
                        worker_exit,
                    )
                    mgr = self._manager_provider() if self._manager_provider is not None else None
                    if mgr is not None and active.run_id in getattr(mgr, "_active_runs", {}):
                        mgr.cancel_run(
                            run_id=active.run_id,
                            actor="daemon:worker",
                            reason="failed",
                            notify_worker=False,
                        )
                    return

                await self._finalize_and_complete(
                    active=active,
                    source_repo=source_repo,
                    wt_path=wt_path,
                    expected_old_oid=expected_old_oid,
                    finalize_lock=finalize_lock,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("blackboard native worker %s failed: %s", active.run_id, exc)
                mgr = self._manager_provider() if self._manager_provider is not None else None
                if mgr is not None and active.run_id in getattr(mgr, "_active_runs", {}):
                    mgr.cancel_run(
                        run_id=active.run_id,
                        actor="daemon:worker",
                        reason="failed",
                        notify_worker=False,
                    )
            finally:
                await _stop_and_dispose()
                self._tasks.pop(active.run_id, None)
                self._closers.pop(active.run_id, None)
                self._sync_pause_hook()

        self._closers[active.run_id] = _stop_and_dispose
        self._tasks[active.run_id] = asyncio.create_task(
            _run_native(), name=f"bb-native-{active.run_id}"
        )
        self._sync_pause_hook()
        return {
            "wired": True,
            "worker_kind": "native",
            "worktree": str(wt_path),
            "readonly_git": True,
            "write_floor": "active",
        }

    async def launch_acp(self, active: ActiveMissionRun, task_md: str) -> dict[str, Any]:
        """Launch a confined outside ACP Blackboard worker in an isolated worktree (read-only ``.git``)."""
        if _pause.current() is not None:
            raise BlackboardError("paused: refusing to launch ACP worker while Pause Everything is active")

        cfg = self._config_provider() or {}
        # B1: hard off-by-default kill switch unless blackboard.workers.enabled is literally True.
        if not blackboard_workers_enabled(cfg):
            return {"wired": False, "status": "claim_only"}

        agent_name = active.acp_agent or ""
        from prometheus.acp.client.registry import UnknownAgent, registry_from_config, resolve

        reg = registry_from_config(cfg)
        if agent_name not in reg and self._acp_driver_factory is None:
            raise BlackboardPolicyError(
                f"acp_agent {agent_name!r} is not registered in acp.clients"
            )
        try:
            agent_spec = resolve(reg, agent_name) if agent_name in reg else None
        except UnknownAgent as exc:
            raise BlackboardPolicyError(str(exc)) from exc

        source_repo, wt_mgr, wt_path, expected_old_oid = await asyncio.to_thread(
            self._create_worker_worktree, active
        )

        try:
            if self._acp_driver_factory is not None:
                driver = self._acp_driver_factory(agent_spec or agent_name, cwd=str(wt_path))
            else:
                assert agent_spec is not None
                from prometheus.acp.client.driver import OutsideAgentDriver

                driver = OutsideAgentDriver(
                    agent_spec,
                    gate=self._gate,
                    approval_queue=self._approval_queue,
                    cwd=str(wt_path),
                    private_paths=self._merged_private_paths(cfg),
                    allow_network=active.allow_network,
                    strict_read_allowlist=True,
                    rebind_cwd_under=self._worktree_base_for(source_repo),
                )
        except Exception as exc:  # noqa: BLE001
            await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
            if isinstance(exc, BlackboardError):
                raise
            raise BlackboardConfinementRefused(f"failed to initialize ACP worker driver: {exc}") from exc

        if _pause.current() is not None:
            await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
            raise BlackboardError("paused: daemon paused before ACP worker started")

        finalize_lock = asyncio.Lock()
        close_task: asyncio.Task[Any] | None = None
        disposed = False

        async def _close_driver(*, propagate_cancel: bool = False) -> None:
            nonlocal close_task
            if close_task is None:
                close_fn = getattr(driver, "close", None)
                if not callable(close_fn):
                    return
                close_task = asyncio.create_task(close_fn(), name=f"bb-acp-close-{active.run_id}")
            was_cancelled = False
            while not close_task.done():
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    was_cancelled = True
                    continue
            try:
                close_task.result()
            except Exception:  # noqa: BLE001
                log.debug("ACP worker driver close failed for %s", active.run_id, exc_info=True)
            if was_cancelled and propagate_cancel:
                raise asyncio.CancelledError

        async def _stop_and_dispose() -> None:
            nonlocal disposed
            # Always stop the outside agent's process group BEFORE any daemon-side git runs.
            await _close_driver()
            async with finalize_lock:
                if not disposed:
                    disposed = True
                    try:
                        await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
                    except Exception:  # noqa: BLE001
                        log.debug("ACP worker worktree disposal failed for %s", active.run_id, exc_info=True)

        timeout_s = _native_worker_timeout(cfg)

        async def _run_acp() -> None:
            try:
                sid = await driver.start(session_id=f"blackboard:{active.run_id}")
                if hasattr(driver, "prompt"):
                    await asyncio.wait_for(driver.prompt(task_md), timeout=timeout_s)
                _ = sid
                # Stop the outside agent's process group COMPLETELY before any daemon-side git!
                await _close_driver(propagate_cancel=True)
                await self._finalize_and_complete(
                    active=active,
                    source_repo=source_repo,
                    wt_path=wt_path,
                    expected_old_oid=expected_old_oid,
                    finalize_lock=finalize_lock,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("blackboard ACP worker %s failed: %s", active.run_id, exc)
                mgr = self._manager_provider() if self._manager_provider is not None else None
                if mgr is not None and active.run_id in getattr(mgr, "_active_runs", {}):
                    mgr.cancel_run(
                        run_id=active.run_id,
                        actor="daemon:worker",
                        reason="failed",
                        notify_worker=False,
                    )
            finally:
                await _stop_and_dispose()
                self._tasks.pop(active.run_id, None)
                self._closers.pop(active.run_id, None)
                self._sync_pause_hook()

        self._closers[active.run_id] = _stop_and_dispose
        self._tasks[active.run_id] = asyncio.create_task(
            _run_acp(), name=f"bb-acp-{active.run_id}"
        )
        self._sync_pause_hook()
        return {
            "wired": True,
            "worker_kind": "acp",
            "acp_agent": agent_name,
            "worktree": str(wt_path),
            "readonly_git": True,
        }

    async def wait_run(self, run_id: str, *, timeout: float | None = None) -> None:
        """Await completion of an active worker task (useful for tests & callers)."""
        task = self._tasks.get(run_id)
        if task is None:
            return
        if timeout is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        else:
            await asyncio.shield(task)

    async def cancel_run(self, run_id: str) -> bool:
        """Cancel one active worker, stop its process group, and dispose its worktree."""
        task = self._tasks.pop(run_id, None)
        closer = self._closers.pop(run_id, None)
        found = task is not None or closer is not None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if closer is not None:
            try:
                await closer()
            except Exception:  # noqa: BLE001
                log.debug("worker closer failed on cancel for %s", run_id, exc_info=True)
        self._sync_pause_hook()
        return found

    async def close_all(self) -> None:
        """Stop every active Blackboard worker and dispose all worktrees (Pause / shutdown)."""
        run_ids = list(set(self._tasks.keys()) | set(self._closers.keys()))
        for rid in run_ids:
            await self.cancel_run(rid)
        self._sync_pause_hook()


__all__ = [
    "BlackboardWorkerService",
    "blackboard_workers_enabled",
]
