"""Wired Blackboard worker launchers (native confined workers + outside ACP workers).

Connects :meth:`BlackboardManager.start_run` to real isolated worktree execution:

1. **Worktree isolation (`#1013`):** Every worker runs in its own managed run worktree
   checked out at ``refs/heads/bb/<mission>/<item>/<agent>`` under ``WorktreeManager``
   caps.
2. **Required write floor & read-only ``.git``:**
   - Native workers wrap their command through :func:`prepare_blackboard_worker_floor`
     (write floor REQUIRED, ``.git`` + source ``.git/config`` + ``.git/hooks`` read-only).
   - Outside ACP workers run through :class:`OutsideAgentDriver` (which enforces the
     Linux ``bwrap`` / macOS F1c Seatbelt floor + read-only ``.git`` + ``acp.private_paths``
     + ``handoffs.restricted_paths``) AFTER ``BlackboardManager.start_run`` has verified
     the roadmap pin, mission ``allowed_acp_agents``, and ``#1015`` folder-bound egress.
3. **Stop-before-git invariant:** Every worker's process group is completely terminated
   and reaped BEFORE any daemon-side ``run_hardened_git`` command touches its worktree.
4. **Roadmap pin re-check:** Before committing worker output and recording completion,
   the daemon re-verifies the mission's pinned ``roadmap.json`` + ``mission.md`` digests.
5. **Pause Everything & shutdown:** Cancels every active worker, terminates its process
   group, disposes its worktree cleanly, and never auto-restarts on resume.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from prometheus.blackboard.board import BlackboardError
from prometheus.blackboard.confinement import (
    BlackboardConfinementRefused,
    ConfinedLaunchSpec,
    prepare_blackboard_worker_floor,
)
from prometheus.blackboard.manager import ActiveMissionRun, BlackboardPolicyError
from prometheus.coding.worktrees import WorktreeCapExceeded, WorktreeManager
from prometheus.engine import pause as _pause
from prometheus.security.git_hardened import (
    HardenedGitError,
    run_hardened_git,
    validate_confined_git_repo,
)

log = logging.getLogger(__name__)


def blackboard_workers_enabled(config: Mapping[str, Any] | None) -> bool:
    """True iff ``blackboard.workers.enabled`` is literally ``True`` (off by default)."""
    if not isinstance(config, Mapping):
        return False
    bb = config.get("blackboard")
    if not isinstance(bb, Mapping):
        return False
    workers = bb.get("workers")
    return isinstance(workers, Mapping) and workers.get("enabled") is True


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


async def _kill_async_process_group(proc: asyncio.subprocess.Process | None) -> None:
    """Terminate an entire ``start_new_session=True`` async subprocess group cleanly before reaping."""
    if proc is None or proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except ProcessLookupError:
            return
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.0)
    except asyncio.TimeoutError:
        pass
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except ProcessLookupError:
                return
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            pass


def _finalize_worktree_to_branch(
    *,
    source_repo: Path,
    worktree_path: Path,
    branch: str,
    item_id: str,
    acting_agent: str,
) -> tuple[str, str]:
    """Commit any worker edits inside *worktree_path* via ``run_hardened_git`` and advance *branch*.

    MUST ONLY BE CALLED AFTER the worker's process group has completely exited.
    Returns ``(commit_sha, tree_sha)``.
    """
    st = run_hardened_git(worktree_path, "status", "--porcelain")
    if st.returncode != 0:
        raise BlackboardError(f"failed to inspect worker worktree status: {st.stderr.strip()}")
    if st.stdout.strip():
        add = run_hardened_git(worktree_path, "add", "-A")
        if add.returncode != 0:
            raise BlackboardError(f"failed to stage worker changes: {add.stderr.strip()}")
        commit = run_hardened_git(
            worktree_path,
            "-c",
            "user.name=Prometheus Blackboard Worker",
            "-c",
            "user.email=blackboard-worker@prometheus.local",
            "commit",
            "--no-verify",
            "-m",
            f"blackboard({item_id}): worker output from {acting_agent}",
        )
        if commit.returncode != 0:
            raise BlackboardError(f"failed to commit worker changes: {commit.stderr.strip()}")

    rev_head = run_hardened_git(worktree_path, "rev-parse", "--verify", "HEAD")
    if rev_head.returncode != 0:
        raise BlackboardError(f"failed to resolve worker HEAD: {rev_head.stderr.strip()}")
    commit_sha = rev_head.stdout.strip()

    rev_tree = run_hardened_git(worktree_path, "rev-parse", "--verify", "HEAD^{tree}")
    if rev_tree.returncode != 0:
        raise BlackboardError(f"failed to resolve worker tree SHA: {rev_tree.stderr.strip()}")
    tree_sha = rev_tree.stdout.strip()

    branch_ref = f"refs/heads/{branch}"
    upd = run_hardened_git(source_repo, "update-ref", branch_ref, commit_sha)
    if upd.returncode != 0:
        raise BlackboardError(f"failed to advance worker branch {branch}: {upd.stderr.strip()}")
    return commit_sha, tree_sha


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
        hcfg = raw_hcfg if isinstance(raw_hcfg, Mapping) else {}
        raw_rpaths = hcfg.get("restricted_paths")
        restricted = (
            tuple(str(p) for p in raw_rpaths if isinstance(p, str) and p.strip())
            if isinstance(raw_rpaths, (list, tuple))
            else ()
        )
        if not restricted:
            return None
        try:
            base_private = current_acp_private_paths()
        except ValueError as exc:
            raise BlackboardConfinementRefused(f"invalid acp.private_paths in config: {exc}") from exc
        return (*base_private, *restricted)

    def _create_worker_worktree(self, active: ActiveMissionRun) -> tuple[Path, WorktreeManager, Path]:
        try:
            source_repo = validate_confined_git_repo(active.repo)
        except HardenedGitError as exc:
            raise BlackboardError(f"invalid git repository for worker run: {exc}") from exc

        wt_mgr = WorktreeManager(source_repo, self._worktree_base_for(source_repo))
        try:
            wt_rec = wt_mgr.create(
                kind="run",
                owner_id=active.run_id,
                name=f"bb-{active.run_id}",
                branch=None,
                start_point=f"refs/heads/{active.branch}",
            )
        except WorktreeCapExceeded as exc:
            raise BlackboardError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise BlackboardError(f"failed to create blackboard worker worktree: {exc}") from exc
        wt_path = Path(wt_rec.path)
        active.worktree_path = str(wt_path)
        return source_repo, wt_mgr, wt_path

    async def _finalize_and_complete(
        self,
        *,
        active: ActiveMissionRun,
        source_repo: Path,
        wt_path: Path,
        exit_code: int,
        output: str,
        source_label: str,
    ) -> None:
        mgr = self._manager_provider() if self._manager_provider is not None else None
        if mgr is None:
            return
        if _pause.current() is not None:
            return
        # Re-verify pinned roadmap before committing worker output & recording acceptance.
        await mgr._verify_pin_or_escalate(
            repo=source_repo,
            mission_id=active.mission_id,
            item_id=active.item_id,
            action="complete_run",
            actor=active.acting_agent,
        )
        _commit_sha, tree_sha = await asyncio.to_thread(
            _finalize_worktree_to_branch,
            source_repo=source_repo,
            worktree_path=wt_path,
            branch=active.branch,
            item_id=active.item_id,
            acting_agent=active.acting_agent,
        )
        if active.run_id in getattr(mgr, "_active_runs", {}):
            mgr.complete_run(
                run_id=active.run_id,
                tree_sha=tree_sha,
                exit_code=exit_code,
                output=output,
                source=source_label,
            )

    async def launch_native(self, active: ActiveMissionRun, task_md: str) -> dict[str, Any]:
        """Launch a confined native Blackboard worker in an isolated worktree (write floor + read-only ``.git``)."""
        if _pause.current() is not None:
            raise BlackboardError("paused: refusing to launch native worker while Pause Everything is active")

        cfg = self._config_provider() or {}
        cmd = _native_worker_command(cfg)
        workers_on = blackboard_workers_enabled(cfg)
        if cmd is None and self._native_runner_factory is None:
            if workers_on:
                raise BlackboardConfinementRefused(
                    "blackboard.workers.enabled is true but blackboard.native_worker.command is not configured"
                )
            return {"wired": False, "status": "claim_only"}

        source_repo, wt_mgr, wt_path = await asyncio.to_thread(self._create_worker_worktree, active)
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
                )
            except BaseException:
                await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
                raise

        if _pause.current() is not None:
            if spec is not None:
                spec.cleanup()
            await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
            raise BlackboardError("paused: daemon paused before native worker started")

        proc_box: dict[str, asyncio.subprocess.Process | None] = {"proc": None}
        disposed = False

        async def _stop_and_dispose() -> None:
            nonlocal disposed
            if proc_box["proc"] is not None:
                await _kill_async_process_group(proc_box["proc"])
                proc_box["proc"] = None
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
                    exit_code, output = await self._native_runner_factory(active, wt_path, task_md)
                else:
                    assert spec is not None
                    proc = await asyncio.create_subprocess_exec(
                        *spec.argv,
                        cwd=str(wt_path),
                        env=spec.env,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                    )
                    proc_box["proc"] = proc
                    out_bytes, _ = await proc.communicate(input=task_md.encode("utf-8"))
                    exit_code = int(proc.returncode or 0)
                    output = out_bytes.decode("utf-8", errors="replace")
                    # Guarantee process group is completely dead before daemon-side git touches worktree.
                    await _kill_async_process_group(proc)
                    proc_box["proc"] = None

                await self._finalize_and_complete(
                    active=active,
                    source_repo=source_repo,
                    wt_path=wt_path,
                    exit_code=exit_code,
                    output=output,
                    source_label="daemon-run",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("blackboard native worker %s failed: %s", active.run_id, exc)
                mgr = self._manager_provider() if self._manager_provider is not None else None
                if mgr is not None and active.run_id in getattr(mgr, "_active_runs", {}):
                    mgr.cancel_run(run_id=active.run_id, actor="daemon:worker", reason="failed")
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
        workers_on = blackboard_workers_enabled(cfg)
        agent_name = active.acp_agent or ""

        from prometheus.acp.client.registry import UnknownAgent, registry_from_config, resolve

        reg = registry_from_config(cfg)
        if agent_name not in reg and self._acp_driver_factory is None:
            if workers_on:
                raise BlackboardPolicyError(
                    f"acp_agent {agent_name!r} is not registered in acp.clients"
                )
            return {"wired": False, "status": "claim_only"}

        try:
            agent_spec = resolve(reg, agent_name) if agent_name in reg else None
        except UnknownAgent as exc:
            raise BlackboardPolicyError(str(exc)) from exc

        source_repo, wt_mgr, wt_path = await asyncio.to_thread(self._create_worker_worktree, active)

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
                )
        except Exception as exc:  # noqa: BLE001
            await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
            if isinstance(exc, BlackboardError):
                raise
            raise BlackboardConfinementRefused(f"failed to initialize ACP worker driver: {exc}") from exc

        if _pause.current() is not None:
            await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
            raise BlackboardError("paused: daemon paused before ACP worker started")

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
            if not disposed:
                disposed = True
                try:
                    await asyncio.to_thread(wt_mgr.dispose, active.run_id, disposition="run_end")
                except Exception:  # noqa: BLE001
                    log.debug("ACP worker worktree disposal failed for %s", active.run_id, exc_info=True)

        async def _run_acp() -> None:
            try:
                sid = await driver.start(session_id=f"blackboard:{active.run_id}")
                reply_text = ""
                if hasattr(driver, "prompt"):
                    res = await driver.prompt(task_md)
                    if isinstance(res, str):
                        reply_text = res
                    elif res is not None:
                        reply_text = str(getattr(res, "text", None) or getattr(res, "stop_reason", "") or "")
                _ = sid
                # Stop the outside agent's process group COMPLETELY before any daemon-side git!
                await _close_driver(propagate_cancel=True)
                await self._finalize_and_complete(
                    active=active,
                    source_repo=source_repo,
                    wt_path=wt_path,
                    exit_code=0,
                    output=reply_text,
                    source_label="agent-report",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.warning("blackboard ACP worker %s failed: %s", active.run_id, exc)
                mgr = self._manager_provider() if self._manager_provider is not None else None
                if mgr is not None and active.run_id in getattr(mgr, "_active_runs", {}):
                    mgr.cancel_run(run_id=active.run_id, actor="daemon:worker", reason="failed")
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
        if task is not None and not task.done():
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
