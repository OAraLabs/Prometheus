"""Open Blackboard manager backing ``/api/blackboard/*`` (`blackboard/0` §8, D18, D22).

Enforces every open-side boundary in code:
- **D3:** off by default (``blackboard.routes.enabled: false``).
- **D4:** open code validates repositories, composes task MDs from the roadmap, enforces
  dependency green-AND-landed checks, runs ``bb_merge`` accept-before-advance, computes
  the overlay, and checks Pause Everything. The pillar only advises through D22 routes.
- **D22:** ``start_run()`` accepts a roadmap ``item_id`` ONLY — never free-form task text.
  Every action writes an audit row naming the acting pillar or owner.
- **B9:** outside workers run strictly through Prometheus's confined ``acp.clients`` driver
  (F1/F1c) with branch-local acceptance recorded as ``source="agent-report"``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.blackboard.board import (
    _DEFAULT_BOARD_REF,
    BlackboardError,
    amend_roadmap,
    append_interpretation,
    compute_overlay,
    init_mission,
    record_branch_acceptance,
)
from prometheus.blackboard.task_composer import TaskSpecLockedError, write_task_md
from prometheus.coding.acceptance import (
    AcceptanceError,
    run_hardened_git,
    validate_confined_git_repo,
    validate_item_id,
    validate_mission_id,
)
from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin.bb_merge import BbMergeInput, BbMergeTool, MergeIntent

log = logging.getLogger(__name__)

_AGENT_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
_MAX_ESCALATIONS_PER_MISSION = 200
_MAX_REASON_CHARS = 1000


def blackboard_routes_enabled(config: Any) -> bool:
    """Literal-true-only gate for ``blackboard.routes.enabled`` (ships ``false``)."""
    section = (config or {}).get("blackboard") if isinstance(config, dict) else None
    if not isinstance(section, dict):
        return False
    routes = section.get("routes")
    if not isinstance(routes, dict):
        return False
    return routes.get("enabled", False) is True


def _validate_agent_slug(raw: str) -> str:
    """Strictly validate an outside-agent name/slug (B3 — safe in git refs, no silent fallback)."""
    slug = (raw or "").strip().lower()
    if (
        not slug
        or not _AGENT_SLUG_RE.fullmatch(slug)
        or ".." in slug
        or slug.endswith((".lock", "."))
    ):
        raise BlackboardError(f"invalid acp_agent identifier: {raw!r}")
    return slug


@dataclass(slots=True)
class ActiveMissionRun:
    run_id: str
    mission_id: str
    item_id: str
    repo: str
    branch: str
    worker_kind: str  # "native" | "acp"
    acting_agent: str
    delegated_by: str
    task_md_path: str
    started_at: float = field(default_factory=time.time)
    worktree_path: str | None = None
    acp_agent: str | None = None
    status: str = "running"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mission_id": self.mission_id,
            "item_id": self.item_id,
            "repo": self.repo,
            "branch": self.branch,
            "worker_kind": self.worker_kind,
            "acting_agent": self.acting_agent,
            "delegated_by": self.delegated_by,
            "task_md_path": self.task_md_path,
            "started_at": self.started_at,
            "worktree_path": self.worktree_path,
            "acp_agent": self.acp_agent,
            "status": self.status,
        }


#: Callback signature for launching a native coding run given the composed task MD.
NativeRunLauncher = Callable[[ActiveMissionRun, str], Awaitable[dict[str, Any] | None]]
#: Callback signature for launching a B9 confined ACP outside worker.
AcpRunLauncher = Callable[[ActiveMissionRun, str], Awaitable[dict[str, Any] | None]]


class BlackboardManager:
    """Daemon-side state and boundary enforcement for ``/api/blackboard/*``."""

    def __init__(
        self,
        *,
        config_provider: Callable[[], dict[str, Any]],
        audit_path: Path,
        run_event_emitter: Any | None = None,
        pause_checker: Callable[[], bool] | None = None,
        native_launcher: NativeRunLauncher | None = None,
        acp_launcher: AcpRunLauncher | None = None,
        board_ref: str = _DEFAULT_BOARD_REF,
    ) -> None:
        self._config_provider = config_provider
        self._audit_path = Path(audit_path)
        self._emitter = run_event_emitter
        self._pause_checker = pause_checker
        self._native_launcher = native_launcher
        self._acp_launcher = acp_launcher
        self._board_ref = board_ref

        self._active_runs: dict[str, ActiveMissionRun] = {}
        self._steering: dict[tuple[str, str], list[str]] = {}
        self._amended_items: dict[str, set[str]] = {}
        self._escalations: dict[str, list[dict[str, Any]]] = {}
        self._unregister_pause: Callable[[], None] | None = None
        try:
            from prometheus.engine import pause as _pause

            async def _on_pause() -> None:
                self.pause_all()

            self._unregister_pause = _pause.register_on_pause(_on_pause)
        except Exception:  # noqa: BLE001 - best-effort hook registration
            log.warning("failed to register BlackboardManager pause callback", exc_info=True)

    def close(self) -> None:
        if self._unregister_pause is not None:
            self._unregister_pause()
            self._unregister_pause = None

    def _is_paused(self) -> bool:
        if self._pause_checker is not None:
            try:
                return bool(self._pause_checker())
            except Exception:  # noqa: BLE001 - fail closed on pause check error
                return True
        try:
            from prometheus.engine import pause as _pause

            return _pause.current() is not None
        except Exception:  # noqa: BLE001 - fail closed if pause state cannot be checked
            return True

    def _check_repo_allowed(self, repo_input: str | Path) -> Path:
        raw_str = str(repo_input or "").strip()
        if not raw_str:
            raise BlackboardError("repo path is required")
        expanded = Path(raw_str).expanduser()
        if expanded.is_symlink():
            raise BlackboardError(f"repository path must not be a symlink: {raw_str!r}")
        cfg = self._config_provider() or {}
        sec_cfg = cfg.get("security") if isinstance(cfg, dict) else None
        from prometheus.context.workspace import validate_workspace_path

        resolved, ws_err = validate_workspace_path(
            raw_str, sec_cfg if isinstance(sec_cfg, dict) else None
        )
        if ws_err is not None or resolved is None:
            raise BlackboardError(f"repository refused: {ws_err or 'invalid workspace path'}")
        bb_cfg = cfg.get("blackboard") if isinstance(cfg, dict) else None
        raw_roots = bb_cfg.get("allowed_repos") if isinstance(bb_cfg, dict) else None
        if isinstance(raw_roots, (list, tuple)) and raw_roots:
            resolved_roots = [Path(str(r)).expanduser().resolve() for r in raw_roots if str(r).strip()]
            if not any(resolved == root or resolved.is_relative_to(root) for root in resolved_roots):
                raise BlackboardError(
                    f"repository {resolved} is outside configured blackboard.allowed_repos"
                )
        try:
            return validate_confined_git_repo(resolved)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

    def _audit(self, action: str, *, actor: str, mission_id: str, detail: dict[str, Any]) -> None:
        row = {
            "ts": time.time(),
            "action": action,
            "actor": actor,
            "mission_id": mission_id,
            **detail,
        }
        try:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        except OSError:
            log.warning("failed to write blackboard audit row", exc_info=True)

    def _live_runs_for_mission(self, mission_id: str) -> list[dict[str, Any]]:
        return [
            r.to_dict()
            for r in self._active_runs.values()
            if r.mission_id == mission_id and r.status == "running"
        ]

    def _active_item_ids_for_mission(self, mission_id: str) -> set[str]:
        return {
            r.item_id
            for r in self._active_runs.values()
            if r.mission_id == mission_id and r.status == "running"
        }

    def create_mission(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        mission_md: str,
        roadmap_md: str,
        base_ref: str = "HEAD",
        actor: str = "owner",
    ) -> dict[str, Any]:
        clean_repo = self._check_repo_allowed(repo)
        res = init_mission(
            clean_repo,
            mission_id=mission_id,
            mission_md=mission_md,
            roadmap_md=roadmap_md,
            base_ref=base_ref,
            board_ref=self._board_ref,
        )
        self._audit(
            "mission_init",
            actor=actor,
            mission_id=res["mission_id"],
            detail={"repo": str(clean_repo), "items_count": res["items_count"]},
        )
        return res

    async def amend_mission_roadmap(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        new_roadmap_md: str,
        actor: str = "owner",
    ) -> dict[str, Any]:
        clean_repo = self._check_repo_allowed(repo)
        res = amend_roadmap(
            clean_repo,
            mission_id=mission_id,
            new_roadmap_md=new_roadmap_md,
            amended_by=actor,
            board_ref=self._board_ref,
        )
        touched = set(res["added_items"]) | set(res["changed_items"])
        self._amended_items.setdefault(res["mission_id"], set()).update(touched)
        self._audit(
            "mission_amended",
            actor=actor,
            mission_id=res["mission_id"],
            detail={"diff_ref": res["diff_ref"], "changed": res["changed_items"]},
        )
        if self._emitter is not None and hasattr(self._emitter, "mission_amended"):
            await self._emitter.mission_amended(
                mission=res["mission_id"],
                diff_ref=res["diff_ref"],
                amended_by=actor,
            )
        return res

    def get_board(self, *, repo: str | Path, mission_id: str) -> dict[str, Any]:
        clean_repo = self._check_repo_allowed(repo)
        try:
            clean_mission = validate_mission_id(mission_id)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc
        escalated_ids = {
            str(e.get("item_id"))
            for e in self._escalations.get(clean_mission, [])
            if e.get("open", True) and e.get("item_id")
        }
        overlay = compute_overlay(
            clean_repo,
            mission_id=clean_mission,
            live_runs=self._live_runs_for_mission(clean_mission),
            amended_items=self._amended_items.get(clean_mission, ()),
            escalated_items=escalated_ids,
            board_ref=self._board_ref,
        )
        overlay["paused"] = self._is_paused()
        overlay["escalations"] = [
            dict(e) for e in self._escalations.get(clean_mission, []) if e.get("open", True)
        ]
        return overlay

    def queue_steering(
        self,
        *,
        mission_id: str,
        item_id: str,
        directive: str,
        actor: str = "owner",
    ) -> dict[str, Any]:
        try:
            clean_mission = validate_mission_id(mission_id)
            clean_item = validate_item_id(item_id)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc
        text = (directive or "").strip()
        if not text:
            raise BlackboardError("steering directive must be non-empty")
        self._steering.setdefault((clean_mission, clean_item), []).append(text)
        self._audit(
            "steering_queued",
            actor=actor,
            mission_id=clean_mission,
            detail={"item_id": clean_item},
        )
        return {
            "mission_id": clean_mission,
            "item_id": clean_item,
            "queued_count": len(self._steering[(clean_mission, clean_item)]),
        }

    async def start_run(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        item_id: str,
        actor: str,
        worker_kind: str = "native",
        acp_agent: str | None = None,
    ) -> dict[str, Any]:
        """Start a worker run for a roadmap ``item_id`` ONLY (D22 — never free-form prompt text)."""
        if self._is_paused():
            raise BlackboardError("paused: cannot start Blackboard runs while Pause Everything is active")

        clean_repo = self._check_repo_allowed(repo)
        try:
            clean_mission = validate_mission_id(mission_id)
            clean_item = validate_item_id(item_id)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

        if worker_kind not in ("native", "acp"):
            raise BlackboardError(f"unsupported worker_kind {worker_kind!r} (expected 'native' or 'acp')")
        validated_acp_agent: str | None = None
        if worker_kind == "acp":
            if not acp_agent or not acp_agent.strip():
                raise BlackboardError("acp_agent is required when worker_kind='acp'")
            agent_slug = _validate_agent_slug(acp_agent)
            validated_acp_agent = agent_slug
            acting_agent = f"acp:{agent_slug}"
        else:
            if acp_agent is not None and str(acp_agent).strip():
                raise BlackboardError("acp_agent is only allowed when worker_kind='acp'")
            agent_slug = "prometheus"
            acting_agent = "prometheus:coder"

        # Verify item exists & dependencies are merged (green AND landed).
        overlay = self.get_board(repo=clean_repo, mission_id=clean_mission)
        item_row = next((it for it in overlay["items"] if it["id"] == clean_item), None)
        if item_row is None:
            raise BlackboardError(f"item {clean_item!r} not found on mission {clean_mission!r}")
        if item_row["status"] == "merged":
            raise BlackboardError(f"item {clean_item!r} is already merged")
        if item_row["missing_dependencies"]:
            raise BlackboardError(
                f"item {clean_item!r} blocked on unmet dependencies: "
                f"{', '.join(item_row['missing_dependencies'])}"
            )

        active_ids = self._active_item_ids_for_mission(clean_mission)
        if clean_item in active_ids:
            raise TaskSpecLockedError(f"item {clean_item!r} already has an active run")

        steers = tuple(self._steering.pop((clean_mission, clean_item), ()))
        task_path, task_md = write_task_md(
            clean_repo,
            mission_id=clean_mission,
            item_id=clean_item,
            live_runs=self._live_runs_for_mission(clean_mission),
            active_item_ids=active_ids,
            steering_directives=steers,
            board_ref=self._board_ref,
        )

        # Create/reset worker branch at the current integration branch tip (§5).
        branch = f"bb/{clean_mission}/{clean_item}/{agent_slug}"
        integrate_ref = f"refs/heads/bb/{clean_mission}/integrate"
        try:
            int_tip = run_hardened_git(
                clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", integrate_ref
            )
            if int_tip.returncode != 0:
                raise BlackboardError(f"integration branch not found: bb/{clean_mission}/integrate")
            branch_ref = f"refs/heads/{branch}"
            existing_b = run_hardened_git(
                clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", branch_ref
            )
            if existing_b.returncode != 0:
                upd = run_hardened_git(
                    clean_repo, "update-ref", branch_ref, int_tip.stdout.strip(), "0" * 40
                )
                if upd.returncode != 0:
                    raise BlackboardError(
                        f"failed to create worker branch {branch}: {upd.stderr.strip()}"
                    )
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

        run_id = uuid.uuid4().hex[:10]
        active = ActiveMissionRun(
            run_id=run_id,
            mission_id=clean_mission,
            item_id=clean_item,
            repo=str(clean_repo),
            branch=branch,
            worker_kind=worker_kind,
            acting_agent=acting_agent,
            delegated_by=actor,
            task_md_path=task_path,
            acp_agent=validated_acp_agent,
        )
        self._active_runs[run_id] = active
        # Clear amended marker once a fresh run starts for the item.
        self._amended_items.get(clean_mission, set()).discard(clean_item)

        self._audit(
            "run_started",
            actor=actor,
            mission_id=clean_mission,
            detail={
                "run_id": run_id,
                "item_id": clean_item,
                "branch": branch,
                "worker_kind": worker_kind,
                "acting_agent": acting_agent,
                "delegated_by": actor,
            },
        )
        if self._emitter is not None and hasattr(self._emitter, "started"):
            await self._emitter.started(
                run_id=run_id,
                facts={
                    "mission": clean_mission,
                    "item_id": clean_item,
                    "worker": acting_agent,
                    "branch": branch,
                    "worktree": active.worktree_path,
                    "delegated_by": actor,
                },
            )

        launch_meta: dict[str, Any] | None = None
        try:
            if worker_kind == "native" and self._native_launcher is not None:
                launch_meta = await self._native_launcher(active, task_md)
            elif worker_kind == "acp" and self._acp_launcher is not None:
                launch_meta = await self._acp_launcher(active, task_md)
        except Exception as exc:  # noqa: BLE001 - release claim on launch failure
            active.status = "failed"
            self._active_runs.pop(run_id, None)
            raise BlackboardError(f"worker launch failed for {clean_item}: {exc}") from exc

        out = active.to_dict()
        out["task_md"] = task_md
        if isinstance(launch_meta, dict):
            out["launch"] = launch_meta
        return out

    def complete_run(
        self,
        *,
        run_id: str,
        tree_sha: str,
        exit_code: int | None,
        output: str,
        source: str | None = None,
    ) -> dict[str, Any]:
        """Release the active run claim and record its branch-local acceptance result (§7)."""
        active = self._active_runs.pop(run_id, None)
        if active is None:
            raise BlackboardError(f"unknown active run_id: {run_id!r}")
        active.status = "completed"
        effective_source = source or ("agent-report" if active.worker_kind == "acp" else "daemon-run")
        rec = record_branch_acceptance(
            active.repo,
            mission_id=active.mission_id,
            item_id=active.item_id,
            run_id=active.run_id,
            tree_sha=tree_sha,
            exit_code=exit_code,
            output=output,
            source=effective_source,
            started_at=active.started_at,
            ended_at=time.time(),
            board_ref=self._board_ref,
        )
        self._audit(
            "run_completed",
            actor=active.acting_agent,
            mission_id=active.mission_id,
            detail={
                "run_id": active.run_id,
                "item_id": active.item_id,
                "passed": rec["passed"],
                "source": effective_source,
            },
        )
        return rec

    def cancel_run(self, *, run_id: str, actor: str, reason: str = "cancelled") -> dict[str, Any]:
        active = self._active_runs.pop(run_id, None)
        if active is None:
            raise BlackboardError(f"unknown active run_id: {run_id!r}")
        active.status = reason
        self._audit(
            "run_cancelled",
            actor=actor,
            mission_id=active.mission_id,
            detail={"run_id": run_id, "item_id": active.item_id, "reason": reason},
        )
        return active.to_dict()

    async def request_merge(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        item_id: str,
        branch: str,
        intent: dict[str, str],
        actor: str,
        sandbox_backend: str | None = None,
    ) -> dict[str, Any]:
        """Request a merge through the open ``bb_merge`` enforcement tool (§7, D18, D22)."""
        if self._is_paused():
            raise BlackboardError("paused: cannot merge while Pause Everything is active")

        clean_repo = self._check_repo_allowed(repo)
        try:
            clean_mission = validate_mission_id(mission_id)
            clean_item = validate_item_id(item_id)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

        if not isinstance(intent, dict):
            raise BlackboardError("intent block must be an object with 'what' and 'why'")
        what = str(intent.get("what") or "").strip()
        why = str(intent.get("why") or "").strip()
        if not what or not why:
            raise BlackboardError("intent block requires non-empty 'what' and 'why'")

        # B6: Bind worker branch strictly to bb/<mission>/<item_id>/<agent> (prevents cross-item merges).
        clean_branch = (branch or "").strip()
        expected_prefix = f"bb/{clean_mission}/{clean_item}/"
        if not clean_branch.startswith(expected_prefix):
            raise BlackboardError(
                f"branch must belong to item {clean_item!r} under {expected_prefix!r} (got {branch!r})"
            )
        agent_part = clean_branch[len(expected_prefix):]
        if "/" in agent_part or not agent_part:
            raise BlackboardError(
                f"branch must be bb/<mission>/<item>/<agent> with a single-segment agent (got {branch!r})"
            )
        _validate_agent_slug(agent_part)

        # Read authoritative depends_on directly from the roadmap on the board.
        overlay = self.get_board(repo=clean_repo, mission_id=clean_mission)
        item_row = next((it for it in overlay["items"] if it["id"] == clean_item), None)
        if item_row is None:
            raise BlackboardError(f"item {clean_item!r} not found on mission {clean_mission!r}")
        deps = list(item_row.get("depends_on") or [])

        tool = BbMergeTool()
        merge_args = BbMergeInput(
            repo=str(clean_repo),
            branch=clean_branch,
            into=f"bb/{clean_mission}/integrate",
            item_id=clean_item,
            intent=MergeIntent(what=what, why=why),
            depends_on=deps,
            mission=clean_mission,
        )
        result = await tool.execute(
            merge_args,
            ToolExecutionContext(cwd=clean_repo),
        )
        meta = dict(result.metadata or {})
        parsed_out: dict[str, Any] = {}
        try:
            maybe_parsed = json.loads(result.output)
            if isinstance(maybe_parsed, dict):
                parsed_out = maybe_parsed
        except (TypeError, ValueError):
            parsed_out = {}

        # B5: Extract full §7 merged_acceptance record, merge_id, and conflict paths from BbMergeTool output.
        raw_acc = parsed_out.get("merged_acceptance")
        merged_acceptance: dict[str, Any] | None = raw_acc if isinstance(raw_acc, dict) else None
        merge_id = str((merged_acceptance or {}).get("merge_id") or "")
        raw_conflict = parsed_out.get("conflict") if "conflict" in parsed_out else meta.get("conflict")
        conflict_paths: list[str] | None = (
            [str(p) for p in raw_conflict]
            if isinstance(raw_conflict, list) and raw_conflict
            else None
        )

        success = not result.is_error and parsed_out.get("merged") is True
        payload: dict[str, Any] = {
            "success": success,
            "error": result.output if result.is_error else None,
            "output": result.output,
            "merge_id": merge_id,
            "merged_acceptance": merged_acceptance,
            "conflict": conflict_paths,
            "metadata": meta,
        }
        self._audit(
            "merge_requested",
            actor=actor,
            mission_id=clean_mission,
            detail={
                "item_id": clean_item,
                "branch": clean_branch,
                "merge_id": merge_id,
                "success": success,
                "conflict": bool(conflict_paths),
            },
        )
        if self._emitter is not None and hasattr(self._emitter, "merge_result"):
            await self._emitter.merge_result(
                item_id=clean_item,
                merge_id=merge_id,
                merged_acceptance=merged_acceptance,
                conflict=conflict_paths,
                intent={"what": what, "why": why},
            )
        return payload

    def add_interpretation(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        item_id: str,
        title: str,
        question: str,
        resolution: str,
        rationale: str,
        actor: str,
        supersedes: str = "none",
    ) -> dict[str, Any]:
        clean_repo = self._check_repo_allowed(repo)
        res = append_interpretation(
            clean_repo,
            mission_id=mission_id,
            item_id=item_id,
            title=title,
            question=question,
            resolution=resolution,
            rationale=rationale,
            decided_by=actor,
            supersedes=supersedes,
            board_ref=self._board_ref,
        )
        self._audit(
            "interpretation_appended",
            actor=actor,
            mission_id=res["mission_id"],
            detail={"item_id": res["item_id"], "title": res["title"]},
        )
        return res

    async def escalate(
        self,
        *,
        mission_id: str,
        item_id: str,
        reason: str,
        evidence: str,
        actor: str,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Record an amendment escalation and drop to Supervised (§4, D22 — NEVER edits roadmap)."""
        try:
            clean_mission = validate_mission_id(mission_id)
            clean_item = validate_item_id(item_id)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc
        clean_reason = (reason or "").strip()
        if not clean_reason:
            raise BlackboardError("escalation reason must be non-empty")
        if len(clean_reason) > _MAX_REASON_CHARS:
            clean_reason = clean_reason[:_MAX_REASON_CHARS]

        esc_id = f"esc-{uuid.uuid4().hex[:10]}"
        entry: dict[str, Any] = {
            "escalation_id": esc_id,
            "mission_id": clean_mission,
            "item_id": clean_item,
            "run_id": run_id,
            "reason": clean_reason,
            "evidence": (evidence or "").strip()[:8000],
            "escalated_by": actor,
            "mode": "supervised",
            "open": True,
            "created_at": time.time(),
        }
        esc_list = self._escalations.setdefault(clean_mission, [])
        esc_list.append(entry)
        if len(esc_list) > _MAX_ESCALATIONS_PER_MISSION:
            del esc_list[:-_MAX_ESCALATIONS_PER_MISSION]
        # Release the active run ONLY if run_id belongs to this exact mission + item.
        if run_id and run_id in self._active_runs:
            active_run = self._active_runs[run_id]
            if active_run.mission_id == clean_mission and active_run.item_id == clean_item:
                active_run.status = "supervised"
                self._active_runs.pop(run_id, None)

        self._audit(
            "amendment_escalated",
            actor=actor,
            mission_id=clean_mission,
            detail={"escalation_id": esc_id, "item_id": clean_item, "run_id": run_id},
        )
        if self._emitter is not None and hasattr(self._emitter, "worker_escalated"):
            await self._emitter.worker_escalated(
                run_id=run_id or "",
                item_id=clean_item,
                request_text=f"{clean_reason}\n\n{entry['evidence']}".strip(),
            )
        return entry

    def pause_all(self) -> int:
        """Stop/mark all active Blackboard runs when Pause Everything fires."""
        count = 0
        for run_id in list(self._active_runs):
            active = self._active_runs.pop(run_id)
            active.status = "paused"
            count += 1
        return count


__all__ = [
    "ActiveMissionRun",
    "BlackboardManager",
    "blackboard_routes_enabled",
]
