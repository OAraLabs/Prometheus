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

import asyncio
import inspect
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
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
    read_board_file,
    record_branch_acceptance,
)
from prometheus.blackboard.confinement import (
    BlackboardConfinementRefused,
    ConfinedLaunchSpec,
    _require_floor_available,
    prepare_blackboard_worker_floor,
)
from prometheus.blackboard.pins import MissionPin, MissionPinStore, RoadmapPinError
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
    allow_network: bool = False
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
            "allow_network": self.allow_network,
            "status": self.status,
        }


#: Callback signature for launching a native coding run given the composed task MD.
NativeRunLauncher = Callable[[ActiveMissionRun, str], Awaitable[dict[str, Any] | None]]
#: Callback signature for launching a B9 confined ACP outside worker.
AcpRunLauncher = Callable[[ActiveMissionRun, str], Awaitable[dict[str, Any] | None]]


class BlackboardPolicyError(BlackboardError):
    """Raised when a mission policy check refuses an outside agent or external egress."""


class BlackboardManager:
    """Daemon-side state and boundary enforcement for ``/api/blackboard/*``."""

    def __init__(
        self,
        *,
        config_provider: Callable[[], dict[str, Any]],
        audit_path: Path,
        pin_store: MissionPinStore | None = None,
        egress_policy: Any | None = None,
        run_event_emitter: Any | None = None,
        pause_checker: Callable[[], bool] | None = None,
        native_launcher: NativeRunLauncher | None = None,
        acp_launcher: AcpRunLauncher | None = None,
        on_cancel_run: Callable[[str], Any] | None = None,
        require_worker_floor: bool = True,
        board_ref: str = _DEFAULT_BOARD_REF,
    ) -> None:
        self._config_provider = config_provider
        self._audit_path = Path(audit_path)
        self._pin_store = pin_store or MissionPinStore(self._audit_path.parent / "blackboard_pins.json")
        self._egress_policy = egress_policy
        self._emitter = run_event_emitter
        self._pause_checker = pause_checker
        self._native_launcher = native_launcher
        self._acp_launcher = acp_launcher
        self._on_cancel_run = on_cancel_run
        self._require_worker_floor = require_worker_floor
        self._board_ref = board_ref

        self._active_runs: dict[str, ActiveMissionRun] = {}
        self._steering: dict[tuple[str, str], list[str]] = {}
        self._amended_items: dict[str, set[str]] = {}
        self._escalations: dict[str, list[dict[str, Any]]] = {}
        self._unregister_pause: Callable[[], None] | None = None

    def _sync_pause_hook(self) -> None:
        """Keep the Pause Everything callback registered ONLY while active runs exist."""
        try:
            from prometheus.engine import pause as _pause
        except Exception:  # noqa: BLE001
            return
        has_active = bool(self._active_runs)
        if has_active and self._unregister_pause is None:
            try:
                async def _on_pause() -> None:
                    self.pause_all()

                self._unregister_pause = _pause.register_on_pause(_on_pause)
            except Exception:  # noqa: BLE001
                log.warning("failed to register BlackboardManager pause callback", exc_info=True)
        elif not has_active and self._unregister_pause is not None:
            self._unregister_pause()
            self._unregister_pause = None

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
        allowed_acp_agents: Sequence[str] = (),
        project_id: str | None = None,
        allow_network: bool = False,
        actor: str = "owner",
    ) -> dict[str, Any]:
        clean_repo = self._check_repo_allowed(repo)
        validated_agents = tuple(_validate_agent_slug(a) for a in allowed_acp_agents)
        clean_proj = project_id.strip() if isinstance(project_id, str) and project_id.strip() else None
        res = init_mission(
            clean_repo,
            mission_id=mission_id,
            mission_md=mission_md,
            roadmap_md=roadmap_md,
            base_ref=base_ref,
            board_ref=self._board_ref,
        )
        # Pin the exact roadmap.json & mission.md digests just committed (zero TOCTOU ref re-read).
        pin = self._pin_store.save_pin(
            clean_repo,
            res["mission_id"],
            roadmap_sha256=res["roadmap_sha256"],
            mission_md_sha256=res["mission_md_sha256"],
            allowed_acp_agents=validated_agents,
            project_id=clean_proj,
            allow_network=bool(allow_network),
            pinned_by=actor,
        )
        res["roadmap_sha256"] = pin.roadmap_sha256
        res["mission_md_sha256"] = pin.mission_md_sha256
        res["allowed_acp_agents"] = list(pin.allowed_acp_agents)
        res["project_id"] = pin.project_id
        res["allow_network"] = pin.allow_network
        self._audit(
            "mission_init",
            actor=actor,
            mission_id=res["mission_id"],
            detail={
                "repo": str(clean_repo),
                "items_count": res["items_count"],
                "roadmap_sha256": pin.roadmap_sha256,
                "mission_md_sha256": pin.mission_md_sha256,
                "allowed_acp_agents": list(pin.allowed_acp_agents),
                "project_id": pin.project_id,
                "allow_network": pin.allow_network,
            },
        )
        return res

    async def amend_mission_roadmap(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        new_roadmap_md: str,
        allowed_acp_agents: Sequence[str] | None = None,
        project_id: str | None = None,
        allow_network: bool | None = None,
        actor: str = "owner",
    ) -> dict[str, Any]:
        clean_repo = self._check_repo_allowed(repo)
        try:
            clean_mission = validate_mission_id(mission_id)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc
        existing_pin = self._pin_store.get_pin(clean_repo, clean_mission)
        if existing_pin is None:
            raise RoadmapPinError(
                f"cannot amend unpinned mission {clean_mission!r}: no daemon-side pin stored"
            )
        # Verify the immutable mission.md constitution has not drifted before amending roadmap.
        raw_mission_md = read_board_file(
            clean_repo,
            mission_id=clean_mission,
            rel_path="mission.md",
            board_ref=self._board_ref,
        )
        if raw_mission_md is None:
            raise RoadmapPinError(f"mission.md missing on board ref for mission {clean_mission!r}")
        from prometheus.blackboard.pins import compute_mission_digest

        actual_mission_sha = compute_mission_digest(raw_mission_md)
        import hmac

        if not hmac.compare_digest(actual_mission_sha, existing_pin.mission_md_sha256):
            detail = (
                f"mission.md constitution digest mismatch during amend for mission {clean_mission!r} "
                f"(expected {existing_pin.mission_md_sha256[:12]}..., actual {actual_mission_sha[:12]}...)"
            )
            self._audit(
                "roadmap_pin_mismatch",
                actor=actor,
                mission_id=clean_mission,
                detail={"blocked_action": "amend", "detail": detail},
            )
            raise RoadmapPinError(f"roadmap_pin_mismatch: {detail}")

        if allowed_acp_agents is not None:
            eff_agents: tuple[str, ...] = tuple(_validate_agent_slug(a) for a in allowed_acp_agents)
        else:
            eff_agents = existing_pin.allowed_acp_agents
        if project_id is not None:
            eff_proj: str | None = project_id.strip() or None
        else:
            eff_proj = existing_pin.project_id
        eff_allow_network = existing_pin.allow_network if allow_network is None else bool(allow_network)

        res = amend_roadmap(
            clean_repo,
            mission_id=clean_mission,
            new_roadmap_md=new_roadmap_md,
            amended_by=actor,
            board_ref=self._board_ref,
        )
        # Pin the exact new roadmap_sha256 generated by amend_roadmap while preserving mission_md_sha256 immutably.
        pin = self._pin_store.save_pin(
            clean_repo,
            res["mission_id"],
            roadmap_sha256=res["roadmap_sha256"],
            mission_md_sha256=existing_pin.mission_md_sha256,
            allowed_acp_agents=eff_agents,
            project_id=eff_proj,
            allow_network=eff_allow_network,
            pinned_by=actor,
        )
        res["roadmap_sha256"] = pin.roadmap_sha256
        res["mission_md_sha256"] = pin.mission_md_sha256
        res["allowed_acp_agents"] = list(pin.allowed_acp_agents)
        res["project_id"] = pin.project_id
        res["allow_network"] = pin.allow_network
        touched = set(res["added_items"]) | set(res["changed_items"])
        self._amended_items.setdefault(res["mission_id"], set()).update(touched)
        self._audit(
            "mission_amended",
            actor=actor,
            mission_id=res["mission_id"],
            detail={
                "diff_ref": res["diff_ref"],
                "changed": res["changed_items"],
                "roadmap_sha256": pin.roadmap_sha256,
            },
        )
        if self._emitter is not None and hasattr(self._emitter, "mission_amended"):
            await self._emitter.mission_amended(
                mission=res["mission_id"],
                diff_ref=res["diff_ref"],
                amended_by=actor,
            )
        return res

    async def _verify_pin_or_escalate(
        self,
        *,
        repo: Path,
        mission_id: str,
        item_id: str,
        action: str,
        actor: str,
    ) -> MissionPin:
        """Verify daemon-side roadmap pin before run/merge/acceptance; mismatch -> refuse + escalate."""
        ok, pin, detail = self._pin_store.verify_roadmap(
            repo, mission_id, board_ref=self._board_ref
        )
        if ok and pin is not None:
            return pin
        self._audit(
            "roadmap_pin_mismatch",
            actor=actor,
            mission_id=mission_id,
            detail={"item_id": item_id, "blocked_action": action, "detail": detail},
        )
        await self.escalate(
            mission_id=mission_id,
            item_id=item_id,
            reason=f"roadmap_pin_mismatch during {action}",
            evidence=detail,
            actor="daemon:roadmap-pin",
        )
        raise RoadmapPinError(f"roadmap_pin_mismatch: {detail}")

    def prepare_worker_confinement(
        self,
        argv: Sequence[str],
        *,
        worktree: str | Path,
        extra_writable: Sequence[Path] = (),
        extra_env: dict[str, str] | None = None,
    ) -> ConfinedLaunchSpec:
        """Wrap any Blackboard worker (native or ACP) in the write floor with read-only ``.git``."""
        return prepare_blackboard_worker_floor(
            argv,
            worktree=worktree,
            extra_writable=extra_writable,
            extra_env=extra_env,
        )

    def get_board(
        self,
        *,
        repo: str | Path,
        mission_id: str,
        expected_roadmap_sha256: str | None = None,
        expected_mission_md_sha256: str | None = None,
    ) -> dict[str, Any]:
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
            expected_roadmap_sha256=expected_roadmap_sha256,
            expected_mission_md_sha256=expected_mission_md_sha256,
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

        # Requirement 1: Verify daemon-side roadmap digest pin before any run starts (mismatch -> refuse + escalate).
        pin = await self._verify_pin_or_escalate(
            repo=clean_repo,
            mission_id=clean_mission,
            item_id=clean_item,
            action="start_run",
            actor=actor,
        )

        # Requirement 4: ACP workers must be on the mission's owner-declared allowlist AND pass #1015 folder-bound egress.
        if worker_kind == "acp":
            assert validated_acp_agent is not None
            if validated_acp_agent not in pin.allowed_acp_agents:
                msg = (
                    f"acp_agent {validated_acp_agent!r} is not on mission {clean_mission!r}'s "
                    f"owner-declared allowed_acp_agents list ({list(pin.allowed_acp_agents)})"
                )
                self._audit(
                    "acp_policy_refused",
                    actor=actor,
                    mission_id=clean_mission,
                    detail={"item_id": clean_item, "acp_agent": validated_acp_agent, "reason": msg},
                )
                raise BlackboardPolicyError(msg)
            if not pin.project_id:
                msg = (
                    f"mission {clean_mission!r} has no project_id bound for external egress verification; "
                    "outside ACP workers are refused"
                )
                self._audit(
                    "acp_policy_refused",
                    actor=actor,
                    mission_id=clean_mission,
                    detail={"item_id": clean_item, "acp_agent": validated_acp_agent, "reason": msg},
                )
                raise BlackboardPolicyError(msg)
            if self._egress_policy is None:
                msg = "external egress policy is unavailable; refusing outside ACP worker launch"
                self._audit(
                    "acp_policy_refused",
                    actor=actor,
                    mission_id=clean_mission,
                    detail={"item_id": clean_item, "acp_agent": validated_acp_agent, "reason": msg},
                )
                raise BlackboardPolicyError(msg)
            from prometheus.handoffs.manager import EgressForbidden, HandoffError

            try:
                self._egress_policy.check_allowed(pin.project_id, cwd=clean_repo)
            except (EgressForbidden, HandoffError) as exc:
                self._audit(
                    "acp_policy_refused",
                    actor=actor,
                    mission_id=clean_mission,
                    detail={
                        "item_id": clean_item,
                        "acp_agent": validated_acp_agent,
                        "project_id": pin.project_id,
                        "reason": str(exc),
                    },
                )
                raise BlackboardPolicyError(str(exc)) from exc

        # Requirement 2: Blackboard workers launch ONLY with the write/read floor verified active
        # (enforced unconditionally whenever require_worker_floor=True, not gated on launcher presence).
        if self._require_worker_floor:
            label = "blackboard native worker" if worker_kind == "native" else "blackboard ACP worker"
            try:
                _require_floor_available(label)
            except BlackboardConfinementRefused as exc:
                self._audit(
                    "worker_confinement_refused",
                    actor=actor,
                    mission_id=clean_mission,
                    detail={"item_id": clean_item, "worker_kind": worker_kind, "reason": str(exc)},
                )
                raise

        # Verify item exists & dependencies are merged (green AND landed), re-verifying exact
        # pinned roadmap.json & mission.md digests on the commit read (eliminates TOCTOU).
        try:
            overlay = self.get_board(
                repo=clean_repo,
                mission_id=clean_mission,
                expected_roadmap_sha256=pin.roadmap_sha256,
                expected_mission_md_sha256=pin.mission_md_sha256,
            )
        except RoadmapPinError as exc:
            self._audit(
                "roadmap_pin_mismatch",
                actor=actor,
                mission_id=clean_mission,
                detail={"item_id": clean_item, "blocked_action": "start_run", "detail": str(exc)},
            )
            await self.escalate(
                mission_id=clean_mission,
                item_id=clean_item,
                reason="roadmap_pin_mismatch during start_run",
                evidence=str(exc),
                actor="daemon:roadmap-pin",
            )
            raise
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
        try:
            task_path, task_md = write_task_md(
                clean_repo,
                mission_id=clean_mission,
                item_id=clean_item,
                live_runs=self._live_runs_for_mission(clean_mission),
                active_item_ids=active_ids,
                steering_directives=steers,
                board_ref=self._board_ref,
                expected_roadmap_sha256=pin.roadmap_sha256,
                expected_mission_md_sha256=pin.mission_md_sha256,
            )
        except RoadmapPinError as exc:
            self._audit(
                "roadmap_pin_mismatch",
                actor=actor,
                mission_id=clean_mission,
                detail={"item_id": clean_item, "blocked_action": "task_compose", "detail": str(exc)},
            )
            await self.escalate(
                mission_id=clean_mission,
                item_id=clean_item,
                reason="roadmap_pin_mismatch during task_compose",
                evidence=str(exc),
                actor="daemon:roadmap-pin",
            )
            raise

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
            allow_network=pin.allow_network,
        )
        self._active_runs[run_id] = active
        self._sync_pause_hook()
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
        except (BlackboardConfinementRefused, BlackboardPolicyError):
            active.status = "failed"
            self._active_runs.pop(run_id, None)
            self._sync_pause_hook()
            raise
        except Exception as exc:  # noqa: BLE001 - release claim on launch failure
            active.status = "failed"
            self._active_runs.pop(run_id, None)
            self._sync_pause_hook()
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
        self._sync_pause_hook()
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

    def cancel_run(
        self,
        *,
        run_id: str,
        actor: str,
        reason: str = "cancelled",
        notify_worker: bool = True,
    ) -> dict[str, Any]:
        active = self._active_runs.pop(run_id, None)
        if active is None:
            raise BlackboardError(f"unknown active run_id: {run_id!r}")
        self._sync_pause_hook()
        active.status = reason
        if notify_worker and self._on_cancel_run is not None:
            try:
                res = self._on_cancel_run(run_id)
                if inspect.iscoroutine(res):
                    try:
                        asyncio.get_running_loop().create_task(res)
                    except RuntimeError:
                        res.close()
                elif inspect.isawaitable(res):
                    try:
                        asyncio.ensure_future(res)
                    except RuntimeError:
                        pass
            except Exception:  # noqa: BLE001
                log.debug("on_cancel_run callback failed for %s", run_id, exc_info=True)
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

        # Requirement 1: Verify daemon-side roadmap digest pin before merge AND pass it into BbMergeTool/acceptance.
        pin = await self._verify_pin_or_escalate(
            repo=clean_repo,
            mission_id=clean_mission,
            item_id=clean_item,
            action="request_merge",
            actor=actor,
        )

        # Read authoritative depends_on directly from the pinned roadmap on the board.
        try:
            overlay = self.get_board(
                repo=clean_repo,
                mission_id=clean_mission,
                expected_roadmap_sha256=pin.roadmap_sha256,
                expected_mission_md_sha256=pin.mission_md_sha256,
            )
        except RoadmapPinError as exc:
            self._audit(
                "roadmap_pin_mismatch",
                actor=actor,
                mission_id=clean_mission,
                detail={"item_id": clean_item, "blocked_action": "request_merge", "detail": str(exc)},
            )
            await self.escalate(
                mission_id=clean_mission,
                item_id=clean_item,
                reason="roadmap_pin_mismatch during request_merge",
                evidence=str(exc),
                actor="daemon:roadmap-pin",
            )
            raise
        item_row = next((it for it in overlay["items"] if it["id"] == clean_item), None)
        if item_row is None:
            raise BlackboardError(f"item {clean_item!r} not found on mission {clean_mission!r}")
        deps = list(item_row.get("depends_on") or [])

        # Inject daemon-side pin store & digest via constructor (never model-visible input).
        tool = BbMergeTool(
            pin_store=self._pin_store,
            expected_roadmap_sha256=pin.roadmap_sha256,
        )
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
        if result.is_error and meta.get("roadmap_pin_error"):
            self._audit(
                "roadmap_pin_mismatch",
                actor=actor,
                mission_id=clean_mission,
                detail={"item_id": clean_item, "blocked_action": "acceptance", "detail": result.output},
            )
            await self.escalate(
                mission_id=clean_mission,
                item_id=clean_item,
                reason="roadmap_pin_mismatch during acceptance",
                evidence=result.output,
                actor="daemon:roadmap-pin",
            )
            raise RoadmapPinError(f"roadmap_pin_mismatch: {result.output}")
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
        if self._is_paused():
            raise BlackboardError("paused: cannot append Blackboard interpretations while Pause Everything is active")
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
        # Release the active run ONLY if run_id belongs to this exact mission + item,
        # and stop its live worker immediately so it cannot commit/advance after escalation.
        if run_id and run_id in self._active_runs:
            active_run = self._active_runs[run_id]
            if active_run.mission_id == clean_mission and active_run.item_id == clean_item:
                active_run.status = "supervised"
                self._active_runs.pop(run_id, None)
                self._sync_pause_hook()
                if self._on_cancel_run is not None:
                    try:
                        res = self._on_cancel_run(run_id)
                        if inspect.isawaitable(res):
                            await res
                    except Exception:  # noqa: BLE001
                        log.debug("on_cancel_run during escalate failed for %s", run_id, exc_info=True)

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
        self._sync_pause_hook()
        return count


__all__ = [
    "ActiveMissionRun",
    "BlackboardConfinementRefused",
    "BlackboardManager",
    "BlackboardPolicyError",
    "blackboard_routes_enabled",
]
