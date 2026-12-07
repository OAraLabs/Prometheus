"""Blackboard protocol v0 REST routes (`blackboard/0` §8, D18, D22).

Off by default (``blackboard.routes.enabled: false``). When disabled, every
route answers ``403 blackboard_routes_disabled`` without touching git or disk.

Credential tiers:
- **D22 Pillar Limited Scope** (``platform == "pillar:blackboard"``) may call ONLY
  the five routes in ``route_access.BLACKBOARD_PILLAR_ALLOWED``:
  - ``GET  /api/blackboard/board``
  - ``POST /api/blackboard/run`` (item id only — rejects free-form prompt/task fields)
  - ``POST /api/blackboard/merge``
  - ``POST /api/blackboard/interpretations``
  - ``POST /api/blackboard/escalate``
- **Operator-only** (global token or owner device; refused to pillars and scoped phones):
  - ``POST /api/blackboard/missions`` (initialize mission + ``bb/<mission>/integrate``)
  - ``POST /api/blackboard/missions/{mission_id}/amend`` (human roadmap amendment)
  - ``POST /api/blackboard/pillars`` (mint revocable D22 pillar credential)
  - ``DELETE /api/blackboard/pillars/{pillar_id}`` (revoke D22 pillar credential)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from prometheus.blackboard.board import BlackboardError
from prometheus.blackboard.confinement import BlackboardConfinementRefused
from prometheus.blackboard.manager import (
    BlackboardManager,
    BlackboardPolicyError,
    blackboard_routes_enabled,
)
from prometheus.blackboard.pins import MissionPinStore, RoadmapPinError
from prometheus.blackboard.task_composer import TaskSpecLockedError

log = logging.getLogger(__name__)

PILLAR_BLACKBOARD_PLATFORM = "pillar:blackboard"

#: Strict allowlist of request keys permitted on POST /api/blackboard/run (D22 containment).
#: Any other key (prompt, task, message, steering, context, etc.) is refused 400.
_ALLOWED_RUN_KEYS = frozenset({
    "repo",
    "mission_id",
    "item_id",
    "worker_kind",
    "acp_agent",
})


def _req_str(body: dict[str, Any], key: str, *, default: str | None = None) -> str:
    """Strictly extract a string field from JSON without coercing lists/dicts via str()."""
    if key not in body or body[key] is None:
        if default is not None:
            return default
        raise BlackboardError(f"field {key!r} must be a non-empty string")
    val = body[key]
    if not isinstance(val, str):
        raise BlackboardError(f"field {key!r} must be a string")
    return val


def _actor_label(request: Request) -> str:
    ident = getattr(request.state, "device_identity", None)
    if ident is None:
        return "owner"
    platform = str(getattr(ident, "platform", "") or "")
    name = str(getattr(ident, "name", None) or getattr(ident, "id", None) or "owner")
    if platform == PILLAR_BLACKBOARD_PLATFORM:
        return f"pillar:{name}"
    return name


def register_blackboard_routes(
    app: FastAPI,
    *,
    config_provider: Callable[[], dict[str, Any]],
    data_dir: str | Path,
    devices_provider: Callable[[], Any],
) -> None:
    """Register ``/api/blackboard/*`` routes on *app* (off unless ``blackboard.routes.enabled``)."""

    def _disabled_response() -> JSONResponse | None:
        if not blackboard_routes_enabled(config_provider()):
            return JSONResponse(
                status_code=403,
                content={
                    "error": "blackboard_routes_disabled",
                    "detail": "Enable blackboard.routes.enabled: true to use /api/blackboard/*",
                },
            )
        return None

    def _manager() -> BlackboardManager:
        existing = getattr(app.state, "blackboard_manager", None)
        if isinstance(existing, BlackboardManager):
            return existing
        base = Path(data_dir)
        # Reuse the exact #1015 folder-bound EgressPolicy store for ACP worker checks.
        handoff_mgr = getattr(app.state, "handoff_manager", None)
        egress_policy = getattr(handoff_mgr, "_egress", None) if handoff_mgr is not None else None
        if egress_policy is None:
            from prometheus.handoffs.manager import EgressPolicy

            cfg = config_provider() or {}
            raw_hcfg = cfg.get("handoffs")
            hcfg: dict[str, Any] = raw_hcfg if isinstance(raw_hcfg, dict) else {}
            raw_rp = hcfg.get("restricted_projects")
            restricted_projects = (
                tuple(str(p) for p in raw_rp if isinstance(p, str) and p.strip())
                if isinstance(raw_rp, (list, tuple))
                else ()
            )
            raw_rpaths = hcfg.get("restricted_paths")
            restricted_paths = (
                tuple(str(p) for p in raw_rpaths if isinstance(p, str) and p.strip())
                if isinstance(raw_rpaths, (list, tuple))
                else ()
            )

            def _chat_project_folder(project_id: str) -> str | None:
                svc = getattr(app.state, "chat_projects", None)
                if svc is None:
                    return None
                store_fn = getattr(svc, "store", None)
                store = store_fn() if callable(store_fn) else None
                if store is None:
                    return None
                raw = (project_id or "").strip()
                if not raw:
                    return None
                proj = store.get(raw)
                if proj is not None:
                    return str(proj.folder) if proj.folder else None
                norm = raw.lower()
                for p in store.all():
                    if p.id.strip().lower() == norm:
                        return str(p.folder) if p.folder else None
                return None

            egress_policy = EgressPolicy(
                base / "handoff_egress.json",
                restricted_projects=restricted_projects,
                restricted_paths=restricted_paths,
                security_config_provider=lambda: (
                    sec
                    if isinstance((sec := (config_provider() or {}).get("security")), dict)
                    else None
                ),
                chat_project_folder_resolver=_chat_project_folder,
            )

        mgr = BlackboardManager(
            config_provider=config_provider,
            audit_path=base / "blackboard_audit.jsonl",
            pin_store=MissionPinStore(base / "blackboard_pins.json"),
            egress_policy=egress_policy,
            run_event_emitter=getattr(app.state, "run_event_emitter", None),
        )
        app.state.blackboard_manager = mgr
        return mgr

    # ── D22 Pillar-accessible routes (also callable by operator) ─────────

    @app.get("/api/blackboard/board")
    async def blackboard_get_board(request: Request, repo: str = "", mission_id: str = ""):
        if (denied := _disabled_response()) is not None:
            return denied
        if not repo.strip() or not mission_id.strip():
            return JSONResponse(
                status_code=400,
                content={"error": "repo and mission_id query parameters are required"},
            )
        try:
            board = _manager().get_board(repo=repo, mission_id=mission_id)
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return {"ok": True, "board": board}

    @app.post("/api/blackboard/run")
    async def blackboard_start_run(request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})

        # D22 containment: strict allowlist of fields on POST /api/blackboard/run.
        unexpected_keys = sorted(set(body.keys()) - _ALLOWED_RUN_KEYS)
        if unexpected_keys:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "free_form_task_refused",
                    "detail": (
                        "POST /api/blackboard/run accepts a roadmap item_id only (D22); "
                        f"unexpected field(s): {', '.join(unexpected_keys)}"
                    ),
                },
            )

        try:
            repo = _req_str(body, "repo").strip()
            mission_id = _req_str(body, "mission_id").strip()
            item_id = _req_str(body, "item_id").strip()
            worker_kind = _req_str(body, "worker_kind", default="native").strip()
            raw_acp = body.get("acp_agent")
            if raw_acp is not None and not isinstance(raw_acp, str):
                raise BlackboardError("field 'acp_agent' must be a string")
            acp_agent = raw_acp
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        if not repo or not mission_id or not item_id:
            return JSONResponse(
                status_code=400,
                content={"error": "repo, mission_id, and item_id are required"},
            )

        try:
            run = await _manager().start_run(
                repo=repo,
                mission_id=mission_id,
                item_id=item_id,
                actor=_actor_label(request),
                worker_kind=worker_kind,
                acp_agent=acp_agent,
            )
        except TaskSpecLockedError as exc:
            return JSONResponse(status_code=409, content={"error": str(exc)})
        except RoadmapPinError as exc:
            return JSONResponse(status_code=409, content={"error": "roadmap_pin_mismatch", "detail": str(exc)})
        except BlackboardPolicyError as exc:
            return JSONResponse(status_code=403, content={"error": "blackboard_policy_refused", "detail": str(exc)})
        except BlackboardConfinementRefused as exc:
            return JSONResponse(status_code=503, content={"error": "confinement_unavailable", "detail": str(exc)})
        except BlackboardError as exc:
            status = 409 if str(exc).startswith("paused:") else 400
            return JSONResponse(status_code=status, content={"error": str(exc)})
        return JSONResponse(status_code=201, content={"ok": True, "run": run})

    @app.post("/api/blackboard/merge")
    async def blackboard_request_merge(request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})

        try:
            repo = _req_str(body, "repo").strip()
            mission_id = _req_str(body, "mission_id").strip()
            item_id = _req_str(body, "item_id").strip()
            branch = _req_str(body, "branch").strip()
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        intent = body.get("intent")
        if not repo or not mission_id or not item_id or not branch:
            return JSONResponse(
                status_code=400,
                content={"error": "repo, mission_id, item_id, and branch are required"},
            )
        if (
            not isinstance(intent, dict)
            or not isinstance(intent.get("what"), str)
            or not isinstance(intent.get("why"), str)
        ):
            return JSONResponse(
                status_code=400,
                content={"error": "intent object with string 'what' and 'why' is required"},
            )

        try:
            result = await _manager().request_merge(
                repo=repo,
                mission_id=mission_id,
                item_id=item_id,
                branch=branch,
                intent=intent,
                actor=_actor_label(request),
            )
        except RoadmapPinError as exc:
            return JSONResponse(status_code=409, content={"error": "roadmap_pin_mismatch", "detail": str(exc)})
        except BlackboardError as exc:
            status = 409 if str(exc).startswith("paused:") else 400
            return JSONResponse(status_code=status, content={"error": str(exc)})
        return {"ok": bool(result.get("success")), "merge": result}

    @app.post("/api/blackboard/interpretations", status_code=201)
    async def blackboard_append_interpretation(request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})

        try:
            entry = _manager().add_interpretation(
                repo=_req_str(body, "repo"),
                mission_id=_req_str(body, "mission_id"),
                item_id=_req_str(body, "item_id"),
                title=_req_str(body, "title"),
                question=_req_str(body, "question"),
                resolution=_req_str(body, "resolution"),
                rationale=_req_str(body, "rationale"),
                actor=_actor_label(request),
                supersedes=_req_str(body, "supersedes", default="none"),
            )
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return JSONResponse(status_code=201, content={"ok": True, "interpretation": entry})

    @app.post("/api/blackboard/escalate", status_code=201)
    async def blackboard_escalate(request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})

        try:
            raw_run_id = body.get("run_id")
            if raw_run_id is not None and not isinstance(raw_run_id, str):
                raise BlackboardError("field 'run_id' must be a string")
            esc = await _manager().escalate(
                mission_id=_req_str(body, "mission_id"),
                item_id=_req_str(body, "item_id"),
                reason=_req_str(body, "reason"),
                evidence=_req_str(body, "evidence", default=""),
                actor=_actor_label(request),
                run_id=raw_run_id or None,
            )
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return JSONResponse(status_code=201, content={"ok": True, "escalation": esc})

    # ── Operator-only mission & D22 pillar credential management ─────────

    @app.post("/api/blackboard/missions", status_code=201)
    async def blackboard_create_mission(request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})
        try:
            raw_allowed = body.get("allowed_acp_agents")
            if raw_allowed is None:
                allowed_acp_agents: list[str] = []
            elif isinstance(raw_allowed, list) and all(isinstance(a, str) for a in raw_allowed):
                allowed_acp_agents = raw_allowed
            else:
                raise BlackboardError("field 'allowed_acp_agents' must be a list of strings")
            raw_proj = body.get("project_id")
            if raw_proj is not None and not isinstance(raw_proj, str):
                raise BlackboardError("field 'project_id' must be a string")
            mission = _manager().create_mission(
                repo=_req_str(body, "repo"),
                mission_id=_req_str(body, "mission_id"),
                mission_md=_req_str(body, "mission_md"),
                roadmap_md=_req_str(body, "roadmap_md"),
                base_ref=_req_str(body, "base_ref", default="HEAD"),
                allowed_acp_agents=allowed_acp_agents,
                project_id=raw_proj,
                actor=_actor_label(request),
            )
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return JSONResponse(status_code=201, content={"ok": True, "mission": mission})

    @app.post("/api/blackboard/missions/{mission_id}/amend")
    async def blackboard_amend_mission(mission_id: str, request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})
        try:
            raw_allowed = body.get("allowed_acp_agents")
            if raw_allowed is None:
                allowed_acp_agents_opt: list[str] | None = None
            elif isinstance(raw_allowed, list) and all(isinstance(a, str) for a in raw_allowed):
                allowed_acp_agents_opt = raw_allowed
            else:
                raise BlackboardError("field 'allowed_acp_agents' must be a list of strings")
            raw_proj = body.get("project_id")
            if raw_proj is not None and not isinstance(raw_proj, str):
                raise BlackboardError("field 'project_id' must be a string")
            result = await _manager().amend_mission_roadmap(
                repo=_req_str(body, "repo"),
                mission_id=mission_id,
                new_roadmap_md=_req_str(body, "roadmap_md"),
                allowed_acp_agents=allowed_acp_agents_opt,
                project_id=raw_proj,
                actor=_actor_label(request),
            )
        except RoadmapPinError as exc:
            return JSONResponse(status_code=409, content={"error": "roadmap_pin_mismatch", "detail": str(exc)})
        except BlackboardError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return {"ok": True, "amendment": result}

    @app.post("/api/blackboard/pillars", status_code=201)
    async def blackboard_mint_pillar(request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "JSON object expected"})
        raw_name = body.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip() or len(raw_name.strip()) > 80:
            return JSONResponse(status_code=400, content={"error": "pillar name (1-80 chars) required"})
        name = raw_name.strip()
        store = devices_provider()
        minted = store.mint(name, PILLAR_BLACKBOARD_PLATFORM)
        _manager()._audit(
            "pillar_credential_minted",
            actor=_actor_label(request),
            mission_id="*",
            detail={"pillar_id": minted["id"], "pillar_name": name},
        )
        return JSONResponse(
            status_code=201,
            content={
                "ok": True,
                "pillar": {
                    "id": minted["id"],
                    "name": minted["name"],
                    "platform": minted["platform"],
                    "token": minted["token"],
                    "scope": "blackboard/0 (D22)",
                },
            },
        )

    @app.delete("/api/blackboard/pillars/{pillar_id}")
    async def blackboard_revoke_pillar(pillar_id: str, request: Request):
        if (denied := _disabled_response()) is not None:
            return denied
        store = devices_provider()
        target = next(
            (
                d
                for d in store.list_devices()
                if d.id == pillar_id
                and d.platform == PILLAR_BLACKBOARD_PLATFORM
                and getattr(d, "revoked_at", None) is None
            ),
            None,
        )
        if target is None:
            return JSONResponse(status_code=404, content={"error": "unknown blackboard pillar credential"})
        store.revoke(pillar_id)
        _manager()._audit(
            "pillar_credential_revoked",
            actor=_actor_label(request),
            mission_id="*",
            detail={"pillar_id": pillar_id, "pillar_name": target.name},
        )
        return {"ok": True, "revoked": pillar_id}
