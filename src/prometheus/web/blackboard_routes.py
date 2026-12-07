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
from prometheus.blackboard.manager import BlackboardManager, blackboard_routes_enabled
from prometheus.blackboard.task_composer import TaskSpecLockedError

log = logging.getLogger(__name__)

PILLAR_BLACKBOARD_PLATFORM = "pillar:blackboard"

#: Free-form prompt/task keys strictly forbidden on POST /api/blackboard/run (D22).
_FORBIDDEN_RUN_KEYS = frozenset({
    "prompt",
    "task",
    "task_md",
    "instructions",
    "description",
    "command",
    "free_text",
})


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
        mgr = BlackboardManager(
            config_provider=config_provider,
            audit_path=Path(data_dir) / "blackboard_audit.jsonl",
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

        # D22 containment: never accept free-form prompt/task text on /api/blackboard/run.
        forbidden_present = sorted(_FORBIDDEN_RUN_KEYS & set(body.keys()))
        if forbidden_present:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "free_form_task_refused",
                    "detail": (
                        "POST /api/blackboard/run accepts a roadmap item_id only (D22); "
                        f"refused field(s): {', '.join(forbidden_present)}"
                    ),
                },
            )

        repo = str(body.get("repo") or "").strip()
        mission_id = str(body.get("mission_id") or "").strip()
        item_id = str(body.get("item_id") or "").strip()
        worker_kind = str(body.get("worker_kind") or "native").strip()
        acp_agent = body.get("acp_agent")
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
                acp_agent=str(acp_agent) if acp_agent is not None else None,
            )
        except TaskSpecLockedError as exc:
            return JSONResponse(status_code=409, content={"error": str(exc)})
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

        repo = str(body.get("repo") or "").strip()
        mission_id = str(body.get("mission_id") or "").strip()
        item_id = str(body.get("item_id") or "").strip()
        branch = str(body.get("branch") or "").strip()
        intent = body.get("intent")
        if not repo or not mission_id or not item_id or not branch:
            return JSONResponse(
                status_code=400,
                content={"error": "repo, mission_id, item_id, and branch are required"},
            )
        if not isinstance(intent, dict):
            return JSONResponse(
                status_code=400,
                content={"error": "intent object with 'what' and 'why' is required"},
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
                repo=str(body.get("repo") or ""),
                mission_id=str(body.get("mission_id") or ""),
                item_id=str(body.get("item_id") or ""),
                title=str(body.get("title") or ""),
                question=str(body.get("question") or ""),
                resolution=str(body.get("resolution") or ""),
                rationale=str(body.get("rationale") or ""),
                actor=_actor_label(request),
                supersedes=str(body.get("supersedes") or "none"),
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
            esc = await _manager().escalate(
                mission_id=str(body.get("mission_id") or ""),
                item_id=str(body.get("item_id") or ""),
                reason=str(body.get("reason") or ""),
                evidence=str(body.get("evidence") or ""),
                actor=_actor_label(request),
                run_id=str(body["run_id"]) if body.get("run_id") else None,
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
            mission = _manager().create_mission(
                repo=str(body.get("repo") or ""),
                mission_id=str(body.get("mission_id") or ""),
                mission_md=str(body.get("mission_md") or ""),
                roadmap_md=str(body.get("roadmap_md") or ""),
                base_ref=str(body.get("base_ref") or "HEAD"),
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
            result = await _manager().amend_mission_roadmap(
                repo=str(body.get("repo") or ""),
                mission_id=mission_id,
                new_roadmap_md=str(body.get("roadmap_md") or ""),
                actor=_actor_label(request),
            )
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
        name = str(body.get("name") or "").strip()
        if not name or len(name) > 80:
            return JSONResponse(status_code=400, content={"error": "pillar name (1-80 chars) required"})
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
            (d for d in store.list_devices() if d.id == pillar_id and d.platform == PILLAR_BLACKBOARD_PLATFORM),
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
