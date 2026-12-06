"""Owner-only REST routes for outside-agent handoffs and per-project egress policy.

Every route here is classified ``OPERATOR_ONLY`` in ``web/route_access.py``:
scoped devices and advisory pillars are refused 403 by the default-deny gate.

Routes:
- ``GET  /api/handoffs/agents``           — list configured ``acp.clients`` & readiness
- ``GET  /api/handoffs``                  — list handoff drafts & runs
- ``POST /api/handoffs``                  — create draft & return server-compiled brief preview
- ``GET  /api/handoffs/{handoff_id}``     — inspect handoff state, brief preview & delegation chain
- ``POST /api/handoffs/{handoff_id}/send``— confirm ``brief_sha256`` and launch confined agent
- ``POST /api/handoffs/{handoff_id}/cancel`` — cancel handoff and stop outside-agent process group
- ``GET  /api/handoffs/egress/{project_id}`` — inspect project external egress policy
- ``PUT  /api/handoffs/egress/{project_id}`` — opt a project in/out (restricted projects refused 403)
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from prometheus.handoffs.manager import (
    EgressPolicy,
    HandoffError,
    HandoffManager,
)

log = logging.getLogger(__name__)


def _actor_label(request: Request) -> str:
    ident = getattr(request.state, "device_identity", None)
    if ident is None:
        return "owner"
    name = getattr(ident, "name", None) or getattr(ident, "id", None) or "owner"
    return str(name)


def register_handoffs_routes(
    app: FastAPI,
    *,
    config_provider: Callable[[], dict[str, Any]],
    data_dir: str | Path,
) -> None:
    """Register owner-only ``/api/handoffs*`` routes on *app*."""

    def _manager() -> HandoffManager:
        existing = getattr(app.state, "handoff_manager", None)
        if isinstance(existing, HandoffManager):
            return existing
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
                return str(proj.folder)
            norm = raw.lower()
            for p in store.all():
                if p.id.strip().lower() == norm:
                    return str(p.folder)
            return None

        base = Path(data_dir)
        policy = EgressPolicy(
            base / "handoff_egress.json",
            restricted_projects=restricted_projects,
            restricted_paths=restricted_paths,
            security_config_provider=lambda: (
                sec if isinstance((sec := (config_provider() or {}).get("security")), dict) else None
            ),
            chat_project_folder_resolver=_chat_project_folder,
        )
        raw_approval_q = getattr(app.state, "approval_queue", None)
        approval_q = raw_approval_q
        if raw_approval_q is not None and not hasattr(raw_approval_q, "request_approval"):
            from prometheus.permissions.approval_queue import worker_queue

            approval_q = worker_queue(raw_approval_q)
        gate = (
            getattr(app.state, "security_gate", None)
            or getattr(approval_q, "_security_gate", None)
            or getattr(raw_approval_q, "_security_gate", None)
        )
        mgr = HandoffManager(
            config_provider=config_provider,
            egress_policy=policy,
            audit_path=base / "handoff_audit.jsonl",
            checkpoint_store=getattr(app.state, "checkpoint_store", None),
            gate=gate,
            approval_queue=approval_q,
        )
        app.state.handoff_manager = mgr
        return mgr

    def _err(exc: HandoffError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.get("/api/handoffs/agents")
    async def list_handoff_agents() -> Any:
        mgr = _manager()
        try:
            return {"agents": mgr.list_agents()}
        except HandoffError as exc:
            return _err(exc)

    @app.get("/api/handoffs/egress/{project_id}")
    async def get_handoff_egress(project_id: str) -> Any:
        mgr = _manager()
        state = mgr.egress_policy.get(project_id)
        return asdict(state)

    @app.put("/api/handoffs/egress/{project_id}")
    async def set_handoff_egress(project_id: str, request: Request) -> Any:
        mgr = _manager()
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict) or "allow_external" not in body:
            return JSONResponse(
                status_code=400,
                content={"error": "allow_external boolean is required"},
            )
        allow = body["allow_external"]
        if not isinstance(allow, bool):
            return JSONResponse(
                status_code=400,
                content={"error": "allow_external must be a boolean"},
            )
        raw_folder = body.get("folder")
        if raw_folder is not None and not isinstance(raw_folder, str):
            return JSONResponse(
                status_code=400,
                content={"error": "folder must be a string"},
            )
        restricted = body.get("restricted", False)
        if not isinstance(restricted, bool):
            return JSONResponse(
                status_code=400,
                content={"error": "restricted must be a boolean"},
            )
        reason = str(body.get("reason") or "")
        cfg = config_provider() or {}
        sec_cfg = cfg.get("security")
        try:
            state = mgr.egress_policy.set_policy(
                project_id,
                allow_external=allow,
                folder=raw_folder,
                restricted=restricted,
                reason=reason,
                security_config=sec_cfg if isinstance(sec_cfg, dict) else None,
            )
            return asdict(state)
        except HandoffError as exc:
            return _err(exc)

    @app.get("/api/handoffs")
    async def list_handoffs() -> Any:
        mgr = _manager()
        return {"handoffs": mgr.list_handoffs()}

    @app.post("/api/handoffs")
    async def create_handoff_draft(request: Request) -> Any:
        mgr = _manager()
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
        try:
            rec = mgr.create_draft(body)
            return JSONResponse(status_code=201, content=rec.to_dict())
        except HandoffError as exc:
            return _err(exc)

    @app.get("/api/handoffs/{handoff_id}")
    async def get_handoff(handoff_id: str) -> Any:
        mgr = _manager()
        try:
            return mgr.get_handoff(handoff_id).to_dict()
        except HandoffError as exc:
            return _err(exc)

    @app.post("/api/handoffs/{handoff_id}/send")
    async def send_handoff(handoff_id: str, request: Request) -> Any:
        mgr = _manager()
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
        digest = str(body.get("brief_sha256") or "")
        try:
            rec = await mgr.confirm_and_send(
                handoff_id,
                brief_sha256=digest,
                actor=_actor_label(request),
            )
            return rec.to_dict()
        except HandoffError as exc:
            return _err(exc)

    @app.post("/api/handoffs/{handoff_id}/cancel")
    async def cancel_handoff(handoff_id: str) -> Any:
        mgr = _manager()
        try:
            rec = await mgr.cancel(handoff_id)
            return rec.to_dict()
        except HandoffError as exc:
            return _err(exc)
