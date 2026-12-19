"""Owner-only REST routes for declarative Bots roster, CRUD, and guarded runner (WP-X.48).

Every route here is classified ``OPERATOR_ONLY`` in ``web/route_access.py``:
scoped devices and advisory pillars are refused 403 by the default-deny gate.

Routes:
- ``GET    /api/bots``                  — list validated bot packages, spend, grant counts & load errors
- ``POST   /api/bots``                  — create a validated bot manifest (atomic 0600, folder-confined)
- ``POST   /api/bots/reload``           — re-scan and validate bot manifests from disk
- ``GET    /api/bots/{bot_id}``         — inspect one bot (with detail/soul/routines/spend) + bot grants
- ``PUT    /api/bots/{bot_id}``         — update a bot manifest (confirm: true required on power widening)
- ``DELETE /api/bots/{bot_id}``         — delete bot + revoke its grants (keep data unless purge + confirm)
- ``POST   /api/bots/{bot_id}/enable``  — enable a bot manifest
- ``POST   /api/bots/{bot_id}/disable`` — disable a bot manifest and cancel active runs
- ``POST   /api/bots/{bot_id}/run``     — execute one guarded bot turn (manual prompt or declared routine)
- ``DELETE /api/bots/{bot_id}/grants``  — revoke all remembered grants scoped strictly to ``bot_id``
- ``PUT    /api/bots/{bot_id}/grants/{grant_id}/run-mode`` — set a bot grant's run mode (``attended`` | ``unattended``; confirm required for ``unattended``)

All imports from :mod:`prometheus.bots` remain lazy inside functions so booting
Prometheus without bots never imports ``prometheus.bots`` (WP-X.48 D3).
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from prometheus.config.paths import config_dir_path
from prometheus.engine import pause as _pause
from prometheus.memory.session_kind import BOT_ID_PATTERN, bot_id_from_session

logger = logging.getLogger(__name__)


def _get_gate(app: FastAPI) -> Any | None:
    queue = getattr(app.state, "approval_queue", None)
    if queue is not None:
        gate = getattr(queue, "_security_gate", None)
        if gate is not None:
            return gate
    return getattr(app.state, "security_gate", None)


def _serialize_grant(g: Any) -> dict[str, Any]:
    run_mode = getattr(g, "run_mode", "attended") or "attended"
    return {
        "id": g.grant_id,
        "kind": g.kind,
        "value": g.value,
        "tool": g.tool_name,
        "scope": g.scope,
        "bot_id": g.bot_id,
        "run_mode": run_mode,
        "applies_to_unattended": run_mode == "unattended",
        "created_at": g.created_at,
        "request_id": g.request_id,
        "describes": g.describe(),
    }


def _bot_grants(gate: Any | None, bot_id: str) -> list[dict[str, Any]]:
    if gate is None or not hasattr(gate, "list_grants"):
        return []
    return [
        _serialize_grant(g)
        for g in gate.list_grants()
        if getattr(g, "bot_id", None) == bot_id
    ]


def _has_bot_manifest_files(bots_dir: Path) -> bool:
    """Pure pathlib probe — returns True iff *bots_dir* contains any YAML manifest file."""
    try:
        if not bots_dir.is_dir():
            return False
        for child in bots_dir.iterdir():
            if child.is_symlink():
                continue
            if child.is_file() and child.suffix in (".yaml", ".yml"):
                return True
            if child.is_dir():
                for name in ("bot.yaml", "bot.yml"):
                    cand = child / name
                    if cand.is_file() and not cand.is_symlink():
                        return True
    except OSError:
        return False
    return False


def _serialize_bot(
    manifest: Any,
    *,
    ledger: Any,
    grants_count: int,
    paused: bool,
    include_detail: bool = False,
    bot_root: Path | None = None,
    last_run: Mapping[str, Any] | None = None,
    pending_approvals_count: int = 0,
) -> dict[str, Any]:
    spent = ledger.spent_today(manifest.id)
    remaining = ledger.remaining_usd(manifest.id, manifest.limits.spend_daily_usd)
    ns = manifest.memory_namespace()
    routines_out = []
    for r in manifest.routines:
        item: dict[str, Any] = {
            "id": r.id,
            "schedule": r.schedule,
            "enabled": r.enabled,
        }
        if include_detail:
            item["prompt"] = r.prompt
        routines_out.append(item)
    watch_folders_out = []
    for w in getattr(manifest, "watch_folders", ()) or ():
        w_item: dict[str, Any] = {
            "id": w.id,
            "path": w.path,
            "glob": w.glob,
            "enabled": w.enabled,
            "cooldown_seconds": w.cooldown_seconds,
        }
        if include_detail:
            w_item["prompt"] = w.prompt
        watch_folders_out.append(w_item)

    payload: dict[str, Any] = {
        "id": manifest.id,
        "name": manifest.name,
        "deployment": manifest.deployment,
        "exposure": manifest.exposure,
        "memory": manifest.memory,
        "approval_mode": getattr(manifest, "approval_mode", "fail"),
        "can_read_main_memory": ns.can_read_main_memory,
        "can_write_main_memory": ns.can_write_main_memory,
        "profile": manifest.profile,
        "enabled": manifest.enabled,
        "paused": paused,
        "group": getattr(manifest, "group", None),
        "tags": list(getattr(manifest, "tags", ()) or ()),
        "workspace": str(manifest.workspace),
        "model": {
            "backend": manifest.model.backend,
            "plan": manifest.model.plan,
            "model": manifest.model.model,
        },
        "limits": {
            "spend_daily_usd": manifest.limits.spend_daily_usd,
            "max_turns_per_run": manifest.limits.max_turns_per_run,
        },
        "spent_today_usd": round(spent, 4),
        "remaining_usd": round(remaining, 4),
        "grants_count": grants_count,
        "pending_approvals_count": max(0, int(pending_approvals_count)),
        "last_run_at": (
            last_run.get("finished_at")
            if isinstance(last_run, Mapping) and last_run.get("finished_at") is not None
            else (last_run.get("started_at") if isinstance(last_run, Mapping) else None)
        ),
        "last_status": (
            last_run.get("status") if isinstance(last_run, Mapping) else None
        ),
        "last_routine": (
            last_run.get("routine_id") if isinstance(last_run, Mapping) else None
        ),
        "allowed_tools": list(manifest.allowed_tools),
        "mcp_tools": list(getattr(manifest, "mcp_tools", ()) or ()),
        "skills": list(getattr(manifest, "skills", ()) or ()),
        "extra_critical": {
            "tools": list(manifest.extra_critical.tools),
            "commands": list(manifest.extra_critical.commands),
            "paths": list(manifest.extra_critical.paths),
        },
        "routines": routines_out,
        "watch_folders": watch_folders_out,
    }
    if include_detail:
        payload["soul"] = manifest.soul
        try:
            from prometheus.bots.manifest import resolve_bot_soul

            payload["soul_text"] = resolve_bot_soul(manifest, bot_root=bot_root)
        except Exception:  # noqa: BLE001
            payload["soul_text"] = ""
    return payload


def register_bots_routes(
    app: FastAPI,
    *,
    config_provider: Callable[[], dict[str, Any]],
    bots_dir: Path | None = None,
) -> None:
    """Register owner-only ``/api/bots*`` roster, CRUD, and runner routes on *app*."""

    def _resolved_bots_dir() -> Path:
        return bots_dir if bots_dir is not None else (config_dir_path() / "bots")

    def _registry_and_ledger(*, reload_manifests: bool = False) -> tuple[Any, Any]:
        # Lazy import preserves WP-X.48 D3: booting Prometheus or constructing the
        # FastAPI app never imports prometheus.bots until an /api/bots route runs.
        from prometheus.bots import (
            BotRegistry,
            BotSpendLedger,
            default_spend_ledger_path,
        )

        cfg = config_provider() or {}
        reg = getattr(app.state, "bot_registry", None)
        if not isinstance(reg, BotRegistry):
            reg = BotRegistry(
                bots_dir=_resolved_bots_dir(),
                config=cfg,
                env=os.environ,
            )
            reg.reload()
            app.state.bot_registry = reg
        elif reload_manifests:
            reg.reload(config=cfg, env=os.environ)
        ledger = getattr(app.state, "bot_spend_ledger", None)
        if not isinstance(ledger, BotSpendLedger):
            ledger = BotSpendLedger(db_path=default_spend_ledger_path())
            app.state.bot_spend_ledger = ledger
        return reg, ledger

    def _get_confirm_store() -> Any:
        from prometheus.bots import BotConfirmTokenStore

        store = getattr(app.state, "bot_confirm_tokens", None)
        if not isinstance(store, BotConfirmTokenStore):
            store = BotConfirmTokenStore()
            app.state.bot_confirm_tokens = store
        return store

    def _confirm_409(exc: Any) -> JSONResponse:
        content: dict[str, Any] = {
            "error": str(exc),
            "code": exc.code,
            "reasons": list(exc.reasons),
        }
        tok = getattr(exc, "confirm_token", None)
        if tok:
            content["confirm_token"] = tok
            content["confirm_expires_in_seconds"] = getattr(exc, "expires_in_seconds", 300)
        return JSONResponse(status_code=409, content=content)

    def _get_runner(*, reload_manifests: bool = False) -> Any:
        from prometheus.bots import BotRunner

        reg, ledger = _registry_and_ledger(reload_manifests=reload_manifests)
        runner = getattr(app.state, "bot_runner", None)
        if not isinstance(runner, BotRunner):
            runner = BotRunner(
                registry=reg,
                spend_ledger=ledger,
                config_provider=config_provider,
                app=app,
            )
            app.state.bot_runner = runner
        else:
            runner.registry = reg
            runner.spend_ledger = ledger
        return runner

    def _ensure_scheduler_running() -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        from prometheus.bots import BotFolderWatchScheduler, BotRoutineScheduler

        routine_task = getattr(app.state, "bot_routine_task", None)
        folder_task = getattr(app.state, "bot_folder_watch_task", None)
        need_routine = routine_task is None or routine_task.done()
        need_folder = folder_task is None or folder_task.done()
        if not need_routine and not need_folder:
            return

        runner = _get_runner(reload_manifests=True)
        if need_routine:
            scheduler = getattr(app.state, "bot_routine_scheduler", None)
            if not isinstance(scheduler, BotRoutineScheduler):
                scheduler = BotRoutineScheduler(runner)
                app.state.bot_routine_scheduler = scheduler
            app.state.bot_routine_task = loop.create_task(
                scheduler.run_loop(),
                name="prometheus-bot-routine-scheduler",
            )
        if need_folder:
            folder_sched = getattr(app.state, "bot_folder_watch_scheduler", None)
            if not isinstance(folder_sched, BotFolderWatchScheduler):
                folder_sched = BotFolderWatchScheduler(runner)
                app.state.bot_folder_watch_scheduler = folder_sched
            app.state.bot_folder_watch_task = loop.create_task(
                folder_sched.run_loop(),
                name="prometheus-bot-folder-watch-scheduler",
            )

    async def _run_bot_session_turn(
        session_id: str,
        base_ctx: Any,
        coro_factory: Callable[[Any, dict[str, Any]], Awaitable[tuple[Any, Any]]],
    ) -> Any:
        """Lazy hook attached to ``app.state`` and ``ws_bridge`` for ``bot:<id>:*`` chats.

        Runs the owner's chat turn strictly inside :class:`BotRunGuard`, builds a per-bot
        isolated ``LoopContext`` (persona soul, workspace, held profile ∩ allowed_tools),
        and persists real multi-round token usage into the daemon's ``BotSpendLedger``
        even on error, turn cap, or cancellation.
        """
        clean_sid = session_id.strip() if isinstance(session_id, str) else ""
        bid = bot_id_from_session(clean_sid)
        if bid is None:
            from prometheus.bots import BotManifestError

            raise BotManifestError(f"malformed bot session id: {session_id!r}")
        from prometheus.bots import BotTurnExecution, build_bot_loop_context

        runner = _get_runner(reload_manifests=True)

        async def _inner(
            manifest: Any,
            soul_text: str,
            effective_max_turns: int,
            guarded_sid: str,
            partial_usage: dict[str, Any],
        ) -> tuple[Any, BotTurnExecution]:
            manifest.workspace.mkdir(parents=True, exist_ok=True)
            bot_ctx = (
                build_bot_loop_context(
                    base_ctx,
                    manifest,
                    session_id=guarded_sid,
                    effective_max_turns=effective_max_turns,
                    soul_text=soul_text,
                    delegated_by="owner",
                    spend_ledger=partial_usage.get("spend_ledger"),
                    run_id=partial_usage.get("run_id"),
                    config=partial_usage.get("config"),
                    unattended=False,
                )
                if base_ctx is not None
                else None
            )
            from contextlib import nullcontext

            from prometheus.engine.tool_context import bot_budget_meter_context

            budget_meter: Any = None
            if bot_ctx is not None:
                prov = getattr(bot_ctx, "provider", None)
                is_proxied = prov is not None and hasattr(prov, "recorded_cost_usd") and hasattr(prov, "_provider")
                if is_proxied:
                    budget_meter = prov
                partial_usage["model"] = str(getattr(bot_ctx, "model", "") or manifest.model.model or "")
                partial_usage["provider_obj"] = getattr(prov, "_provider", prov) if is_proxied else prov
                partial_usage["billed_by_proxy"] = False
            meter_cm = bot_budget_meter_context(budget_meter) if budget_meter is not None else nullcontext()
            with meter_cm:
                result = await coro_factory(bot_ctx, partial_usage)
            reply_text = ""
            usage = None
            if isinstance(result, tuple) and len(result) >= 2:
                reply_text = str(result[0] or "")
                usage = result[1]
            acc_in = max(0, int(partial_usage.get("input_tokens") or 0))
            acc_out = max(0, int(partial_usage.get("output_tokens") or 0))
            if acc_in == 0 and acc_out == 0 and usage is not None:
                acc_in = max(0, int(getattr(usage, "input_tokens", 0) or 0))
                acc_out = max(0, int(getattr(usage, "output_tokens", 0) or 0))
            prov_after = getattr(bot_ctx, "provider", None) if bot_ctx is not None else None
            proxy_billed = bool(
                prov_after is not None and int(getattr(prov_after, "calls_billed", 0) or 0) > 0
            )
            partial_usage["billed_by_proxy"] = proxy_billed
            if proxy_billed and prov_after is not None:
                execution = BotTurnExecution(
                    reply=reply_text,
                    model=str(
                        partial_usage.get("model")
                        or getattr(bot_ctx, "model", "")
                        or manifest.model.model
                        or ""
                    ),
                    input_tokens=int(getattr(prov_after, "recorded_input_tokens", 0) or acc_in),
                    output_tokens=int(getattr(prov_after, "recorded_output_tokens", 0) or acc_out),
                    provider_obj=getattr(prov_after, "_provider", prov_after),
                    cost_usd_override=float(getattr(prov_after, "recorded_cost_usd", 0.0)),
                )
            else:
                execution = BotTurnExecution(
                    reply=reply_text,
                    model=str(
                        partial_usage.get("model")
                        or getattr(bot_ctx, "model", "")
                        or manifest.model.model
                        or ""
                    ),
                    input_tokens=acc_in,
                    output_tokens=acc_out,
                    provider_obj=getattr(prov_after, "_provider", prov_after) if prov_after is not None else None,
                )
            return result, execution

        return await runner.run_guarded_session_turn(bid, clean_sid, _inner)

    def _make_bot_compaction_meter(bot_id: str) -> Any | None:
        """Lazy factory returning a per-bot budget meter for background ``bot:*`` LCM compaction."""
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return None
        import uuid as _uuid

        from prometheus.bots.runner import _BotBudgetProviderProxy

        reg, ledger = _registry_and_ledger(reload_manifests=True)
        manifest = reg.get(bot_id)
        if manifest is None or not manifest.enabled:
            return None
        return _BotBudgetProviderProxy(
            None,
            manifest=manifest,
            spend_ledger=ledger,
            run_id=f"compact-{_uuid.uuid4().hex[:12]}",
        )

    app.state.run_bot_session_turn = _run_bot_session_turn
    app.state.start_bot_routine_scheduler = _ensure_scheduler_running
    app.state._bots_dir_resolver = _resolved_bots_dir
    app.state.bot_budget_meter_factory = _make_bot_compaction_meter
    for _attr in ("session_mgr", "session_manager"):
        _sm = getattr(app.state, _attr, None)
        if _sm is not None and hasattr(_sm, "bot_budget_meter_factory"):
            _sm.bot_budget_meter_factory = _make_bot_compaction_meter

    def _last_run_for(bot_id: str) -> dict[str, Any] | None:
        runner = getattr(app.state, "bot_runner", None)
        if runner is not None and hasattr(runner, "last_run"):
            rec = runner.last_run(bot_id)
            if isinstance(rec, dict):
                return rec
        scheduler = getattr(app.state, "bot_routine_scheduler", None)
        if scheduler is not None and hasattr(scheduler, "history"):
            for item in reversed(scheduler.history):
                if isinstance(item, dict) and item.get("bot_id") == bot_id:
                    return item
        return None

    def _pending_approvals_for(bot_id: str) -> int:
        queue = getattr(app.state, "approval_queue", None)
        if queue is None or not hasattr(queue, "list_pending"):
            return 0
        try:
            return sum(
                1 for a in queue.list_pending() if getattr(a, "bot_id", None) == bot_id
            )
        except Exception:  # noqa: BLE001
            return 0

    async def _cancel_and_withdraw_bot(bot_id: str, *, why: str) -> tuple[int, list[str]]:
        runner = getattr(app.state, "bot_runner", None)
        cancelled = runner.cancel_bot(bot_id) if runner is not None and hasattr(runner, "cancel_bot") else 0
        queue = getattr(app.state, "approval_queue", None)
        withdrawn: list[str] = []
        if queue is not None and hasattr(queue, "withdraw_bot"):
            try:
                withdrawn = await queue.withdraw_bot(bot_id, why=why)
            except Exception:  # noqa: BLE001 - best-effort withdrawal
                logger.warning("failed to withdraw pending approvals for bot %s", bot_id, exc_info=True)
        return cancelled, withdrawn

    def _roster_payload(*, reload_manifests: bool) -> dict[str, Any]:
        reg, ledger = _registry_and_ledger(reload_manifests=reload_manifests)
        manifests, errors = reg.snapshot()
        gate = _get_gate(app)
        paused = _pause.current() is not None
        bots = [
            _serialize_bot(
                m,
                ledger=ledger,
                grants_count=len(_bot_grants(gate, m.id)),
                paused=paused,
                include_detail=False,
                last_run=_last_run_for(m.id),
                pending_approvals_count=_pending_approvals_for(m.id),
            )
            for m in manifests
        ]
        return {
            "bots": bots,
            "errors": errors,
            "paused": paused,
            "bots_dir": str(reg.bots_dir),
        }

    @app.get("/api/bots")
    async def list_bots() -> Any:
        return _roster_payload(reload_manifests=True)

    @app.post("/api/bots/reload")
    async def reload_bots() -> Any:
        return _roster_payload(reload_manifests=True)

    @app.post("/api/bots")
    async def create_bot_route(request: Request) -> Any:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})

        from prometheus.bots import (
            BotAlreadyExistsError,
            BotManifestError,
            BotPlanNotAllowedError,
            create_bot,
        )

        reg, ledger = _registry_and_ledger(reload_manifests=True)
        cfg = config_provider() or {}
        try:
            manifest = create_bot(
                reg.bots_dir,
                body,
                config=cfg,
                env=os.environ,
            )
        except BotAlreadyExistsError as exc:
            return JSONResponse(status_code=409, content={"error": str(exc), "code": "already_exists"})
        except BotPlanNotAllowedError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc), "code": "plan_not_allowed"})
        except BotManifestError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        reg.reload(config=cfg, env=os.environ)
        if manifest.routines or getattr(manifest, "watch_folders", ()):
            _ensure_scheduler_running()
        gate = _get_gate(app)
        paused = _pause.current() is not None
        grants = _bot_grants(gate, manifest.id)
        return JSONResponse(
            status_code=201,
            content={
                "ok": True,
                "bot": _serialize_bot(
                    manifest,
                    ledger=ledger,
                    grants_count=len(grants),
                    paused=paused,
                    include_detail=True,
                    bot_root=reg.bots_dir / manifest.id,
                    last_run=_last_run_for(manifest.id),
                ),
            },
        )

    @app.get("/api/bots/{bot_id}")
    async def get_bot(bot_id: str) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        reg, ledger = _registry_and_ledger(reload_manifests=True)
        manifest = reg.get(bot_id)
        if manifest is None:
            return JSONResponse(status_code=404, content={"error": f"unknown bot: {bot_id!r}"})
        gate = _get_gate(app)
        paused = _pause.current() is not None
        grants = _bot_grants(gate, manifest.id)
        return {
            "bot": _serialize_bot(
                manifest,
                ledger=ledger,
                grants_count=len(grants),
                paused=paused,
                include_detail=True,
                bot_root=reg.bots_dir / manifest.id,
                last_run=_last_run_for(manifest.id),
                pending_approvals_count=_pending_approvals_for(manifest.id),
            ),
            "grants": grants,
            "recent_spend": ledger.recent_entries(manifest.id, limit=20),
            "paused": paused,
        }

    @app.put("/api/bots/{bot_id}")
    async def update_bot_route(bot_id: str, request: Request) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})

        confirm = body.get("confirm") is True
        raw_token = body.get("confirm_token")
        confirm_token = raw_token if isinstance(raw_token, str) else None
        from prometheus.bots import (
            BotConfirmationRequiredError,
            BotManifestError,
            BotNotFoundError,
            BotPlanNotAllowedError,
            update_bot,
        )

        reg, ledger = _registry_and_ledger(reload_manifests=True)
        cfg = config_provider() or {}
        try:
            manifest, widening = update_bot(
                reg.bots_dir,
                bot_id,
                body,
                confirm=confirm,
                confirm_token=confirm_token,
                confirm_store=_get_confirm_store(),
                config=cfg,
                env=os.environ,
            )
        except BotNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})
        except BotConfirmationRequiredError as exc:
            return _confirm_409(exc)
        except BotPlanNotAllowedError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc), "code": "plan_not_allowed"})
        except BotManifestError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        reg.reload(config=cfg, env=os.environ)
        if (
            not manifest.enabled
            or manifest.approval_mode != "ask"
            or manifest.exposure != "internal"
        ):
            await _cancel_and_withdraw_bot(
                bot_id,
                why=f"bot {bot_id!r} was updated (disabled or tightened)",
            )
        if (manifest.routines or getattr(manifest, "watch_folders", ())) and manifest.enabled:
            _ensure_scheduler_running()
        gate = _get_gate(app)
        paused = _pause.current() is not None
        grants = _bot_grants(gate, manifest.id)
        return {
            "ok": True,
            "widening_confirmed": widening,
            "bot": _serialize_bot(
                manifest,
                ledger=ledger,
                grants_count=len(grants),
                paused=paused,
                include_detail=True,
                bot_root=reg.bots_dir / manifest.id,
                last_run=_last_run_for(manifest.id),
                pending_approvals_count=_pending_approvals_for(manifest.id),
            ),
        }

    @app.delete("/api/bots/{bot_id}")
    async def delete_bot_route(bot_id: str, request: Request) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        if "purge" in request.query_params or "confirm" in request.query_params:
            return JSONResponse(
                status_code=400,
                content={"error": "purge and confirm must be passed as booleans in the JSON body, not query parameters"},
            )

        purge = False
        confirm = False
        confirm_token: str | None = None
        raw_body = await request.body()
        if raw_body.strip():
            # purge, confirm & confirm_token are accepted strictly in the JSON body (never query strings).
            try:
                body = await request.json()
            except Exception:
                return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
            if not isinstance(body, dict):
                return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
            purge = body.get("purge", False)
            confirm = body.get("confirm", False)
            raw_tok = body.get("confirm_token")
            if not isinstance(purge, bool):
                return JSONResponse(status_code=400, content={"error": "purge must be a boolean"})
            if not isinstance(confirm, bool):
                return JSONResponse(status_code=400, content={"error": "confirm must be a boolean"})
            if raw_tok is not None and not isinstance(raw_tok, str):
                return JSONResponse(status_code=400, content={"error": "confirm_token must be a string"})
            confirm_token = raw_tok

        from prometheus.bots import (
            BotConfirmationRequiredError,
            BotManifestError,
            BotNotFoundError,
            delete_bot,
        )

        reg, _ledger = _registry_and_ledger(reload_manifests=True)
        gate = _get_gate(app)
        cfg = config_provider() or {}
        try:
            result = delete_bot(
                reg.bots_dir,
                bot_id,
                purge=purge,
                confirm=confirm,
                confirm_token=confirm_token,
                confirm_store=_get_confirm_store(),
                gate=gate,
            )
        except BotNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})
        except BotConfirmationRequiredError as exc:
            return _confirm_409(exc)
        except BotManifestError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        cancelled, _withdrawn = await _cancel_and_withdraw_bot(
            bot_id,
            why=f"bot {bot_id!r} was deleted",
        )
        reg.reload(config=cfg, env=os.environ)
        result["cancelled_runs"] = cancelled
        return result

    @app.post("/api/bots/{bot_id}/enable")
    async def enable_bot_route(bot_id: str, request: Request) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        confirm = False
        confirm_token: str | None = None
        raw_body = await request.body()
        if raw_body.strip():
            try:
                body = await request.json()
            except Exception:
                return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
            if not isinstance(body, dict):
                return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
            raw_confirm = body.get("confirm", False)
            if not isinstance(raw_confirm, bool):
                return JSONResponse(status_code=400, content={"error": "confirm must be a boolean"})
            confirm = raw_confirm
            raw_tok = body.get("confirm_token")
            if raw_tok is not None and not isinstance(raw_tok, str):
                return JSONResponse(status_code=400, content={"error": "confirm_token must be a string"})
            confirm_token = raw_tok

        from prometheus.bots import (
            BotConfirmationRequiredError,
            BotManifestError,
            BotNotFoundError,
            BotPlanNotAllowedError,
            set_bot_enabled,
        )

        reg, ledger = _registry_and_ledger(reload_manifests=True)
        cfg = config_provider() or {}
        try:
            manifest = set_bot_enabled(
                reg.bots_dir,
                bot_id,
                enabled=True,
                confirm=confirm,
                confirm_token=confirm_token,
                confirm_store=_get_confirm_store(),
                config=cfg,
                env=os.environ,
            )
        except BotNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})
        except BotConfirmationRequiredError as exc:
            return _confirm_409(exc)
        except BotPlanNotAllowedError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc), "code": "plan_not_allowed"})
        except BotManifestError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        reg.reload(config=cfg, env=os.environ)
        if manifest.routines or getattr(manifest, "watch_folders", ()):
            _ensure_scheduler_running()
        gate = _get_gate(app)
        paused = _pause.current() is not None
        grants = _bot_grants(gate, manifest.id)
        return {
            "ok": True,
            "bot": _serialize_bot(
                manifest,
                ledger=ledger,
                grants_count=len(grants),
                paused=paused,
                include_detail=True,
                bot_root=reg.bots_dir / manifest.id,
                last_run=_last_run_for(manifest.id),
                pending_approvals_count=_pending_approvals_for(manifest.id),
            ),
        }

    @app.post("/api/bots/{bot_id}/disable")
    async def disable_bot_route(bot_id: str) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        from prometheus.bots import (
            BotManifestError,
            BotNotFoundError,
            set_bot_enabled,
        )

        reg, ledger = _registry_and_ledger(reload_manifests=True)
        cfg = config_provider() or {}
        try:
            manifest = set_bot_enabled(
                reg.bots_dir,
                bot_id,
                enabled=False,
                config=cfg,
                env=os.environ,
            )
        except BotNotFoundError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})
        except BotManifestError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        cancelled, _withdrawn = await _cancel_and_withdraw_bot(
            bot_id,
            why=f"bot {bot_id!r} was disabled",
        )
        reg.reload(config=cfg, env=os.environ)
        gate = _get_gate(app)
        paused = _pause.current() is not None
        grants = _bot_grants(gate, manifest.id)
        return {
            "ok": True,
            "cancelled_runs": cancelled,
            "bot": _serialize_bot(
                manifest,
                ledger=ledger,
                grants_count=len(grants),
                paused=paused,
                include_detail=True,
                bot_root=reg.bots_dir / manifest.id,
                last_run=_last_run_for(manifest.id),
                pending_approvals_count=_pending_approvals_for(manifest.id),
            ),
        }

    @app.post("/api/bots/{bot_id}/run")
    async def run_bot_route(bot_id: str, request: Request) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        if _pause.current() is not None:
            return JSONResponse(
                status_code=423,
                content={"error": "paused", "detail": "Prometheus is paused; bots cannot run until resumed"},
            )
        try:
            raw = await request.body()
            body = await request.json() if raw.strip() else {}
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})

        routine_id = body.get("routine_id")
        prompt = body.get("prompt")
        session_suffix = body.get("session_suffix") or "main"
        requested_max_turns = body.get("max_turns")
        attended = body.get("attended", False)

        if routine_id is not None and (not isinstance(routine_id, str) or not routine_id.strip()):
            return JSONResponse(status_code=400, content={"error": "routine_id must be a non-empty string"})
        if not isinstance(session_suffix, str) or not session_suffix.strip():
            return JSONResponse(status_code=400, content={"error": "session_suffix must be a non-empty string"})
        if not isinstance(attended, bool):
            return JSONResponse(status_code=400, content={"error": "attended must be a boolean"})
        if requested_max_turns is not None and (
            isinstance(requested_max_turns, bool)
            or not isinstance(requested_max_turns, int)
            or requested_max_turns < 1
        ):
            return JSONResponse(status_code=400, content={"error": "max_turns must be a positive integer"})

        from prometheus.bots import (
            BotBudgetExceededError,
            BotManifestError,
            BotPlanNotAllowedError,
        )

        runner = _get_runner(reload_manifests=True)
        try:
            if routine_id:
                result = await runner.run_routine(
                    bot_id,
                    routine_id.strip(),
                    requested_max_turns=requested_max_turns,
                )
            else:
                if not isinstance(prompt, str) or not prompt.strip():
                    return JSONResponse(
                        status_code=400,
                        content={"error": "prompt (or routine_id) is required"},
                    )
                result = await runner.run_turn(
                    bot_id,
                    prompt.strip(),
                    session_suffix=session_suffix.strip(),
                    requested_max_turns=requested_max_turns,
                    unattended=not attended,
                )
        except _pause.Paused as exc:
            return JSONResponse(status_code=423, content={"error": "paused", "detail": str(exc)})
        except asyncio.TimeoutError:
            return JSONResponse(
                status_code=504,
                content={"error": "timeout", "detail": f"bot {bot_id!r} run timed out"},
            )
        except BotBudgetExceededError as exc:
            return JSONResponse(status_code=402, content={"error": "budget_exceeded", "detail": str(exc)})
        except BotPlanNotAllowedError as exc:
            return JSONResponse(status_code=422, content={"error": "plan_not_allowed", "detail": str(exc)})
        except LookupError as exc:
            return JSONResponse(status_code=404, content={"error": str(exc)})
        except (BotManifestError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        except RuntimeError as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})

        return result.to_dict()

    @app.delete("/api/bots/{bot_id}/grants")
    async def revoke_bot_grants(bot_id: str) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        reg, _ledger = _registry_and_ledger(reload_manifests=True)
        gate = _get_gate(app)
        matching = (
            [g for g in gate.list_grants() if getattr(g, "bot_id", None) == bot_id]
            if gate is not None and hasattr(gate, "list_grants")
            else []
        )
        # Allow revoking orphaned grants even if the bot manifest was removed or broken.
        if reg.get(bot_id) is None and not matching:
            return JSONResponse(status_code=404, content={"error": f"unknown bot: {bot_id!r}"})
        if gate is None:
            return {"ok": True, "bot_id": bot_id, "revoked_count": 0, "revoked_ids": []}
        revoked_ids: list[str] = []
        for g in matching:
            if gate.remove_grant(g.grant_id):
                revoked_ids.append(g.grant_id)
        return {
            "ok": True,
            "bot_id": bot_id,
            "revoked_count": len(revoked_ids),
            "revoked_ids": revoked_ids,
        }

    @app.put("/api/bots/{bot_id}/grants/{grant_id}/run-mode")
    async def set_bot_grant_run_mode_route(bot_id: str, grant_id: str, request: Request) -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        clean_grant_id = grant_id.strip() if isinstance(grant_id, str) else ""
        if not clean_grant_id:
            return JSONResponse(status_code=400, content={"error": "grant_id is required"})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})

        unknown_keys = set(body.keys()) - {"run_mode", "confirm", "confirm_token"}
        if unknown_keys:
            return JSONResponse(
                status_code=400,
                content={"error": f"unknown key(s): {', '.join(sorted(str(k) for k in unknown_keys))}"},
            )

        run_mode = body.get("run_mode")
        if not isinstance(run_mode, str) or run_mode not in ("attended", "unattended"):
            return JSONResponse(
                status_code=400,
                content={"error": "run_mode must be 'attended' or 'unattended'"},
            )
        raw_confirm = body.get("confirm", False)
        if not isinstance(raw_confirm, bool):
            return JSONResponse(status_code=400, content={"error": "confirm must be a boolean"})
        raw_tok = body.get("confirm_token")
        if raw_tok is not None and not isinstance(raw_tok, str):
            return JSONResponse(status_code=400, content={"error": "confirm_token must be a string"})

        gate = _get_gate(app)
        if gate is None or not hasattr(gate, "list_grants"):
            return JSONResponse(status_code=404, content={"error": "security gate unavailable"})
        match = next(
            (g for g in gate.list_grants() if g.grant_id == clean_grant_id and getattr(g, "bot_id", None) == bot_id),
            None,
        )
        if match is None:
            return JSONResponse(
                status_code=404,
                content={"error": f"unknown grant {clean_grant_id!r} for bot {bot_id!r}"},
            )

        current_mode = getattr(match, "run_mode", "attended") or "attended"
        if run_mode == "unattended" and current_mode != "unattended":
            from prometheus.permissions.always_ask import is_always_ask as _is_always_ask

            extra_aa = getattr(gate, "_always_ask_tools", ()) or ()
            if _is_always_ask(match.tool_name, is_read_only=False, extra_patterns=extra_aa):
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": f"tool {match.tool_name!r} is always-ask and cannot be promoted to unattended"
                    },
                )
            from prometheus.bots import BotConfirmationRequiredError, canonical_payload_digest

            reasons = [
                f"allowing grant {match.grant_id!r} ({match.describe()}) to apply to scheduled and unattended runs of bot {bot_id!r}"
            ]
            digest = canonical_payload_digest(
                {
                    "bot_id": bot_id,
                    "grant_id": match.grant_id,
                    "kind": match.kind,
                    "value": match.value,
                    "tool": match.tool_name,
                    "scope": match.scope,
                    "args_digest": getattr(match, "args_digest", ""),
                    "widened": getattr(match, "widened", None),
                    "run_mode": "unattended",
                }
            )
            store = _get_confirm_store()
            if not (
                raw_confirm is True
                and store.verify_and_consume(
                    raw_tok,
                    action="grant_run_mode",
                    bot_id=bot_id,
                    reasons=reasons,
                    payload_digest=digest,
                )
            ):
                tok = store.issue(
                    "grant_run_mode",
                    bot_id,
                    reasons,
                    payload_digest=digest,
                )
                return _confirm_409(
                    BotConfirmationRequiredError(
                        "grant_unattended_requires_confirm",
                        reasons,
                        confirm_token=tok,
                        expires_in_seconds=int(store._ttl),
                    )
                )

        try:
            updated = gate.set_grant_run_mode(
                clean_grant_id,
                bot_id=bot_id,
                run_mode=run_mode,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        except OSError as exc:
            return JSONResponse(status_code=500, content={"error": str(exc)})
        if updated is None:
            return JSONResponse(
                status_code=404,
                content={"error": f"unknown grant {clean_grant_id!r} for bot {bot_id!r}"},
            )
        return {
            "ok": True,
            "bot_id": bot_id,
            "grant": _serialize_grant(updated),
        }

    @app.get("/api/bots/{bot_id}/files")
    async def list_bot_files_route(bot_id: str, path: str = "") -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        reg, _ledger = _registry_and_ledger(reload_manifests=True)
        manifest = reg.get(bot_id)
        if manifest is None:
            return JSONResponse(status_code=404, content={"error": f"unknown bot: {bot_id!r}"})
        from prometheus.bots.folder_watch import BotWorkspacePathError, list_bot_workspace_files

        try:
            return await asyncio.to_thread(list_bot_workspace_files, manifest.workspace, path)
        except BotWorkspacePathError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})

    @app.get("/api/bots/{bot_id}/files/read")
    async def read_bot_file_route(bot_id: str, path: str = "") -> Any:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            return JSONResponse(status_code=400, content={"error": f"invalid bot_id: {bot_id!r}"})
        reg, _ledger = _registry_and_ledger(reload_manifests=True)
        manifest = reg.get(bot_id)
        if manifest is None:
            return JSONResponse(status_code=404, content={"error": f"unknown bot: {bot_id!r}"})
        from prometheus.bots.folder_watch import BotWorkspacePathError, read_bot_workspace_file

        try:
            return await asyncio.to_thread(read_bot_workspace_file, manifest.workspace, path)
        except BotWorkspacePathError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})


def attach_bridge(app: FastAPI, bridge: Any) -> None:
    """Attach the lazy bot-session runner hook to *bridge* and wire lazy scheduler lifecycle.

    Uses zero top-level ``prometheus.bots`` imports: on daemon startup, checks with pure
    ``pathlib`` whether any bot manifests exist on disk before starting the routine scheduler.
    """
    hook = getattr(app.state, "run_bot_session_turn", None)
    if hook is not None:
        bridge.bot_session_runner = hook
    meter_factory = getattr(app.state, "bot_budget_meter_factory", None)
    if meter_factory is not None:
        for _sm in (
            getattr(bridge, "session_mgr", None),
            getattr(app.state, "session_mgr", None),
            getattr(app.state, "session_manager", None),
        ):
            if _sm is not None and hasattr(_sm, "bot_budget_meter_factory"):
                _sm.bot_budget_meter_factory = meter_factory

    async def _on_startup() -> None:
        resolver = getattr(app.state, "_bots_dir_resolver", None)
        resolved_dir = resolver() if callable(resolver) else (config_dir_path() / "bots")
        if _has_bot_manifest_files(resolved_dir):
            starter = getattr(app.state, "start_bot_routine_scheduler", None)
            if callable(starter):
                starter()

    async def _on_shutdown() -> None:
        for attr in ("bot_routine_task", "bot_folder_watch_task"):
            task = getattr(app.state, attr, None)
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
        ledger = getattr(app.state, "bot_spend_ledger", None)
        if ledger is not None and hasattr(ledger, "close"):
            try:
                ledger.close()
            except Exception:  # noqa: BLE001
                logger.debug("bot_spend_ledger close failed", exc_info=True)

    app.router.add_event_handler("startup", _on_startup)
    app.router.add_event_handler("shutdown", _on_shutdown)
