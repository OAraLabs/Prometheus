"""Bot live execution runner and daemon-side routine scheduler (WP-X.48).

Every bot turn — whether triggered by a scheduled routine, a manual ``POST /api/bots/{id}/run``,
or an owner chat on a ``bot:<id>:*`` session — executes through :class:`BotRunGuard`:

1. Pause Everything check + active turn tracking (cancels mid-run on Pause; resume starts nothing).
2. Live unattended-plan eligibility check (B-5).
3. Persisted UTC-day spend cap enforcement (:class:`BotSpendLedger`) from real usage rows (#987).
4. Per-bot turn cap, ``bot_run_context``, isolated memory/wiki/LCM scope, additive ``extra_critical``,
   confined ``bash`` floor, and approvals labeled with ``bot_id``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from prometheus.bots.manifest import (
    BotManifest,
    BotManifestError,
    resolve_bot_soul,
)
from prometheus.bots.runtime import (
    BotBudgetExceededError,
    BotRegistry,
    BotRunGuard,
    BotSpendLedger,
)
from prometheus.engine import pause as _pause
from prometheus.memory.session_kind import BOT_ID_PATTERN

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BotTurnExecution:
    """Raw output of a single bot turn executor invocation."""

    reply: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    provider: str | None = None
    plan: str | None = None
    billing_mode: str | None = None
    provider_obj: object | None = None
    cost_usd_override: float | None = None


@dataclass(frozen=True)
class BotTurnResult:
    """Completed bot turn receipt returned by :class:`BotRunner`."""

    run_id: str
    bot_id: str
    session_id: str
    reply: str
    model: str
    provider: str | None
    plan: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    spent_today_usd: float
    remaining_usd: float
    routine_id: str | None = None
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": True,
            "run_id": self.run_id,
            "bot_id": self.bot_id,
            "session_id": self.session_id,
            "reply": self.reply,
            "model": self.model,
            "provider": self.provider,
            "plan": self.plan,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "spent_today_usd": round(self.spent_today_usd, 4),
            "remaining_usd": round(self.remaining_usd, 4),
            "routine_id": self.routine_id,
            "status": self.status,
        }


TurnExecutor = Callable[[BotManifest, str, str, int, str], Awaitable[BotTurnExecution]]


def _extract_usage_tokens(usage: Any) -> tuple[int, int]:
    if usage is None:
        return 0, 0
    in_tok = int(
        getattr(usage, "input_tokens", None)
        or getattr(usage, "prompt_tokens", None)
        or (usage.get("input_tokens") if isinstance(usage, Mapping) else 0)
        or 0
    )
    out_tok = int(
        getattr(usage, "output_tokens", None)
        or getattr(usage, "completion_tokens", None)
        or (usage.get("output_tokens") if isinstance(usage, Mapping) else 0)
        or 0
    )
    return max(0, in_tok), max(0, out_tok)


_BOT_FORBIDDEN_TOOLS: frozenset[str] = frozenset(
    {"cron_create", "cron_list", "cron_delete", "sessions_spawn"}
)


def _build_bot_profile(manifest: BotManifest, base_ctx: Any | None = None) -> Any:
    """Build a held, bot-owned ``AgentProfile`` intersecting profile + allowed_tools - forbidden tools."""
    from prometheus.config.profiles import _BUILTINS, AgentProfile

    base_profile = _BUILTINS.get(manifest.profile)
    if base_profile is None and base_ctx is not None:
        resolver = getattr(base_ctx, "profile_resolver", None)
        store = getattr(resolver, "_store", None) if resolver is not None else None
        if store is not None and hasattr(store, "get"):
            try:
                base_profile = store.get(manifest.profile)
            except Exception:  # noqa: BLE001
                base_profile = None

    exclude = set(_BOT_FORBIDDEN_TOOLS)
    if base_profile is not None and getattr(base_profile, "exclude_tools", None):
        exclude.update(base_profile.exclude_tools)

    base_tools: list[str] | None
    if base_profile is None:
        # Unknown profile name fails closed rather than opening all tools.
        base_tools = []
    else:
        base_tools = list(base_profile.tools) if base_profile.tools is not None else None

    if manifest.allowed_tools:
        manifest_allowed = [t for t in manifest.allowed_tools if t not in exclude]
        if base_tools is None:
            effective_tools: list[str] | None = manifest_allowed
        else:
            allowed_set = set(manifest_allowed)
            effective_tools = [t for t in base_tools if t in allowed_set and t not in exclude]
    else:
        if base_tools is None:
            effective_tools = None
        else:
            effective_tools = [t for t in base_tools if t not in exclude]

    return AgentProfile(
        name=f"bot:{manifest.id}:{manifest.profile}",
        description=f"Bot manifest hold for {manifest.id}",
        bootstrap_files=[],
        tools=effective_tools,
        exclude_tools=sorted(exclude),
        held=True,
        bot_owned=True,
    )


def build_bot_loop_context(
    base_ctx: Any,
    manifest: BotManifest,
    *,
    session_id: str,
    effective_max_turns: int,
    soul_text: str,
    delegated_by: str = "owner",
) -> Any:
    """Clone *base_ctx* into an isolated per-bot ``LoopContext`` without mutating *base_ctx*."""
    bot_prompt = (
        f"# Bot Persona: {manifest.name} (`{manifest.id}`)\n\n"
        f"{soul_text}\n\n"
        f"Operating rules:\n"
        f"- You are running as bot `{manifest.id}` in isolated workspace `{manifest.workspace}`.\n"
        f"- Memory mode: `{manifest.memory}` (main memory is never writable by bots).\n"
        f"- Cron management and bot-to-bot messaging are disabled.\n"
    )
    bot_profile = _build_bot_profile(manifest, base_ctx=base_ctx)
    updates: dict[str, Any] = {
        "system_prompt": bot_prompt,
        "cwd": manifest.workspace,
        "max_turns": effective_max_turns,
        "max_tool_iterations": min(
            int(getattr(base_ctx, "max_tool_iterations", effective_max_turns) or effective_max_turns),
            effective_max_turns,
        ),
        "acting_agent": f"bot:{manifest.id}",
        "delegated_by": delegated_by,
    }
    if hasattr(base_ctx, "session_id"):
        updates["session_id"] = session_id
    if hasattr(base_ctx, "workspace_resolver"):
        ws = manifest.workspace
        updates["workspace_resolver"] = lambda _sid, _ws=ws: _ws
    if hasattr(base_ctx, "profile_resolver"):
        updates["profile_resolver"] = lambda *_args, _p=bot_profile: _p
    if manifest.model.model and hasattr(base_ctx, "model"):
        updates["model"] = manifest.model.model
    return dataclasses.replace(base_ctx, **updates)


async def default_app_turn_executor(
    app: Any,
    manifest: BotManifest,
    session_id: str,
    prompt: str,
    effective_max_turns: int,
    soul_text: str,
    *,
    delegated_by: str = "owner",
) -> BotTurnExecution:
    """Execute one bot turn through the daemon's real ``run_loop`` + ``session_mgr``."""
    from prometheus.engine.agent_loop import run_loop

    bridge = getattr(app.state, "ws_bridge", None)
    base_ctx = getattr(bridge, "loop_context", None) if bridge is not None else None
    if base_ctx is None:
        base_ctx = getattr(app.state, "loop_context", None)
    if base_ctx is None:
        raise RuntimeError("bot runner unavailable — daemon loop_context is not wired")

    session_mgr = getattr(bridge, "session_mgr", None) if bridge is not None else None
    if session_mgr is None:
        session_mgr = getattr(app.state, "session_manager", None)

    manifest.workspace.mkdir(parents=True, exist_ok=True)
    bot_ctx = build_bot_loop_context(
        base_ctx,
        manifest,
        session_id=session_id,
        effective_max_turns=effective_max_turns,
        soul_text=soul_text,
        delegated_by=delegated_by,
    )

    session = None
    original_len: int | None = None
    if session_mgr is not None:
        if hasattr(session_mgr, "rehydrate_if_cold"):
            session_mgr.rehydrate_if_cold(session_id)
        session = session_mgr.get_or_create(session_id)
        session.add_user_message(prompt)
        messages = session.get_messages()
        original_len = len(messages)
    else:
        messages = [{"role": "user", "content": prompt}]

    reply_chunks: list[str] = []
    final_text = ""
    served_model = str(getattr(bot_ctx, "model", "") or manifest.model.model or "")
    total_in = 0
    total_out = 0

    async for event, usage in run_loop(
        bot_ctx,
        messages,
        mode="agent",
        session_id=session_id,
        surface="bot",
    ):
        ev_name = type(event).__name__
        if ev_name in ("AssistantTextDelta", "TextDelta"):
            delta = getattr(event, "text", "") or ""
            if delta:
                reply_chunks.append(delta)
        elif ev_name == "AssistantTurnComplete":
            text = getattr(event, "text", None) or getattr(event, "final_text", None) or ""
            if not text:
                msg = getattr(event, "message", None)
                if msg is not None and hasattr(msg, "text"):
                    text = msg.text or ""
            if text:
                final_text = text
            sm = getattr(event, "served_model", None)
            if sm:
                served_model = str(sm)
            in_t, out_t = _extract_usage_tokens(usage)
            total_in += in_t
            total_out += out_t

    if session is not None and original_len is not None and hasattr(session, "persist_loop_result"):
        try:
            session.persist_loop_result(original_len)
        except Exception:  # noqa: BLE001
            log.debug("bot turn persist_loop_result failed for %s", session_id, exc_info=True)

    reply = final_text or "".join(reply_chunks)
    return BotTurnExecution(
        reply=reply,
        model=served_model,
        input_tokens=total_in,
        output_tokens=total_out,
        provider_obj=getattr(bot_ctx, "provider", None),
    )


class BotRunner:
    """Executes every bot turn (manual, scheduled routine, or owner chat) under :class:`BotRunGuard`."""

    def __init__(
        self,
        *,
        registry: BotRegistry,
        spend_ledger: BotSpendLedger,
        config_provider: Callable[[], Mapping[str, Any]] | None = None,
        env_provider: Callable[[], Mapping[str, str]] | None = None,
        turn_executor: TurnExecutor | None = None,
        app: Any | None = None,
    ) -> None:
        self.registry = registry
        self.spend_ledger = spend_ledger
        self._config_provider = config_provider or (lambda: {})
        self._env_provider = env_provider or (lambda: os.environ)
        self._turn_executor = turn_executor
        self._app = app
        self._active_tasks: dict[str, set[asyncio.Task[Any]]] = {}

    def _guard(self) -> BotRunGuard:
        return BotRunGuard(
            spend_ledger=self.spend_ledger,
            config=self._config_provider() or {},
            env=self._env_provider(),
        )

    def _resolve_manifest(self, bot_id: str) -> BotManifest:
        if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
            raise BotManifestError(f"invalid bot_id: {bot_id!r}")
        self.registry.reload(
            config=self._config_provider() or {},
            env=self._env_provider(),
        )
        manifest = self.registry.get(bot_id)
        if manifest is None:
            raise LookupError(f"unknown bot: {bot_id!r}")
        return manifest

    def _track_current_task(self, bot_id: str) -> tuple[asyncio.Task[Any] | None, set[asyncio.Task[Any]]]:
        task = asyncio.current_task()
        bucket = self._active_tasks.setdefault(bot_id, set())
        if task is not None:
            bucket.add(task)
        return task, bucket

    def cancel_bot(self, bot_id: str) -> int:
        """Cancel all currently running turns for *bot_id*."""
        bucket = list(self._active_tasks.get(bot_id, ()))
        cancelled = 0
        for task in bucket:
            if not task.done():
                task.cancel()
                cancelled += 1
        return cancelled

    def active_count(self, bot_id: str | None = None) -> int:
        if bot_id is not None:
            return sum(1 for t in self._active_tasks.get(bot_id, ()) if not t.done())
        return sum(
            sum(1 for t in bucket if not t.done())
            for bucket in self._active_tasks.values()
        )

    def _record_turn_usage(
        self,
        manifest: BotManifest,
        execution: BotTurnExecution,
        *,
        run_id: str,
        now: float | None,
    ) -> float:
        if execution.cost_usd_override is not None:
            self.spend_ledger.record_spend(
                manifest.id,
                execution.cost_usd_override,
                now=now,
                provider=execution.provider or manifest.model.backend,
                plan=execution.plan or manifest.model.plan,
                model=execution.model or manifest.model.model,
                input_tokens=execution.input_tokens,
                output_tokens=execution.output_tokens,
                billing_mode=execution.billing_mode,
                run_id=run_id,
            )
            return float(execution.cost_usd_override)
        return self.spend_ledger.record_usage_row(
            manifest.id,
            model=execution.model or manifest.model.model or "",
            input_tokens=execution.input_tokens,
            output_tokens=execution.output_tokens,
            provider=execution.provider or manifest.model.backend,
            plan=execution.plan or manifest.model.plan,
            billing_mode=execution.billing_mode,
            provider_obj=execution.provider_obj,
            run_id=run_id,
            now=now,
        )

    async def run_turn(
        self,
        bot_id: str,
        prompt: str,
        *,
        session_suffix: str = "main",
        routine_id: str | None = None,
        requested_max_turns: int | None = None,
        now: float | None = None,
    ) -> BotTurnResult:
        """Run one guarded bot turn (manual run-now or routine) and persist real usage spend."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        manifest = self._resolve_manifest(bot_id)
        soul_text = resolve_bot_soul(manifest, bot_root=self.registry.bots_dir / manifest.id)
        run_id = uuid.uuid4().hex
        delegated_by = f"bot_routine:{routine_id}" if routine_id else "owner"

        async def _execute(session_id: str, effective_max_turns: int) -> BotTurnExecution:
            if self._turn_executor is not None:
                return await self._turn_executor(
                    manifest, session_id, prompt.strip(), effective_max_turns, soul_text
                )
            if self._app is not None:
                return await default_app_turn_executor(
                    self._app,
                    manifest,
                    session_id,
                    prompt.strip(),
                    effective_max_turns,
                    soul_text,
                    delegated_by=delegated_by,
                )
            raise RuntimeError("no bot turn executor wired")

        task, bucket = self._track_current_task(manifest.id)
        try:
            execution = await self._guard().run(
                manifest,
                _execute,
                session_suffix=session_suffix,
                requested_max_turns=requested_max_turns,
                now=now,
            )
        finally:
            if task is not None:
                bucket.discard(task)

        cost_usd = self._record_turn_usage(manifest, execution, run_id=run_id, now=now)
        spent_today = self.spend_ledger.spent_today(manifest.id, now=now)
        remaining = self.spend_ledger.remaining_usd(
            manifest.id, manifest.limits.spend_daily_usd, now=now
        )
        return BotTurnResult(
            run_id=run_id,
            bot_id=manifest.id,
            session_id=manifest.session_id(session_suffix),
            reply=execution.reply,
            model=execution.model or manifest.model.model or "",
            provider=execution.provider or manifest.model.backend,
            plan=execution.plan or manifest.model.plan,
            input_tokens=execution.input_tokens,
            output_tokens=execution.output_tokens,
            cost_usd=cost_usd,
            spent_today_usd=spent_today,
            remaining_usd=remaining,
            routine_id=routine_id,
        )

    async def run_routine(
        self,
        bot_id: str,
        routine_id: str,
        *,
        now: float | None = None,
    ) -> BotTurnResult:
        """Execute a declared routine for *bot_id* through :meth:`run_turn`."""
        manifest = self._resolve_manifest(bot_id)
        routine = next((r for r in manifest.routines if r.id == routine_id), None)
        if routine is None:
            raise LookupError(f"unknown routine {routine_id!r} for bot {bot_id!r}")
        if not routine.enabled:
            raise BotManifestError(f"routine {routine_id!r} for bot {bot_id!r} is disabled")
        return await self.run_turn(
            bot_id,
            routine.prompt,
            session_suffix=f"routine-{routine.id}",
            routine_id=routine.id,
            now=now,
        )

    async def run_guarded_session_turn(
        self,
        bot_id: str,
        session_id: str,
        coro_factory: Callable[[BotManifest, str, int, str], Awaitable[tuple[Any, BotTurnExecution | None]]],
        *,
        now: float | None = None,
    ) -> Any:
        """Wrap an owner chat turn on ``bot:<id>:<suffix>`` inside :class:`BotRunGuard`."""
        manifest = self._resolve_manifest(bot_id)
        soul_text = resolve_bot_soul(manifest, bot_root=self.registry.bots_dir / manifest.id)
        prefix = f"bot:{manifest.id}:"
        suffix = session_id[len(prefix):] if session_id.startswith(prefix) else "main"
        if not suffix:
            suffix = "main"
        run_id = uuid.uuid4().hex

        async def _wrapped(_sid: str, effective_max_turns: int) -> tuple[Any, BotTurnExecution | None]:
            return await coro_factory(manifest, soul_text, effective_max_turns, session_id)

        task, bucket = self._track_current_task(manifest.id)
        try:
            result, execution = await self._guard().run(
                manifest,
                _wrapped,
                session_suffix=suffix,
                now=now,
            )
        finally:
            if task is not None:
                bucket.discard(task)

        if execution is not None:
            self._record_turn_usage(manifest, execution, run_id=run_id, now=now)
        return result


def _routine_occurrence_key(schedule: str, now_dt: datetime) -> str | None:
    """Most recent cron occurrence at or before *now_dt* (UTC ISO string)."""
    try:
        from croniter import croniter
    except Exception:
        return None
    base = now_dt.astimezone(timezone.utc)
    try:
        # Advance by 1 second so an exact boundary minute matches itself.
        prev = croniter(schedule, base.replace(second=59, microsecond=0)).get_prev(datetime)
        return prev.astimezone(timezone.utc).isoformat()
    except Exception:
        return None


class BotRoutineScheduler:
    """Daemon-side scheduler for bot ``routines`` (stamped as each bot; bots cannot touch cron).

    Pause Everything contract:
    - While paused, :meth:`tick` advances occurrence watermarks WITHOUT dispatching
      any routine.
    - When resumed, missed occurrences during the pause are NOT replayed; routines
      wait for their next naturally scheduled occurrence.
    """

    def __init__(self, runner: BotRunner) -> None:
        self.runner = runner
        self._watermarks: dict[tuple[str, str], str] = {}
        self._seeded: bool = False
        self._history: list[dict[str, Any]] = []

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def _seed_watermarks(self, manifests: list[BotManifest], now_dt: datetime) -> None:
        for m in manifests:
            for r in m.routines:
                occ = _routine_occurrence_key(r.schedule, now_dt)
                if occ is not None:
                    self._watermarks[(m.id, r.id)] = occ
        self._seeded = True

    async def tick(
        self,
        *,
        now: datetime | None = None,
        seed_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Evaluate all enabled bot routines at *now* and dispatch newly-due occurrences."""
        now_dt = (
            now.astimezone(timezone.utc)
            if now is not None
            else datetime.now(timezone.utc)
        )
        now_ts = now_dt.timestamp()

        self.runner.registry.reload(
            config=self.runner._config_provider() or {},
            env=self.runner._env_provider(),
        )
        manifests = self.runner.registry.list_manifests()

        if seed_only or not self._seeded:
            self._seed_watermarks(manifests, now_dt)
            return []

        # Pause Everything holds the schedule and advances watermarks so resume
        # never replays ticks that fell while paused.
        if _pause.current() is not None:
            for m in manifests:
                for r in m.routines:
                    occ = _routine_occurrence_key(r.schedule, now_dt)
                    if occ is not None:
                        self._watermarks[(m.id, r.id)] = occ
            return []

        dispatched: list[dict[str, Any]] = []
        for m in manifests:
            if not m.enabled:
                continue
            for r in m.routines:
                if not r.enabled:
                    continue
                occ = _routine_occurrence_key(r.schedule, now_dt)
                if occ is None:
                    continue
                key = (m.id, r.id)
                prev = self._watermarks.get(key)
                if prev is None:
                    # Newly added routine: watermark to current slot; fires on next slot.
                    self._watermarks[key] = occ
                    continue
                if occ <= prev:
                    continue
                # Remember dispatch BEFORE running so a crash never causes a runaway loop.
                self._watermarks[key] = occ
                entry: dict[str, Any] = {
                    "bot_id": m.id,
                    "routine_id": r.id,
                    "occurrence": occ,
                    "started_at": now_ts,
                }
                try:
                    result = await self.runner.run_routine(m.id, r.id, now=now_ts)
                    entry["status"] = "completed"
                    entry["run_id"] = result.run_id
                    entry["cost_usd"] = result.cost_usd
                except _pause.Paused:
                    entry["status"] = "paused"
                except BotBudgetExceededError as exc:
                    entry["status"] = "budget_exceeded"
                    entry["error"] = str(exc)
                    log.warning("BotRoutineScheduler: %s/%s skipped: %s", m.id, r.id, exc)
                except asyncio.CancelledError:
                    entry["status"] = "cancelled"
                    raise
                except Exception as exc:  # noqa: BLE001
                    entry["status"] = "failed"
                    entry["error"] = str(exc)
                    log.warning("BotRoutineScheduler: %s/%s failed: %s", m.id, r.id, exc)
                self._history.append(entry)
                dispatched.append(entry)
        return dispatched

    async def run_loop(self, *, interval_seconds: float = 30.0) -> None:
        """Background daemon tick loop (exits cleanly on cancellation)."""
        await self.tick(seed_only=True)
        while True:
            await asyncio.sleep(interval_seconds)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.warning("BotRoutineScheduler tick error", exc_info=True)
