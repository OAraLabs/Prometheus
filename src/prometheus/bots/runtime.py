"""Runtime guards for Bot execution: registry, spend caps, Pause Everything, and v1 messaging rules.

Every Bot routine or turn enters through :class:`BotRunGuard`, which enforces:

1. **Pause Everything:** Refuses to start when paused, and runs inside
   :func:`prometheus.engine.pause.run_as_turn` so activating Pause Everything
   mid-run cancels active bot turns immediately.
2. **Unattended plan check (B-5):** Re-validates the bot's model/plan against
   live config and environment before launching (catching env changes after load).
3. **Daily spend limit:** Refuses runs once the bot's daily USD spend cap is reached.
4. **Per-bot gate & additive critical rules (B-1 / B-4):** Enters
   :func:`prometheus.engine.tool_context.bot_run_context` so remembered grants are
   scoped strictly to ``manifest.id`` and ``extra_critical`` is merged additively.
5. **No bot-to-bot messaging in v1 (B-6):** :func:`assert_no_bot_to_bot_message`
   refuses any dispatch from a bot session to another bot session.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from prometheus.bots.manifest import (
    BotManifest,
    BotManifestError,
    check_unattended_plan_eligibility,
    load_bot_manifest,
)
from prometheus.engine import pause as _pause
from prometheus.engine.tool_context import (
    RUN_SESSION,
    bot_run_context,
    is_bot_run_context,
)
from prometheus.memory.session_kind import is_bot_session

log = logging.getLogger(__name__)
T = TypeVar("T")


class BotBudgetExceededError(RuntimeError):
    """Raised when a bot has reached its configured daily spend limit."""


class BotMessagingRefusedError(PermissionError):
    """Raised when a bot attempts a disallowed bot-to-bot message in v1 (B-6)."""


def assert_no_bot_to_bot_message(
    sender_session_id: str | None,
    target_session_id: str | None,
) -> None:
    """Refuse bot-to-bot messaging in v1 (WP-X.48 / B-6).

    Bot-originated messages carry no owner authority. Until a future version
    defines explicit inter-bot trust rules, any attempt by a bot session (or an
    active ``RUN_BOT_ID`` context) to send a message to another ``bot:*`` session
    is refused.
    """
    sender_is_bot = is_bot_session(sender_session_id) or is_bot_run_context()
    if sender_is_bot and is_bot_session(target_session_id):
        raise BotMessagingRefusedError(
            "bot-to-bot messaging is disabled in v1 (bot messages carry no owner authority)"
        )


def _utc_day(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() if ts is None else ts))


class BotSpendLedger:
    """Thread-safe in-memory UTC-day spend tracker enforcing ``limits.spend_daily_usd`` per bot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._daily_usd: dict[tuple[str, str], float] = {}

    def spent_today(self, bot_id: str, *, now: float | None = None) -> float:
        with self._lock:
            return self._daily_usd.get((bot_id, _utc_day(now)), 0.0)

    def record_spend(self, bot_id: str, usd: float, *, now: float | None = None) -> float:
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(float(usd)) or usd < 0:
            raise ValueError("usd spend delta must be a finite non-negative number")
        key = (bot_id, _utc_day(now))
        with self._lock:
            updated = self._daily_usd.get(key, 0.0) + float(usd)
            self._daily_usd[key] = updated
            return updated

    def remaining_usd(
        self,
        bot_id: str,
        limit_usd: float,
        *,
        now: float | None = None,
    ) -> float:
        return max(0.0, float(limit_usd) - self.spent_today(bot_id, now=now))

    def check_budget(self, manifest: BotManifest, *, now: float | None = None) -> None:
        spent = self.spent_today(manifest.id, now=now)
        if spent >= manifest.limits.spend_daily_usd:
            raise BotBudgetExceededError(
                f"bot {manifest.id!r} reached daily spend limit "
                f"(${spent:.2f} / ${manifest.limits.spend_daily_usd:.2f})"
            )


class BotRegistry:
    """Loads and indexes validated :class:`BotManifest` packages from a directory.

    Supports both flat files (``<bots_dir>/<id>.yaml``) and per-bot folders
    (``<bots_dir>/<id>/bot.yaml``). Invalid manifests are recorded in :meth:`errors`
    rather than crashing daemon boot.
    """

    def __init__(
        self,
        bots_dir: str | Path | None = None,
        *,
        config: Mapping[str, Any] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._bots_dir = (
            Path(bots_dir).expanduser()
            if bots_dir is not None
            else Path.home() / ".prometheus" / "bots"
        )
        self._config = config
        self._env = env
        self._lock = threading.Lock()
        self._manifests: dict[str, BotManifest] = {}
        self._errors: dict[str, str] = {}

    @property
    def bots_dir(self) -> Path:
        return self._bots_dir

    def reload(
        self,
        *,
        config: Mapping[str, Any] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> dict[str, BotManifest]:
        """Discover and validate all bot manifests under ``bots_dir`` atomically."""
        with self._lock:
            effective_config = config if config is not None else self._config
            effective_env = env if env is not None else self._env

        new_manifests: dict[str, BotManifest] = {}
        new_errors: dict[str, str] = {}
        if not self._bots_dir.exists() or not self._bots_dir.is_dir():
            with self._lock:
                self._config = effective_config
                self._env = effective_env
                self._manifests = new_manifests
                self._errors = new_errors
                return {}

        bots_root = self._bots_dir.resolve()
        candidates: list[tuple[Path, Path]] = []
        for entry in sorted(self._bots_dir.iterdir()):
            target: Path | None = None
            if entry.is_file() and entry.suffix in (".yaml", ".yml"):
                target = entry
            elif entry.is_dir():
                for name in ("bot.yaml", "bot.yml"):
                    nested = entry / name
                    if nested.is_file():
                        target = nested
                        break
            if target is None:
                continue
            try:
                resolved_target = target.resolve()
                resolved_target.relative_to(bots_root)
            except (OSError, ValueError, RuntimeError):
                new_errors[str(target)] = (
                    f"manifest path {target} resolves outside bots_dir ({bots_root})"
                )
                log.warning("BotRegistry: refused symlink/path outside bots_dir: %s", target)
                continue
            candidates.append((target, resolved_target))

        for display_path, resolved_path in candidates:
            try:
                manifest = load_bot_manifest(
                    resolved_path,
                    config=effective_config,
                    env=effective_env,
                    enforce_unattended_plan=True,
                )
            except BotManifestError as exc:
                new_errors[str(display_path)] = str(exc)
                log.warning("BotRegistry: refused manifest %s: %s", display_path, exc)
                continue
            if manifest.id in new_manifests:
                new_errors[str(display_path)] = f"duplicate bot id {manifest.id!r}"
                log.warning(
                    "BotRegistry: duplicate bot id %r in %s (keeping %s)",
                    manifest.id,
                    display_path,
                    new_manifests[manifest.id].source_path,
                )
                continue
            new_manifests[manifest.id] = manifest

        with self._lock:
            self._config = effective_config
            self._env = effective_env
            self._manifests = new_manifests
            self._errors = new_errors
            return dict(self._manifests)

    def get(self, bot_id: str) -> BotManifest | None:
        with self._lock:
            return self._manifests.get(bot_id)

    def list_manifests(self) -> list[BotManifest]:
        with self._lock:
            return [self._manifests[k] for k in sorted(self._manifests)]

    def errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._errors)

    def snapshot(self) -> tuple[list[BotManifest], dict[str, str]]:
        """Return a consistent ``(manifests, errors)`` snapshot under the lock."""
        with self._lock:
            return (
                [self._manifests[k] for k in sorted(self._manifests)],
                dict(self._errors),
            )


class BotRunGuard:
    """Single runtime entry guard for executing a bot turn or routine."""

    def __init__(
        self,
        *,
        spend_ledger: BotSpendLedger | None = None,
        config: Mapping[str, Any] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.spend_ledger = spend_ledger or BotSpendLedger()
        self._config = config
        self._env = env

    async def run(
        self,
        manifest: BotManifest,
        coro_factory: Callable[[str, int], Awaitable[T]],
        *,
        session_suffix: str = "main",
        requested_max_turns: int | None = None,
        now: float | None = None,
    ) -> T:
        """Execute *coro_factory(session_id, effective_max_turns)* under all bot guards.

        * Refuses immediately if Pause Everything is active (raises ``pause.Paused``).
        * Refuses disabled bots, interactive-only plans (B-5), or exhausted daily budgets.
        * Scopes ``RUN_BOT_ID``, ``RUN_SESSION``, and additive ``RUN_EXTRA_CRITICAL``
          for the duration of the turn, and tracks the task under ``pause.run_as_turn``
          so activating Pause Everything mid-run cancels it.
        """
        if not manifest.enabled:
            raise BotManifestError(f"bot {manifest.id!r} is disabled")

        # 1. Pause Everything stops every bot before start.
        _pause.check()

        # 2. Re-check unattended model/plan eligibility against live env/config (B-5).
        check_unattended_plan_eligibility(
            manifest.model,
            config=self._config,
            env=self._env,
        )

        # 3. Enforce daily spend cap.
        self.spend_ledger.check_budget(manifest, now=now)

        # 4. Cap max_turns to the manifest's ceiling.
        effective_max_turns = manifest.limits.max_turns_per_run
        if requested_max_turns is not None:
            if isinstance(requested_max_turns, bool) or not isinstance(requested_max_turns, int) or requested_max_turns < 1:
                raise ValueError("requested_max_turns must be a positive integer")
            effective_max_turns = min(effective_max_turns, requested_max_turns)

        sid = manifest.session_id(session_suffix)
        extra_rules = manifest.extra_critical.to_critical_rules()
        memory_scope = manifest.memory_namespace().to_scope()

        async def _scoped() -> T:
            session_tok = RUN_SESSION.set(sid)
            try:
                with bot_run_context(
                    manifest.id,
                    extra_critical=extra_rules,
                    memory_scope=memory_scope,
                ):
                    return await coro_factory(sid, effective_max_turns)
            finally:
                try:
                    RUN_SESSION.reset(session_tok)
                except ValueError:
                    RUN_SESSION.set(None)

        return await _pause.run_as_turn(_scoped())
