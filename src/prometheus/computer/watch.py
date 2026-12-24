"""Passive, read-only Window Watch for bound desktop apps ("Tell me when it says Build Succeeded").

DESIGN & SECURITY FLOORS
------------------------
* **Strictly read-only.** A watch calls ONLY ``driver.observe(...)`` — it never
  dispatches ``act()``, never captures screenshots, and never writes to disk.
* **Person-bound app only.** A watch attaches to the chat session's existing
  person-consented ``Binding`` (``runner.binding_for(session_id)``). It cannot
  watch arbitrary unbound apps or start from inside a tool call / while paused.
* **No password-oracle side channel.** Password/protected elements and editable
  input fields are excluded from text matching, and password-manager vault
  windows (and any configured ``runner.privacy`` denylist) fail closed and stop
  the watch immediately.
* **Flicker debounce.** A match must hold for 2 consecutive polls before firing
  ``happened`` so transient redraws do not false-trigger.
* **Hard ceilings.** Max 4 concurrent watches per session, 16 daemon-wide, poll
  interval clamped to [2.0s, 60.0s], max lifetime 6 hours.
* **Content-free telemetry.** Emitted ``computer_watch_update`` frames carry
  only the watch id, session id, bound app name, capped human summary (``what``),
  status, and reason — never raw window text, element tokens, pids, or window ids.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from prometheus.computer.discovery import resolve_window
from prometheus.computer.door import (
    AgentPaused,
    ComputerUseOff,
    DoorRefused,
    IntegrationDown,
    InToolContext,
    NeedsConsent,
    PersonCheck,
    TaskBusy,
)
from prometheus.engine.tool_context import in_tool_execution
from prometheus.permissions.approver import Approver

logger = logging.getLogger(__name__)

MAX_WATCHES_PER_SESSION = 4
MAX_WATCHES_TOTAL = 16
MIN_POLL_INTERVAL_S = 2.0
MAX_POLL_INTERVAL_S = 60.0
DEFAULT_POLL_INTERVAL_S = 3.0
MIN_DURATION_S = 10.0
MAX_DURATION_S = 6 * 3600.0
MAX_QUERY_LEN = 120
MAX_CONSECUTIVE_MISSES = 4

_PASSWORD_ROLE_WORDS = ("password", "secure")
_EDITABLE_FIELD_ROLES: frozenset[str] = frozenset({
    "text", "entry", "text box", "textbox", "edit", "line edit",
    "axtextfield", "axsecuretextfield", "password text", "combo box",
})
_PROGRESS_ROLES: frozenset[str] = frozenset({
    "progress bar", "progressbar", "progress indicator",
    "axprogressindicator", "axlevelindicator",
})

# Minimal hardcoded password-manager vault floor (mirrors privacy.py so watch.py
# stays fail-closed even when imported standalone).
_VAULT_RE = re.compile(
    r"(?:1password|agilebits|bitwarden|vaultwarden|lastpass|dashlane|"
    r"nordpass|keepass(?:xc)?|keepersecurity|keeper\s*password|enpass|"
    r"roboform|strongbox|proton\s*\.?\s*pass|keychain\s*access|"
    r"com\.apple\.passwords|chrome://password-manager|about:logins|"
    r"vault\.bitwarden\.|passwords\.google\.com|pass\.proton\.me)",
    re.IGNORECASE,
)


def _fold_words(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    out: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn"):
            continue
        if cat == "Cc" and not ch.isspace():
            continue
        out.append(ch)
    cleaned = "".join(out).lower()
    return " ".join(re.findall(r"[a-z0-9]+", cleaned))


def _cap(text: str, limit: int = 80) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _is_vault_or_private(
    app_name: str,
    title: str,
    *,
    privacy: Any = None,
    app_names: tuple[str, ...] = (),
) -> bool:
    for candidate in (app_name, title, *app_names):
        if candidate and _VAULT_RE.search(candidate):
            return True
    if privacy is not None:
        try:
            from prometheus.computer.privacy import private_target_reason

            if private_target_reason(
                app_name, title, config=privacy, app_names=app_names
            ) is not None:
                return True
        except Exception:  # noqa: BLE001 - fail closed if privacy module errored
            return True
    return False


def _role_is_password(role: str) -> bool:
    low = (role or "").strip().lower()
    return any(w in low for w in _PASSWORD_ROLE_WORDS)


def _role_is_editable_field(role: str) -> bool:
    low = (role or "").strip().lower()
    return low in _EDITABLE_FIELD_ROLES or _role_is_password(low)


def _role_is_progress(role: str) -> bool:
    low = (role or "").strip().lower()
    return low in _PROGRESS_ROLES or "progress" in low


def _parse_percent(text: str) -> int | None:
    m = re.search(r"(\d{1,3})\s*%", text or "")
    if m:
        val = int(m.group(1))
        if 0 <= val <= 100:
            return val
    return None


def observation_contains_phrase(obs: Any, phrase: str) -> bool:
    """Exact word-sequence match across non-editable, non-password AX elements."""
    needle = _fold_words(phrase)
    if not needle:
        return False
    padded_needle = f" {needle} "
    elements = list(getattr(obs, "elements", ()) or ())
    ctx_nodes = list(getattr(obs, "context_nodes", ()) or ())
    for node in (*elements, *ctx_nodes):
        role = str(getattr(node, "role", "") or "")
        if _role_is_editable_field(role):
            continue
        label = str(getattr(node, "label", "") or "")
        if not label:
            continue
        folded = _fold_words(label)
        if folded and padded_needle in f" {folded} ":
            return True
    return False


def _progress_bars(obs: Any) -> list[tuple[int, str, int | None]]:
    out: list[tuple[int, str, int | None]] = []
    elements = list(getattr(obs, "elements", ()) or ())
    ctx_nodes = list(getattr(obs, "context_nodes", ()) or ())
    seen: set[int] = set()
    for node in (*elements, *ctx_nodes):
        idx = int(getattr(node, "element_index", -1))
        if idx in seen:
            continue
        role = str(getattr(node, "role", "") or "")
        if not _role_is_progress(role):
            continue
        seen.add(idx)
        label = str(getattr(node, "label", "") or "")
        pct = _parse_percent(label)
        out.append((idx, label, pct))
    return out


@dataclass(frozen=True)
class WatchSpec:
    """Validated parameters for one passive read-only window watch."""

    session_id: str
    shows: str | None = None
    gone: str | None = None
    progress: bool = False
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    max_duration_s: float = MAX_DURATION_S


@dataclass
class WindowWatch:
    """Live state of one passive read-only window watch."""

    watch_id: str
    session_id: str
    target: str
    app: str
    what: str
    mode: str  # "shows" | "gone" | "progress"
    query: str
    status: str = "watching"  # "watching" | "happened" | "lost" | "cancelled"
    detail: str = ""
    created_at: float = 0.0
    ended_at: float | None = None
    polls: int = 0
    _sure: int = 0
    _misses: int = 0
    _last_pct: int | None = None
    _task: asyncio.Task[None] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "watch_id": self.watch_id,
            "session_id": self.session_id,
            "target": self.target,
            "app": self.app,
            "what": self.what,
            "mode": self.mode,
            "status": self.status,
            "detail": self.detail,
            "created_at": self.created_at,
            "ended_at": self.ended_at,
            "polls": self.polls,
        }


class WatchManager:
    """Manages passive read-only window watches backed by a ``ComputerTaskRunner``."""

    def __init__(
        self,
        runner: Any,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._runner = runner
        self._clock = clock
        self._wall = wall
        self._watches: dict[str, WindowWatch] = {}

    def _active_watches(self, session_id: str | None = None) -> list[WindowWatch]:
        return [
            w for w in self._watches.values()
            if w.status == "watching" and (session_id is None or w.session_id == session_id)
        ]

    def list(self, session_id: str | None = None) -> list[WindowWatch]:
        return [
            w for w in self._watches.values()
            if session_id is None or w.session_id == session_id
        ]

    def get(self, watch_id: str) -> WindowWatch | None:
        return self._watches.get(watch_id)

    def _guard(self, by: Approver, session_id: str) -> None:
        if in_tool_execution():
            raise InToolContext(
                "A window watch cannot be started from inside a tool call — only a person may."
            )
        people: PersonCheck = self._runner.people
        people.require(by)
        people.refuse_held_session(session_id)
        from prometheus.engine import pause as _pause

        if _pause.current() is not None:
            raise AgentPaused("Prometheus is paused. Nothing new starts until it is resumed.")

    @staticmethod
    def _validate_spec(spec: WatchSpec) -> tuple[str, str, float, float]:
        shows = (spec.shows or "").strip() if spec.shows is not None else ""
        gone = (spec.gone or "").strip() if spec.gone is not None else ""
        kinds = int(bool(shows)) + int(bool(gone)) + int(bool(spec.progress))
        if kinds != 1:
            raise DoorRefused(
                "Specify exactly one watch condition: 'shows', 'gone', or 'progress': true."
            )
        if shows:
            if len(shows) > MAX_QUERY_LEN or not _fold_words(shows):
                raise DoorRefused(
                    f"'shows' must contain searchable words and be at most {MAX_QUERY_LEN} characters."
                )
            mode, query = "shows", shows
        elif gone:
            if len(gone) > MAX_QUERY_LEN or not _fold_words(gone):
                raise DoorRefused(
                    f"'gone' must contain searchable words and be at most {MAX_QUERY_LEN} characters."
                )
            mode, query = "gone", gone
        else:
            mode, query = "progress", ""

        poll_s = float(spec.poll_interval_s)
        if poll_s < MIN_POLL_INTERVAL_S or poll_s > MAX_POLL_INTERVAL_S:
            poll_s = max(MIN_POLL_INTERVAL_S, min(MAX_POLL_INTERVAL_S, poll_s))
        dur_s = float(spec.max_duration_s)
        if dur_s < MIN_DURATION_S or dur_s > MAX_DURATION_S:
            dur_s = max(MIN_DURATION_S, min(MAX_DURATION_S, dur_s))
        return mode, query, poll_s, dur_s

    async def start(self, spec: WatchSpec, *, by: Approver) -> WindowWatch:
        """Start a passive read-only watch on the session's bound app."""
        self._guard(by, spec.session_id)
        mode, query, poll_s, dur_s = self._validate_spec(spec)

        if len(self._active_watches()) >= MAX_WATCHES_TOTAL:
            raise TaskBusy(
                f"Reached the maximum of {MAX_WATCHES_TOTAL} active window watches."
            )
        if len(self._active_watches(spec.session_id)) >= MAX_WATCHES_PER_SESSION:
            raise TaskBusy(
                f"Reached the maximum of {MAX_WATCHES_PER_SESSION} active window watches in this session."
            )

        if not getattr(self._runner.integration, "enabled", False):
            raise ComputerUseOff("Computer use is off on this daemon.")
        binding = self._runner.binding_for(spec.session_id)
        if binding is None:
            raise NeedsConsent(
                "Bind an app to this session first before starting a window watch."
            )

        driver = await self._runner._driver()
        apps, windows = await self._runner._discover(driver)
        from prometheus.computer.discovery import RESOLVED, resolve_app

        res = resolve_app(binding.app, apps, windows, self._runner.aliases)
        if res.status != RESOLVED or res.app is None:
            raise NeedsConsent(f"{binding.app} is not on screen.", options=res.options)

        win_title = getattr(res.window, "title", "") if res.window is not None else ""
        if _is_vault_or_private(
            res.app.name,
            win_title,
            privacy=getattr(self._runner, "privacy", None),
            app_names=tuple(binding._app_names()),
        ):
            raise DoorRefused("Cannot watch a password-manager vault or excluded private window.")

        # Initial observation to validate precondition ("already says X" / "no progress bar")
        window = await asyncio.to_thread(resolve_window, driver, res.app.pid)
        if window is None:
            raise IntegrationDown(f"{binding.app} has no visible window to watch.")
        initial_obs = await asyncio.to_thread(
            driver.observe, binding.target, binding.app, res.app.pid, window.window_id
        )
        last_pct: int | None = None
        if mode == "shows":
            if observation_contains_phrase(initial_obs, query):
                raise DoorRefused(f'{binding.app} already shows "{_cap(query, 40)}".')
            what = f'"{_cap(query, 40)}" in {binding.app}'
        elif mode == "gone":
            if not observation_contains_phrase(initial_obs, query):
                raise DoorRefused(f'{binding.app} does not currently show "{_cap(query, 40)}".')
            what = f'"{_cap(query, 40)}" to disappear from {binding.app}'
        else:
            bars = [b for b in _progress_bars(initial_obs) if b[2] != 100]
            if len(bars) == 0:
                raise DoorRefused(f"No active progress bar found in {binding.app}.")
            if len(bars) > 1:
                raise DoorRefused(f"Found {len(bars)} progress bars in {binding.app}; cannot pick one unambiguously.")
            bar_label = _cap(bars[0][1], 40) if bars[0][1] else "progress bar"
            last_pct = bars[0][2]
            what = f"{bar_label} in {binding.app}"

        watch = WindowWatch(
            watch_id=uuid.uuid4().hex[:8],
            session_id=spec.session_id,
            target=binding.target,
            app=binding.app,
            what=what,
            mode=mode,
            query=query,
            created_at=self._wall(),
            _last_pct=last_pct,
        )
        self._watches[watch.watch_id] = watch
        await self._emit(watch)
        watch._task = asyncio.create_task(
            self._loop(watch, driver, res.app.pid, poll_s, dur_s),
            name=f"computer-watch-{watch.watch_id}",
        )
        return watch

    def cancel(self, watch_id: str) -> bool:
        """Cancel an active watch. Never refused to any authenticated caller."""
        watch = self._watches.get(watch_id)
        if watch is None or watch.status != "watching":
            return False
        watch.status = "cancelled"
        watch.detail = "cancelled"
        watch.ended_at = self._wall()
        if watch._task is not None and not watch._task.done():
            watch._task.cancel()
        self._runner._spawn(self._emit(watch))
        return True

    def cancel_session(self, session_id: str) -> int:
        count = 0
        for w in list(self._active_watches(session_id)):
            if self.cancel(w.watch_id):
                count += 1
        return count

    def close(self) -> None:
        for w in list(self._active_watches()):
            self.cancel(w.watch_id)

    async def _emit(self, watch: WindowWatch) -> None:
        live = getattr(self._runner, "live", None)
        if live is None:
            return
        fn = getattr(live, "watch_update", None)
        if callable(fn):
            try:
                await fn(watch)
            except Exception:  # noqa: BLE001 - watch never fails due to log emitter
                logger.debug("watch_update emit failed", exc_info=True)

    async def _loop(
        self,
        watch: WindowWatch,
        driver: Any,
        pid: int,
        poll_s: float,
        dur_s: float,
    ) -> None:
        started = self._clock()
        try:
            while watch.status == "watching":
                await asyncio.sleep(poll_s)
                if watch.status != "watching":
                    break
                if self._clock() - started > dur_s:
                    watch.status = "lost"
                    watch.detail = f"Stopped waiting for {watch.what} after timeout."
                    break
                from prometheus.engine import pause as _pause

                if _pause.current() is not None:
                    watch.status = "lost"
                    watch.detail = "Stopped watching because Prometheus was paused."
                    break
                binding = self._runner.binding_for(watch.session_id)
                if binding is None:
                    watch.status = "lost"
                    watch.detail = "Stopped watching because the app binding ended."
                    break
                window = await asyncio.to_thread(resolve_window, driver, pid)
                if window is None:
                    watch._misses += 1
                    watch._sure = 0
                    if watch._misses > MAX_CONSECUTIVE_MISSES:
                        watch.status = "lost"
                        watch.detail = f"Can no longer see {watch.app}."
                        break
                    continue
                if _is_vault_or_private(
                    watch.app,
                    getattr(window, "title", "") or "",
                    privacy=getattr(self._runner, "privacy", None),
                    app_names=tuple(binding._app_names()),
                ):
                    watch.status = "lost"
                    watch.detail = "Stopped watching because a private window came to the front."
                    break
                try:
                    obs = await asyncio.to_thread(
                        driver.observe, watch.target, watch.app, pid, window.window_id
                    )
                except Exception:  # noqa: BLE001
                    watch._misses += 1
                    watch._sure = 0
                    if watch._misses > MAX_CONSECUTIVE_MISSES:
                        watch.status = "lost"
                        watch.detail = f"Could not read {watch.app} repeatedly."
                        break
                    continue
                watch._misses = 0
                watch.polls += 1
                hit_msg = self._evaluate_poll(watch, obs)
                if hit_msg is not None:
                    watch._sure += 1
                    if watch._sure >= 2:
                        watch.status = "happened"
                        watch.detail = hit_msg
                        break
                else:
                    watch._sure = 0
        except asyncio.CancelledError:
            if watch.status == "watching":
                watch.status = "cancelled"
                watch.detail = "cancelled"
        finally:
            if watch.ended_at is None:
                watch.ended_at = self._wall()
            await self._emit(watch)

    @staticmethod
    def _evaluate_poll(watch: WindowWatch, obs: Any) -> str | None:
        if watch.mode == "shows":
            if observation_contains_phrase(obs, watch.query):
                return f'{watch.app} now shows "{_cap(watch.query, 60)}"'
            return None
        if watch.mode == "gone":
            if not observation_contains_phrase(obs, watch.query):
                return f'"{_cap(watch.query, 60)}" is gone from {watch.app}'
            return None
        bars = _progress_bars(obs)
        if bars:
            pct = bars[0][2]
            if pct is not None:
                watch._last_pct = pct
                if pct >= 100:
                    return f"Progress finished (100%) in {watch.app}"
            return None
        # Progress bar disappeared — could be completed or cancelled
        if watch._last_pct is not None and watch._last_pct >= 80:
            return f"Progress bar in {watch.app} finished (last seen at {watch._last_pct}%)"
        return f"Progress bar in {watch.app} is gone — please check it"
