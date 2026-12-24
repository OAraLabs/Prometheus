"""Passive, read-only Window Watch for bound desktop apps ("Tell me when it says Build Succeeded").

DESIGN & SECURITY FLOORS
------------------------
* **Strictly read-only.** A watch calls ONLY ``driver.observe(...)`` — it never
  dispatches ``act()``, never captures screenshots, and never writes to disk.
* **Person-bound app only (binding-ID pinned).** A watch attaches to the chat
  session's existing person-consented ``Binding`` and pins its ``binding_id``.
  Unbinding, rebinding to another app, or pausing Prometheus terminates the
  watch immediately.
* **D19 window-identity & vault floor.** Every poll verifies live
  ``window.app_name`` and ``obs.app`` against ``binding._app_names()``, rejects
  hardcoded password-manager vaults (and any configured ``runner.privacy``
  denylist), and never lets a watch cross onto another app or PID-reused window.
* **No password-oracle side channel.** Password/protected/editable/document/web
  elements are excluded from text matching, and any observation containing a
  password/secure role or unnamed GTK4 text box (or degraded/truncated walk)
  fails closed.
* **Flicker debounce & task coexistence.** A match must hold for 2 consecutive
  polls before firing ``happened``. Polls defer while a ``ComputerTask`` is
  running on the same target so watches never invalidate active snapshots.
* **Hard ceilings & content-free telemetry.** Max 4 active watches per session,
  16 daemon-wide, finite poll interval clamped to [2.0s, 60.0s], max lifetime
  6 hours, bounded retained history, and zero raw AX text leaked into telemetry.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import math
import os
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
from prometheus.computer.types import is_content_or_document_role
from prometheus.engine.tool_context import in_tool_execution
from prometheus.permissions.approver import Approver
from prometheus.permissions.computer_extent import normalise_term

logger = logging.getLogger(__name__)

MAX_WATCHES_PER_SESSION = 4
MAX_WATCHES_TOTAL = 16
MAX_RETAINED_ENDED = 64
MIN_POLL_INTERVAL_S = 2.0
MAX_POLL_INTERVAL_S = 60.0
DEFAULT_POLL_INTERVAL_S = 3.0
MIN_DURATION_S = 10.0
MAX_DURATION_S = 6 * 3600.0
MAX_QUERY_LEN = 120
MAX_CONSECUTIVE_MISSES = 4

_PASSWORD_ROLE_WORDS = ("password", "secure")
_EDITABLE_FIELD_ROLES: frozenset[str] = frozenset({
    "text", "entry", "text box", "textbox", "edit", "line edit", "editcontrol",
    "documentcontrol", "textarea", "searchbox", "search box", "combobox",
    "combo box", "spin button", "spinbutton",
    "axtextfield", "axsecuretextfield", "axtextarea", "axsearchfield",
    "axcombobox", "password text",
})
_PROGRESS_ROLES: frozenset[str] = frozenset({
    "progress bar", "progressbar", "progress indicator",
    "axprogressindicator", "axlevelindicator",
})

# Standalone hardcoded password-manager vault floor (matches NFKD-folded text).
# Will be replaced with prometheus.computer.privacy once #1119 lands on main.
_VAULT_APP_RE = re.compile(
    r"(?:1password|agilebits|bitwarden|vaultwarden|lastpass|dashlane|"
    r"nordpass|keepass(?:xc)?|keepersecurity|keeper\s+password|enpass|"
    r"roboform|strongbox|proton(?:\s+|\.)?pass|keychain\s+access|"
    r"com\.apple\.passwords|passwords\s+and\s+keys|icloud\s+passwords|"
    r"seahorse|kwalletmanager|gnome-keyring)",
    re.IGNORECASE,
)
_BROWSER_SUFFIX = r"(?:google\s+chrome|chromium|brave|microsoft\s+edge|edge|safari|mozilla\s+firefox|firefox|vivaldi|opera|arc)"
_VAULT_TITLE_RE = re.compile(
    r"^(?:"
    rf"(?:google\s+)?password\s+manager(?:\s*[-—–|]\s*{_BROWSER_SUFFIX})?$|"
    r"(?:logins\s*(?:&|and)\s*passwords|passwords)\s*[-—–|]\s*(?:mozilla\s+)?firefox$|"
    rf"icloud\s+passwords(?:\s*[-—–|]\s*{_BROWSER_SUFFIX})?$|"
    r"(?:bitwarden(?:\s+web)?\s+vault|vaultwarden(?:\s+web)?|(?:my\s+)?vault\s*[-—–|]\s*bitwarden)(?:\s*[-—–|].*)?$|"
    r"(?:all\s+items|favorites|vaults?|my\s+vault)\s*[-—–|]\s*1password(?:\s*[-—–|].*)?$|"
    rf"1password(?:\s+(?:web|vault))?(?:\s*[-—–|]\s*{_BROWSER_SUFFIX})?$|"
    rf"proton(?:\s+|\.)?pass(?:\s*[-—–|]\s*(?:{_BROWSER_SUFFIX}|vault))?$|"
    r"(?:dashlane(?:\s+web)?\s+vault|(?:my\s+)?vault\s*[-—–|]\s*lastpass|lastpass\s+vault|nordpass\s+vault|keeper\s+(?:web\s+)?vault)(?:\s*[-—–|].*)?$"
    r")",
    re.IGNORECASE,
)
_VAULT_URL_RE = re.compile(
    r"(?:chrome://password-manager|about:logins|vault\.bitwarden\.|"
    r"passwords\.google\.com|pass\.proton\.me|app\.dashlane\.com|icloud\.com/passwords)",
    re.IGNORECASE,
)


def _strip_controls(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    out: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn"):
            continue
        if cat == "Cc" and not ch.isspace():
            continue
        out.append(ch)
    return " ".join("".join(out).split())


def _fold_words(text: str) -> str:
    """Extract Unicode word tokens (supports Latin, Cyrillic, CJK, Arabic, etc.)."""
    cleaned = _strip_controls(text).casefold()
    return " ".join(re.findall(r"[^\W_]+", cleaned))


def _cap(text: str, limit: int = 80) -> str:
    flat = _strip_controls(str(text or ""))
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _is_vault_or_private(
    app_name: str,
    title: str,
    *,
    privacy: Any = None,
    app_names: tuple[str, ...] = (),
) -> bool:
    for candidate in (app_name, *app_names):
        folded = _strip_controls(candidate).lower()
        if folded and _VAULT_APP_RE.search(folded):
            return True
    folded_title = _strip_controls(title).lower()
    if folded_title and (_VAULT_TITLE_RE.search(folded_title) or _VAULT_URL_RE.search(folded_title)):
        return True
    if privacy is not None and importlib.util.find_spec("prometheus.computer.privacy") is not None:
        try:
            from prometheus.computer.privacy import private_target_reason

            if private_target_reason(
                app_name, title, config=privacy, app_names=app_names
            ) is not None:
                return True
        except Exception:  # noqa: BLE001 - fail closed if privacy check errors
            return True
    return False


def _role_is_password(role: str) -> bool:
    low = (role or "").strip().lower()
    return any(w in low for w in _PASSWORD_ROLE_WORDS)


def _role_is_excluded_for_watch(node: Any) -> bool:
    if getattr(node, "editable", False) is True:
        return True
    if getattr(node, "in_web_content", False) is True:
        return True
    role = str(getattr(node, "role", "") or "").strip().lower()
    if _role_is_password(role) or role in _EDITABLE_FIELD_ROLES:
        return True
    return is_content_or_document_role(role)


def _role_is_progress(role: str) -> bool:
    low = (role or "").strip().lower()
    return low in _PROGRESS_ROLES or "progress" in low


def _parse_percent(raw: Any) -> int | None:
    """Parse progress percentage from '%' strings, 0..1 fractions ('1.0'), or 0..100 numbers ('100')."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        if 0.0 <= raw <= 1.0:
            return int(round(raw * 100.0))
        if 0.0 <= raw <= 100.0:
            return int(round(raw))
        return None
    if isinstance(raw, int):
        return raw if 0 <= raw <= 100 else None
    text = str(raw).strip()
    if not text:
        return None
    m_pct = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", text)
    if m_pct:
        val = float(m_pct.group(1))
        if 0.0 <= val <= 100.0:
            return int(round(val))
        return None
    m_num = re.fullmatch(r"(\d+(?:\.\d+)?)", text)
    if m_num:
        num_str = m_num.group(1)
        val = float(num_str)
        if not math.isfinite(val):
            return None
        if "." in num_str and 0.0 <= val <= 1.0:
            return int(round(val * 100.0))
        if 0.0 <= val <= 100.0:
            return int(round(val))
    return None


def _all_nodes(obs: Any) -> list[Any]:
    elements = list(getattr(obs, "elements", ()) or ())
    ctx_nodes = list(getattr(obs, "context_nodes", ()) or ())
    return [*elements, *ctx_nodes]


def _observation_safety_issue(obs: Any) -> str | None:
    """Return ``'password'``, ``'incomplete'``, or ``None`` for an Observation.

    Fail closed on password/secure roles, unnamed GTK4 text boxes, or
    degraded/truncated/unusable walks so watches can neither probe passwords
    nor false-trigger ``gone`` / ``progress`` on empty degraded snapshots.
    """
    if getattr(obs, "unusable_reason", None):
        return "incomplete"
    if getattr(obs, "degraded", False) or getattr(obs, "truncated", False):
        return "incomplete"
    for node in _all_nodes(obs):
        role = str(getattr(node, "role", "") or "").strip().lower()
        if _role_is_password(role):
            return "password"
        if role == "text box" and not str(getattr(node, "label", "") or "").strip():
            return "password"
    return None


def observation_contains_phrase(obs: Any, phrase: str) -> bool:
    """Exact word-sequence match across non-editable, non-password, non-web AX nodes."""
    if _observation_safety_issue(obs) is not None:
        return False
    needle = _fold_words(phrase)
    if not needle:
        return False
    padded_needle = f" {needle} "
    for node in _all_nodes(obs):
        if _role_is_excluded_for_watch(node):
            continue
        label = str(getattr(node, "label", "") or "")
        if not label:
            continue
        folded = _fold_words(label)
        if folded and padded_needle in f" {folded} ":
            return True
    return False


def _progress_bars(obs: Any) -> list[tuple[int, int | None]]:
    """Return ``(element_index, pct)`` for each non-web progress indicator."""
    out: list[tuple[int, int | None]] = []
    seen: set[int] = set()
    for node in _all_nodes(obs):
        idx = int(getattr(node, "element_index", -1))
        if idx in seen:
            continue
        if getattr(node, "in_web_content", False) is True:
            continue
        role = str(getattr(node, "role", "") or "")
        if not _role_is_progress(role):
            continue
        seen.add(idx)
        pct = _parse_percent(getattr(node, "value", None))
        if pct is None:
            pct = _parse_percent(getattr(node, "label", ""))
        out.append((idx, pct))
    return out


def _app_matches_binding(reported: Any, allowed_names: set[str]) -> bool:
    if not isinstance(reported, str) or not reported.strip():
        return False
    return normalise_term(reported) in allowed_names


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
    binding_id: str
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
    _bar_index: int | None = None
    _last_pct: int | None = None
    _emitted_end: bool = False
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

    def _prune_ended(self) -> None:
        ended = [w for w in self._watches.values() if w.status != "watching"]
        if len(ended) <= MAX_RETAINED_ENDED:
            return
        ended.sort(key=lambda w: w.ended_at or w.created_at)
        for old in ended[: len(ended) - MAX_RETAINED_ENDED]:
            self._watches.pop(old.watch_id, None)

    def list(self, session_id: str | None = None) -> list[WindowWatch]:
        return [
            w for w in self._watches.values()
            if session_id is None or w.session_id == session_id
        ]

    def get(self, watch_id: str) -> WindowWatch | None:
        return self._watches.get(watch_id)

    def _check_not_paused(self) -> None:
        from prometheus.engine import pause as _pause

        if _pause.current() is not None:
            raise AgentPaused("Prometheus is paused. Nothing new starts until it is resumed.")

    def _guard(self, by: Approver, session_id: str) -> None:
        if in_tool_execution():
            raise InToolContext(
                "A window watch cannot be started from inside a tool call — only a person may."
            )
        people: PersonCheck = self._runner.people
        people.require(by)
        people.refuse_held_session(session_id)
        self._check_not_paused()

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

        if isinstance(spec.poll_interval_s, bool) or not math.isfinite(float(spec.poll_interval_s)):
            raise DoorRefused("poll_interval_s must be a finite number.")
        if isinstance(spec.max_duration_s, bool) or not math.isfinite(float(spec.max_duration_s)):
            raise DoorRefused("max_duration_s must be a finite number.")
        poll_s = max(MIN_POLL_INTERVAL_S, min(MAX_POLL_INTERVAL_S, float(spec.poll_interval_s)))
        dur_s = max(MIN_DURATION_S, min(MAX_DURATION_S, float(spec.max_duration_s)))
        return mode, query, poll_s, dur_s

    def _check_caps(self, session_id: str) -> None:
        if len(self._active_watches()) >= MAX_WATCHES_TOTAL:
            raise TaskBusy(
                f"Reached the maximum of {MAX_WATCHES_TOTAL} active window watches."
            )
        if len(self._active_watches(session_id)) >= MAX_WATCHES_PER_SESSION:
            raise TaskBusy(
                f"Reached the maximum of {MAX_WATCHES_PER_SESSION} active window watches in this session."
            )

    async def start(self, spec: WatchSpec, *, by: Approver) -> WindowWatch:
        """Start a passive read-only watch on the session's bound app."""
        self._guard(by, spec.session_id)
        mode, query, poll_s, dur_s = self._validate_spec(spec)
        self._check_caps(spec.session_id)

        if not getattr(self._runner.integration, "enabled", False):
            raise ComputerUseOff("Computer use is off on this daemon.")
        binding = self._runner.binding_for(spec.session_id)
        if binding is None:
            raise NeedsConsent(
                "Bind an app to this session first before starting a window watch."
            )

        driver = await self._runner._driver()
        try:
            apps, windows = await self._runner._discover(driver)
        except Exception as exc:  # noqa: BLE001
            raise IntegrationDown(f"Could not inspect running windows ({exc.__class__.__name__}).") from exc

        from prometheus.computer.discovery import RESOLVED, resolve_app

        res = resolve_app(binding.app, apps, windows, self._runner.aliases)
        if res.status != RESOLVED or res.app is None:
            raise NeedsConsent(f"{binding.app} is not on screen.", options=res.options)

        allowed_names = set(binding._app_names())
        app_identifiers = [res.app.name, *allowed_names]
        if res.app.bundle_id:
            app_identifiers.append(res.app.bundle_id)
        if res.app.launch_path:
            app_identifiers.append(os.path.basename(res.app.launch_path))
        privacy = getattr(self._runner, "privacy", None)
        res_title = getattr(res.window, "title", "") if res.window is not None else ""
        if _is_vault_or_private(
            res.app.name, res_title, privacy=privacy, app_names=tuple(app_identifiers)
        ):
            raise DoorRefused("Cannot watch a password-manager vault or excluded private window.")

        try:
            window = await asyncio.to_thread(resolve_window, driver, res.app.pid)
        except Exception as exc:  # noqa: BLE001
            raise IntegrationDown(f"Could not locate {binding.app}'s window ({exc.__class__.__name__}).") from exc
        if window is None:
            raise IntegrationDown(f"{binding.app} has no visible window to watch.")
        win_app = getattr(window, "app_name", "") or ""
        win_title = getattr(window, "title", "") or ""
        if not _app_matches_binding(win_app, allowed_names):
            raise DoorRefused(f"The active window no longer belongs to {binding.app}.")
        if _is_vault_or_private(
            win_app, win_title, privacy=privacy, app_names=tuple(app_identifiers)
        ):
            raise DoorRefused("Cannot watch a password-manager vault or excluded private window.")

        try:
            initial_obs = await asyncio.to_thread(
                driver.observe, binding.target, binding.app, res.app.pid, window.window_id
            )
        except Exception as exc:  # noqa: BLE001
            raise IntegrationDown(f"Could not observe {binding.app} ({exc.__class__.__name__}).") from exc
        obs_app = str(getattr(initial_obs, "app", "") or "")
        obs_title = str(getattr(initial_obs, "window_title", "") or "")
        if not _app_matches_binding(obs_app, allowed_names):
            raise DoorRefused(f"Observed window does not match bound app {binding.app}.")
        if _is_vault_or_private(
            obs_app, obs_title, privacy=privacy, app_names=tuple(app_identifiers)
        ):
            raise DoorRefused("Cannot watch a password-manager vault or excluded private window.")
        safety = _observation_safety_issue(initial_obs)
        if safety == "password":
            raise DoorRefused("Cannot watch a window containing a password or protected field.")
        if safety == "incomplete":
            raise IntegrationDown(f"Could not read a complete accessibility tree for {binding.app}.")

        bar_index: int | None = None
        last_pct: int | None = None
        if mode == "shows":
            if observation_contains_phrase(initial_obs, query):
                raise DoorRefused(f'{binding.app} already shows "{_cap(query, 40)}".')
            what = f'"{_cap(query, 40)}" in {_cap(binding.app, 40)}'
        elif mode == "gone":
            if not observation_contains_phrase(initial_obs, query):
                raise DoorRefused(f'{binding.app} does not currently show "{_cap(query, 40)}".')
            what = f'"{_cap(query, 40)}" to disappear from {_cap(binding.app, 40)}'
        else:
            bars = [b for b in _progress_bars(initial_obs) if b[1] != 100]
            if len(bars) == 0:
                raise DoorRefused(f"No active progress bar found in {binding.app}.")
            if len(bars) > 1:
                raise DoorRefused(
                    f"Found {len(bars)} progress bars in {binding.app}; cannot pick one unambiguously."
                )
            bar_index, last_pct = bars[0]
            # Static label only — never echo raw AX bar label into persisted telemetry.
            what = f"progress bar in {_cap(binding.app, 40)}"

        # Atomic post-await re-checks (no await between here and registration + task creation).
        self._check_not_paused()
        current_binding = self._runner.binding_for(spec.session_id)
        if current_binding is None or current_binding.binding_id != binding.binding_id:
            raise NeedsConsent("App binding changed while starting the watch — please retry.")
        self._check_caps(spec.session_id)

        watch = WindowWatch(
            watch_id=uuid.uuid4().hex[:8],
            session_id=spec.session_id,
            binding_id=binding.binding_id,
            target=binding.target,
            app=binding.app,
            what=what,
            mode=mode,
            query=query,
            created_at=self._wall(),
            _bar_index=bar_index,
            _last_pct=last_pct,
        )
        self._watches[watch.watch_id] = watch
        watch._task = asyncio.create_task(
            self._loop(watch, driver, res.app.pid, allowed_names, poll_s, dur_s),
            name=f"computer-watch-{watch.watch_id}",
        )
        audit_fn = getattr(self._runner, "_audit_note", None)
        if callable(audit_fn):
            audit_fn(by, f"computer watch {watch.watch_id} started in {watch.app} ({mode})")
        await self._emit(watch)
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
        else:
            self._runner._spawn(self._emit_terminal(watch))
        self._prune_ended()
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

    async def _emit_terminal(self, watch: WindowWatch) -> None:
        if watch._emitted_end:
            return
        watch._emitted_end = True
        await self._emit(watch)

    async def _loop(
        self,
        watch: WindowWatch,
        driver: Any,
        pid: int,
        allowed_names: set[str],
        poll_s: float,
        dur_s: float,
    ) -> None:
        started = self._clock()
        try:
            while watch.status == "watching":
                remaining = dur_s - (self._clock() - started)
                if remaining <= 0:
                    watch.status = "lost"
                    watch.detail = f"Stopped waiting for {watch.what} after timeout."
                    break
                await asyncio.sleep(min(poll_s, remaining))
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
                if (
                    binding is None
                    or binding.binding_id != watch.binding_id
                    or binding.app != watch.app
                    or binding.target != watch.target
                ):
                    watch.status = "lost"
                    watch.detail = "Stopped watching because the app binding ended or changed."
                    break
                # Defer while an active ComputerTask is running on the same target so
                # we never contend for the driver lock or invalidate its snapshot.
                running_fn = getattr(self._runner, "running", None)
                if callable(running_fn) and any(
                    getattr(t, "target", None) == watch.target for t in running_fn()
                ):
                    continue
                try:
                    window = await asyncio.to_thread(resolve_window, driver, pid)
                except Exception:  # noqa: BLE001
                    watch._misses += 1
                    watch._sure = 0
                    if watch._misses > MAX_CONSECUTIVE_MISSES:
                        watch.status = "lost"
                        watch.detail = f"Could not locate {watch.app} repeatedly."
                        break
                    continue
                if window is None:
                    watch._misses += 1
                    watch._sure = 0
                    if watch._misses > MAX_CONSECUTIVE_MISSES:
                        watch.status = "lost"
                        watch.detail = f"Can no longer see {watch.app}."
                        break
                    continue
                win_app = getattr(window, "app_name", "") or ""
                win_title = getattr(window, "title", "") or ""
                if not _app_matches_binding(win_app, allowed_names):
                    watch.status = "lost"
                    watch.detail = f"Stopped watching because the window no longer belongs to {watch.app}."
                    break
                privacy = getattr(self._runner, "privacy", None)
                if _is_vault_or_private(
                    win_app, win_title, privacy=privacy, app_names=tuple(allowed_names)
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
                obs_app = str(getattr(obs, "app", "") or "")
                obs_title = str(getattr(obs, "window_title", "") or "")
                if not _app_matches_binding(obs_app, allowed_names):
                    watch.status = "lost"
                    watch.detail = f"Stopped watching because the observed window no longer belongs to {watch.app}."
                    break
                if _is_vault_or_private(
                    obs_app, obs_title, privacy=privacy, app_names=tuple(allowed_names)
                ):
                    watch.status = "lost"
                    watch.detail = "Stopped watching because a private window came to the front."
                    break
                safety = _observation_safety_issue(obs)
                if safety == "password":
                    watch.status = "lost"
                    watch.detail = "Stopped watching because a password or protected field appeared."
                    break
                if safety == "incomplete":
                    watch._misses += 1
                    watch._sure = 0
                    if watch._misses > MAX_CONSECUTIVE_MISSES:
                        watch.status = "lost"
                        watch.detail = f"Could not read a complete view of {watch.app}."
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
        except Exception as exc:  # noqa: BLE001 - never leave a zombie watching slot
            logger.warning("computer watch %s failed", watch.watch_id, exc_info=True)
            watch.status = "lost"
            watch.detail = f"Watch stopped due to an internal error ({exc.__class__.__name__})."
        finally:
            if watch.status == "watching":
                watch.status = "lost"
                watch.detail = watch.detail or "Watch ended unexpectedly."
            if watch.ended_at is None:
                watch.ended_at = self._wall()
            watch._task = None
            self._prune_ended()
            await self._emit_terminal(watch)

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
        # Match tracked progress bar index first; fall back only if exactly one bar exists.
        matched = [b for b in bars if watch._bar_index is not None and b[0] == watch._bar_index]
        target_bar = matched[0] if matched else (bars[0] if len(bars) == 1 else None)
        if target_bar is not None:
            pct = target_bar[1]
            if pct is not None:
                watch._last_pct = pct
                if pct >= 100:
                    return f"Progress finished (100%) in {watch.app}"
            return None
        if watch._last_pct is not None and watch._last_pct >= 80:
            return f"Progress bar in {watch.app} finished (last seen at {watch._last_pct}%)"
        return f"Progress bar in {watch.app} is gone — please check it"
