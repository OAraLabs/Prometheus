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
import os
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

from prometheus.bots.manifest import (
    BotManifest,
    BotManifestError,
    check_unattended_plan_eligibility,
    load_bot_manifest,
)
from prometheus.config.paths import data_dir_path
from prometheus.engine import pause as _pause
from prometheus.engine.tool_context import (
    APPROVAL_REQUEST_ID,
    APPROVED_CARD,
    OWNER_APPROVED,
    RUN_ACTING,
    RUN_BOT_BUDGET_METER,
    RUN_DELEGATED,
    RUN_SESSION,
    TOOL_EXECUTION,
    TURN_MCP_HEADERS,
    TURN_TRUST,
    BotGuardRefusalError,
    bot_run_context,
    is_bot_run_context,
    is_private_or_local_host,
)
from prometheus.memory.session_kind import is_bot_session
from prometheus.providers.registry import LOCAL_PROVIDERS

log = logging.getLogger(__name__)
T = TypeVar("T")


class BotBudgetExceededError(BotGuardRefusalError):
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


def default_spend_ledger_path() -> Path:
    """Default durable SQLite path for persisted per-bot daily spend (creates nothing)."""
    return data_dir_path() / "bot_spend_ledger.db"


_SPEND_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS bot_spend_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bot_id TEXT NOT NULL,
    utc_day TEXT NOT NULL,
    usd REAL NOT NULL,
    provider TEXT,
    plan TEXT,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    billing_mode TEXT,
    run_id TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bot_spend_bot_day
    ON bot_spend_entries (bot_id, utc_day);
CREATE TABLE IF NOT EXISTS bot_routine_watermarks (
    bot_id TEXT NOT NULL,
    routine_id TEXT NOT NULL,
    last_occurrence TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (bot_id, routine_id)
);
"""


_LOCAL_BACKENDS: frozenset[str] = LOCAL_PROVIDERS | frozenset(
    {"local", "llama-cpp", "llamacpp", "mlx", "lmstudio", "openai_compat", "openai-compatible"}
)
#: The one local provider name that can also point at a paid service on the internet: only its address tells.
_COMPATIBLE_BACKENDS: frozenset[str] = frozenset({"openai_compatible", "openai_compat", "openai-compatible"})
_HOME_SUFFIXES = (".lan", ".home", ".ts.net")


def is_home_address(url: str | None) -> bool:
    """True when *url* names this computer, a private or tailnet address, or a name only a home network has.

    Nothing is resolved. An empty address, or any other name, is not a home address.
    """
    text = (url or "").strip()
    try:
        host = (urlsplit(text if "//" in text else f"//{text}").hostname or "").rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    if "." not in host and ":" not in host:
        return True
    return host.endswith(_HOME_SUFFIXES) or is_private_or_local_host(host)


def is_local_backend(backend: str | None, address: str | None = None) -> bool:
    """True when *backend* serves from hardware you own. ``openai_compatible`` does only at a home *address*: a bot on
    a paid service must keep counting toward its daily limit, so an unknown address is not local."""
    name = (backend or "").strip().lower()
    if name in _COMPATIBLE_BACKENDS:
        return is_home_address(address)
    return name in _LOCAL_BACKENDS


# Conservative fail-closed fallback USD/1M rate when a metered/cloud model is absent
# from telemetry.cost.price_for so unpriced cloud models never silently bill $0.00.
_UNKNOWN_METERED_INPUT_USD_PER_M: float = 15.0
_UNKNOWN_METERED_OUTPUT_USD_PER_M: float = 75.0


def _chmod_ledger_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        try:
            if p.exists() and not p.is_symlink():
                os.chmod(p, 0o600)
        except OSError:
            pass


def _assert_no_ledger_symlinks(db_path: Path) -> None:
    if db_path.parent.is_symlink():
        raise RuntimeError(f"bot spend ledger parent directory must not be a symlink: {db_path.parent}")
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.is_symlink():
            raise RuntimeError(f"bot spend ledger path must not be a symlink: {p}")


class BotSpendLedger:
    """Thread-safe UTC-day spend tracker enforcing ``limits.spend_daily_usd`` per bot.

    When ``db_path`` is supplied, entries persist in SQLite (``0600``) keyed by
    ``(bot_id, utc_day)`` with real provider/plan/model/token metadata so a
    daemon restart never resets a bot's daily cap. When ``db_path`` is ``None``,
    tracks spend in memory (for lightweight unit tests).
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._db_path: Path | None = Path(db_path).expanduser() if db_path is not None else None
        self._conn: sqlite3.Connection | None = None
        self._daily_usd: dict[tuple[str, str], float] = {}

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def _ensure_conn_locked(self, *, create: bool) -> sqlite3.Connection | None:
        if self._db_path is None:
            return None
        if self._conn is not None:
            return self._conn
        _assert_no_ledger_symlinks(self._db_path)
        if not create and not self._db_path.exists():
            return None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_ledger_symlinks(self._db_path)
        if not self._db_path.exists():
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(str(self._db_path), flags, 0o600)
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            finally:
                os.close(fd)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SPEND_SCHEMA_SQL)
        conn.commit()
        _chmod_ledger_files(self._db_path)
        self._conn = conn
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def load_routine_watermarks(self) -> dict[tuple[str, str], str]:
        """Read persisted routine occurrence watermarks from this floored SQLite ledger."""
        with self._lock:
            conn = self._ensure_conn_locked(create=False)
            if conn is None:
                return {}
            rows = conn.execute(
                "SELECT bot_id, routine_id, last_occurrence FROM bot_routine_watermarks"
            ).fetchall()
            out: dict[tuple[str, str], str] = {}
            for bid, rid, occ in rows:
                if isinstance(bid, str) and bid and isinstance(rid, str) and rid and isinstance(occ, str) and occ:
                    out[(bid, rid)] = occ
            return out

    def save_routine_watermarks(self, entries: Mapping[tuple[str, str], str]) -> None:
        """Persist routine occurrence watermarks atomically inside this floored SQLite ledger."""
        if not entries:
            return
        now_ts = time.time()
        with self._lock:
            conn = self._ensure_conn_locked(create=True)
            if conn is None:
                return
            conn.executemany(
                """
                INSERT INTO bot_routine_watermarks (bot_id, routine_id, last_occurrence, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(bot_id, routine_id) DO UPDATE SET
                    last_occurrence = excluded.last_occurrence,
                    updated_at = excluded.updated_at
                """,
                [(bid, rid, occ, now_ts) for (bid, rid), occ in entries.items()],
            )
            conn.commit()
            if self._db_path is not None:
                _chmod_ledger_files(self._db_path)

    def delete_routine_watermarks(self, bot_id: str, routine_ids: Iterable[str] | None = None) -> int:
        """Delete persisted routine watermarks for *bot_id* (all of its routines when *routine_ids* is None)."""
        with self._lock:
            conn = self._ensure_conn_locked(create=False)
            if conn is None:
                return 0
            if routine_ids is None:
                cur = conn.execute("DELETE FROM bot_routine_watermarks WHERE bot_id = ?", (bot_id,))
            else:
                ids = [rid for rid in routine_ids if isinstance(rid, str) and rid]
                if not ids:
                    return 0
                cur = conn.executemany(
                    "DELETE FROM bot_routine_watermarks WHERE bot_id = ? AND routine_id = ?",
                    [(bot_id, rid) for rid in ids],
                )
            conn.commit()
            return max(0, int(cur.rowcount or 0))

    def spent_today(self, bot_id: str, *, now: float | None = None) -> float:
        day = _utc_day(now)
        with self._lock:
            conn = self._ensure_conn_locked(create=False)
            if conn is not None:
                row = conn.execute(
                    "SELECT COALESCE(SUM(usd), 0.0) FROM bot_spend_entries WHERE bot_id = ? AND utc_day = ?",
                    (bot_id, day),
                ).fetchone()
                total = float(row[0]) if row and row[0] is not None else 0.0
                self._daily_usd[(bot_id, day)] = total
                return total
            return self._daily_usd.get((bot_id, day), 0.0)

    def record_spend(
        self,
        bot_id: str,
        usd: float,
        *,
        now: float | None = None,
        provider: str | None = None,
        plan: str | None = None,
        model: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        billing_mode: str | None = None,
        run_id: str | None = None,
    ) -> float:
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(float(usd)) or usd < 0:
            raise ValueError("usd spend delta must be a finite non-negative number")
        ts = time.time() if now is None else float(now)
        day = _utc_day(ts)
        delta = float(usd)
        with self._lock:
            conn = self._ensure_conn_locked(create=True)
            if conn is not None:
                conn.execute(
                    """
                    INSERT INTO bot_spend_entries
                      (bot_id, utc_day, usd, provider, plan, model,
                       input_tokens, output_tokens, billing_mode, run_id, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        bot_id,
                        day,
                        delta,
                        provider,
                        plan,
                        model,
                        input_tokens,
                        output_tokens,
                        billing_mode,
                        run_id,
                        ts,
                    ),
                )
                conn.commit()
                if self._db_path is not None:
                    _chmod_ledger_files(self._db_path)
                row = conn.execute(
                    "SELECT COALESCE(SUM(usd), 0.0) FROM bot_spend_entries WHERE bot_id = ? AND utc_day = ?",
                    (bot_id, day),
                ).fetchone()
                updated = float(row[0]) if row and row[0] is not None else 0.0
                self._daily_usd[(bot_id, day)] = updated
                return updated
            updated = self._daily_usd.get((bot_id, day), 0.0) + delta
            self._daily_usd[(bot_id, day)] = updated
            return updated

    def record_usage_row(
        self,
        bot_id: str,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        provider: str | None = None,
        plan: str | None = None,
        billing_mode: str | None = None,
        provider_obj: object | None = None,
        run_id: str | None = None,
        now: float | None = None,
    ) -> float:
        """Compute USD cost from real usage tokens + provider/plan (#987) and persist it."""
        from prometheus.telemetry.cost import (
            billing_for,
            billing_host_of,
            billing_stamp_full,
            price_for,
            provider_plan_stamp,
        )

        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))

        stamped_provider = provider
        stamped_plan = plan
        stamped_mode = billing_mode
        if provider_obj is not None:
            p_id, p_plan = provider_plan_stamp(provider_obj)
            if stamped_provider is None:
                stamped_provider = p_id
            if stamped_plan is None:
                stamped_plan = p_plan
            if stamped_mode is None:
                stamped_mode, _marker = billing_stamp_full(model, provider_obj)
        if stamped_mode is None:
            stamped_mode = billing_for(model or "")[0]
        # A declared local backend/provider always bills as local ($0.00), even when
        # provider_obj is absent and the served model id has no '/' or '.gguf'.
        on_own_hardware = is_local_backend(stamped_provider, billing_host_of(provider_obj))
        if stamped_mode in (None, "unknown") and on_own_hardware:
            stamped_mode = "local"
        # Never misclassify an explicitly remote/cloud backend (e.g. openrouter "vendor/model")
        # as "local" solely because the model string contains a slash.
        if stamped_mode == "local" and stamped_provider and not on_own_hardware:
            stamped_mode = "api"

        if stamped_mode in ("local", "subscription"):
            cost_usd = 0.0
        else:
            pricing = price_for(model or "", prompt_tokens=in_tok)
            if pricing is None:
                if in_tok > 0 or out_tok > 0:
                    cost_usd = (
                        in_tok * _UNKNOWN_METERED_INPUT_USD_PER_M
                        + out_tok * _UNKNOWN_METERED_OUTPUT_USD_PER_M
                    ) / 1_000_000.0
                else:
                    cost_usd = 0.0
            else:
                input_price, output_price = pricing
                cost_usd = (in_tok * input_price + out_tok * output_price) / 1_000_000.0

        self.record_spend(
            bot_id,
            cost_usd,
            now=now,
            provider=stamped_provider,
            plan=stamped_plan,
            model=model or None,
            input_tokens=in_tok,
            output_tokens=out_tok,
            billing_mode=stamped_mode,
            run_id=run_id,
        )
        return cost_usd

    def recent_entries(self, bot_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent persisted spend entries for *bot_id* (empty for in-memory ledgers)."""
        with self._lock:
            conn = self._ensure_conn_locked(create=False)
            if conn is None:
                return []
            rows = conn.execute(
                """
                SELECT utc_day, usd, provider, plan, model, input_tokens, output_tokens,
                       billing_mode, run_id, ts
                FROM bot_spend_entries
                WHERE bot_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (bot_id, max(1, int(limit))),
            ).fetchall()
        return [
            {
                "utc_day": r[0],
                "usd": float(r[1]),
                "provider": r[2],
                "plan": r[3],
                "model": r[4],
                "input_tokens": r[5],
                "output_tokens": r[6],
                "billing_mode": r[7],
                "run_id": r[8],
                "ts": float(r[9]),
            }
            for r in rows
        ]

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
        if self._bots_dir.is_symlink():
            new_errors[str(self._bots_dir)] = "bots_dir may not be a symlink"
            with self._lock:
                self._config = effective_config
                self._env = effective_env
                self._manifests = {}
                self._errors = new_errors
                return {}

        candidates: list[tuple[Path, Path]] = []
        top_entries: list[Path] = []
        for entry in sorted(self._bots_dir.iterdir()):
            if entry.is_symlink():
                new_errors[str(entry)] = f"refusing symlink entry under bots_dir: {entry}"
                log.warning("BotRegistry: refused symlink entry under bots_dir: %s", entry)
                continue
            top_entries.append(entry)
            target: Path | None = None
            if entry.is_file() and entry.suffix in (".yaml", ".yml"):
                target = entry
            elif entry.is_dir():
                for name in ("bot.yaml", "bot.yml"):
                    nested = entry / name
                    if nested.is_symlink():
                        new_errors[str(nested)] = f"refusing symlink manifest: {nested}"
                        log.warning("BotRegistry: refused symlink manifest: %s", nested)
                        target = None
                        break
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

        loaded_by_id: dict[str, list[tuple[Path, BotManifest]]] = {}
        for display_path, resolved_path in candidates:
            try:
                manifest = load_bot_manifest(
                    resolved_path,
                    bots_dir=bots_root,
                    config=effective_config,
                    env=effective_env,
                    enforce_unattended_plan=True,
                    # A watch folder that became invalid after saving costs that trigger only.
                    lenient_watch_paths=True,
                )
            except BotManifestError as exc:
                new_errors[str(display_path)] = str(exc)
                log.warning("BotRegistry: refused manifest %s: %s", display_path, exc)
                continue
            loaded_by_id.setdefault(manifest.id, []).append((display_path, manifest))

        # Quarantine ANY duplicate bot_id (refuse BOTH manifests so neither can hijack grants/ledger).
        survivors: list[tuple[Path, BotManifest]] = []
        for bid, items in loaded_by_id.items():
            if len(items) > 1:
                for disp, _m in items:
                    new_errors[str(disp)] = f"ambiguous duplicate bot id {bid!r} (quarantined)"
                log.warning("BotRegistry: quarantined %d conflicting manifests for bot id %r", len(items), bid)
                continue
            survivors.append(items[0])

        # Enforce zero workspace/folder overlap across bots and across all top-level entries under bots_dir.
        def _paths_overlap(a: Path, b: Path) -> bool:
            try:
                ra, rb = a.resolve(), b.resolve()
                return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)
            except (OSError, ValueError, RuntimeError):
                return True

        quarantined_ids: set[str] = set()
        for idx, (disp_a, man_a) in enumerate(survivors):
            ws_a = man_a.workspace.resolve()
            own_folder_a = (bots_root / man_a.id).resolve()
            # Refuse if workspace overlaps any other top-level entry under bots_dir.
            for other_entry in top_entries:
                try:
                    other_res = other_entry.resolve()
                except OSError:
                    continue
                if other_res == own_folder_a:
                    continue
                if _paths_overlap(ws_a, other_res):
                    quarantined_ids.add(man_a.id)
                    new_errors[str(disp_a)] = (
                        f"workspace {ws_a} overlaps another entry under bots_dir ({other_res})"
                    )
                    break
            # Refuse folder-style manifest whose folder is inside or equals any bot's workspace.
            if man_a.source_path is not None and man_a.source_path.name in ("bot.yaml", "bot.yml"):
                folder_a = man_a.source_path.resolve().parent
                for _disp_b, man_b in survivors:
                    ws_b = man_b.workspace.resolve()
                    if folder_a == ws_b or folder_a.is_relative_to(ws_b):
                        quarantined_ids.add(man_a.id)
                        new_errors[str(disp_a)] = (
                            f"folder-style manifest {disp_a} resides inside bot {man_b.id!r}'s workspace"
                        )
                        break
            # Pairwise workspace overlap check.
            for disp_b, man_b in survivors[idx + 1 :]:
                if _paths_overlap(ws_a, man_b.workspace.resolve()):
                    quarantined_ids.add(man_a.id)
                    quarantined_ids.add(man_b.id)
                    msg = f"workspace overlaps between bots {man_a.id!r} and {man_b.id!r}"
                    new_errors[str(disp_a)] = msg
                    new_errors[str(disp_b)] = msg

        for _disp, man in survivors:
            if man.id not in quarantined_ids:
                new_manifests[man.id] = man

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

    def precheck(
        self,
        manifest: BotManifest,
        *,
        now: float | None = None,
        delegation_chain: tuple[str, ...] | None = None,
    ) -> None:
        """Refuse a turn that may not start: disabled bot, non-internal delegation target, Pause
        Everything, an ineligible model/plan, or an exhausted daily budget. :meth:`run` calls this
        first; the runner also calls it before a run queues for the local model, so a run that could
        not start is refused at once instead of after waiting its turn."""
        if not manifest.enabled:
            raise BotManifestError(f"bot {manifest.id!r} is disabled")
        if delegation_chain and manifest.exposure != "internal":
            raise BotManifestError(
                f"bot {manifest.id!r} cannot receive delegated handoffs because its exposure is "
                f"{manifest.exposure!r} (only 'internal' bots may be delegation targets)"
            )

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

    async def run(
        self,
        manifest: BotManifest,
        coro_factory: Callable[[str, int], Awaitable[T]],
        *,
        session_suffix: str = "main",
        requested_max_turns: int | None = None,
        now: float | None = None,
        unattended: bool = False,
        delegation_chain: tuple[str, ...] | None = None,
    ) -> T:
        """Execute *coro_factory(session_id, effective_max_turns)* under all bot guards.

        * Refuses immediately if Pause Everything is active (raises ``pause.Paused``).
        * Refuses disabled bots, interactive-only plans (B-5), or exhausted daily budgets.
        * Scopes ``RUN_BOT_ID``, ``RUN_SESSION``, additive ``RUN_EXTRA_CRITICAL``,
          ``RUN_BOT_MEMORY_SCOPE``, and ``RUN_BOT_DELEGATION_SCOPE`` for the duration of
          the turn, and tracks the task under ``pause.run_as_turn`` so activating Pause
          Everything mid-run cancels it.
        """
        self.precheck(manifest, now=now, delegation_chain=delegation_chain)

        # 4. Cap max_turns to the manifest's ceiling.
        effective_max_turns = manifest.limits.max_turns_per_run
        if requested_max_turns is not None:
            if isinstance(requested_max_turns, bool) or not isinstance(requested_max_turns, int) or requested_max_turns < 1:
                raise ValueError("requested_max_turns must be a positive integer")
            effective_max_turns = min(effective_max_turns, requested_max_turns)

        sid = manifest.session_id(session_suffix)
        extra_rules = manifest.extra_critical.to_critical_rules()
        memory_scope = manifest.memory_namespace().to_scope()
        effective_unattended_ask = bool(
            unattended and manifest.approval_mode == "ask" and manifest.exposure == "internal"
        )
        browser_scope = manifest.browser_scope()
        delegation_scope = manifest.delegation_scope()

        async def _scoped() -> T:
            # Clear ambient caller ContextVars (per-turn MCP headers, prior tool approval flags,
            # caller budget meter) as defense-in-depth so nothing leaks across bot handoffs.
            cleared_tokens = (
                (RUN_SESSION, RUN_SESSION.set(sid), None),
                (TURN_MCP_HEADERS, TURN_MCP_HEADERS.set(None), None),
                (OWNER_APPROVED, OWNER_APPROVED.set(False), False),
                (APPROVED_CARD, APPROVED_CARD.set(None), None),
                (APPROVAL_REQUEST_ID, APPROVAL_REQUEST_ID.set(None), None),
                (TOOL_EXECUTION, TOOL_EXECUTION.set(None), None),
                (RUN_BOT_BUDGET_METER, RUN_BOT_BUDGET_METER.set(None), None),
                (RUN_ACTING, RUN_ACTING.set(None), None),
                (RUN_DELEGATED, RUN_DELEGATED.set(None), None),
                (TURN_TRUST, TURN_TRUST.set((True, None)), (True, None)),
            )
            try:
                with bot_run_context(
                    manifest.id,
                    extra_critical=extra_rules,
                    memory_scope=memory_scope,
                    unattended=unattended,
                    unattended_ask=effective_unattended_ask,
                    allowed_skills=manifest.skills,
                    browser_scope=browser_scope,
                    delegation_scope=delegation_scope,
                    delegation_chain=delegation_chain,
                ):
                    return await coro_factory(sid, effective_max_turns)
            finally:
                for var, tok, fallback in reversed(cleared_tokens):
                    try:
                        var.reset(tok)  # type: ignore[arg-type]
                    except ValueError:
                        var.set(fallback)  # type: ignore[arg-type]

        return await _pause.run_as_turn(_scoped())
