"""One-time repair for ``memory.db`` and the compiled Prometheus wiki.

DRY RUN BY DEFAULT. Run ``oara memory-repair`` to inspect the plan without
touching any files, then stop the daemon and run ``oara memory-repair --apply``
to execute after a WAL-safe SQLite backup. ``--apply`` refuses while the daemon
is running (checked via ``daemon.lock`` PID/start-time and the web health port).

Repairs performed (each reversible via the backup + timestamped archive):

1. **Archive junk facts and wiki pages (never delete).** Any non-manual fact
   flagged by :func:`prometheus.memory.entity_validation.classify_fact` (the
   fact-junk reasons only — never retroactive structural ``filename`` /
   ``code_identifier`` checks, so existing ``llama.cpp`` / ``Node.js`` /
   ``Vue.js`` facts stay intact) is written to ``<archive>/archived_facts.jsonl``
   before being removed from ``memories`` (with ``memories_fts`` rebuilt and
   DB-private keyed rewind guards recorded in ``memory.db`` so a rewind of older
   messages cannot resurrect them). Junk wiki pages and noisy insight pages are
   moved into ``<archive>/wiki/`` before regenerating ``index.md``.
2. **Recompute decayed confidence.** Restores ``manual=1`` (``/note``) rows to
   ``1.0`` and recomputes elapsed-time confidence for non-manual rows sitting
   at or below ``min_confidence`` without ever exceeding a fact's original
   confidence (reads exact pre-decay confidences from ``--baseline-from`` when
   supplied, else uses the conservative extractor default ``0.5``). Charges
   owed elapsed decay on all other non-floored facts from the prior
   ``decay_charged_through`` mark before advancing the mark to ``now``.
3. **Rewind extraction cursors safely.** Auto-detects the rewind point from the
   newest surviving ambient fact timestamp (refusing an automatic rewind to
   rowid ``0`` unless ``--allow-full-rewind`` or explicit ``--rewind-to-rowid``
   is passed), protects forgotten sessions (``session_tombstones``) so they are
   never re-mined, and records a ``store_marks`` watermark so a second
   ``--apply`` never re-mines already-mined rows.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from prometheus.config.defaults import config_search_paths
from prometheus.config.paths import (
    config_dir_path,
    lcm_db_path,
    resolve_wiki_root,
)
from prometheus.memory.entity_validation import classify_entity, classify_fact
from prometheus.memory.store import MemoryStore
from prometheus.memory.wiki_compiler import WikiCompiler, _safe_filename
from prometheus.sentinel.memory_consolidator import DECAY_MARK

# Conservative default matching MemoryExtractor's own fallback confidence (0.5),
# never inflating facts whose pre-decay confidence is unknown.
DEFAULT_BASELINE_CONFIDENCE = 0.5
DEFAULT_STALE_DAYS = 90
DEFAULT_DECAY_RATE = 0.05
DEFAULT_MIN_CONFIDENCE = 0.1
DEFAULT_MAX_INSIGHT_ENTITIES = 50
DEFAULT_HEALTH_PORT = 8005
REPAIR_REWIND_MARK = "memory_repair_last_rewind_rowid"


@dataclass
class MemoryRepairPlan:
    """Read-only preview of what ``oara memory-repair --apply`` will do."""

    memory_db: Path
    lcm_db: Path | None
    wiki_root: Path
    archive_root: Path
    config_dir: Path
    health_port: int | None = None
    daemon_running_reason: str | None = None
    total_memories: int = 0
    junk_fact_ids: list[str] = field(default_factory=list)
    junk_reasons: dict[str, int] = field(default_factory=dict)
    junk_wiki_pages: list[Path] = field(default_factory=list)
    manual_restore_count: int = 0
    confidence_recompute_count: int = 0
    owed_decay_count: int = 0
    rewind_target_rowid: int | None = None
    rewind_source: str = "none"
    rewind_refused: bool = False
    cursors_to_rewind: int = 0
    current_global_cursor: int = 0
    tombstoned_sessions_protected: int = 0
    tombstoned_session_floors: dict[str, int] = field(default_factory=dict)
    baseline_from: Path | None = None


@dataclass
class MemoryRepairResult:
    """Summary returned by :func:`apply_memory_repair`."""

    backup_path: Path
    archive_dir: Path
    archived_facts: int = 0
    archived_wiki_pages: int = 0
    manual_restored: int = 0
    confidence_recomputed: int = 0
    owed_decay_charged: int = 0
    cursors_rewound: int = 0
    tombstoned_sessions_pinned: int = 0
    rewind_target_rowid: int | None = None
    wiki_pages_regenerated: int = 0


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _load_config_dict(config_path: Path | None = None) -> dict[str, Any]:
    """Best-effort read of the same ``prometheus.yaml`` the daemon uses.

    Uses :func:`prometheus.config.defaults.config_search_paths` so repo-local
    ``config/prometheus.yaml`` is checked first on checkout/deploy-clone
    installs, falling back to ``<config_dir>/prometheus.yaml``.
    """
    for path in config_search_paths(config_path):
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, yaml.YAMLError):
                return {}
    return {}


def check_daemon_running(
    config_dir: Path | None = None,
    *,
    health_port: int | None = DEFAULT_HEALTH_PORT,
) -> str | None:
    """Return a human-readable reason if a Prometheus daemon appears to be running.

    Checks both ``<config_dir>/daemon.lock`` (using the same PID + process
    start-time/epoch verification as :mod:`prometheus.gateway.status`) and,
    when *health_port* is set (default ``8005``), ``http://127.0.0.1:<port>/health``.
    Any HTTP response — including 4xx/5xx error replies — proves a server is
    listening and is treated as running. Returns ``None`` when no live daemon
    is detected.
    """
    from prometheus.gateway.status import (
        _process_alive,
        _process_start_time,
        _process_started_epoch,
        _started_after_lock_was_written,
    )

    cfg_dir = config_dir or config_dir_path()
    lock_path = cfg_dir / "daemon.lock"
    if lock_path.exists():
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict):
            old_pid = existing.get("pid", -1)
            if isinstance(old_pid, int) and old_pid > 0 and _process_alive(old_pid):
                old_start = existing.get("start_time")
                current_start = _process_start_time(old_pid)
                if old_start is not None and current_start is not None and old_start == current_start:
                    return f"daemon.lock held by live PID {old_pid}"
                if old_start is None:
                    old_epoch = existing.get("started_epoch")
                    current_epoch = (
                        _process_started_epoch(old_pid)
                        if isinstance(old_epoch, (int, float))
                        else None
                    )
                    if current_epoch is not None:
                        if current_epoch == old_epoch:
                            return f"daemon.lock held by live PID {old_pid}"
                    elif not _started_after_lock_was_written(old_pid, existing.get("started_at")):
                        return f"daemon.lock held by live PID {old_pid}"

    if health_port is not None and health_port > 0:
        url = f"http://127.0.0.1:{int(health_port)}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=0.35) as resp:  # noqa: S310
                return (
                    f"daemon health endpoint responding (HTTP {resp.status}) "
                    f"on 127.0.0.1:{int(health_port)}"
                )
        except urllib.error.HTTPError as exc:
            # Any HTTP status (401/403/404/500/503) proves something is bound
            # and answering on the daemon's port — fail closed as running.
            return (
                f"daemon health endpoint responding (HTTP {exc.code}) "
                f"on 127.0.0.1:{int(health_port)}"
            )
        except (urllib.error.URLError, OSError, TimeoutError):
            pass

    return None


def _backup_sqlite(db: Path, stamp: str) -> Path:
    """WAL-safe copy via SQLite's online backup API; never overwrites."""
    dest = db.with_name(f"{db.name}.pre-repair-{stamp}")
    n = 1
    while dest.exists():
        dest = db.with_name(f"{db.name}.pre-repair-{stamp}-{n}")
        n += 1
    src = sqlite3.connect(str(db))
    dst = sqlite3.connect(str(dest))
    try:
        with dst:
            src.backup(dst)
    finally:
        dst.close()
        src.close()
    return dest


def _unique_archive_dir(archive_root: Path, stamp: str) -> Path:
    dest = archive_root / stamp
    n = 1
    while dest.exists():
        dest = archive_root / f"{stamp}-{n}"
        n += 1
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def _elapsed_confidence(
    last_mentioned: float,
    *,
    now: float,
    baseline: float,
    stale_days: int,
    decay_rate: float,
    min_confidence: float,
) -> float:
    stale_since = last_mentioned + stale_days * 86400.0
    if now <= stale_since:
        return min(1.0, max(min_confidence, baseline))
    periods = (now - stale_since) / (30.0 * 86400.0)
    return max(min_confidence, round(baseline - decay_rate * periods, 4))


def _owed_decay_confidence(
    current_conf: float,
    last_mentioned: float,
    charged_through: float | None,
    *,
    now: float,
    stale_days: int,
    decay_rate: float,
    min_confidence: float,
) -> float:
    """Exact same elapsed-time decay math as MemoryConsolidator._decay_confidence."""
    if current_conf <= min_confidence:
        return current_conf
    stale_since = last_mentioned + stale_days * 86400.0
    start = stale_since if charged_through is None else max(stale_since, charged_through)
    if now <= start:
        return current_conf
    periods = (now - start) / (30.0 * 86400.0)
    return max(min_confidence, current_conf - decay_rate * periods)


def _load_original_confidences(baseline_from: Path | None) -> dict[str, float]:
    """Read ``{memory_id: confidence}`` from an optional pre-decay backup DB."""
    if baseline_from is None:
        return {}
    if not baseline_from.is_file():
        raise ValueError(f"--baseline-from database not found: {baseline_from}")
    conn = sqlite3.connect(f"file:{baseline_from}?mode=ro", uri=True)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'"
        ).fetchone()
        if not has_table:
            return {}
        return {
            str(r[0]): float(r[1])
            for r in conn.execute("SELECT id, confidence FROM memories")
            if r[0] is not None and r[1] is not None
        }
    finally:
        conn.close()


def _is_noisy_insight_page(page_path: Path, max_entities: int) -> bool:
    """True if a ``queries/insight-*.md`` page's frontmatter carries junk or
    an oversized entity cluster."""
    try:
        text = page_path.read_text(encoding="utf-8")
    except OSError:
        return False
    if not text.startswith("---"):
        return False
    parts = text.split("---", 2)
    if len(parts) < 3:
        return False
    try:
        fm = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return False
    if not isinstance(fm, dict):
        return False
    entities = fm.get("entities")
    if not isinstance(entities, list):
        return False
    if len(entities) > max_entities:
        return True
    junk = sum(1 for e in entities if classify_entity(str(e)) is not None)
    return junk > 0 and (junk / max(len(entities), 1)) >= 0.2


def _parse_since_timestamp(value: str) -> float:
    """Parse ``YYYY-MM-DD`` or ISO-8601 timestamp into UTC epoch seconds."""
    text = value.strip()
    try:
        if len(text) == 10:
            dt = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            return dt.timestamp()
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(
            f"invalid --rewind-since value {value!r}: expected YYYY-MM-DD or ISO-8601 timestamp"
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _load_tombstoned_session_floors(lcm_db: Path | None) -> dict[str, int]:
    """Return ``{session_id: max_tombstoned_rowid}`` for forgotten sessions in *lcm_db*."""
    if lcm_db is None or not lcm_db.exists():
        return {}
    conn = sqlite3.connect(f"file:{lcm_db}?mode=ro", uri=True)
    try:
        has_tomb = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_tombstones'"
        ).fetchone()
        has_msgs = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_messages'"
        ).fetchone()
        if not has_tomb or not has_msgs:
            return {}
        rows = conn.execute(
            "SELECT m.session_id, MAX(m.rowid) "
            "FROM lcm_messages m "
            "JOIN session_tombstones t ON t.session_id = m.session_id "
            "WHERE m.timestamp <= t.deleted_at "
            "GROUP BY m.session_id"
        ).fetchall()
        return {str(sid): int(mx) for sid, mx in rows if sid and mx is not None}
    finally:
        conn.close()


def _resolve_rewind_rowid(
    *,
    lcm_db: Path | None,
    latest_ambient_ts: float | None,
    prior_repair_rewind: float | None,
    rewind_to_rowid: int | None,
    rewind_since: str | None,
    no_rewind: bool,
    allow_full_rewind: bool,
) -> tuple[int | None, str, bool]:
    """Return ``(target_rowid, source_label, refused)``."""
    if no_rewind:
        return None, "disabled", False
    # Validate --rewind-since up front even if lcm.db is absent.
    parsed_since_ts: float | None = None
    if rewind_since is not None:
        parsed_since_ts = _parse_since_timestamp(rewind_since)
    if rewind_to_rowid is not None:
        val = max(0, int(rewind_to_rowid))
        return val, f"explicit rowid {val}", False
    if lcm_db is None or not lcm_db.exists():
        raise ValueError(
            f"lcm.db not found at {lcm_db}; pass --lcm-db <path>, --rewind-to-rowid <n>, or --no-rewind"
        )

    # Idempotency: a second automatic --apply must never pick a newer auto
    # target and re-mine rows already mined (mention_count inflation).
    if rewind_since is None and prior_repair_rewind is not None:
        return (
            None,
            f"already rewound to rowid {int(prior_repair_rewind)} by prior memory-repair "
            "(pass --rewind-since or --rewind-to-rowid to override)",
            False,
        )

    since_ts: float | None = None
    label = "auto"
    if parsed_since_ts is not None:
        since_ts = parsed_since_ts
        label = f"since {rewind_since}"
    elif latest_ambient_ts is not None:
        since_ts = latest_ambient_ts
        iso = datetime.fromtimestamp(since_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        label = f"auto (newest fact {iso})"
    else:
        if allow_full_rewind:
            return 0, "explicit --allow-full-rewind (no ambient facts -> rowid 0)", False
        return (
            None,
            "refused (no ambient facts; automatic rewind to rowid 0 requires "
            "--allow-full-rewind, --rewind-since, or --rewind-to-rowid)",
            True,
        )

    conn = sqlite3.connect(f"file:{lcm_db}?mode=ro", uri=True)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_messages'"
        ).fetchone()
        if not has_table:
            return None, "lcm_messages table absent", False
        has_tomb = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_tombstones'"
        ).fetchone()
        sql = "SELECT MIN(rowid) FROM lcm_messages WHERE timestamp >= ?"
        if has_tomb:
            sql += (
                " AND NOT EXISTS (SELECT 1 FROM session_tombstones t "
                "WHERE t.session_id = lcm_messages.session_id "
                "AND t.deleted_at >= lcm_messages.timestamp)"
            )
        row = conn.execute(sql, (since_ts,)).fetchone()
        if row and row[0] is not None:
            target = max(0, int(row[0]) - 1)
            if target == 0 and rewind_since is None and not allow_full_rewind:
                return (
                    None,
                    "refused (auto target resolved to rowid 0; pass --allow-full-rewind "
                    "or --rewind-to-rowid 0 to confirm full-history re-mine)",
                    True,
                )
            return target, label, False
        mx = conn.execute("SELECT MAX(rowid) FROM lcm_messages").fetchone()
        return int(mx[0] or 0), label, False
    finally:
        conn.close()


def _load_memory_state_ro(
    memory_db: Path,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, float]]:
    conn = sqlite3.connect(f"file:{memory_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM memories")]
        cursors: dict[str, int] = {}
        has_cursors = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='extractor_cursors'"
        ).fetchone()
        if has_cursors:
            for r in conn.execute("SELECT scope, last_row_id FROM extractor_cursors"):
                cursors[str(r["scope"])] = int(r["last_row_id"])
        marks: dict[str, float] = {}
        has_marks = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='store_marks'"
        ).fetchone()
        if has_marks:
            for r in conn.execute("SELECT name, value FROM store_marks"):
                marks[str(r["name"])] = float(r["value"])
        return rows, cursors, marks
    finally:
        conn.close()


def plan_memory_repair(
    *,
    memory_db: Path | None = None,
    lcm_db: Path | None = None,
    wiki_root: Path | None = None,
    archive_root: Path | None = None,
    config_path: Path | None = None,
    config: dict[str, Any] | None = None,
    health_port: int | None = None,
    baseline_from: Path | None = None,
    now: float | None = None,
    baseline_confidence: float = DEFAULT_BASELINE_CONFIDENCE,
    stale_days: int = DEFAULT_STALE_DAYS,
    decay_rate: float = DEFAULT_DECAY_RATE,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_insight_entities: int = DEFAULT_MAX_INSIGHT_ENTITIES,
    rewind_to_rowid: int | None = None,
    rewind_since: str | None = None,
    allow_full_rewind: bool = False,
    no_rewind: bool = False,
    no_archive: bool = False,
    no_recompute: bool = False,
) -> MemoryRepairPlan:
    """Inspect ``memory.db``, ``lcm.db`` and ``wiki/`` read-only and build a repair plan."""
    cfg_dir = config_dir_path()
    cfg = config if config is not None else _load_config_dict(config_path)
    mdb = memory_db or (cfg_dir / "memory.db")
    ldb = lcm_db if lcm_db is not None else lcm_db_path()
    wroot = wiki_root or resolve_wiki_root(cfg)
    aroot = archive_root or (cfg_dir / "memory-archive")
    now_ts = time.time() if now is None else now

    effective_port = health_port
    if effective_port is None:
        raw_web = cfg.get("web")
        web_cfg: dict[str, Any] = raw_web if isinstance(raw_web, dict) else {}
        if web_cfg.get("enabled", True):
            raw_port = web_cfg.get("api_port")
            effective_port = int(raw_port) if raw_port else DEFAULT_HEALTH_PORT
    elif effective_port <= 0:
        effective_port = None

    # Scope daemon lock check to the target config_dir (or memory_db's parent if custom).
    lock_dir = mdb.parent if memory_db is not None else cfg_dir
    daemon_reason = check_daemon_running(lock_dir, health_port=effective_port)

    plan = MemoryRepairPlan(
        memory_db=mdb,
        lcm_db=ldb,
        wiki_root=wroot,
        archive_root=aroot,
        config_dir=lock_dir,
        health_port=effective_port,
        daemon_running_reason=daemon_reason,
        baseline_from=baseline_from,
    )
    if not mdb.exists():
        return plan

    rows, cursors, marks = _load_memory_state_ro(mdb)
    plan.total_memories = len(rows)
    plan.current_global_cursor = cursors.get("*", 0)
    charged_through = marks.get(DECAY_MARK)
    prior_repair_rewind = marks.get(REPAIR_REWIND_MARK)
    orig_confs = _load_original_confidences(baseline_from)

    surviving_rows: list[dict[str, Any]] = []
    junk_ids: list[str] = []
    reasons: dict[str, int] = {}

    for r in rows:
        is_manual = bool(r.get("manual"))
        # Archive ONLY by the new fact-junk reasons (classify_fact), never the
        # legacy structural filename/code_identifier check — existing facts for
        # llama.cpp, Node.js, Vue.js, .NET stay untouched.
        reason = (
            None
            if (no_archive or is_manual)
            else classify_fact(r.get("entity_name"), r.get("fact"), manual=False)
        )
        if reason is not None:
            junk_ids.append(str(r["id"]))
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            surviving_rows.append(r)

    plan.junk_fact_ids = junk_ids
    plan.junk_reasons = reasons

    # Wiki pages to archive (entity pages whose entity fails junk filter or has
    # 0 surviving valid facts + noisy insight pages).
    if not no_archive and wroot.is_dir():
        surviving_linkable = WikiCompiler.page_entities_for(surviving_rows)
        valid_stems = {_safe_filename(name).casefold() for name in surviving_linkable}
        for subdir in ("people", "clients", "projects", "topics"):
            d = wroot / subdir
            if not d.is_dir():
                continue
            for page in sorted(d.glob("*.md")):
                stem = page.stem
                if (
                    classify_entity(stem) is not None
                    or stem.casefold() not in valid_stems
                ):
                    plan.junk_wiki_pages.append(page)
        qdir = wroot / "queries"
        if qdir.is_dir():
            for page in sorted(qdir.glob("insight-*.md")):
                if _is_noisy_insight_page(page, max_insight_entities):
                    plan.junk_wiki_pages.append(page)

    # Confidence recomputation preview over surviving rows.
    if not no_recompute:
        for r in surviving_rows:
            conf = float(r.get("confidence", 0.0))
            last = float(r.get("last_mentioned") or r.get("timestamp") or 0.0)
            if r.get("manual"):
                if conf < 1.0:
                    plan.manual_restore_count += 1
            elif conf <= min_confidence:
                rid = str(r["id"])
                orig = orig_confs.get(rid)
                eff_base = orig if orig is not None else baseline_confidence
                target = _elapsed_confidence(
                    last,
                    now=now_ts,
                    baseline=eff_base,
                    stale_days=stale_days,
                    decay_rate=decay_rate,
                    min_confidence=min_confidence,
                )
                if orig is not None:
                    target = min(target, orig)
                if target > conf:
                    plan.confidence_recompute_count += 1
            else:
                decayed = _owed_decay_confidence(
                    conf,
                    last,
                    charged_through,
                    now=now_ts,
                    stale_days=stale_days,
                    decay_rate=decay_rate,
                    min_confidence=min_confidence,
                )
                if decayed < conf:
                    plan.owed_decay_count += 1

    # Forgotten sessions (session_tombstones) protection.
    tomb_floors = _load_tombstoned_session_floors(ldb)
    plan.tombstoned_session_floors = tomb_floors
    plan.tombstoned_sessions_protected = len(tomb_floors)

    # Rewind preview.
    ambient_ts = [
        float(r["timestamp"])
        for r in surviving_rows
        if not r.get("manual") and r.get("timestamp") is not None
    ]
    latest_ambient = max(ambient_ts) if ambient_ts else None
    target_rowid, source, refused = _resolve_rewind_rowid(
        lcm_db=ldb,
        latest_ambient_ts=latest_ambient,
        prior_repair_rewind=prior_repair_rewind,
        rewind_to_rowid=rewind_to_rowid,
        rewind_since=rewind_since,
        no_rewind=no_rewind,
        allow_full_rewind=allow_full_rewind,
    )
    plan.rewind_target_rowid = target_rowid
    plan.rewind_source = source
    plan.rewind_refused = refused
    if target_rowid is not None:
        plan.cursors_to_rewind = sum(
            1
            for scope, v in cursors.items()
            if v > max(target_rowid, tomb_floors.get(scope, 0))
        )
    return plan


def apply_memory_repair(
    plan: MemoryRepairPlan,
    *,
    now: float | None = None,
    baseline_confidence: float = DEFAULT_BASELINE_CONFIDENCE,
    stale_days: int = DEFAULT_STALE_DAYS,
    decay_rate: float = DEFAULT_DECAY_RATE,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    no_archive: bool = False,
    no_recompute: bool = False,
    no_rewind: bool = False,
    check_daemon: bool = True,
) -> MemoryRepairResult:
    """Execute *plan* after refusing if the daemon is running and taking a WAL-safe backup."""
    if check_daemon:
        running = check_daemon_running(plan.config_dir, health_port=plan.health_port)
        if running is not None:
            raise RuntimeError(
                f"Prometheus daemon appears to be running ({running}). "
                "Stop the daemon before running `oara memory-repair --apply`."
            )
    if not no_rewind and plan.rewind_refused:
        raise RuntimeError(
            f"Rewind refused: {plan.rewind_source}. "
            "Pass --rewind-since, --rewind-to-rowid, --allow-full-rewind, or --no-rewind."
        )
    if not plan.memory_db.exists():
        raise FileNotFoundError(f"memory.db not found at {plan.memory_db}")

    now_ts = time.time() if now is None else now
    stamp = _stamp()
    backup_path = _backup_sqlite(plan.memory_db, stamp)
    archive_dir = _unique_archive_dir(plan.archive_root, stamp)
    orig_confs = _load_original_confidences(plan.baseline_from)

    result = MemoryRepairResult(backup_path=backup_path, archive_dir=archive_dir)
    archived_pairs: list[tuple[str, str]] = []
    pre_rewind_max_cursor = plan.current_global_cursor

    conn = sqlite3.connect(str(plan.memory_db))
    conn.row_factory = sqlite3.Row
    try:
        has_cursors_pre = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='extractor_cursors'"
        ).fetchone()
        if has_cursors_pre:
            mx_row = conn.execute(
                "SELECT COALESCE(MAX(last_row_id), 0) FROM extractor_cursors"
            ).fetchone()
            if mx_row is not None:
                pre_rewind_max_cursor = max(pre_rewind_max_cursor, int(mx_row[0] or 0))
        # 1. Archive junk facts (write full JSONL copy BEFORE deleting from active table).
        if not no_archive and plan.junk_fact_ids:
            junk_set = set(plan.junk_fact_ids)
            archive_jsonl = archive_dir / "archived_facts.jsonl"
            archived_rows: list[dict[str, Any]] = []
            for r in conn.execute("SELECT * FROM memories"):
                if str(r["id"]) in junk_set:
                    d = dict(r)
                    archived_rows.append(d)
                    archived_pairs.append((str(d.get("entity_name") or ""), str(d.get("fact") or "")))
            with archive_jsonl.open("w", encoding="utf-8") as fh:
                for row_dict in archived_rows:
                    fh.write(json.dumps(row_dict, sort_keys=True) + "\n")
            with conn:
                conn.executemany(
                    "DELETE FROM memories WHERE id = ?",
                    [(rid,) for rid in plan.junk_fact_ids],
                )
                # Write DB-private keyed rewind guards in the same transaction
                # BEFORE step 3 rewinds extractor_cursors, so a mid-repair crash
                # can never leave cursors rewound without guards in place.
                if archived_pairs:
                    guard_key = MemoryStore._get_or_create_guard_key(conn)
                    cutoff_rowid = max(0, int(pre_rewind_max_cursor))
                    conn.executemany(
                        "INSERT INTO deleted_fact_guards (digest, deleted_at, max_message_rowid) "
                        "VALUES (?, ?, ?) "
                        "ON CONFLICT(digest) DO UPDATE SET "
                        "deleted_at = MAX(deleted_at, excluded.deleted_at), "
                        "max_message_rowid = MAX(max_message_rowid, excluded.max_message_rowid)",
                        [
                            (
                                MemoryStore._rewind_guard_digest(guard_key, ent, txt),
                                now_ts,
                                cutoff_rowid,
                            )
                            for ent, txt in archived_pairs
                        ],
                    )
                has_fts = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
                ).fetchone()
                if has_fts:
                    conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            result.archived_facts = len(archived_rows)

        # 2. Recompute decayed confidence on floored rows AND charge owed decay
        # on all other non-floored rows before advancing decay_charged_through.
        if not no_recompute:
            has_marks = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='store_marks'"
            ).fetchone()
            charged_through: float | None = None
            if has_marks:
                mrow = conn.execute(
                    "SELECT value FROM store_marks WHERE name = ?", (DECAY_MARK,)
                ).fetchone()
                if mrow is not None:
                    charged_through = float(mrow["value"])

            updates: list[tuple[float, str]] = []
            for r in conn.execute("SELECT id, confidence, last_mentioned, timestamp, manual FROM memories"):
                rid = str(r["id"])
                conf = float(r["confidence"])
                last = float(r["last_mentioned"] or r["timestamp"] or 0.0)
                if r["manual"]:
                    if conf < 1.0:
                        updates.append((1.0, rid))
                        result.manual_restored += 1
                elif conf <= min_confidence:
                    orig = orig_confs.get(rid)
                    eff_base = orig if orig is not None else baseline_confidence
                    target = _elapsed_confidence(
                        last,
                        now=now_ts,
                        baseline=eff_base,
                        stale_days=stale_days,
                        decay_rate=decay_rate,
                        min_confidence=min_confidence,
                    )
                    if orig is not None:
                        target = min(target, orig)
                    if target > conf:
                        updates.append((target, rid))
                        result.confidence_recomputed += 1
                else:
                    # Charge owed elapsed decay on non-floored facts so advancing
                    # decay_charged_through never lets them skip decay.
                    decayed = _owed_decay_confidence(
                        conf,
                        last,
                        charged_through,
                        now=now_ts,
                        stale_days=stale_days,
                        decay_rate=decay_rate,
                        min_confidence=min_confidence,
                    )
                    if decayed < conf:
                        updates.append((decayed, rid))
                        result.owed_decay_charged += 1
            with conn:
                if updates:
                    conn.executemany(
                        "UPDATE memories SET confidence = ? WHERE id = ?",
                        updates,
                    )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS store_marks ("
                    "name TEXT PRIMARY KEY, value REAL NOT NULL, updated_at REAL NOT NULL)"
                )
                if charged_through is None or now_ts > charged_through:
                    conn.execute(
                        "INSERT INTO store_marks (name, value, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(name) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        (DECAY_MARK, now_ts, now_ts),
                    )

        # 3. Rewind extractor_cursors while protecting tombstoned sessions.
        if not no_rewind and plan.rewind_target_rowid is not None:
            has_cursors = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='extractor_cursors'"
            ).fetchone()
            if has_cursors:
                tomb_floors = plan.tombstoned_session_floors
                rewound = 0
                pinned = 0
                with conn:
                    existing_cursors = [
                        (str(r["scope"]), int(r["last_row_id"]))
                        for r in conn.execute("SELECT scope, last_row_id FROM extractor_cursors")
                    ]
                    for scope, cur_val in existing_cursors:
                        floor = max(plan.rewind_target_rowid, tomb_floors.get(scope, 0))
                        if cur_val > floor:
                            conn.execute(
                                "UPDATE extractor_cursors SET last_row_id = ?, updated_at = ? "
                                "WHERE scope = ?",
                                (floor, now_ts, scope),
                            )
                            rewound += 1
                    # Pin every tombstoned session's cursor at >= its tombstoned max_rowid
                    # so neither sweep nor flush can re-mine forgotten messages.
                    for sid, tomb_max in tomb_floors.items():
                        conn.execute(
                            "INSERT INTO extractor_cursors (scope, last_row_id, updated_at) "
                            "VALUES (?, ?, ?) "
                            "ON CONFLICT(scope) DO UPDATE SET "
                            "last_row_id = MAX(last_row_id, excluded.last_row_id), "
                            "updated_at = excluded.updated_at",
                            (sid, tomb_max, now_ts),
                        )
                        pinned += 1
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS store_marks ("
                        "name TEXT PRIMARY KEY, value REAL NOT NULL, updated_at REAL NOT NULL)"
                    )
                    conn.execute(
                        "INSERT INTO store_marks (name, value, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(name) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        (REPAIR_REWIND_MARK, float(plan.rewind_target_rowid), now_ts),
                    )
                result.cursors_rewound = rewound
                result.tombstoned_sessions_pinned = pinned
                result.rewind_target_rowid = plan.rewind_target_rowid

        # Checkpoint WAL cleanly.
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
    finally:
        conn.close()

    # 4. Archive junk wiki pages (move — never delete) and rebuild index cleanly.
    if not no_archive and plan.junk_wiki_pages:
        wiki_archive = archive_dir / "wiki"
        moved = 0
        for page in plan.junk_wiki_pages:
            if not page.exists():
                continue
            try:
                rel = page.relative_to(plan.wiki_root)
            except ValueError:
                rel = Path(page.name)
            dest = wiki_archive / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(page), str(dest))
            moved += 1
        result.archived_wiki_pages = moved

        if plan.wiki_root.is_dir():
            store = MemoryStore(db_path=plan.memory_db)
            compiler = WikiCompiler(store=store, wiki_root=plan.wiki_root)
            regen = compiler.regenerate_all()
            result.wiki_pages_regenerated = regen.get("pages", 0)

    manifest = {
        "stamp": stamp,
        "backup_path": str(backup_path),
        "archived_facts": result.archived_facts,
        "archived_wiki_pages": result.archived_wiki_pages,
        "manual_restored": result.manual_restored,
        "confidence_recomputed": result.confidence_recomputed,
        "owed_decay_charged": result.owed_decay_charged,
        "cursors_rewound": result.cursors_rewound,
        "tombstoned_sessions_pinned": result.tombstoned_sessions_pinned,
        "rewind_target_rowid": result.rewind_target_rowid,
        "junk_reasons": plan.junk_reasons,
    }
    (archive_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result
