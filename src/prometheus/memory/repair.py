"""One-time repair for ``memory.db`` and the compiled Prometheus wiki.

DRY RUN BY DEFAULT. Run ``oara memory-repair`` to inspect the plan without
touching any files, then ``oara memory-repair --apply`` (with the daemon
stopped) to execute after a WAL-safe SQLite backup.

Repairs performed (each reversible via the backup + timestamped archive):

1. **Archive junk facts and wiki pages (never delete).** Any non-manual fact
   flagged by :func:`prometheus.memory.entity_validation.classify_fact` is
   written to ``<archive>/archived_facts.jsonl`` before being removed from the
   active ``memories`` table (and ``memories_fts`` is rebuilt). Junk entity
   pages and noisy insight pages in ``wiki/`` are moved into
   ``<archive>/wiki/`` before regenerating ``index.md``.
2. **Recompute decayed confidence.** Restores ``manual=1`` (``/note``) rows to
   ``1.0`` and recomputes elapsed-time confidence for non-manual rows sitting
   at or below ``min_confidence`` (the historical casualty of per-cycle decay
   before elapsed-time decay landed), then updates ``decay_charged_through``.
3. **Rewind extraction cursors.** Clamps ``extractor_cursors`` back to a target
   ``lcm_messages`` rowid (auto-detected from the newest surviving ambient fact
   timestamp, or specified via ``--rewind-since`` / ``--rewind-to-rowid``) so
   the next ``MemoryExtractor`` pass re-mines conversations that were skipped
   during an extraction failure.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from prometheus.config.paths import config_dir_path, get_wiki_root, lcm_db_path
from prometheus.memory.entity_validation import classify_entity, classify_fact
from prometheus.memory.store import MemoryStore
from prometheus.memory.wiki_compiler import WikiCompiler, _safe_filename
from prometheus.sentinel.memory_consolidator import DECAY_MARK

DEFAULT_BASELINE_CONFIDENCE = 0.8
DEFAULT_STALE_DAYS = 90
DEFAULT_DECAY_RATE = 0.05
DEFAULT_MIN_CONFIDENCE = 0.1
DEFAULT_MAX_INSIGHT_ENTITIES = 50


@dataclass
class MemoryRepairPlan:
    """Read-only preview of what ``oara memory-repair --apply`` will do."""

    memory_db: Path
    lcm_db: Path | None
    wiki_root: Path
    archive_root: Path
    total_memories: int = 0
    junk_fact_ids: list[str] = field(default_factory=list)
    junk_reasons: dict[str, int] = field(default_factory=dict)
    junk_wiki_pages: list[Path] = field(default_factory=list)
    manual_restore_count: int = 0
    confidence_recompute_count: int = 0
    rewind_target_rowid: int | None = None
    rewind_source: str = "none"
    cursors_to_rewind: int = 0
    current_global_cursor: int = 0


@dataclass
class MemoryRepairResult:
    """Summary returned by :func:`apply_memory_repair`."""

    backup_path: Path
    archive_dir: Path
    archived_facts: int = 0
    archived_wiki_pages: int = 0
    manual_restored: int = 0
    confidence_recomputed: int = 0
    cursors_rewound: int = 0
    rewind_target_rowid: int | None = None
    wiki_pages_regenerated: int = 0


def _stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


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
    if len(text) == 10:
        dt = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _resolve_rewind_rowid(
    *,
    lcm_db: Path | None,
    latest_ambient_ts: float | None,
    rewind_to_rowid: int | None,
    rewind_since: str | None,
    no_rewind: bool,
) -> tuple[int | None, str]:
    if no_rewind:
        return None, "disabled"
    if rewind_to_rowid is not None:
        return max(0, int(rewind_to_rowid)), f"explicit rowid {max(0, int(rewind_to_rowid))}"
    if lcm_db is None or not lcm_db.exists():
        return None, "lcm.db not found"

    since_ts: float | None = None
    label = "auto"
    if rewind_since:
        since_ts = _parse_since_timestamp(rewind_since)
        label = f"since {rewind_since}"
    elif latest_ambient_ts is not None:
        since_ts = latest_ambient_ts
        iso = datetime.fromtimestamp(since_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        label = f"auto (newest fact {iso})"
    else:
        return 0, "auto (no ambient facts — rewind to 0)"

    conn = sqlite3.connect(f"file:{lcm_db}?mode=ro", uri=True)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_messages'"
        ).fetchone()
        if not has_table:
            return None, "lcm_messages table absent"
        row = conn.execute(
            "SELECT MIN(rowid) FROM lcm_messages WHERE timestamp >= ?",
            (since_ts,),
        ).fetchone()
        if row and row[0] is not None:
            return max(0, int(row[0]) - 1), label
        # Every message is older than since_ts -> nothing to rewind past.
        mx = conn.execute("SELECT MAX(rowid) FROM lcm_messages").fetchone()
        return int(mx[0] or 0), label
    finally:
        conn.close()


def _load_memory_rows_ro(memory_db: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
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
        return rows, cursors
    finally:
        conn.close()


def plan_memory_repair(
    *,
    memory_db: Path | None = None,
    lcm_db: Path | None = None,
    wiki_root: Path | None = None,
    archive_root: Path | None = None,
    now: float | None = None,
    baseline_confidence: float = DEFAULT_BASELINE_CONFIDENCE,
    stale_days: int = DEFAULT_STALE_DAYS,
    decay_rate: float = DEFAULT_DECAY_RATE,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_insight_entities: int = DEFAULT_MAX_INSIGHT_ENTITIES,
    rewind_to_rowid: int | None = None,
    rewind_since: str | None = None,
    no_rewind: bool = False,
    no_archive: bool = False,
    no_recompute: bool = False,
) -> MemoryRepairPlan:
    """Inspect ``memory.db``, ``lcm.db`` and ``wiki/`` read-only and build a repair plan."""
    cfg_dir = config_dir_path()
    mdb = memory_db or (cfg_dir / "memory.db")
    ldb = lcm_db if lcm_db is not None else lcm_db_path()
    wroot = wiki_root or get_wiki_root()
    aroot = archive_root or (cfg_dir / "memory-archive")
    now_ts = time.time() if now is None else now

    plan = MemoryRepairPlan(
        memory_db=mdb,
        lcm_db=ldb,
        wiki_root=wroot,
        archive_root=aroot,
    )
    if not mdb.exists():
        return plan

    rows, cursors = _load_memory_rows_ro(mdb)
    plan.total_memories = len(rows)
    plan.current_global_cursor = cursors.get("*", 0)

    surviving_rows: list[dict[str, Any]] = []
    junk_ids: list[str] = []
    reasons: dict[str, int] = {}

    for r in rows:
        is_manual = bool(r.get("manual"))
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

    # Wiki pages to archive (entity pages with no surviving valid entity + noisy insights)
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

    # Confidence recomputation preview over surviving rows
    if not no_recompute:
        for r in surviving_rows:
            conf = float(r.get("confidence", 0.0))
            if r.get("manual"):
                if conf < 1.0:
                    plan.manual_restore_count += 1
            elif conf <= min_confidence:
                last = float(r.get("last_mentioned") or r.get("timestamp") or 0.0)
                target = _elapsed_confidence(
                    last,
                    now=now_ts,
                    baseline=baseline_confidence,
                    stale_days=stale_days,
                    decay_rate=decay_rate,
                    min_confidence=min_confidence,
                )
                if target > conf:
                    plan.confidence_recompute_count += 1

    # Rewind preview
    ambient_ts = [
        float(r["timestamp"])
        for r in surviving_rows
        if not r.get("manual") and r.get("timestamp") is not None
    ]
    latest_ambient = max(ambient_ts) if ambient_ts else None
    target_rowid, source = _resolve_rewind_rowid(
        lcm_db=ldb,
        latest_ambient_ts=latest_ambient,
        rewind_to_rowid=rewind_to_rowid,
        rewind_since=rewind_since,
        no_rewind=no_rewind,
    )
    plan.rewind_target_rowid = target_rowid
    plan.rewind_source = source
    if target_rowid is not None:
        plan.cursors_to_rewind = sum(
            1 for v in cursors.values() if v > target_rowid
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
) -> MemoryRepairResult:
    """Execute *plan* after taking a WAL-safe backup of ``memory.db``."""
    if not plan.memory_db.exists():
        raise FileNotFoundError(f"memory.db not found at {plan.memory_db}")

    now_ts = time.time() if now is None else now
    stamp = _stamp()
    backup_path = _backup_sqlite(plan.memory_db, stamp)
    archive_dir = _unique_archive_dir(plan.archive_root, stamp)

    result = MemoryRepairResult(backup_path=backup_path, archive_dir=archive_dir)

    conn = sqlite3.connect(str(plan.memory_db))
    conn.row_factory = sqlite3.Row
    try:
        # 1. Archive junk facts (write full JSONL copy BEFORE deleting from active table).
        if not no_archive and plan.junk_fact_ids:
            junk_set = set(plan.junk_fact_ids)
            archive_jsonl = archive_dir / "archived_facts.jsonl"
            archived_rows: list[dict[str, Any]] = []
            for r in conn.execute("SELECT * FROM memories"):
                if str(r["id"]) in junk_set:
                    archived_rows.append(dict(r))
            with archive_jsonl.open("w", encoding="utf-8") as fh:
                for row_dict in archived_rows:
                    fh.write(json.dumps(row_dict, sort_keys=True) + "\n")
            with conn:
                conn.executemany(
                    "DELETE FROM memories WHERE id = ?",
                    [(rid,) for rid in plan.junk_fact_ids],
                )
                has_fts = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
                ).fetchone()
                if has_fts:
                    conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            result.archived_facts = len(archived_rows)

        # 2. Recompute decayed confidence on surviving rows.
        if not no_recompute:
            updates: list[tuple[float, str]] = []
            for r in conn.execute("SELECT id, confidence, last_mentioned, timestamp, manual FROM memories"):
                conf = float(r["confidence"])
                if r["manual"]:
                    if conf < 1.0:
                        updates.append((1.0, str(r["id"])))
                        result.manual_restored += 1
                elif conf <= min_confidence:
                    last = float(r["last_mentioned"] or r["timestamp"] or 0.0)
                    target = _elapsed_confidence(
                        last,
                        now=now_ts,
                        baseline=baseline_confidence,
                        stale_days=stale_days,
                        decay_rate=decay_rate,
                        min_confidence=min_confidence,
                    )
                    if target > conf:
                        updates.append((target, str(r["id"])))
                        result.confidence_recomputed += 1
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
                conn.execute(
                    "INSERT INTO store_marks (name, value, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(name) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (DECAY_MARK, now_ts, now_ts),
                )

        # 3. Rewind extractor_cursors.
        if not no_rewind and plan.rewind_target_rowid is not None:
            has_cursors = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='extractor_cursors'"
            ).fetchone()
            if has_cursors:
                with conn:
                    cur = conn.execute(
                        "UPDATE extractor_cursors SET last_row_id = ?, updated_at = ? "
                        "WHERE last_row_id > ?",
                        (plan.rewind_target_rowid, now_ts, plan.rewind_target_rowid),
                    )
                    result.cursors_rewound = cur.rowcount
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

    # Write machine-readable archive manifest for auditability / rollback.
    manifest = {
        "stamp": stamp,
        "backup_path": str(backup_path),
        "archived_facts": result.archived_facts,
        "archived_wiki_pages": result.archived_wiki_pages,
        "manual_restored": result.manual_restored,
        "confidence_recomputed": result.confidence_recomputed,
        "cursors_rewound": result.cursors_rewound,
        "rewind_target_rowid": result.rewind_target_rowid,
        "junk_reasons": plan.junk_reasons,
    }
    (archive_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result
