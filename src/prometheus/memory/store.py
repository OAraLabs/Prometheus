"""SQLite-backed memory store with FTS5 search.

Schema mirrors OpenClaw's proven memories table structure.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import sqlite3
import string
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from uuid import uuid4

from prometheus.config.paths import get_config_dir
from prometheus.security.log_redaction import redact_capture, redact_json_text, redact_secrets

log = logging.getLogger(__name__)

_DB_NAME = "memory.db"

# Reserved ``extractor_cursors.scope`` key: the DEFAULT FLOOR for any session
# that has no cursor row of its own. Not a session id — '*' cannot collide with
# one, because every real session id is ``<platform>:<id>`` or a reserved
# literal, and none is a bare asterisk.
#
# It is load-bearing, not bookkeeping: a per-session cursor is authoritative
# when present, and this is what an ABSENT one resolves to. Without it a
# brand-new session, or a fresh install, would resolve to rowid 0 and read the
# entire store.
EXTRACTOR_GLOBAL_SCOPE = "*"

# The one ``source_event_ids`` entry a ``/note`` records. It names no chat, so a note cannot be
# traced to the conversation it was typed in, only to the fact it was merged into.
MANUAL_SOURCE = "manual"

_DEDUP_TRAILING = string.punctuation + " "


def _normalize_for_dedup(text: str) -> str:
    """Normalize a fact/entity string for duplicate detection.

    Lowercase + collapse internal whitespace + strip trailing
    punctuation/whitespace. Deterministic; no embeddings. Strings that
    differ only by case, spacing, or trailing punctuation collapse to the
    same key; genuinely different wording stays distinct.
    """
    if not text:
        return ""
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed.rstrip(_DEDUP_TRAILING)


def _get_db_path() -> Path:
    return get_config_dir() / _DB_NAME


class MemoryWriteError(RuntimeError):
    """A memory write failed to commit a row.

    Raised — never swallowed — so a failed write surfaces to the caller (and the
    user) instead of being hidden behind a false success. Closes the false-ack
    bug class for every write path, not just the concurrency one.
    """


class MemoryStore:
    """SQLite memory store with FTS5 full-text search.

    Tables:
      messages  — conversation history (with FTS5 index)
      memories  — extracted entity facts (with FTS5 index)
      summaries — compressed conversation summaries

    Thread-safety: the daemon drives one MemoryStore from several threads — the
    memory extractor's batch, synthesis, sentinel, and the Telegram /note
    handler. A single sqlite connection is NOT safe for concurrent writers: the
    shared transaction state corrupts and a write is silently lost (acked but
    never committed). So every mutation funnels through the single ``_write``
    choke-point under one lock — single-writer discipline at the connection
    level, and a future write path physically cannot forget the lock because
    ``_write`` is the only committer.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else _get_db_path()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # Serializes ALL access to the shared connection — writes AND reads.
        # Store reads are infrequent (periodic SENTINEL/compile, on-demand
        # /status·/memory; the per-turn path is file-based wiki_query, never a
        # store read), so locking them adds no hot-path latency and removes the
        # read-vs-write sqlite C-API collision entirely. RLock: reentrant, so a
        # write path that composes another (dedupe_existing -> delete/update)
        # can't deadlock; one lock, no lock-ordering risk.
        self._lock = threading.RLock()
        self._apply_schema()

    # ------------------------------------------------------------------
    # Connection choke-points — the ONLY code that touches self._conn
    # ------------------------------------------------------------------

    def _write(self, fn):
        """Run ``fn(conn)`` under the lock, commit, return its result — the sole
        committer.

        On ANY error: roll back and RE-RAISE — never swallow, so a failed or
        lost write surfaces instead of a false success.
        """
        with self._lock:
            try:
                result = fn(self._conn)
                self._conn.commit()
                return result
            except Exception:
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                raise

    def _read(self, fn):
        """Run ``fn(conn)`` under the same lock and return its result (no commit).

        Serializes reads with writes on the shared connection so a read can't hit
        the C-API misuse mid-write or see torn state.
        """
        with self._lock:
            return fn(self._conn)

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _apply_schema(self) -> None:
        self._write(lambda conn: conn.executescript("""
            PRAGMA journal_mode=WAL;

            -- DEPRECATED 2026-05-26 — superseded by LCM (LCMConversationStore)
            -- as the conversation store. Kept temporarily because tests still
            -- exercise this path; remove in follow-up PR alongside the test
            -- cleanup. No new code should call this. See:
            -- fix/memory-lcm-full-rewire commit message.
            CREATE TABLE IF NOT EXISTS messages (
                id          TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   REAL NOT NULL,
                compressed  INTEGER NOT NULL DEFAULT 0
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                id UNINDEXED,
                content,
                content='messages',
                content_rowid='rowid'
            );

            CREATE TABLE IF NOT EXISTS memories (
                id                TEXT PRIMARY KEY,
                entity_type       TEXT NOT NULL,
                entity_name       TEXT NOT NULL,
                relationship      TEXT NOT NULL,
                fact              TEXT NOT NULL,
                confidence        REAL NOT NULL DEFAULT 0.5,
                source_event_ids  TEXT NOT NULL DEFAULT '[]',
                last_mentioned    REAL NOT NULL,
                mention_count     INTEGER NOT NULL DEFAULT 1,
                tags              TEXT NOT NULL DEFAULT '[]',
                timestamp         REAL NOT NULL,
                manual            INTEGER NOT NULL DEFAULT 0
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                id UNINDEXED,
                entity_name,
                fact,
                content='memories',
                content_rowid='rowid'
            );

            CREATE TABLE IF NOT EXISTS summaries (
                id                  TEXT PRIMARY KEY,
                source_message_ids  TEXT NOT NULL DEFAULT '[]',
                summary_text        TEXT NOT NULL,
                level               INTEGER NOT NULL DEFAULT 1,
                timestamp           REAL NOT NULL
            );

            -- How far the MemoryExtractor has consumed the LCM conversation
            -- store. Lives here, in the extractor's OWN store, rather than in
            -- lcm.db: extraction progress is a fact about the consumer, and the
            -- conversation store stays read-only from the extractor's side.
            --
            -- ``scope`` is a session_id, or '*' for the reserved default floor
            -- (see EXTRACTOR_GLOBAL_SCOPE). ``last_row_id`` is an LCM rowid —
            -- monotonic, unique, and restart-stable, unlike the timestamp this
            -- replaced. It superseded a single in-memory float that served two
            -- scopes at once and therefore failed in BOTH directions: reset to
            -- 0.0 on every restart (re-mining the oldest rows across all
            -- sessions) while a per-session pre-compaction flush advanced it
            -- globally (stranding every other session's rows below it forever).
            CREATE TABLE IF NOT EXISTS extractor_cursors (
                scope       TEXT PRIMARY KEY,
                last_row_id INTEGER NOT NULL,
                updated_at  REAL NOT NULL
            );

            -- Named marks a maintenance pass keeps about THIS store. First
            -- user: the MemoryConsolidator's ``decay_charged_through``, the
            -- wall-clock time up to which confidence decay has been charged,
            -- so decay goes by elapsed time and a restart never charges the
            -- same window twice. It lives with the facts it describes: a
            -- restored or replaced memory.db carries its own mark.
            CREATE TABLE IF NOT EXISTS store_marks (
                name        TEXT PRIMARY KEY,
                value       REAL NOT NULL,
                updated_at  REAL NOT NULL
            );

            -- FTS sync triggers (passive-recall sprint). Both FTS tables are
            -- external-content (content=); FTS5 requires index maintenance to
            -- go through the special 'delete' command keyed by the CONTENT
            -- table's rowid. The store used to hand-roll DML instead —
            -- INSERT without rowid (mints an orphan index row per write) and
            -- plain DELETE (never reaches the index) — which corrupted the
            -- index over time ("fts5: missing row N from content table").
            -- Triggers make every write path sync by construction, including
            -- raw SQL like dedupe_existing. _migrate_fts_integrity() rebuilds
            -- once to heal indexes corrupted by the old path.
            CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
                INSERT INTO messages_fts(rowid, id, content)
                VALUES (new.rowid, new.id, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, id, content)
                VALUES ('delete', old.rowid, old.id, old.content);
            END;
            CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, id, content)
                VALUES ('delete', old.rowid, old.id, old.content);
                INSERT INTO messages_fts(rowid, id, content)
                VALUES (new.rowid, new.id, new.content);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_fts_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, id, entity_name, fact)
                VALUES (new.rowid, new.id, new.entity_name, new.fact);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_fts_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, id, entity_name, fact)
                VALUES ('delete', old.rowid, old.id, old.entity_name, old.fact);
            END;
            CREATE TRIGGER IF NOT EXISTS memories_fts_au AFTER UPDATE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, id, entity_name, fact)
                VALUES ('delete', old.rowid, old.id, old.entity_name, old.fact);
                INSERT INTO memories_fts(rowid, id, entity_name, fact)
                VALUES (new.rowid, new.id, new.entity_name, new.fact);
            END;
        """))
        self._migrate_manual_column()
        self._migrate_fts_integrity()

    def _migrate_manual_column(self) -> None:
        """Add the ``manual`` flag column to a pre-manual-layer memories table.

        Idempotent: a no-op when the column already exists (the common path on
        every startup — no snapshot, no write). When it is missing (a DB created
        before the manual layer), snapshot the DB out-of-tree first, then ALTER.
        Fail loud — a failed snapshot or ALTER propagates rather than leaving the
        table half-migrated.
        """
        cols = {
            row[1]
            for row in self._read(
                lambda conn: conn.execute("PRAGMA table_info(memories)").fetchall()
            )
        }
        if "manual" in cols:
            return
        self._snapshot_db()
        self._write(
            lambda conn: conn.execute(
                "ALTER TABLE memories ADD COLUMN manual INTEGER NOT NULL DEFAULT 0"
            )
        )

    def _migrate_fts_integrity(self) -> None:
        """One-time rebuild of both FTS indexes (passive-recall sprint).

        DBs written before the sync triggers existed carry corrupted
        external-content indexes: the old hand-rolled DML inserted without a
        rowid (orphan index rows) and deleted without the FTS 'delete'
        command, so any MATCH could raise "fts5: missing row N from content
        table". ``PRAGMA user_version`` gates the rebuild to once per DB;
        the triggers keep it consistent from then on. Fail loud — a failed
        rebuild propagates rather than leaving search broken but silent.
        """
        version = self._read(
            lambda conn: conn.execute("PRAGMA user_version").fetchone()[0]
        )
        if version >= 1:
            return
        has_rows = self._read(
            lambda conn: conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            or conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        )
        if has_rows:
            # Only snapshot DBs with data — fresh/empty stores (every unit
            # test, first boot) have nothing to protect.
            self._snapshot_db(reason="FTS rebuild")

        def _op(conn):
            conn.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
            conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')")
            conn.execute("PRAGMA user_version = 1")

        self._write(_op)
        if has_rows:
            log.info("MemoryStore: FTS indexes rebuilt (one-time integrity migration)")

    def _snapshot_db(self, *, reason: str = "manual migration") -> None:
        """Back the database up out-of-tree, timestamped, before a migration.

        The copy is made with SQLite's backup API, never by copying the file:
        the store runs in WAL mode, and a committed write lives in
        ``memory.db-wal`` until a checkpoint folds it into ``memory.db``, so a
        copy of the file alone can miss committed rows. The copy is checked
        before it counts as a snapshot.

        A snapshot never overwrites a snapshot. The stamp is one-second
        granular and one open can snapshot twice (a pre-manual DB with rows
        runs the manual-column migration, then the FTS rebuild), so the file
        is created exclusively, and a taken name moves to the next free
        ``-N`` suffix. Fail loud: a failed or corrupt copy is removed and the
        error propagates, so no migration runs unprotected and nothing
        half-written is left looking like a backup.
        """
        src = self._db_path
        if not src.exists():
            return  # nothing to back up (in-memory / brand-new DB)
        ts = time.strftime("%Y%m%dT%H%M%S", time.localtime())
        dst = src.with_name(f"{src.name}.backup-{ts}")
        n = 0
        while True:
            try:
                # Owner-only from its first byte; an existing file is never reused.
                os.close(os.open(dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                break
            except FileExistsError:
                n += 1
                dst = src.with_name(f"{src.name}.backup-{ts}-{n}")

        def _refuse_to_spin(status: int, remaining: int, total: int) -> None:
            # Python's backup retries BUSY/LOCKED forever; a migration must not
            # hang the daemon's start.
            if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise sqlite3.OperationalError(f"{src} was locked during the snapshot")

        try:
            copy = sqlite3.connect(str(dst))
            try:
                self._read(lambda conn: conn.backup(copy, progress=_refuse_to_spin))
                integrity = copy.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                copy.close()
            if integrity != "ok":
                raise sqlite3.DatabaseError(
                    f"snapshot {dst} failed integrity_check: {integrity}"
                )
        except BaseException:
            # A partial or corrupt copy is not a backup: never leave one looking like one.
            dst.unlink(missing_ok=True)
            raise
        log.info("MemoryStore: snapshotted %s -> %s before %s", src, dst, reason)

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    # DEPRECATED 2026-05-26 — superseded by LCM (LCMConversationStore)
    # as the conversation store. Kept temporarily because tests still
    # exercise this path; remove in follow-up PR alongside the test
    # cleanup. No new code should call this. See:
    # fix/memory-lcm-full-rewire commit message.
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        message_id: str | None = None,
        compressed: bool = False,
    ) -> str:
        """Insert a conversation message. Returns the message ID."""
        mid = message_id or uuid4().hex
        now = time.time()

        def _op(conn):
            # FTS stays in sync via the messages_fts_* triggers (OR REPLACE
            # is DELETE+INSERT under the hood, firing both AD and AI).
            conn.execute(
                "INSERT OR REPLACE INTO messages (id, session_id, role, content, timestamp, compressed)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (mid, session_id, role, content, now, int(compressed)),
            )

        self._write(_op)
        return mid

    def get_messages(
        self,
        session_id: str,
        *,
        since: float | None = None,
        compressed: bool | None = None,
        limit: int = 200,
    ) -> list[dict]:
        """Return messages for a session, newest first."""
        query = "SELECT * FROM messages WHERE session_id = ?"
        params: list = [session_id]
        if since is not None:
            query += " AND timestamp >= ?"
            params.append(since)
        if compressed is not None:
            query += " AND compressed = ?"
            params.append(int(compressed))
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._read(lambda conn: conn.execute(query, params).fetchall())
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Memories
    # ------------------------------------------------------------------

    def persist_memory(
        self,
        entity_type: str,
        entity_name: str,
        fact: str,
        confidence: float,
        *,
        relationship: str | None = None,
        source_event_ids: list[str] | None = None,
        tags: list[str] | None = None,
        memory_id: str | None = None,
        manual: bool = False,
    ) -> str:
        """Insert or update a memory fact. Returns the memory ID.

        ``manual`` flags a human-asserted fact (e.g. ``/note``). On a dedup
        hit the flag is *unioned* (``MAX``) onto the existing row — once manual,
        stays manual — so a ``/note`` that matches an ambient fact upgrades that
        one row rather than creating a duplicate.

        Provenance is mandatory: ``source_event_ids`` must be a non-empty
        list, else this raises ``ValueError``. Silent source-less writes
        render as ``source: unknown`` in the wiki and are the bug class
        SPRINT MEMORY-1 closes (forward-regression invariant).

        Deduplication is *normalized*: a fact is a duplicate of an existing
        one when, for the same entity (case-insensitive), the two facts
        normalize equal (see :func:`_normalize_for_dedup`). Lexical
        paraphrases — case / whitespace / trailing punctuation — coalesce
        into one row (``mention_count`` incremented, ``source_event_ids``
        unioned, confidence maxed); genuinely different facts stay separate.
        """
        if not source_event_ids:
            raise ValueError(
                "persist_memory requires a non-empty source_event_ids — "
                "provenance is mandatory (no silent 'unknown' writes)"
            )

        # Token shapes are redacted before a fact is kept (X.37): recall reads
        # facts back into the system prompt, and the wiki compiles them into
        # pages. Dedup then compares redacted text with redacted text.
        entity_name = redact_secrets(entity_name)
        fact = redact_secrets(fact)
        tags = redact_capture(tags) if tags else tags
        now = time.time()
        rel = redact_secrets(relationship) if relationship else "fact"
        norm_fact = _normalize_for_dedup(fact)

        def _op(conn):
            # Normalized duplicate check: scan this entity's rows (few) and
            # match on the normalized fact. Entity match is case-insensitive.
            candidates = conn.execute(
                "SELECT id, fact, source_event_ids FROM memories"
                " WHERE entity_name = ? COLLATE NOCASE",
                (entity_name,),
            ).fetchall()
            existing = next(
                (c for c in candidates if _normalize_for_dedup(c["fact"]) == norm_fact),
                None,
            )

            if existing:
                mid = existing["id"]
                merged_sources = sorted(
                    set(json.loads(existing["source_event_ids"] or "[]"))
                    | set(source_event_ids)
                )
                cur = conn.execute(
                    "UPDATE memories SET confidence = MAX(confidence, ?),"
                    " mention_count = mention_count + 1, last_mentioned = ?,"
                    " source_event_ids = ?, manual = MAX(manual, ?) WHERE id = ?",
                    (confidence, now, json.dumps(merged_sources), int(manual), mid),
                )
                if cur.rowcount != 1:
                    raise MemoryWriteError(
                        f"persist_memory: dedup UPDATE matched {cur.rowcount} rows "
                        f"for id={mid} (expected 1)"
                    )
                return mid

            mid = memory_id or uuid4().hex
            cur = conn.execute(
                "INSERT INTO memories"
                " (id, entity_type, entity_name, relationship, fact, confidence,"
                "  source_event_ids, last_mentioned, mention_count, tags, timestamp,"
                "  manual)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)",
                (
                    mid,
                    entity_type,
                    entity_name,
                    rel,
                    fact,
                    confidence,
                    json.dumps(source_event_ids or []),
                    now,
                    json.dumps(tags or []),
                    now,
                    int(manual),
                ),
            )
            if cur.rowcount != 1:
                raise MemoryWriteError(
                    f"persist_memory: INSERT wrote {cur.rowcount} rows (expected 1)"
                )
            # FTS index entry is created by the memories_fts_ai trigger.
            return mid

        return self._write(_op)

    # ------------------------------------------------------------------
    # Extractor cursors
    # ------------------------------------------------------------------

    def get_extractor_cursor(self, scope: str) -> int:
        """Last LCM rowid consumed for *scope*, or 0 if it has no row.

        0 means "no cursor recorded", NOT "start from the beginning" — callers
        resolve an absent per-session cursor against the reserved global floor
        (:data:`EXTRACTOR_GLOBAL_SCOPE`), which is what stops a fresh install
        AND a brand-new session from being read from rowid 0.
        """
        row = self._read(lambda conn: conn.execute(
            "SELECT last_row_id FROM extractor_cursors WHERE scope = ?", (scope,)
        ).fetchone())
        return int(row["last_row_id"]) if row else 0

    def set_extractor_cursor(self, scope: str, row_id: int) -> None:
        """Advance *scope*'s cursor to *row_id*.

        Monotonic by construction: ``MAX(existing, new)``, so an out-of-order
        or stale write can never rewind a cursor and re-expose already-mined
        rows. That property is the whole point of the table, so it is enforced
        in SQL rather than left to every caller.
        """
        def _op(conn):
            conn.execute(
                "INSERT INTO extractor_cursors (scope, last_row_id, updated_at)"
                " VALUES (?, ?, ?)"
                " ON CONFLICT(scope) DO UPDATE SET"
                "   last_row_id = MAX(last_row_id, excluded.last_row_id),"
                "   updated_at = excluded.updated_at",
                (scope, int(row_id), time.time()),
            )

        self._write(_op)

    def get_mark(self, name: str) -> float | None:
        """The value of mark *name* (see ``store_marks``), or None if unset."""
        row = self._read(lambda conn: conn.execute(
            "SELECT value FROM store_marks WHERE name = ?", (name,)
        ).fetchone())
        return float(row["value"]) if row else None

    def set_mark(self, name: str, value: float) -> None:
        """Set mark *name* to *value*."""
        def _op(conn):
            conn.execute(
                "INSERT INTO store_marks (name, value, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET"
                "   value = excluded.value, updated_at = excluded.updated_at",
                (name, float(value), time.time()),
            )

        self._write(_op)

    def delete_mark(self, name: str) -> None:
        """Delete mark *name* from ``store_marks`` if present."""
        self._write(lambda conn: conn.execute("DELETE FROM store_marks WHERE name = ?", (name,)))

    def seed_extractor_cursor_if_absent(
        self, row_id: int, per_session: dict[str, int] | None = None,
    ) -> bool:
        """One-time migration: set the global floor to *row_id* if unset.

        THE MIGRATION TRADE, stated where it is made. Seeding at 0 — the
        obvious default — would make the first pass after this change perform
        exactly the full-history re-mine the change exists to prevent, once,
        over the entire conversation store. So the global floor is seeded from
        the CURRENT max rowid: everything already in the store is treated as
        consumed. Anything genuinely unmined before this deploy stays unmined,
        permanently. That is the deliberate cost of not re-mining ~5 MB of
        history on first boot, and it is a one-way door.

        ``per_session`` additionally writes one row per session at that
        session's own max rowid. **Given a correct global floor it is
        behaviourally inert** — an absent per-session cursor already resolves
        to that floor, and ``_cursor_for`` takes ``max(global, own)``, so a
        session seeded at its own (lower) max rowid reads exactly the rows it
        would have read anyway; ``test_per_session_seeding_is_behaviourally_inert``
        pins that.

        Given an INCORRECT global floor it is not inert — it is a backstop, and
        that was discovered rather than designed: mutating the global seed to 0
        left the mined set unchanged, because the per-session rows excluded the
        same history. Worth stating plainly, because it means the two are not
        independent controls and a test asserting only the mined set cannot
        distinguish them (§3b's defence-in-depth variant).

        It is there for AUDITABILITY, which a one-way door earns: after the
        deploy you can read the table and see, per session, the exact rowid
        the migration decided was already consumed. With only the '*' row the
        state is equally correct and shows one number for 131 sessions, so
        "did the migration do the right thing for MY chat" is unanswerable
        without re-deriving it. A migration you cannot audit after the fact is
        one you have to trust, and this one cannot be re-run.

        Returns True if it seeded, False if a cursor already existed (so the
        caller can log which happened rather than guess).
        """
        def _op(conn):
            cur = conn.execute(
                "INSERT OR IGNORE INTO extractor_cursors"
                " (scope, last_row_id, updated_at) VALUES (?, ?, ?)",
                (EXTRACTOR_GLOBAL_SCOPE, int(row_id), time.time()),
            )
            # Only when the global row was genuinely absent: this is the
            # migration, not a repair. Re-seeding per-session rows on a later
            # boot could otherwise write a stale floor beside a live cursor.
            if cur.rowcount == 1 and per_session:
                now = time.time()
                conn.executemany(
                    "INSERT OR IGNORE INTO extractor_cursors"
                    " (scope, last_row_id, updated_at) VALUES (?, ?, ?)",
                    [(str(s), int(r), now) for s, r in per_session.items() if s],
                )
            return cur.rowcount == 1

        return self._write(_op)

    def dedupe_existing(self) -> int:
        """One-time backfill: collapse normalized-equal rows per entity.

        For each group of rows that are normalized-equal (same normalized
        entity_name + normalized fact), keep the earliest row and merge the
        rest into it: ``source_event_ids`` UNIONed, ``mention_count`` SUMMED,
        confidence MAXed. Dropping either source or count would silently
        shred provenance — so union-and-sum is the invariant, not a count
        target. Returns the number of rows removed. No-op on an empty store.
        """
        rows = self._read(
            lambda conn: conn.execute(
                "SELECT id, entity_name, fact, confidence, source_event_ids,"
                " mention_count, timestamp FROM memories"
            ).fetchall()
        )

        groups: dict[tuple[str, str], list] = defaultdict(list)
        for r in rows:
            key = (
                _normalize_for_dedup(r["entity_name"]),
                _normalize_for_dedup(r["fact"]),
            )
            groups[key].append(r)

        removed = 0
        for group in groups.values():
            if len(group) < 2:
                continue
            # Earliest row (smallest timestamp) is the survivor.
            group = sorted(group, key=lambda r: r["timestamp"])
            survivor = group[0]
            sources = set(json.loads(survivor["source_event_ids"] or "[]"))
            mentions = survivor["mention_count"]
            conf = survivor["confidence"]
            for loser in group[1:]:
                sources |= set(json.loads(loser["source_event_ids"] or "[]"))
                mentions += loser["mention_count"]
                conf = max(conf, loser["confidence"])
                self.delete_memory(loser["id"], record_rewind_guard=False)
                removed += 1
            self.update_memory(
                survivor["id"],
                source_event_ids=sorted(sources),
                mention_count=mentions,
                confidence=conf,
            )
        return removed

    def search_memories(
        self,
        *,
        query: str | None = None,
        entity: str | None = None,
        entity_type: str | None = None,
        min_confidence: float = 0.0,
        limit: int = 20,
        match_any: bool = False,
    ) -> list[dict]:
        """Search memories by full-text query or by entity name / type.

        ``match_any`` switches the FTS query from implicit AND to OR over
        the tokens. The default AND is right for targeted lookups; recall
        passes whole-message keyword sets where requiring every token to
        appear in one fact would almost never match (bm25 rank still puts
        multi-token hits first).
        """
        if query:
            # FTS5 search. Sanitize like the LCM stores — this site passed
            # the raw query into MATCH, so punctuation ('.', '?') raised
            # fts5 syntax errors (same class as the lcm_expand_query bug).
            from prometheus.memory.lcm_fts5 import sanitize_fts5_query

            safe_query = sanitize_fts5_query(query)
            if not safe_query:
                return []
            if match_any:
                # The sanitizer emits space-joined quoted word tokens (no
                # spaces inside a token), so splitting on " " is exact.
                safe_query = " OR ".join(safe_query.split(" "))
            sql = (
                "SELECT m.* FROM memories m"
                " JOIN memories_fts fts ON m.id = fts.id"
                " WHERE memories_fts MATCH ? AND m.confidence >= ?"
                " ORDER BY rank LIMIT ?"
            )
            params = (safe_query, min_confidence, limit)
        elif entity:
            sql = (
                "SELECT * FROM memories"
                " WHERE entity_name LIKE ? AND confidence >= ?"
                " ORDER BY confidence DESC LIMIT ?"
            )
            params = (f"%{entity}%", min_confidence, limit)
        elif entity_type:
            sql = (
                "SELECT * FROM memories"
                " WHERE entity_type = ? AND confidence >= ?"
                " ORDER BY confidence DESC LIMIT ?"
            )
            params = (entity_type, min_confidence, limit)
        else:
            sql = (
                "SELECT * FROM memories WHERE confidence >= ?"
                " ORDER BY confidence DESC LIMIT ?"
            )
            params = (min_confidence, limit)
        rows = self._read(lambda conn: conn.execute(sql, params).fetchall())

        results = []
        for row in rows:
            d = dict(row)
            d["source_event_ids"] = json.loads(d["source_event_ids"])
            d["tags"] = json.loads(d["tags"])
            results.append(d)
        return results

    def get_all_memories(
        self,
        *,
        min_confidence: float = 0.0,
        limit: int = 1000,
    ) -> list[dict]:
        """Return all memories above *min_confidence*, newest first."""
        rows = self._read(
            lambda conn: conn.execute(
                "SELECT * FROM memories WHERE confidence >= ?"
                " ORDER BY timestamp DESC LIMIT ?",
                (min_confidence, limit),
            ).fetchall()
        )
        results = []
        for row in rows:
            d = dict(row)
            d["source_event_ids"] = json.loads(d["source_event_ids"])
            d["tags"] = json.loads(d["tags"])
            results.append(d)
        return results

    def update_memory(self, memory_id: str, **fields: object) -> None:
        """Update arbitrary columns on a memory by ID."""
        if not fields:
            return
        allowed = {
            "entity_type", "entity_name", "relationship", "fact",
            "confidence", "source_event_ids", "last_mentioned",
            "mention_count", "tags",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return

        # Redacted as persist_memory does: an update is a write of a fact too.
        for key in ("entity_type", "entity_name", "relationship", "fact"):
            if isinstance(updates.get(key), str):
                updates[key] = redact_secrets(updates[key])
        if "tags" in updates:
            tags = updates["tags"]
            updates["tags"] = redact_json_text(tags) if isinstance(tags, str) else redact_capture(tags)

        # Serialize JSON fields
        for key in ("source_event_ids", "tags"):
            if key in updates and isinstance(updates[key], list):
                updates[key] = json.dumps(updates[key])

        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [memory_id]

        def _op(conn):
            # FTS re-index happens via the memories_fts_au trigger.
            conn.execute(
                f"UPDATE memories SET {set_clause} WHERE id = ?", values  # noqa: S608
            )

        self._write(_op)

    _REWIND_GUARD_KEY_ID = 1

    @staticmethod
    def _ensure_rewind_guard_tables(conn: sqlite3.Connection) -> None:
        """Lazily create private rewind-guard tables inside ``memory.db``.

        Created only when a deletion/repair guard is actually written, so a
        fresh store's schema stays unchanged and no loose sidecar file ever
        touches disk. Neither table contains plaintext or TEXT columns.
        """
        conn.execute(
            "CREATE TABLE IF NOT EXISTS store_keys ("
            "key_id INTEGER PRIMARY KEY, "
            "key BLOB NOT NULL, "
            "created_at REAL NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS deleted_fact_guards ("
            "digest BLOB PRIMARY KEY, "
            "deleted_at REAL NOT NULL, "
            "max_message_rowid INTEGER NOT NULL DEFAULT 0)"
        )

    @classmethod
    def _get_or_create_guard_key(cls, conn: sqlite3.Connection) -> bytes:
        cls._ensure_rewind_guard_tables(conn)
        row = conn.execute(
            "SELECT key FROM store_keys WHERE key_id = ?",
            (cls._REWIND_GUARD_KEY_ID,),
        ).fetchone()
        if row is not None:
            return bytes(row["key"])
        key = os.urandom(32)
        conn.execute(
            "INSERT INTO store_keys (key_id, key, created_at) VALUES (?, ?, ?)",
            (cls._REWIND_GUARD_KEY_ID, key, time.time()),
        )
        return key

    @classmethod
    def _get_guard_key(cls, conn: sqlite3.Connection) -> bytes | None:
        has_keys = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='store_keys'"
        ).fetchone()
        if not has_keys:
            return None
        row = conn.execute(
            "SELECT key FROM store_keys WHERE key_id = ?",
            (cls._REWIND_GUARD_KEY_ID,),
        ).fetchone()
        return bytes(row["key"]) if row is not None else None

    @staticmethod
    def _rewind_guard_digest(key: bytes, entity_name: str, fact: str) -> bytes:
        """Keyed HMAC-SHA256 digest of a normalized ``(entity_name, fact)`` pair."""
        norm_entity = " ".join((entity_name or "").casefold().split())
        norm_fact = " ".join((fact or "").casefold().split())
        return hmac.new(
            key,
            f"{norm_entity}\x00{norm_fact}".encode("utf-8"),
            hashlib.sha256,
        ).digest()

    @staticmethod
    def _current_max_cursor(conn: sqlite3.Connection) -> int:
        has_cursors = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='extractor_cursors'"
        ).fetchone()
        if not has_cursors:
            return 0
        row = conn.execute(
            "SELECT COALESCE(MAX(last_row_id), 0) FROM extractor_cursors"
        ).fetchone()
        return int(row[0] or 0) if row is not None else 0

    def record_rewind_guard(
        self,
        entity_name: str,
        fact: str,
        *,
        deleted_at: float | None = None,
        max_message_rowid: int | None = None,
    ) -> None:
        """Record a DB-private keyed rewind guard for *(entity_name, fact)*.

        Applies ONLY during a cursor rewind to messages older than *deleted_at*
        (and at or below *max_message_rowid* when known). A fact spoken again in
        a newer conversation is re-learned normally.
        """
        ts = time.time() if deleted_at is None else float(deleted_at)

        def _op(conn):
            key = self._get_or_create_guard_key(conn)
            digest = self._rewind_guard_digest(key, entity_name, fact)
            cutoff_rowid = (
                self._current_max_cursor(conn)
                if max_message_rowid is None
                else max(0, int(max_message_rowid))
            )
            conn.execute(
                "INSERT INTO deleted_fact_guards (digest, deleted_at, max_message_rowid) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(digest) DO UPDATE SET "
                "deleted_at = MAX(deleted_at, excluded.deleted_at), "
                "max_message_rowid = MAX(max_message_rowid, excluded.max_message_rowid)",
                (digest, ts, cutoff_rowid),
            )

        self._write(_op)

    def is_fact_rewind_suppressed(
        self,
        entity_name: str,
        fact: str,
        *,
        batch_max_timestamp: float | None = None,
        batch_max_rowid: int | None = None,
    ) -> bool:
        """True only if *(entity_name, fact)* has a rewind guard AND the batch
        being mined predates that deletion.

        Messages newer than ``deleted_at`` (or with rowid above the cursor at
        deletion time) are NEVER suppressed so re-learning in new chats works.
        """
        if batch_max_timestamp is None and batch_max_rowid is None:
            return False

        def _op(conn):
            key = self._get_guard_key(conn)
            if key is None:
                return None
            has_guards = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='deleted_fact_guards'"
            ).fetchone()
            if not has_guards:
                return None
            digest = self._rewind_guard_digest(key, entity_name, fact)
            return conn.execute(
                "SELECT deleted_at, max_message_rowid FROM deleted_fact_guards WHERE digest = ?",
                (digest,),
            ).fetchone()

        row = self._read(_op)
        if row is None:
            return False
        deleted_at = float(row["deleted_at"])
        guard_rowid = int(row["max_message_rowid"] or 0)
        if batch_max_timestamp is not None and float(batch_max_timestamp) > deleted_at:
            return False
        if guard_rowid > 0 and batch_max_rowid is not None and int(batch_max_rowid) > guard_rowid:
            return False
        return True

    def delete_memory(
        self,
        memory_id: str,
        *,
        record_rewind_guard: bool = False,
        deleted_at: float | None = None,
        max_message_rowid: int | None = None,
    ) -> None:
        """Delete a memory (its FTS entry follows via the AD trigger).

        Defaults to ``record_rewind_guard=False`` so routine deletes never
        write rewind guards by accident. Callers that explicitly want a
        ``memory-repair`` rewind not to resurrect the deleted fact from older
        messages pass ``record_rewind_guard=True`` (new chats still re-learn
        it normally).
        """
        ts = time.time() if deleted_at is None else float(deleted_at)

        def _op(conn):
            pair: tuple[str, str] | None = None
            if record_rewind_guard:
                row = conn.execute(
                    "SELECT entity_name, fact FROM memories WHERE id = ?",
                    (memory_id,),
                ).fetchone()
                if row is not None:
                    pair = (str(row["entity_name"] or ""), str(row["fact"] or ""))
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            if pair is not None:
                key = self._get_or_create_guard_key(conn)
                digest = self._rewind_guard_digest(key, pair[0], pair[1])
                cutoff_rowid = (
                    self._current_max_cursor(conn)
                    if max_message_rowid is None
                    else max(0, int(max_message_rowid))
                )
                conn.execute(
                    "INSERT INTO deleted_fact_guards (digest, deleted_at, max_message_rowid) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(digest) DO UPDATE SET "
                    "deleted_at = MAX(deleted_at, excluded.deleted_at), "
                    "max_message_rowid = MAX(max_message_rowid, excluded.max_message_rowid)",
                    (digest, ts, cutoff_rowid),
                )

        self._write(_op)

    # ------------------------------------------------------------------
    # Retraction (an owner's explicit purge of a chat)
    # ------------------------------------------------------------------

    def legacy_rows_for_session(
        self, session_id: str, purged_message_ids: Iterable[str]
    ) -> dict[str, list[str]]:
        """What the deprecated ``messages`` / ``summaries`` tables hold for a chat.

        Both tables are superseded by LCM and nothing writes them any more, but an install that
        ran before the supersession still has rows, and "this must not be on the disk" has no
        exception for old tables. A summary is the chat's when every message it was drawn from is
        the chat's: the legacy messages in this table, or the LCM ids being purged.
        """
        def _op(conn):
            message_ids = [
                r["id"] for r in conn.execute(
                    "SELECT id FROM messages WHERE session_id = ?", (session_id,))
            ]
            gone = set(message_ids) | set(purged_message_ids)
            summary_ids = []
            for r in conn.execute("SELECT id, source_message_ids FROM summaries"):
                sources = json.loads(r["source_message_ids"] or "[]")
                if sources and all(s in gone for s in sources):
                    summary_ids.append(r["id"])
            return message_ids, summary_ids

        message_ids, summary_ids = self._read(_op)
        return {"message_ids": message_ids, "summary_ids": summary_ids}

    def retract(
        self,
        *,
        delete_ids: Iterable[str] = (),
        strip_fact_ids: Iterable[str] = (),
        strip_message_ids: Iterable[str] = (),
        legacy_session_id: str | None = None,
        legacy_summary_ids: Iterable[str] = (),
        cursor_scope: str | None = None,
        marks: Mapping[str, float] | None = None,
    ) -> dict[str, int]:
        """Undo what was learned from a purged chat, in ONE transaction, then scrub the file.

        ``delete_ids`` are facts to remove. For each fact in ``strip_fact_ids`` the fact stays and
        ``strip_message_ids`` (the purged chat's messages) stop being among its sources; its
        ``mention_count`` is scaled by the share of sources that survive, floor 1. The strip is done
        against the row AS IT IS INSIDE THE TRANSACTION, not against a list computed earlier: the
        extractor may have merged a new source into the fact since the plan was made, and writing
        the planned list back would erase it. A fact left with no source at all is deleted, since
        provenance is mandatory and nothing supports it; except a ``manual`` one (a ``/note`` the
        owner asserted), which keeps :data:`MANUAL_SOURCE` as its source because a human, not a
        chat, is what supports it.
        ``legacy_*`` clear the deprecated tables, ``cursor_scope`` drops the chat's extractor
        cursor, and ``marks`` are named marks written in the same transaction (the purge uses one
        to remember that the wiki still has to be rebuilt).

        Raises on any failure and rolls the whole thing back: a half-retracted store would tell the
        owner a fact was gone while it was not. The scrub is not optional. A plain DELETE leaves the
        row's bytes in freed pages, and FTS5 keeps the TERM in the index after its document is
        unlinked (``optimize`` merges it away), and in WAL mode the rows live in the ``-wal``
        sidecar until it is checkpointed. Same three steps as ``LCMConversationStore.purge_session``,
        for the same reasons.
        """
        delete_list = list(dict.fromkeys(delete_ids))
        strip_list = list(dict.fromkeys(strip_fact_ids))
        strip_set = set(strip_message_ids)
        summary_list = list(dict.fromkeys(legacy_summary_ids))

        def _op(conn):
            counts = {"deleted": 0, "rewritten": 0, "legacy_messages": 0,
                      "legacy_summaries": 0, "cursors": 0}
            guard_key = self._get_guard_key(conn)
            has_guards = bool(
                guard_key is not None
                and conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='deleted_fact_guards'"
                ).fetchone()
            )
            for start in range(0, len(delete_list), 500):
                chunk = delete_list[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                if has_guards and guard_key is not None:
                    # Purge must leave zero trace and never block re-learning:
                    # drop any pre-existing rewind guard for retracted facts.
                    digests = [
                        (
                            self._rewind_guard_digest(
                                guard_key,
                                str(row["entity_name"] or ""),
                                str(row["fact"] or ""),
                            ),
                        )
                        for row in conn.execute(
                            f"SELECT entity_name, fact FROM memories WHERE id IN ({placeholders})",  # noqa: S608
                            chunk,
                        )
                    ]
                    if digests:
                        conn.executemany(
                            "DELETE FROM deleted_fact_guards WHERE digest = ?",
                            digests,
                        )
                counts["deleted"] += conn.execute(
                    f"DELETE FROM memories WHERE id IN ({placeholders})",  # noqa: S608
                    chunk,
                ).rowcount
            for memory_id in strip_list:
                row = conn.execute(
                    "SELECT source_event_ids, mention_count, manual FROM memories WHERE id = ?",
                    (memory_id,),
                ).fetchone()
                if row is None:
                    continue  # already gone: a retry, or a concurrent delete
                sources = json.loads(row["source_event_ids"] or "[]")
                remaining = [s for s in sources if s not in strip_set]
                scale_from = len(remaining)
                if not remaining and row["manual"]:
                    remaining = [MANUAL_SOURCE]
                if not remaining:
                    counts["deleted"] += conn.execute(
                        "DELETE FROM memories WHERE id = ?", (memory_id,)).rowcount
                    continue
                scaled = max(1, round(int(row["mention_count"] or 1) * scale_from / len(sources)))
                counts["rewritten"] += conn.execute(
                    "UPDATE memories SET source_event_ids = ?, mention_count = ? WHERE id = ?",
                    (json.dumps(sorted(remaining)), scaled, memory_id),
                ).rowcount
            if legacy_session_id is not None:
                counts["legacy_messages"] = conn.execute(
                    "DELETE FROM messages WHERE session_id = ?", (legacy_session_id,)
                ).rowcount
            for start in range(0, len(summary_list), 500):
                chunk = summary_list[start : start + 500]
                counts["legacy_summaries"] += conn.execute(
                    f"DELETE FROM summaries WHERE id IN ({','.join('?' * len(chunk))})",  # noqa: S608
                    chunk,
                ).rowcount
            if cursor_scope is not None:
                counts["cursors"] = conn.execute(
                    "DELETE FROM extractor_cursors WHERE scope = ?", (cursor_scope,)
                ).rowcount
                # Drop any per-scope stuck/skip marks for the purged session so
                # purge leaves zero trace of the session id in store_marks.
                conn.execute(
                    "DELETE FROM store_marks WHERE name IN (?, ?, ?)",
                    (
                        f"extractor_stuck_rowid:{cursor_scope}",
                        f"extractor_stuck_count:{cursor_scope}",
                        f"extractor_last_skip_rowid:{cursor_scope}",
                    ),
                )
            now = time.time()
            for name, value in (marks or {}).items():
                conn.execute(
                    "INSERT INTO store_marks (name, value, updated_at) VALUES (?, ?, ?)"
                    " ON CONFLICT(name) DO UPDATE SET"
                    "   value = excluded.value, updated_at = excluded.updated_at",
                    (name, float(value), now),
                )
            # fts5's 'delete' (the triggers' doing) unlinks a document but leaves its TERM in the
            # index b-tree; 'optimize' merges the segments and drops it for real.
            conn.execute("INSERT INTO memories_fts (memories_fts) VALUES ('optimize')")
            conn.execute("INSERT INTO messages_fts (messages_fts) VALUES ('optimize')")
            return counts

        with self._lock:
            prior = self._conn.execute("PRAGMA secure_delete").fetchone()[0]
            self._conn.execute("PRAGMA secure_delete = ON")
            try:
                counts = self._write(_op)
            finally:
                self._conn.execute(f"PRAGMA secure_delete = {'ON' if prior else 'OFF'}")
            # Reclaim the freed pages and empty the WAL sidecar, or the purged text is still in a
            # file next to the database.
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.execute("VACUUM")
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # Scrub matching records from quarantine archive/log on disk too so even
        # direct retract() callers leave zero trace of purged chats.
        if strip_set:
            from prometheus.memory.entity_validation import (
                _default_junk_archive_path,
                purge_archived_junk_facts,
            )

            candidates: list[Path] = []
            if str(self._db_path) != ":memory:":
                candidates.append(self._db_path.with_name("memory-quarantine-archive.jsonl"))
            default_arch = _default_junk_archive_path()
            if all(c.resolve() != default_arch.resolve() for c in candidates):
                candidates.append(default_arch)
            for arch_path in candidates:
                purge_archived_junk_facts(strip_set, archive_path=arch_path)
        return counts

    def get_memory(self, memory_id: str) -> dict | None:
        """Return a single memory by ID."""
        row = self._read(
            lambda conn: conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
        )
        if row is None:
            return None
        d = dict(row)
        d["source_event_ids"] = json.loads(d["source_event_ids"])
        d["tags"] = json.loads(d["tags"])
        return d

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    def add_summary(
        self,
        summary_text: str,
        source_message_ids: list[str],
        *,
        level: int = 1,
        summary_id: str | None = None,
    ) -> str:
        """Store a conversation summary. Returns the summary ID."""
        sid = summary_id or uuid4().hex
        self._write(
            lambda conn: conn.execute(
                "INSERT INTO summaries (id, source_message_ids, summary_text, level, timestamp)"
                " VALUES (?, ?, ?, ?, ?)",
                (sid, json.dumps(source_message_ids), summary_text, level, time.time()),
            )
        )
        return sid

    def get_summaries(self, *, level: int | None = None, limit: int = 10) -> list[dict]:
        """Return summaries, newest first."""
        if level is not None:
            sql = (
                "SELECT * FROM summaries WHERE level = ?"
                " ORDER BY timestamp DESC LIMIT ?"
            )
            params: tuple = (level, limit)
        else:
            sql = "SELECT * FROM summaries ORDER BY timestamp DESC LIMIT ?"
            params = (limit,)
        rows = self._read(lambda conn: conn.execute(sql, params).fetchall())
        results = []
        for row in rows:
            d = dict(row)
            d["source_message_ids"] = json.loads(d["source_message_ids"])
            results.append(d)
        return results

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
