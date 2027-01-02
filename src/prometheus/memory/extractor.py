"""Async memory extractor — batch-processes conversation messages into structured facts.

Adapted from OpenClaw's production memory_extractor (battle-tested, 30-min cadence).
Changes from original:
  - Reads from Prometheus MemoryStore (messages table) instead of Archive SQLite
  - Calls ModelProvider instead of Claude API directly
  - Retains identical extraction prompt, entity categories, confidence scoring,
    deduplication logic, and batch size (10-20 events per call)
  - 2026-07 wiki-quality audit: machine-harness sessions (bakeoff/eval,
    coding mode, gym, smoke, "system") are excluded from mining, and a fact
    that paraphrases an existing one folds into that row before persist
  - Writes facts to the SQLite memories table only; the human-facing wiki
    under ``~/.prometheus/wiki/`` is a pure projection rendered from that
    store by the WikiCompiler (there is no second markdown writer here)
  - 2026-08 cursor fix: extraction progress is a DURABLE per-scope ROWID
    cursor in ``memory.db`` (``extractor_cursors``). It replaced a single
    in-memory ``_last_processed_ts`` float that served two scopes at once and
    so failed in BOTH directions from one root cause: it reset to 0.0 on every
    restart (re-mining the 500 oldest uncompacted rows across ALL sessions —
    and because ``persist_memory`` increments ``mention_count`` on a dedup hit
    while ``mention_count >= 2`` is the wiki page-worthiness threshold, a
    re-mine could promote a one-off mention to a wiki page), while a
    per-session pre-compaction flush advanced the same global value and
    stranded every other session's older rows below it permanently

TRUST-CONTEXT: this extractor is an autonomous, model-driven write path
— there is no human in the loop to sanction each fact. Its write surface
is SQLite only (``MemoryStore``); the wiki is regenerated from the store,
never written to directly from here.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from typing import TYPE_CHECKING, Callable

from prometheus.memory.entity_validation import (
    archive_dropped_fact,
    classify_entity,
    classify_fact,
    quarantine,
)
from prometheus.memory.store import EXTRACTOR_GLOBAL_SCOPE, MemoryStore
from prometheus.utils.file_extract import owner_words

if TYPE_CHECKING:
    from prometheus.providers.base import ModelProvider

log = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Extraction prompt (kept verbatim from OpenClaw production)
# ------------------------------------------------------------------

_EXTRACTION_PROMPT = """\
You are a memory extraction system. Analyze the following conversation messages
and extract structured facts about entities mentioned.

For each fact, output a JSON object on its own line with these fields:
  entity_type: one of person, place, organization, task, tool, concept, preference
  entity_name: the specific name of the entity
  relationship: how this entity relates to the user (e.g. "colleague", "uses daily", "works at")
  fact: a single concrete, specific statement about the entity
  confidence: float 0.0-1.0 based on how explicitly stated the fact is
  tags: list of relevant keyword strings

Rules:
- Only extract facts that are clearly stated, not inferred.
- One fact per JSON object. Multiple objects for multiple facts.
- Skip generic statements ("the user said hello").
- Confidence >= 0.8: explicitly stated. 0.5-0.8: implied. < 0.5: uncertain.
- Output ONLY JSON objects, one per line. No prose, no markdown.
- If there are no facts worth extracting, output: []

Messages:
{messages}
"""

_BATCH_SIZE = 15  # messages per extraction call
_DEFAULT_CADENCE_SECONDS = 1800  # 30 minutes
_DEFAULT_MAX_PARSE_FAILURES = 3  # consecutive format failures on one batch before skipping it
#: Stands for a reply the output limit stopped before its first word. Empty, it
#: read as "nothing worth remembering" and its messages were never read again.
#: This is JSON without a fact, so the batch is held and tried again like any
#: reply that made no sense, with the same limit on how often.
_CUT_BEFORE_ANSWER = '{"no_answer": "the output limit stopped the reply before its first word"}'
_STUCK_ROWID_MARK_PREFIX = "extractor_stuck_rowid:"
_STUCK_COUNT_MARK_PREFIX = "extractor_stuck_count:"
_LAST_SKIP_ROWID_MARK_PREFIX = "extractor_last_skip_rowid:"
_JSON_KEY_OPEN_RE = re.compile(r'\{\s*"')


def _supports_exclude_tombstoned(fn: object) -> bool:
    """Return True if *fn* accepts ``exclude_tombstoned`` (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return "exclude_tombstoned" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

# ------------------------------------------------------------------
# Extraction hygiene (2026-07 wiki-quality audit)
# ------------------------------------------------------------------

# Machine-harness session families: eval/bakeoff runs, coding mode, gym
# harvests, smoke scripts, and the reserved "system" id. Their chatter is
# fixture/eval material, not conversation with the user — mining it filed the
# eval library "marshmallow" as a client organization and dozens of
# path-trivia "facts" about the user. Module constants are the per-install
# tuning surface (same idiom as entity_validation).
# Promoted to memory/session_kind.py — retention, /api/status and the clients need the same
# answer, and a second copy of this list is how one of them drifts. Re-exported under the old
# private names so this module's existing callers and tests keep working.
# noqa: F401 — the two constants are DELIBERATE RE-EXPORTS, not dead imports.
# ruff removed them while the lint gate was being wired; the comment above said
# they were re-exports and the linter cannot read prose.
# tests/test_session_kind.py::test_the_contract_is_still_the_one_the_extractor_uses
# pins all three, which is what caught it.
from prometheus.memory.session_kind import (  # noqa: E402,F401
    MACHINE_SESSION_IDS as _MACHINE_SESSION_IDS,
    MACHINE_SESSION_PREFIXES as _MACHINE_SESSION_PREFIXES,
    bot_id_from_session as _bot_id_from_session,
    is_bot_session as _is_bot_session,
    is_machine_session as _is_machine_session,
)


# Near-duplicate folding: the model re-states the same fact in slightly
# different words on every pass (people/will.md accumulated ~80 path-trivia
# paraphrases). ``persist_memory`` dedups exact normalized matches only, so
# paraphrases pile up as new rows. A new fact whose token set overlaps an
# existing fact of the same entity at or above this threshold is folded into
# that row instead. Deterministic — no embeddings, no network.
_NEAR_DUP_THRESHOLD = 0.75
_NEAR_DUP_SCAN_LIMIT = 200  # store rows scanned per entity when folding

# Scaffolding the extraction model wraps every fact in ("The user's ...",
# "... appears to be ..."). Excluded from the similarity token set so
# paraphrases differing only in scaffolding fold together.
_FACT_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "has", "have", "her", "his", "in", "is", "it", "its", "of", "on",
    "or", "s", "that", "the", "their", "this", "to", "was", "were", "with",
    "user", "users",
    "also", "appear", "appears", "based", "called", "indicates", "indicating",
    "likely", "named", "seems", "suggesting", "suggests",
})
_FACT_TOKEN_RE = re.compile(r"[a-z0-9.]+")


def _fact_token_set(fact: str) -> frozenset[str]:
    """Content tokens of a fact: lowercased, stopwords dropped, edge dots
    stripped (keeps IPs/versions whole while shedding sentence periods)."""
    tokens = (t.strip(".") for t in _FACT_TOKEN_RE.findall((fact or "").lower()))
    return frozenset(t for t in tokens if t and t not in _FACT_STOPWORDS)


def _near_dup_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """max(Jaccard, containment) over two token sets.

    Containment catches "same fact plus extra inferred fluff", which pure
    Jaccard under-scores.
    """
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    return max(overlap / len(a | b), overlap / min(len(a), len(b)))


def _blocks(part: object) -> list[dict] | None:
    """A row's structured blocks from ``content_json``, or None for a row written before it existed."""
    raw = getattr(part, "content_json", None)
    if not raw:
        return None
    try:
        blocks = json.loads(raw)
    except ValueError:
        return None
    return [b for b in blocks if isinstance(b, dict)] if isinstance(blocks, list) else None


def _owner_words(part: object) -> str:
    """The words the owner typed in user row *part*, or "" when it is not the owner's own message.

    The owner's own: role user, provenance "user", trusted, and not written by an author who isn't the owner
    (``engine.messages.NOT_THE_OWNER``: a scoped device, the Paperclip gateway).
    Of that message, only the owner's text blocks: not a composer reference (a block of its own) and not the upload,
    picture and sticker text or attachment notes a gateway writes inline (``file_extract.owner_words``). A tool
    result's row has no text block, so it yields "".
    """
    from prometheus.engine.messages import NOT_THE_OWNER
    from prometheus.web.references import is_reference_block

    if getattr(part, "role", "") != "user" or (getattr(part, "provenance", "user") or "user") != "user":
        return ""
    if not getattr(part, "is_trusted", True) or getattr(part, "author", None) in NOT_THE_OWNER:
        return ""
    blocks = _blocks(part)
    if blocks is None:
        text = getattr(part, "content", "") or ""
    else:
        text = "".join(str(b.get("text", "")) for b in blocks
                       if b.get("type") == "text" and not is_reference_block(str(b.get("text", ""))))
    return owner_words(text)[0]


class MemoryExtractor:
    """Extract structured entity facts from conversation history.

    Usage (standalone):
        extractor = MemoryExtractor(store, provider)
        await extractor.run_once()

    Usage (background loop):
        await extractor.run_forever(interval=1800)
    """

    def __init__(
        self,
        store: MemoryStore,
        provider: ModelProvider,
        *,
        model: str = "default",
        batch_size: int = _BATCH_SIZE,
        max_parse_failures: int = _DEFAULT_MAX_PARSE_FAILURES,
        post_extract_callback: Callable[[list[dict]], None] | None = None,
        signal_bus: object | None = None,
        telemetry: object | None = None,
        lcm_conversation_store: object | None = None,
        allow_bot_id: str | None = None,
    ) -> None:
        from prometheus.learning.llm_envelope import LLMCallEnvelope

        self._store = store  # facts store (.persist_memory + .search_memories)
        self._provider = provider
        self._model = model
        self._batch_size = batch_size
        self._max_parse_failures = max(1, int(max_parse_failures))
        self._post_extract_callback = post_extract_callback
        self._signal_bus = signal_bus
        self._allow_bot_id = allow_bot_id.strip() if isinstance(allow_bot_id, str) and allow_bot_id.strip() else None
        self._last_run: float = 0.0
        # Progress is now a DURABLE, PER-SCOPE ROWID cursor in ``memory.db``
        # (``extractor_cursors``), not an in-memory timestamp. The float this
        # replaced was a single value serving two scopes, and it failed in both
        # directions at once — see :meth:`_cursor_for` and the module history.
        self._seeded = False
        # PR fix/memory-lcm-full-rewire (2026-05-26): conversation reads
        # now come from LCM, not MemoryStore.messages (which was unwired
        # — nothing produced to it). If ``lcm_conversation_store`` is
        # None at construction time (e.g. CLI / unit tests where LCM
        # isn't set up), ``run_once`` lazily looks it up via
        # ``LCMEngine.conversation_store`` if a wired engine is later
        # set on the daemon. The injection point keeps unit tests simple.
        self._lcm_conv_store = lcm_conversation_store
        # Sprint S4 A1: shared LLMCallEnvelope. on_failure="return_none", and
        # _process_batch passes that None up so run_once can hold the cursor
        # (no redundant try/except). Failures still land in
        # telemetry.silent_failures with full traceback.
        self._telemetry = telemetry
        self._envelope = LLMCallEnvelope(
            subsystem="memory_extractor",
            telemetry=telemetry,
            on_failure="return_none",
        )
        # Seed the migration floor AT CONSTRUCTION, not lazily on the first
        # pass. Doing it lazily looked equivalent and was not: the first pass is
        # 30 minutes after boot (or whenever a compaction flush fires), so
        # everything said in between would have been seeded PAST and never
        # mined — the under-extraction failure this whole change exists to cure,
        # reintroduced by its own migration. Caught by six pre-existing tests
        # going red, not by reading the code.
        #
        # It is a one-time event (INSERT OR IGNORE on an absent cursor), so the
        # only rows it can skip are those already in the store when the daemon
        # first boots after this lands. In ``daemon.py`` the gateways start at
        # ~541 and this runs at ~862, so a message arriving inside that startup
        # window on that single boot is the residual, bounded loss.
        self._seed_cursor_once(self._resolve_lcm_conv_store())

    @property
    def signal_bus(self) -> object | None:
        return self._signal_bus

    @signal_bus.setter
    def signal_bus(self, bus: object) -> None:
        """Set signal bus after construction (used by daemon.py wiring)."""
        self._signal_bus = bus

    async def run_once(self, session_id: str | None = None) -> tuple[int, list[dict]]:
        """Run one extraction pass.

        Returns ``(count_persisted, list_of_fact_dicts)`` so callers
        (e.g. WikiCompiler) can act on the freshly-extracted facts.

        Progress is a DURABLE ROWID cursor, per scope
        (:meth:`_cursor_for`). ``session_id=None`` is the cross-session sweep
        and reads against the reserved global floor; a ``session_id`` (the
        pre-compaction flush) reads against that session's own cursor and
        advances only it, so one session's flush can no longer strand another
        session's rows.
        """
        conv_store = self._resolve_lcm_conv_store()
        if conv_store is None:
            log.debug(
                "MemoryExtractor: LCM conversation store unavailable, "
                "skipping pass"
            )
            return 0, []

        self._seed_cursor_once(conv_store)
        since_row_id = self._cursor_for(session_id)

        # LCM read — returns list[MessagePart]. Convert to the dict shape
        # _process_batch / _format_messages expect (matching the legacy
        # MemoryStore.messages row dict: id, session_id, role, content,
        # timestamp). Token counts come from the MessagePart for free
        # but aren't used downstream.
        #
        # ``include_compacted=False`` preserves the previous read's semantics —
        # the extractor must not re-process summaries-of-summaries. Note the
        # consequence, unchanged from the timestamp cursor but worth stating: a
        # row compacted before extraction reaches it is skipped AND the cursor
        # moves past it. Compaction is therefore still the deadline it always
        # was; this fix is about restarts, not about that race.
        read_kwargs: dict[str, object] = {
            "limit": 500,
            "session_id": session_id,
            "include_compacted": False,
        }
        if _supports_exclude_tombstoned(conv_store.messages_after_id):
            read_kwargs["exclude_tombstoned"] = True
        parts = conv_store.messages_after_id(since_row_id, **read_kwargs)
        rows_read = parts  # the unfiltered read, for a held advance below

        # The cursor advances over EVERY row READ this pass — including rows
        # dropped just below as already-consumed, and the non-user /
        # machine-session rows filtered out further down — so skipped turns
        # aren't re-scanned on each cadence. Computed from the unfiltered read
        # for exactly that reason, and per session, because that is the scope
        # the cursor is keyed on.
        max_row_by_scope = self._max_row_by_scope(parts, session_id)

        # A sweep's single global-floor query cannot express each session's own
        # cursor; this applies it per row. See _drop_already_consumed.
        parts = self._drop_already_consumed(parts, session_id)

        # TRUST-CONTEXT: only the owner teaches, and only in their own words (GHSA-f68r-xfv4-83fr). Not an assistant
        # reply: it can repeat a tool's result, an upload or a page the model read turns earlier. Not a tool result,
        # an injected turn (task_supervisor job output, cron, orchestrator), a group member or a scoped device. Read
        # from the PERSISTED provenance, trust and author columns; never re-derived from message text.
        owner_parts = [(part, _owner_words(part)) for part in parts]
        owner_parts = [(part, words) for part, words in owner_parts if words]
        skipped = len(parts) - len(owner_parts)
        if skipped:
            log.debug(
                "MemoryExtractor: skipped %d message(s) that are not the owner's own words — "
                "not mined into memory", skipped,
            )

        # HYGIENE + BOT ISOLATION (WP-X.48 / B-2):
        # 1. Drop machine-harness sessions (evals/bakeoff, coding mode, gym,
        #    smoke, "system").
        # 2. Main extractor (allow_bot_id is None) NEVER mines bot:* sessions
        #    into main shared memory/wiki. A bot's own isolated extractor
        #    (allow_bot_id set) ONLY mines sessions belonging to that exact bot.
        conversational_parts = [
            (part, words) for part, words in owner_parts
            if not _is_machine_session(part.session_id)
            and (
                not _is_bot_session(part.session_id)
                if self._allow_bot_id is None
                else _bot_id_from_session(part.session_id) == self._allow_bot_id
            )
        ]
        machine_skipped = len(owner_parts) - len(conversational_parts)
        if machine_skipped:
            log.debug(
                "MemoryExtractor: skipped %d machine-session message(s) — "
                "not mined into memory", machine_skipped,
            )

        messages = [
            {
                "id": part.message_id,
                "session_id": part.session_id,
                "role": part.role,
                "content": words,
                "timestamp": part.timestamp,
                "row_id": int(getattr(part, "row_id", 0) or 0),
            }
            for part, words in conversational_parts
        ]

        if not messages:
            # Still advance past any skipped non-user rows so they aren't re-read.
            self._advance_cursors(max_row_by_scope)
            log.debug("MemoryExtractor: no new user-provenance messages to process")
            return 0, []

        scope_key = session_id if session_id is not None else EXTRACTOR_GLOBAL_SCOPE
        self._prefetched_next: tuple[int, str] | None = None
        total_persisted = 0
        all_facts: list[dict] = []
        for i in range(0, len(messages), self._batch_size):
            batch = messages[i : i + self._batch_size]
            next_batch = messages[i + self._batch_size : i + 2 * self._batch_size]
            result = await self._process_batch(
                batch, scope_key=scope_key, next_batch=next_batch or None,
            )
            if result is None:
                # The model call failed (outage, rate limit, timeout) OR hit a
                # format failure under its retry cap. Advancing past this batch
                # would mark rows that were never mined as consumed, a permanent
                # loss. So the cursor stops just below it, and the pass stops too:
                # a later batch mined now could not be advanced past this one, and
                # would be mined again on the retry.
                held_at = min(m["row_id"] for m in batch)
                max_row_by_scope = self._max_row_by_scope(
                    rows_read, session_id, below=held_at,
                )
                log.warning(
                    "MemoryExtractor: batch of %d message(s) failed; holding "
                    "the cursor below rowid %d so they are retried next pass",
                    len(batch), held_at,
                )
                break
            persisted, facts = result
            total_persisted += persisted
            all_facts.extend(facts)

        # Advance over all rows seen this pass (mined + skipped), so a trailing
        # run of skipped task turns isn't re-read on the next pass, but never
        # past a failed batch.
        self._advance_cursors(max_row_by_scope)
        self._last_run = time.time()
        log.info("MemoryExtractor: persisted %d memories from %d messages", total_persisted, len(messages))

        # SENTINEL: emit extraction_complete signal (Sprint 9)
        if self._signal_bus and all_facts:
            try:
                from prometheus.sentinel.signals import ActivitySignal
                await self._signal_bus.emit(ActivitySignal(
                    kind="extraction_complete",
                    payload={"count": total_persisted, "facts": len(all_facts)},
                    source="memory_extractor",
                ))
            except Exception:
                log.debug("MemoryExtractor: signal emission failed (SENTINEL not available)")

        return total_persisted, all_facts

    async def run_forever(
        self,
        interval: float = _DEFAULT_CADENCE_SECONDS,
        session_id: str | None = None,
    ) -> None:
        """Run extraction on a repeating interval (default 30 minutes)."""
        log.info("MemoryExtractor: starting background loop every %.0fs", interval)
        while True:
            try:
                _count, facts = await self.run_once(session_id=session_id)
                if facts and self._post_extract_callback:
                    try:
                        self._post_extract_callback(facts)
                    except Exception:
                        log.exception("MemoryExtractor: post-extract callback failed")
            except Exception:
                log.exception("MemoryExtractor: extraction pass failed")
            await asyncio.sleep(interval)

    # ------------------------------------------------------------------
    # Cursors
    #
    # THE INVARIANT: a per-session cursor is AUTHORITATIVE when present; the
    # reserved global scope is what an ABSENT one resolves to. Everything below
    # exists to keep that true, because it is what makes each row mined at most
    # once no matter which entry point reaches it first:
    #
    #   sweep mines to rowid N  → cursor[each touched session] = its max,
    #                             cursor['*'] = N
    #   flush(X) reads > cursor[X]                → never re-reads the sweep's rows
    #   flush(X) mines to M     → cursor[X] = M    (global untouched)
    #   next sweep reads X from cursor[X] = M      → never re-reads the flush's rows
    #   brand-new session Y     → no cursor row, resolves to '*' = N,
    #                             and every row of Y is > N anyway
    #
    # The version this replaced had ONE float for both scopes, so the third and
    # fourth lines collided: a flush advanced the value the sweep read from.
    # ------------------------------------------------------------------

    def _cursor_for(self, session_id: str | None) -> int:
        """The rowid floor for the QUERY.

        ``max`` of the global floor and the session's own cursor — never
        either alone. A session cursor ahead of the global floor means a flush
        already consumed those rows; a global floor ahead of the session cursor
        means a sweep did. Taking the max is the only choice that cannot
        re-expose rows either one has passed.
        """
        global_floor = self._store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE)
        if session_id is None:
            return global_floor
        return max(global_floor, self._store.get_extractor_cursor(session_id))

    def _drop_already_consumed(self, parts: list, session_id: str | None) -> list:
        """Per-row floor for the cross-session sweep.

        THE GAP THIS CLOSES, found by its own test rather than by reading the
        code: the sweep issues ONE query against the global floor, so it cannot
        express "and also respect each session's own cursor". A flush that ran
        ahead of the global floor left its rows selectable by the next sweep,
        which re-mined them — the same double-mine the whole fix exists to
        prevent, just moved one layer down.

        Single-session passes need nothing here: :meth:`_cursor_for` already
        folded that session's cursor into the query floor.
        """
        if session_id is not None:
            return parts
        floors: dict[str, int] = {}
        kept = []
        for part in parts:
            sid = part.session_id or ""
            if sid not in floors:
                floors[sid] = self._store.get_extractor_cursor(sid) if sid else 0
            if int(getattr(part, "row_id", 0) or 0) > floors[sid]:
                kept.append(part)
        dropped = len(parts) - len(kept)
        if dropped:
            log.debug(
                "MemoryExtractor: %d row(s) already consumed by a per-session "
                "flush — not re-mined", dropped,
            )
        return kept

    @staticmethod
    def _max_row_by_scope(
        parts: list, session_id: str | None, below: int | None = None,
    ) -> dict[str, int]:
        """``{scope: max rowid seen}`` for the rows this pass read.

        A sweep touches many sessions, so it advances each session's own cursor
        plus the global floor. A single-session pass advances only that session
        — deliberately NOT the global floor, which is the whole fix: a
        pre-compaction flush must not move the value every other session is
        read against.

        ``below`` excludes rows at or above that rowid: the first row of a batch
        whose model call failed, so nothing from it onward counts as consumed.
        """
        out: dict[str, int] = {}
        for part in parts:
            row_id = int(getattr(part, "row_id", 0) or 0)
            if not row_id or (below is not None and row_id >= below):
                continue
            sid = part.session_id
            if sid:
                out[sid] = max(out.get(sid, 0), row_id)
            if session_id is None:
                out[EXTRACTOR_GLOBAL_SCOPE] = max(
                    out.get(EXTRACTOR_GLOBAL_SCOPE, 0), row_id
                )
        return out

    def _advance_cursors(self, max_row_by_scope: dict[str, int]) -> None:
        """Persist the pass's progress. Best-effort per scope.

        A cursor that fails to advance means rows are re-read next pass — noisy
        but not lossy — so a write failure must not abort the pass. It IS
        logged: silently failing to advance is how a cursor becomes decorative.
        """
        for scope, row_id in max_row_by_scope.items():
            try:
                self._store.set_extractor_cursor(scope, row_id)
                if row_id > 0:
                    self._clear_stuck_batch(scope, cursor_rowid=row_id)
            except Exception:
                log.warning(
                    "MemoryExtractor: failed to advance cursor for scope %r to "
                    "rowid %d — those rows will be re-read next pass",
                    scope, row_id, exc_info=True,
                )

    def _seed_cursor_once(self, conv_store: object | None) -> None:
        """Seed the global floor from the store's CURRENT max rowid, once.

        See :meth:`MemoryStore.seed_extractor_cursor_if_absent` for the trade.
        Called from ``__init__``; retried on the first pass only if the store
        was not yet resolvable then (late-wired CLI paths). A no-op the moment
        a cursor row exists, so it can never rewind a live cursor.
        """
        if self._seeded or conv_store is None:
            return
        self._seeded = True
        try:
            existing = self._store.get_extractor_cursor(EXTRACTOR_GLOBAL_SCOPE)
            if existing:
                return
            # The global floor comes from the TABLE's max rowid, never from
            # list_sessions(): that aggregate excludes tombstoned sessions
            # ("forget session"), so a floor derived from it sits BELOW a
            # forgotten chat's rows and the first pass re-mines them. The live
            # box has 5 tombstones and would have been correct only by
            # coincidence (its highest row happens not to be tombstoned).
            high = int(conv_store.max_rowid_all())  # type: ignore[attr-defined]
            # Per-session AUDIT rows still come from list_sessions(); a
            # tombstoned session correctly gets none and falls back to the
            # global floor, which is now guaranteed to be at or above its rows.
            per_session: dict[str, int] = {}
            for row in conv_store.list_sessions():  # type: ignore[attr-defined]
                sid = row.get("session_id")
                if sid:
                    per_session[str(sid)] = int(row.get("watermark") or 0)
            if self._store.seed_extractor_cursor_if_absent(high, per_session):
                log.info(
                    "MemoryExtractor: seeded the extraction cursor at rowid %d "
                    "across %d session(s) (existing history treated as already "
                    "consumed — see seed_extractor_cursor_if_absent for the "
                    "trade)", high, len(per_session),
                )
        except Exception:
            log.warning(
                "MemoryExtractor: cursor seeding failed; this pass falls back "
                "to whatever cursor exists", exc_info=True,
            )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _process_batch(
        self,
        messages: list[dict],
        *,
        scope_key: str = EXTRACTOR_GLOBAL_SCOPE,
        next_batch: list[dict] | None = None,
    ) -> tuple[int, list[dict]] | None:
        """Send one batch to the LLM and persist extracted facts.

        Returns ``(count_persisted, list_of_persisted_fact_dicts)``, or ``None``
        when the model call failed. ``None`` is not ``(0, [])``: "the model
        found nothing" consumes the batch, a failed call must not.
        """
        row_ids = [int(m.get("row_id") or 0) for m in messages if m.get("row_id")]
        rowid_min = min(row_ids) if row_ids else 0
        rowid_max = max(row_ids) if row_ids else 0

        raw: str | None = None
        prefetched = getattr(self, "_prefetched_next", None)
        if prefetched is not None and prefetched[0] == rowid_min:
            raw = prefetched[1]
            self._prefetched_next = None
        else:
            self._prefetched_next = None
            formatted = self._format_messages(messages)
            prompt = _EXTRACTION_PROMPT.format(messages=formatted)
            # Envelope returns None on failure (writes telemetry.silent_failures).
            # Drops the redundant outer try/except per Sprint 4 audit.
            raw = await self._call_model(prompt)
        if raw is None:
            return None

        facts, format_failed = self._parse_facts_result(raw)
        if format_failed:
            # JSON-shaped output that yielded zero valid facts (e.g. a
            # misconfigured grammar forcing tool-call JSON, or broken schema)
            # is a failed extraction, not "nothing worth remembering". Hold
            # the cursor up to ``_max_parse_failures`` consecutive attempts on
            # the same batch, then skip a single poisoned batch so later
            # sessions are not wedged. When a second consecutive batch also
            # hits the cap (looking systemic), probe the next batch ONCE if one
            # is waiting: if that probe parses cleanly, skip this poisoned
            # batch too so adjacent bad batches never wedge the sweep for good;
            # hold only if the probe also fails (or no next batch exists yet).
            consecutive = self._bump_stuck_batch(scope_key, rowid_min)
            at_cap = consecutive >= self._max_parse_failures
            systemic = False
            if at_cap and self._has_unrecovered_skip(scope_key):
                if next_batch:
                    probe_prompt = _EXTRACTION_PROMPT.format(
                        messages=self._format_messages(next_batch)
                    )
                    probe_raw = await self._call_model(probe_prompt)
                    if probe_raw is None:
                        systemic = True
                    else:
                        _probe_facts, probe_failed = self._parse_facts_result(probe_raw)
                        if probe_failed:
                            systemic = True
                        else:
                            next_rids = [
                                int(m.get("row_id") or 0)
                                for m in next_batch
                                if m.get("row_id")
                            ]
                            self._prefetched_next = (
                                min(next_rids) if next_rids else 0,
                                probe_raw,
                            )
                else:
                    systemic = True
            skipped = at_cap and not systemic
            self._record_parse_failure(
                raw,
                len(messages),
                rowid_min=rowid_min,
                rowid_max=rowid_max,
                consecutive=consecutive,
                skipped=skipped,
                systemic=systemic,
            )
            if systemic:
                log.error(
                    "MemoryExtractor: systemic JSON parse failure in scope %r "
                    "(batch rowids %d..%d reached %d failures right after a prior "
                    "skipped batch); holding cursor instead of skipping history",
                    scope_key, rowid_min, rowid_max, consecutive,
                )
                return None
            if skipped:
                log.error(
                    "MemoryExtractor: skipping batch rowids %d..%d in scope %r after %d "
                    "consecutive JSON parse failures so extraction does not wedge",
                    rowid_min, rowid_max, scope_key, consecutive,
                )
                self._mark_batch_skipped(scope_key, rowid_max or rowid_min)
                self._clear_stuck_batch(scope_key, batch_rowid_min=rowid_min)
                return 0, []
            return None

        # Only clear this scope's stuck counter if THIS exact stuck batch
        # succeeded; unrelated successes never wipe another batch's or scope's
        # failure count. Any successful parse clears the systemic-skip flag for
        # this scope.
        self._clear_stuck_batch(scope_key, batch_rowid_min=rowid_min)
        self._clear_last_skip(scope_key)
        timestamps = [
            float(m["timestamp"])
            for m in messages
            if m.get("timestamp") is not None
        ]
        batch_max_ts = max(timestamps) if timestamps else None
        batch_max_rowid = rowid_max if rowid_max > 0 else None
        source_ids = [m["id"] for m in messages]
        persisted = 0
        persisted_facts: list[dict] = []
        for fact in facts:
            entity_name = fact.get("entity_name", "")
            fact_text = fact.get("fact")
            # Rewind-only guard: never resurrect a deleted/archived fact from
            # messages older than the deletion. Newer messages re-learn normally.
            if (
                isinstance(fact_text, str)
                and hasattr(self._store, "is_fact_rewind_suppressed")
                and self._store.is_fact_rewind_suppressed(
                    str(entity_name),
                    fact_text,
                    batch_max_timestamp=batch_max_ts,
                    batch_max_rowid=batch_max_rowid,
                )
            ):
                log.debug(
                    "MemoryExtractor: skipping rewind-suppressed fact for %r", entity_name
                )
                continue
            # Structural + junk gate: never persist paths, code identifiers,
            # test/eval artifacts, or empty-conversation meta chatter as facts.
            # Full fact text is archived losslessly to the owner-only JSONL
            # archive (scrubbed on chat purge); the .log records entity/reason
            # only so fact text never lingers outside the archive.
            reason = classify_entity(entity_name) or classify_fact(entity_name, fact_text)
            if reason is not None:
                archive_dropped_fact(
                    fact,
                    reason,
                    context="extractor",
                    source_event_ids=source_ids,
                )
                quarantine(
                    str(entity_name),
                    reason,
                    context="extractor",
                )
                continue
            # Near-duplicate folding: rewrite a paraphrase to the stored
            # canonical text so persist_memory's exact-normalized dedup merges
            # it into the existing row (mention_count++, sources unioned)
            # instead of minting a new one.
            canonical = self._fold_near_duplicate(entity_name, fact["fact"])
            if canonical is not None:
                fact["fact"] = canonical
            try:
                self._store.persist_memory(
                    entity_type=fact.get("entity_type", "concept"),
                    entity_name=fact["entity_name"],
                    fact=fact["fact"],
                    confidence=float(fact.get("confidence", 0.5)),
                    relationship=fact.get("relationship"),
                    source_event_ids=source_ids,
                    tags=fact.get("tags", []),
                )
                # Carry provenance into the dict handed to the WikiCompiler
                # callback. The source ids are persisted to memory.db above,
                # but _parse_facts() produced this dict without them, so the
                # wiki rendered "source: unknown". Re-attach the real ids.
                fact["source_event_ids"] = source_ids
                persisted += 1
                persisted_facts.append(fact)
            except Exception:
                log.exception("MemoryExtractor: failed to persist fact: %s", fact)
        return persisted, persisted_facts

    def _fold_near_duplicate(self, entity_name: str, fact: object) -> str | None:
        """Return the stored fact text *fact* is a near-duplicate of, or ``None``.

        Best-effort — any lookup failure means "no fold", never a failed pass.
        """
        if not isinstance(fact, str):
            return None
        new_tokens = _fact_token_set(fact)
        if not new_tokens:
            return None
        try:
            candidates = self._store.search_memories(
                entity=entity_name, limit=_NEAR_DUP_SCAN_LIMIT
            )
            target = entity_name.strip().lower()
            for row in candidates:
                # search_memories(entity=) is a LIKE %...% match — hold
                # folding to exact (case-insensitive) entity identity.
                if (row.get("entity_name") or "").strip().lower() != target:
                    continue
                existing = row.get("fact") or ""
                sim = _near_dup_similarity(new_tokens, _fact_token_set(existing))
                if sim >= _NEAR_DUP_THRESHOLD:
                    if existing != fact:
                        log.debug(
                            "MemoryExtractor: folding near-duplicate fact for %r"
                            " (similarity %.2f): %r -> %r",
                            entity_name, sim, fact, existing,
                        )
                    return existing
        except Exception:
            log.debug(
                "MemoryExtractor: near-duplicate scan failed for %r — "
                "persisting without folding", entity_name, exc_info=True,
            )
        return None

    @staticmethod
    def _stuck_marks(scope_key: str) -> tuple[str, str, str]:
        return (
            f"{_STUCK_ROWID_MARK_PREFIX}{scope_key}",
            f"{_STUCK_COUNT_MARK_PREFIX}{scope_key}",
            f"{_LAST_SKIP_ROWID_MARK_PREFIX}{scope_key}",
        )

    def _bump_stuck_batch(self, scope_key: str, rowid_min: int) -> int:
        """Increment and return consecutive parse-failure count for *(scope_key, rowid_min)*."""
        rowid_mark, count_mark, _ = self._stuck_marks(scope_key)
        try:
            prev_row = self._store.get_mark(rowid_mark)
            prev_cnt = self._store.get_mark(count_mark)
            if prev_row is not None and int(prev_row) == int(rowid_min) and int(prev_cnt or 0) > 0:
                count = int(prev_cnt or 0) + 1
            else:
                count = 1
            self._store.set_mark(rowid_mark, float(rowid_min))
            self._store.set_mark(count_mark, float(count))
            return count
        except Exception:
            # Minimal mock stores without store_marks fall back to per-scope in-memory tracking.
            mem = getattr(self, "_mem_stuck", None)
            if mem is None:
                mem = {}
                self._mem_stuck = mem
            prev = mem.get(scope_key)
            if prev is not None and prev[0] == rowid_min and prev[1] > 0:
                count = prev[1] + 1
            else:
                count = 1
            mem[scope_key] = (rowid_min, count)
            return count

    def _clear_stuck_batch(
        self,
        scope_key: str,
        *,
        batch_rowid_min: int | None = None,
        cursor_rowid: int | None = None,
    ) -> None:
        """Clear *scope_key*'s stuck counter ONLY if that exact stuck batch
        succeeded or the scope's cursor has moved to/past the stuck rowid."""
        rowid_mark, count_mark, _ = self._stuck_marks(scope_key)
        mem = getattr(self, "_mem_stuck", None)
        if isinstance(mem, dict) and scope_key in mem:
            stuck_row, stuck_cnt = mem[scope_key]
            if stuck_cnt > 0 and (
                (batch_rowid_min is not None and int(batch_rowid_min) == int(stuck_row))
                or (cursor_rowid is not None and int(cursor_rowid) >= int(stuck_row))
            ):
                mem.pop(scope_key, None)
        try:
            stuck_cnt = self._store.get_mark(count_mark)
            if not stuck_cnt:
                return
            stuck_row = self._store.get_mark(rowid_mark)
            if stuck_row is None:
                return
            if (
                (batch_rowid_min is not None and int(batch_rowid_min) == int(stuck_row))
                or (cursor_rowid is not None and int(cursor_rowid) >= int(stuck_row))
            ):
                if hasattr(self._store, "delete_mark"):
                    self._store.delete_mark(rowid_mark)
                    self._store.delete_mark(count_mark)
                else:
                    self._store.set_mark(count_mark, 0.0)
        except Exception:
            pass

    def _has_unrecovered_skip(self, scope_key: str) -> bool:
        _, _, skip_mark = self._stuck_marks(scope_key)
        try:
            val = self._store.get_mark(skip_mark)
            return bool(val and float(val) > 0.0)
        except Exception:
            mem = getattr(self, "_mem_last_skip", None)
            return bool(isinstance(mem, dict) and mem.get(scope_key, 0) > 0)

    def _mark_batch_skipped(self, scope_key: str, rowid: int) -> None:
        _, _, skip_mark = self._stuck_marks(scope_key)
        marker = max(1, int(rowid))
        try:
            self._store.set_mark(skip_mark, float(marker))
        except Exception:
            mem = getattr(self, "_mem_last_skip", None)
            if mem is None:
                mem = {}
                self._mem_last_skip = mem
            mem[scope_key] = marker

    def _clear_last_skip(self, scope_key: str) -> None:
        _, _, skip_mark = self._stuck_marks(scope_key)
        mem = getattr(self, "_mem_last_skip", None)
        if isinstance(mem, dict):
            mem.pop(scope_key, None)
        try:
            if hasattr(self._store, "delete_mark"):
                self._store.delete_mark(skip_mark)
            elif self._store.get_mark(skip_mark):
                self._store.set_mark(skip_mark, 0.0)
        except Exception:
            pass

    def _record_parse_failure(
        self,
        raw: str,
        batch_size: int,
        *,
        rowid_min: int = 0,
        rowid_max: int = 0,
        consecutive: int = 1,
        skipped: bool = False,
        systemic: bool = False,
    ) -> None:
        """Record a JSON format failure in telemetry (best-effort, never raises)."""
        if self._telemetry is None:
            return
        from prometheus.security.log_redaction import redact_secrets

        safe_head = redact_secrets(raw[:120])
        suffix = ""
        if systemic:
            suffix = (
                f" (systemic format failure — holding rowids {rowid_min}..{rowid_max} "
                f"after {consecutive} attempts)"
            )
        elif skipped:
            suffix = f" (skipped rowids {rowid_min}..{rowid_max} after {consecutive} attempts)"
        exc = ValueError(
            f"MemoryExtractor: no facts parsed from {len(raw)} chars of "
            f"JSON-shaped model output{suffix}"
        )
        try:
            if hasattr(self._telemetry, "record_silent_failure"):
                self._telemetry.record_silent_failure(
                    subsystem="memory_extractor",
                    operation="parse_memory_batch",
                    exc=exc,
                    context={
                        "output_chars": len(raw),
                        "batch_size": batch_size,
                        "rowid_min": rowid_min,
                        "rowid_max": rowid_max,
                        "consecutive_failures": consecutive,
                        "skipped": skipped,
                        "systemic": systemic,
                        "head": safe_head,
                    },
                )
            if hasattr(self._telemetry, "record_run"):
                self._telemetry.record_run(
                    subsystem="memory_extractor",
                    operation="parse_memory_batch",
                    outcome="failed",
                    summary={
                        "output_chars": len(raw),
                        "batch_size": batch_size,
                        "rowid_min": rowid_min,
                        "rowid_max": rowid_max,
                        "consecutive_failures": consecutive,
                        "skipped": skipped,
                        "systemic": systemic,
                    },
                    model=self._model,
                )
        except Exception:
            log.debug("MemoryExtractor: failed to record parse failure", exc_info=True)

    async def _call_model(self, prompt: str) -> str | None:
        """Invoke the model via LLMCallEnvelope. Returns None on failure."""
        return await self._envelope.call(
            provider=self._provider,
            model=self._model,
            prompt=prompt,
            max_tokens=2048,
            operation="extract_memory_batch",
            cut_before_answer=_CUT_BEFORE_ANSWER,
        )

    def _resolve_lcm_conv_store(self) -> object | None:
        """Return the LCMConversationStore handle, or ``None`` if unavailable.

        Resolution order:
          1. Explicitly-injected ``lcm_conversation_store`` from ``__init__``
             (used by unit tests for direct control)
          2. The conversation store on the module-level LCM engine, if a
             daemon has wired one via ``LCMEngine`` initialisation
             (production path)

        Returns ``None`` if neither path yields a store — in that case
        ``run_once`` skips the pass without raising.
        """
        if self._lcm_conv_store is not None:
            return self._lcm_conv_store
        try:
            from prometheus.tools.builtin import lcm_grep
        except Exception:
            return None
        engine = getattr(lcm_grep, "_engine", None)
        if engine is None:
            return None
        try:
            return engine.conversation_store
        except Exception:
            return None

    @staticmethod
    def _format_messages(messages: list[dict]) -> str:
        lines: list[str] = []
        for m in messages:
            role = m.get("role", "unknown")
            content = m.get("content", "")
            lines.append(f"[{role}]: {content}")
        return "\n".join(lines)

    @classmethod
    def _parse_facts(cls, raw: str) -> list[dict]:
        """Parse facts from JSON, fenced JSON, or newline-delimited JSON.

        Models commonly pretty-print JSON across multiple lines or wrap it in
        Markdown fences. Parsing one line at a time silently discarded those
        valid responses, leaving memory extraction with zero facts.
        """
        facts, _ = cls._parse_facts_result(raw)
        return facts

    @staticmethod
    def _is_empty_json_reply(value: object) -> bool:
        """True when a parsed JSON document cleanly means 'no facts here'."""
        if value is None or value == [] or value == {}:
            return True
        if isinstance(value, dict):
            # Wrapper envelopes like {"facts": []}, {"facts": null},
            # {"entities": []}, {"memories": null}, etc.
            return all(v in (None, [], {}) for v in value.values())
        return False

    @classmethod
    def _parse_facts_result(cls, raw: str) -> tuple[list[dict], bool]:
        """Return ``(facts, format_failed)``.

        ``format_failed`` is True only when the model emitted JSON-shaped text
        that yielded zero valid fact objects and was not a well-formed empty
        reply (``[]``, ``{}``, ``{"facts": []}``, ``{"facts": null}``,
        ``{"entities": []}``, etc.) or prose that merely contains braces
        (e.g. ``"Nothing about {user} here."``).
        """
        required = {"entity_name", "fact"}
        text = raw.strip()
        if not text:
            return [], False

        # Markdown fences are presentation, not part of the JSON payload.
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].lstrip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
            if not text:
                return [], False

        def valid_facts(value: object) -> list[dict]:
            if isinstance(value, dict):
                # Accept either one fact or a common {"facts": [...]} envelope.
                nested = value.get("facts")
                candidates = nested if isinstance(nested, list) else [value]
            elif isinstance(value, list):
                candidates = value
            else:
                return []
            return [
                item for item in candidates
                if isinstance(item, dict) and required.issubset(item)
            ]

        parsed_any_json_obj = False
        # Preferred path: one complete JSON document (object or array).
        try:
            document = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            parsed = valid_facts(document)
            if parsed:
                return parsed, False
            if cls._is_empty_json_reply(document):
                # The model's way of saying "nothing here", not a format failure.
                return [], False
            if isinstance(document, (dict, list)):
                parsed_any_json_obj = True

        # Fallback: decode consecutive JSON values from prose/NDJSON. Unlike
        # splitlines(), raw_decode supports pretty-printed, multi-line objects.
        decoder = json.JSONDecoder()
        facts: list[dict] = []
        all_decoded_empty = True
        decoded_count = 0
        pos = 0
        while pos < len(text):
            start = text.find("{", pos)
            if start < 0:
                break
            try:
                obj, end = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                pos = start + 1
                continue
            decoded_count += 1
            if not cls._is_empty_json_reply(obj):
                all_decoded_empty = False
            facts.extend(valid_facts(obj))
            pos = end

        if facts:
            return facts, False
        if decoded_count > 0 and all_decoded_empty:
            return [], False

        json_shaped = parsed_any_json_obj or decoded_count > 0 or bool(_JSON_KEY_OPEN_RE.search(text))
        if json_shaped:
            # JSON-shaped output that yields nothing is a format failure, and
            # without this it reads exactly like "nothing worth remembering"
            # (#798). Prose (even with placeholder braces like "{user}") does
            # not trip it.
            from prometheus.security.log_redaction import redact_secrets

            log.warning(
                "MemoryExtractor: no facts parsed from %d chars of JSON-shaped "
                "model output; head: %r",
                len(raw), redact_secrets(raw[:120]),
            )
            return [], True
        return [], False
