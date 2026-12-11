# Provenance: NEW for the MEMORY-3 follow-up "passive recall" sprint — closes
#             the "memory/wiki is write-only to the model" gap from
#             MEMORY-AUDIT-20260617 (§3: extraction→wiki pipeline never feeds
#             back into the agent's per-turn context).
"""Passive memory recall — surface stored facts relevant to the current turn.

The extraction pipeline (``MemoryExtractor`` → ``memory.db`` →
``WikiCompiler``) has always been write-only from the model's point of view:
facts flow OUT of conversations but never back IN unless the model explicitly
calls ``wiki_query``. ``MemoryRecall`` closes that loop: at the start of each
``run_loop`` invocation the latest user message is matched (FTS5, any-token)
against the ``memories`` table and the best few facts ride that run's system
prompt as a ``# Recalled memory`` section.

Design constraints (mirroring the steer / empty-retry-nudge channel in
``engine.agent_loop``):

- **Request-only.** The block is appended to the per-run system-prompt copy,
  never to ``messages`` — recalled facts must not enter durable history, or
  the extractor would re-extract its own output on the next cycle (a
  self-reinforcing feedback loop).
- **Fail-open.** Any store error degrades to "no recall"; a broken
  ``memory.db`` must never block a turn.
- **Bounded.** Hard caps on fact count and characters keep the local model's
  context cost predictable.
- **Manual-first.** ``/note`` facts (``manual=1``, max-trust) outrank ambient
  extracted facts, same as ``wiki_query``'s ranking priority.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)

# Words that carry no recall signal. Deliberately small: over-stripping hurts
# more than under-stripping because FTS5 bm25 already down-ranks common terms.
_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has
    have how i if in into is it its just like me my no not of on or our out
    over please should so than that the their them then there these they this
    to us up was we were what when where which who why will with would you
    your yours
    """.split()
)

# Word tokens worth searching on: 3+ chars, letters/digits/underscore. Keeps
# identifiers like "memory_db" whole; drops "ok"/"hi"-class noise.
_KEYWORD_RE = re.compile(r"[A-Za-z0-9_]{3,}")


@dataclass
class RecallConfig:
    """Knobs for passive recall, read from the ``memory.recall`` config block."""

    enabled: bool = True
    max_facts: int = 6        # hard cap on facts injected per turn
    max_chars: int = 900      # hard cap on the whole rendered block
    min_confidence: float = 0.6
    max_keywords: int = 12    # cap on search terms taken from the message
    per_entity_cap: int = 2   # diversity guard: max facts from one entity
    brain_passive_enabled: bool = False  # passive brain pre-context injection is off by default (lean on-demand lookup)
    brain_max_chars: int = 1800   # cap for optional passive brain extension recall
    brain_timeout_s: float = 0.25  # tight local timeout; fail-open on timeout

    @classmethod
    def from_config(cls, config: dict | None) -> "RecallConfig":
        section = ((config or {}).get("memory") or {}).get("recall") or {}
        defaults = cls()
        return cls(
            enabled=bool(section.get("enabled", defaults.enabled)),
            max_facts=int(section.get("max_facts", defaults.max_facts)),
            max_chars=int(section.get("max_chars", defaults.max_chars)),
            min_confidence=float(
                section.get("min_confidence", defaults.min_confidence)
            ),
            max_keywords=int(section.get("max_keywords", defaults.max_keywords)),
            per_entity_cap=int(
                section.get("per_entity_cap", defaults.per_entity_cap)
            ),
            brain_passive_enabled=bool(
                section.get("brain_passive_enabled", defaults.brain_passive_enabled)
            ),
            brain_max_chars=max(
                200,
                min(8000, int(section.get("brain_max_chars", defaults.brain_max_chars))),
            ),
            brain_timeout_s=max(
                0.05,
                min(2.0, float(section.get("brain_timeout_s", defaults.brain_timeout_s))),
            ),
        )


class BrainExtensionRecallClient:
    """Fail-open HTTP client for an out-of-process ``brain`` Extension (``POST /v1/recall``).

    Reuses :class:`prometheus.extensions.registry.ExtensionEntry` so loopback
    restriction, ``allow_remote`` gating, and bearer token headers follow the
    exact extension security contract.
    """

    def __init__(self, entry, *, timeout_s: float = 0.25, max_chars: int = 1800) -> None:
        self._entry = entry
        self._timeout_s = min(float(timeout_s), float(getattr(entry, "timeout_s", timeout_s)))
        self._max_chars = max_chars

    @property
    def extension_name(self) -> str:
        return str(getattr(self._entry, "name", "brain"))

    def recall(self, query: str) -> str:
        """Query ``POST /v1/recall``; return rendered snippet or ``""`` (fail-open)."""
        if not query or not getattr(self._entry, "enabled", True):
            return ""
        try:
            import httpx

            # trust_env=False: the request carries the Extension's bearer token, and a proxy named in the
            # environment (HTTPS_PROXY and the like) must never be sent it.
            url = f"{self._entry.url}/v1/recall"
            headers = dict(self._entry.read_headers())
            with httpx.Client(timeout=self._timeout_s, trust_env=False) as client:
                resp = client.post(
                    url,
                    json={"query": query, "max_chars": self._max_chars},
                    headers=headers,
                )
            if resp.status_code != 200:
                log.debug("BrainExtensionRecallClient(%s): HTTP %d", self.extension_name, resp.status_code)
                return ""
            data = resp.json()
            if not isinstance(data, dict) or not data.get("triggered"):
                return ""
            rendered = str(data.get("rendered") or "").strip()
            if not rendered:
                return ""
            return rendered[: self._max_chars]
        except Exception:
            log.debug(
                "BrainExtensionRecallClient(%s): unreachable or timed out — falling back to core memory",
                self.extension_name,
                exc_info=True,
            )
            return ""

    def search(
        self,
        query: str,
        *,
        library: str | None = None,
        libraries: list[str] | None = None,
        exclude_sensitive: bool = False,
        limit: int = 8,
    ) -> dict | None:
        """Query ``POST /v1/search`` for active hybrid + graph search; returns None on failure (fail-open)."""
        if not query or not getattr(self._entry, "enabled", True):
            return None
        try:
            import httpx

            url = f"{self._entry.url}/v1/search"
            headers = dict(self._entry.read_headers())
            payload: dict = {"query": query, "limit": max(1, min(25, int(limit)))}
            if library:
                payload["library"] = library
            if libraries is not None:
                payload["libraries"] = list(libraries)
            if exclude_sensitive:
                payload["exclude_sensitive"] = True
            # Active tool calls allow slightly more headroom than passive per-turn recall
            active_timeout = min(max(self._timeout_s * 4.0, 1.0), float(getattr(self._entry, "timeout_s", 2.0)))
            with httpx.Client(timeout=active_timeout, trust_env=False) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code != 200:
                log.debug("BrainExtensionRecallClient(%s).search: HTTP %d", self.extension_name, resp.status_code)
                return None
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception:
            log.debug(
                "BrainExtensionRecallClient(%s).search: unreachable or timed out — falling back to built-in search",
                self.extension_name,
                exc_info=True,
            )
            return None


def resolve_brain_extension(config: dict | None, recall_cfg: RecallConfig | None = None) -> BrainExtensionRecallClient | None:
    """Return a :class:`BrainExtensionRecallClient` if a ``brain`` extension is enabled in *config*."""
    if not config:
        return None
    try:
        from prometheus.extensions.registry import load_extension_registry

        registry = load_extension_registry(config)
    except Exception:
        log.warning("Failed to load extensions registry for brain recall — skipping", exc_info=True)
        return None

    entry = registry.get("brain")
    if entry is None:
        for candidate in registry.enabled_entries():
            if candidate.kind == "brain":
                entry = candidate
                break
    if entry is None or not entry.enabled:
        return None
    rcfg = recall_cfg or RecallConfig.from_config(config)
    return BrainExtensionRecallClient(
        entry,
        timeout_s=rcfg.brain_timeout_s,
        max_chars=rcfg.brain_max_chars,
    )


_REF_HEADER = "# Recalled from attached libraries"


def _with_brain(core: str, brain: str) -> str:
    """The memory block (unchanged), then the brain Extension's recall framed as untrusted reference data."""
    if not brain:
        return core
    from prometheus.memory.reference_framing import frame

    block = frame(brain, header=_REF_HEADER)
    return f"{core}\n\n{block}" if core else block

_HEADER = "# Recalled memory"
_PREAMBLE = (
    "Facts recalled from long-term memory because they may relate to the "
    "current request. Treat them as background you already know: apply them "
    "when relevant, silently ignore them when not, and do not narrate that "
    "they were retrieved or cite \"my memory\"."
)


class MemoryRecall:
    """Match the latest user message against stored facts and render a block.

    Stateless between calls; safe to share across sessions. The store's own
    read-lock wrappers make concurrent use from the event loop safe, and the
    single FTS query per turn is a few milliseconds against a multi-MB db —
    negligible next to a model call.

    With ``brain_passive_enabled`` and a ``brain`` Extension wired, the Extension's
    recall follows the memory block as its own block, framed as untrusted reference
    data (``memory.reference_framing``). The memory block itself is exactly what it
    was without the Extension.
    """

    def __init__(
        self,
        store,
        config: RecallConfig | None = None,
        *,
        brain_extension: BrainExtensionRecallClient | None = None,
    ) -> None:
        self._store = store
        self._config = config or RecallConfig()
        self._brain_extension = brain_extension

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def recall(self, query: str) -> str:
        """Return a rendered ``# Recalled memory`` block, or ``""``.

        Empty string means "inject nothing" — blank/stopword-only queries,
        no matching facts, and store errors all land here (fail-open).
        """
        core = self._recall_memory(query)
        if not self._brain_wanted(query):
            return core
        return _with_brain(core, self._brain_extension.recall(query))  # type: ignore[union-attr]

    async def arecall(self, query: str) -> str:
        """:meth:`recall` for the event loop: the brain Extension's HTTP call runs in a worker thread, so a slow
        Extension never stalls other sessions. The memory.db part runs here, as it always has."""
        core = self._recall_memory(query)
        if not self._brain_wanted(query):
            return core
        import asyncio

        return _with_brain(core, await asyncio.to_thread(self._brain_extension.recall, query))  # type: ignore[union-attr]

    def _brain_wanted(self, query: str) -> bool:
        cfg = self._config
        return bool(
            self._brain_extension is not None and cfg.enabled and cfg.brain_passive_enabled and query
            and not self._isolated_bot_run() and not self._held_run()
        )

    @staticmethod
    def _held_run() -> bool:
        """A held run (a voice device, or any device the owner holds to a profile) gets no passive brain recall:
        the Extension searches every library, sensitive ones included, and the held run's tools may not."""
        from prometheus.config.paths import run_is_held

        return run_is_held()

    @staticmethod
    def _isolated_bot_run() -> bool:
        """B-2 / B-3: isolated or malformed bot runs never passively recall main memory or the brain vault."""
        from prometheus.engine.tool_context import bot_can_read_main_memory, is_bot_run_context

        return is_bot_run_context() and not bot_can_read_main_memory()

    def _recall_memory(self, query: str) -> str:
        """The memory.db block, exactly as before the brain Extension existed."""
        cfg = self._config
        if not cfg.enabled or not query:
            return ""
        if self._isolated_bot_run():
            return ""
        keywords = self._extract_keywords(query)
        if not keywords:
            return ""
        try:
            candidates = self._store.search_memories(
                query=" ".join(keywords),
                min_confidence=cfg.min_confidence,
                limit=cfg.max_facts * 4,  # headroom for dedup + entity cap
                match_any=True,
            )
        except Exception:
            log.warning(
                "MemoryRecall: search failed — continuing without recall",
                exc_info=True,
            )
            return ""
        selected = self._select(candidates)
        if not selected:
            return ""
        return self._render(selected)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _extract_keywords(self, query: str) -> list[str]:
        seen: set[str] = set()
        keywords: list[str] = []
        for token in _KEYWORD_RE.findall(query.lower()):
            if token in _STOPWORDS or token in seen:
                continue
            seen.add(token)
            keywords.append(token)
            if len(keywords) >= self._config.max_keywords:
                break
        return keywords

    def _select(self, candidates: list[dict]) -> list[dict]:
        """Manual-first, deduped, entity-capped shortlist within budget."""
        # Stable sort: manual (/note) facts to the front, FTS relevance order
        # preserved within each group.
        ordered = sorted(
            candidates, key=lambda m: 0 if m.get("manual") else 1
        )
        from prometheus.memory.store import _normalize_for_dedup

        seen_facts: set[str] = set()
        per_entity: dict[str, int] = {}
        selected: list[dict] = []
        for mem in ordered:
            fact = (mem.get("fact") or "").strip()
            if not fact:
                continue
            norm = _normalize_for_dedup(fact)
            if norm in seen_facts:
                continue
            entity_key = (mem.get("entity_name") or "").strip().lower()
            if per_entity.get(entity_key, 0) >= self._config.per_entity_cap:
                continue
            seen_facts.add(norm)
            per_entity[entity_key] = per_entity.get(entity_key, 0) + 1
            selected.append(mem)
            if len(selected) >= self._config.max_facts:
                break
        return selected

    def _render(self, selected: list[dict]) -> str:
        lines = [_HEADER, "", _PREAMBLE, ""]
        block_len = sum(len(line) + 1 for line in lines)
        rendered_any = False
        for mem in selected:
            entity = (mem.get("entity_name") or "").strip()
            fact = (mem.get("fact") or "").strip()
            marker = "[user note] " if mem.get("manual") else ""
            line = f"- {marker}{entity}: {fact}" if entity else f"- {marker}{fact}"
            if block_len + len(line) + 1 > self._config.max_chars:
                break
            lines.append(line)
            block_len += len(line) + 1
            rendered_any = True
        if not rendered_any:
            return ""
        return "\n".join(lines)
