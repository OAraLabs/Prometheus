"""WikiSynthesizer — idle-time LLM synthesis for Prometheus's wiki/memory zone.

It runs on the daemon's main provider, and sends the memory facts it rewrites to it. On a hosted main
provider it does not start unless the owner sets ``sentinel.wiki_synthesis_allow_hosted: true``
(``wiki_synthesis_refusal``).

Replaces raw bullet dumps from ``WikiCompiler`` with clean, deduplicated,
human-readable Markdown pages during SENTINEL AutoDream idle cycles, while
preserving ``memory.db`` as the auditable evidence ledger.

Hard guardrails (safe for 9B local models):
- **Zone-confined:** Writes ONLY under ``wiki_root/{people,clients,projects,topics}/``
  (plus ``index.md`` / ``log.md``). Structurally cannot touch ``notes/``, ``raw/``,
  ``wiki/sources/``, or any attached read-only Reference Library.
- **Code-owned structure:** YAML frontmatter, ``facts_hash``, ``## Pinned Notes``
  (verbatim ``manual=1`` /note rows), and ``## Related`` (verified linkable
  entities only) are assembled deterministically in code — the LLM never drops a
  pinned note or invents broken wikilinks.
- **Dirty-queue + budget-capped:** Computes a stable SHA-256 ``facts_hash`` per
  entity and skips unchanged pages before any LLM call. Caps pages per cycle
  (default 3) and checks ``should_continue()`` between pages so ``idle_end``
  stops synthesis immediately.
- **Fail-safe & atomic:** On LLM error, pause, or post-validation failure, the
  existing page is left untouched and the entity remains dirty for the next cycle.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import yaml

from prometheus.config.paths import get_wiki_root
from prometheus.memory.entity_validation import classify_entity, quarantine
from prometheus.memory.wiki_compiler import (
    WikiCompiler,
    _safe_filename,
    entity_page_relpath,
)
from prometheus.security.log_redaction import redact_secrets

if TYPE_CHECKING:
    from prometheus.telemetry.tracker import ToolCallTelemetry
    from prometheus.memory.store import MemoryStore
    from prometheus.providers.base import ModelProvider

log = logging.getLogger(__name__)

_ALLOWED_ENTITY_SUBDIRS: frozenset[str] = frozenset({"people", "clients", "projects", "topics"})
_FACTS_HASH_RE = re.compile(r"^facts_hash:\s*([0-9a-f]{64})\s*$", re.MULTILINE)
_SLUG_NORM_RE = re.compile(r"[^a-z0-9]+")
_MAX_FACTS_IN_PROMPT = 40

_SYNTHESIS_PROMPT = """\
You are maintaining one entity page in a personal knowledge wiki.
Synthesize the raw extracted facts below into concise, readable Markdown.

Entity: {entity_name} (type: {entity_type})

Facts (oldest to newest; newer facts supersede older contradicting facts):
{facts}

Respond using ONLY these exact Markdown headings (do NOT output YAML frontmatter,
do NOT output a top-level # title, and do NOT invent facts not present above):

## Summary
2-3 clear sentences explaining what this entity is and why it matters.

## Current State
- Concise, deduplicated bullets capturing the latest known state (fold superseded details).

## Key Decisions & History
- Dated milestones or notable choices with provenance tags if present (omit section body with "- None recorded." if none).
"""


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _norm_slug(name: str) -> str:
    """Alphanumeric-only canonical key so CoreEngine, core-engine, and Core Engine collapse to one entity."""
    return _SLUG_NORM_RE.sub("", (name or "").strip().lower())


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.localtime())


@dataclass
class SynthCycleResult:
    """Summary of one WikiSynthesizer run."""

    synthesized: list[str] = field(default_factory=list)
    skipped_clean: int = 0
    failed: list[str] = field(default_factory=list)
    aborted_early: bool = False


def wiki_synthesis_refusal(
    provider_name: str | None, sentinel_config: dict | None, *, address: str | None = None,
) -> str | None:
    """Why wiki synthesis may not start on this provider, or None.

    Synthesis sends memory facts (people, clients, projects) to the daemon's main provider. A hosted provider
    takes them off the owner's hardware, so it needs ``sentinel.wiki_synthesis_allow_hosted: true``; only a
    literal ``true`` counts. *address* is where the provider's server is: an ``openai_compatible`` one is hosted
    unless that is a home address.
    """
    from prometheus.context.prompt_assembler import is_hosted_provider

    if not is_hosted_provider(provider_name, address):
        return None
    if (sentinel_config or {}).get("wiki_synthesis_allow_hosted", False) is True:
        return None
    return (f"wiki synthesis is not started: the main provider {provider_name!r} is hosted, and synthesis would "
            "send memory facts to it. Set sentinel.wiki_synthesis_allow_hosted: true to allow it.")


class WikiSynthesizer:
    """Idle-time entity page synthesizer for Prometheus's own writable wiki."""

    def __init__(
        self,
        store: MemoryStore,
        provider: ModelProvider,
        *,
        model: str = "default",
        wiki_root: Path | None = None,
        wiki_compiler: WikiCompiler | None = None,
        max_pages_per_cycle: int = 3,
        max_tokens: int = 1200,
        telemetry: ToolCallTelemetry | None = None,
    ) -> None:
        from prometheus.learning.llm_envelope import LLMCallEnvelope

        self._store = store
        self._provider = provider
        self._model = model
        self._wiki = Path(wiki_root).resolve() if wiki_root else get_wiki_root().resolve()
        self._compiler = wiki_compiler or WikiCompiler(store=store, wiki_root=self._wiki)
        self._max_pages = max(1, min(25, int(max_pages_per_cycle)))
        self._max_tokens = max(256, min(4096, int(max_tokens)))
        self._envelope = LLMCallEnvelope(
            subsystem="wiki_synthesizer",
            telemetry=telemetry,
            on_failure="return_none",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def synthesize_dirty(
        self,
        *,
        max_pages: int | None = None,
        should_continue: Callable[[], bool] | None = None,
    ) -> SynthCycleResult:
        """Synthesize up to *max_pages* dirty entity pages in ``wiki_root``."""
        budget = self._max_pages if max_pages is None else max(1, min(50, int(max_pages)))
        result = SynthCycleResult()

        all_memories = self._store.get_all_memories(limit=1_000_000)
        if not all_memories:
            return result

        # Group memories by normalized slug (absorbs case + punctuation variants like
        # "Beacon Desktop" / "beacon-desktop" into one canonical entity page).
        clusters = self._group_entities(all_memories)
        linkable = {c["canonical"]: c["entity_type"] for c in clusters.values()}
        if not linkable:
            return result

        # Rank dirty candidates: manual (/note) pages first, then most facts
        dirty_queue: list[tuple[dict, list[dict], str, Path]] = []
        for cluster in clusters.values():
            entity_name = cluster["canonical"]
            entity_type = cluster["entity_type"]
            reason = classify_entity(entity_name)
            if reason is not None:
                quarantine(str(entity_name), reason, context="wiki_synthesize")
                continue

            facts = cluster["facts"]
            facts.sort(key=lambda r: (r.get("timestamp") or 0.0, r.get("fact") or ""))
            fhash = self.compute_facts_hash(entity_name, facts)
            page_path = self._confined_entity_path(entity_type, entity_name)

            if self._read_facts_hash(page_path) == fhash:
                result.skipped_clean += 1
                continue
            dirty_queue.append((cluster, facts, fhash, page_path))

        dirty_queue.sort(
            key=lambda item: (
                0 if any(r.get("manual") for r in item[1]) else 1,
                -len(item[1]),
                item[0]["canonical"].lower(),
            )
        )

        for cluster, facts, fhash, page_path in dirty_queue[:budget]:
            if should_continue is not None and not should_continue():
                result.aborted_early = True
                break

            entity_name = cluster["canonical"]
            entity_type = cluster["entity_type"]
            aliases = sorted(a for a in cluster["aliases"] if a != entity_name)

            synthesized_body = await self._call_llm(entity_name, entity_type, facts)
            if synthesized_body is None:
                result.failed.append(entity_name)
                continue

            parsed_sections = self._validate_llm_output(synthesized_body)
            if parsed_sections is None:
                log.warning("WikiSynthesizer: post-validation rejected output for %r", entity_name)
                result.failed.append(entity_name)
                continue

            rendered = self._assemble_page(
                entity_name=entity_name,
                entity_type=entity_type,
                facts=facts,
                facts_hash=fhash,
                aliases=aliases,
                linkable=linkable,
                sections=parsed_sections,
            )
            await asyncio.to_thread(self._under_compiler_lock, self._atomic_write, page_path, rendered)
            result.synthesized.append(entity_name)

        if result.synthesized:
            await asyncio.to_thread(self._under_compiler_lock, self._finish_cycle, result)
            log.info(
                "WikiSynthesizer: synthesized %d page(s) (%d unchanged, %d failed)",
                len(result.synthesized),
                result.skipped_clean,
                len(result.failed),
            )

        return result

    # ------------------------------------------------------------------
    # Entity grouping & fingerprinting
    # ------------------------------------------------------------------

    @staticmethod
    def _group_entities(memories: list[dict]) -> dict[str, dict]:
        """Group page-worthy entities by normalized slug, preserving aliases."""
        raw_groups: dict[str, dict] = {}
        order = 0
        for row in memories:
            name = (row.get("entity_name") or "").strip()
            if not name:
                continue
            key = _norm_slug(name)
            if not key:
                continue
            if key not in raw_groups:
                raw_groups[key] = {
                    "mentions": 0,
                    "entity_type": row.get("entity_type", "concept"),
                    "manual": False,
                    "spellings": {},
                    "aliases": set(),
                    "facts": [],
                    "order": order,
                }
                order += 1
            grp = raw_groups[key]
            weight = row.get("mention_count", 1) or 1
            grp["mentions"] += weight
            grp["spellings"][name] = grp["spellings"].get(name, 0) + weight
            grp["aliases"].add(name)
            grp["facts"].append(row)
            if row.get("manual"):
                grp["manual"] = True

        qualified: dict[str, dict] = {}
        for key, grp in raw_groups.items():
            canonical = max(
                grp["spellings"].items(),
                key=lambda kv: (kv[1], -grp["order"]),
            )[0]
            if classify_entity(canonical) is None and (grp["mentions"] >= 2 or grp["manual"]):
                grp["canonical"] = canonical
                qualified[key] = grp
        return qualified

    @staticmethod
    def compute_facts_hash(entity_name: str, facts: list[dict]) -> str:
        """Deterministic SHA-256 fingerprint of an entity's surviving facts.

        Excludes confidence/mention_count so dedup merges that don't alter fact
        substance do not force re-synthesis.
        """
        lines = sorted(
            f"{1 if r.get('manual') else 0}\t{WikiCompiler._fact_date(r)}\t{_norm_text(r.get('fact') or '')}"
            for r in facts
            if (r.get("fact") or "").strip()
        )
        payload = "\n".join([_norm_slug(entity_name), *lines])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _read_facts_hash(page_path: Path) -> str | None:
        try:
            text = page_path.read_text(encoding="utf-8")
        except OSError:
            return None
        if not text.startswith("---"):
            return None
        parts = text.split("---", 2)
        if len(parts) < 3:
            return None
        m = _FACTS_HASH_RE.search(parts[1])
        return m.group(1) if m else None

    # ------------------------------------------------------------------
    # Zone confinement & atomic write
    # ------------------------------------------------------------------

    def _confined_entity_path(self, entity_type: str, entity_name: str) -> Path:
        """Resolve entity page path and structurally refuse any escape outside entity subdirs."""
        rel = Path(entity_page_relpath(entity_type, entity_name))
        if len(rel.parts) != 2 or rel.parts[0] not in _ALLOWED_ENTITY_SUBDIRS:
            raise ValueError(f"Refused non-entity wiki target: {rel}")
        safe_name = _safe_filename(entity_name)
        if not safe_name or safe_name in (".", ".."):
            raise ValueError(f"Refused unsafe entity filename: {entity_name!r}")
        target = (self._wiki / rel).resolve()
        if not target.is_relative_to(self._wiki):
            raise ValueError(f"Refused path escaping wiki_root: {target}")
        return target

    def _under_compiler_lock(self, fn: Callable[..., None], *args: object) -> None:
        """Run *fn* holding the WikiCompiler's lock (in a worker thread), so a compile and a synthesis never
        write the same page, the index or the watermark at once."""
        lock = getattr(self._compiler, "_lock", None)
        if lock is None:
            fn(*args)
            return
        with lock:
            fn(*args)

    def _finish_cycle(self, result: SynthCycleResult) -> None:
        self._compiler._regenerate_index()
        self._compiler._log_line(
            f"synthesize | {len(result.synthesized)} page(s) synthesized, "
            f"{result.skipped_clean} unchanged"
        )
        self._compiler._update_watermark()

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        """Replace *path* atomically without following a link anywhere along it (``safe_fs``): the wiki is a
        folder a shell can change, and a folder swapped for a link must not redirect the daemon's write."""
        from prometheus.security import safe_fs

        safe_fs.write_text(path, content, create_parents=True)

    # ------------------------------------------------------------------
    # LLM call & 9B-safe post-validation
    # ------------------------------------------------------------------

    async def _call_llm(self, entity_name: str, entity_type: str, facts: list[dict]) -> str | None:
        fact_lines: list[str] = []
        for r in facts[-_MAX_FACTS_IN_PROMPT:]:
            src = sorted(r.get("source_event_ids") or [])
            tag = src[0][:8] if src else "unknown"
            pin = "[PINNED] " if r.get("manual") else ""
            fact_lines.append(f"- {pin}{r['fact']} (source: {tag}, {WikiCompiler._fact_date(r)})")

        prompt = _SYNTHESIS_PROMPT.format(
            entity_name=entity_name,
            entity_type=entity_type,
            facts="\n".join(fact_lines),
        )
        return await self._envelope.call(
            provider=self._provider,
            model=self._model,
            prompt=prompt,
            max_tokens=self._max_tokens,
            operation="synthesize_entity_page",
            context={"entity": entity_name, "fact_count": len(facts)},
        )

    @staticmethod
    def _validate_llm_output(raw: str) -> dict[str, str] | None:
        """Validate and extract required sections from LLM output.

        Returns ``{"summary": ..., "current_state": ..., "history": ...}`` or
        ``None`` if output is malformed, empty, or contains frontmatter injection.
        """
        text = (raw or "").strip()
        if len(text) < 40:
            return None
        # Strip accidental surrounding markdown fence if a small model wraps its answer
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()
        # Reject leaked YAML frontmatter markers
        if text.startswith("---"):
            return None

        text = redact_secrets(text)

        # Parse required H2 sections
        sec_map: dict[str, list[str]] = {}
        current: str | None = None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                h = stripped[3:].strip().lower()
                if h == "summary":
                    current = "summary"
                elif h == "current state":
                    current = "current_state"
                elif h in ("key decisions & history", "key decisions and history", "history"):
                    current = "history"
                else:
                    current = None
                if current is not None and current not in sec_map:
                    sec_map[current] = []
                continue
            if current is not None:
                sec_map[current].append(line)

        summary = "\n".join(sec_map.get("summary", [])).strip()
        current_state = "\n".join(sec_map.get("current_state", [])).strip()
        history = "\n".join(sec_map.get("history", [])).strip()

        if len(summary) < 15 or len(current_state) < 10:
            return None
        return {
            "summary": summary,
            "current_state": current_state,
            "history": history,
        }

    # ------------------------------------------------------------------
    # Deterministic page assembly (Code owns frontmatter, Pinned Notes, Related)
    # ------------------------------------------------------------------

    def _assemble_page(
        self,
        *,
        entity_name: str,
        entity_type: str,
        facts: list[dict],
        facts_hash: str,
        aliases: list[str],
        linkable: dict[str, str],
        sections: dict[str, str],
    ) -> str:
        dates = [WikiCompiler._fact_date(r) for r in facts if WikiCompiler._fact_date(r) != "unknown"]
        first_seen = min(dates) if dates else _today()
        last_updated = max(dates) if dates else _today()
        pinned_rows = [r for r in facts if r.get("manual") and (r.get("fact") or "").strip()]

        # Verified cross-links derived deterministically from facts + synthesized prose
        related: set[str] = set()
        known = set(linkable)
        for r in facts:
            related.update(WikiCompiler._detect_related_entities(r.get("fact", ""), entity_name, known))
        for body_part in sections.values():
            related.update(WikiCompiler._detect_related_entities(body_part, entity_name, known))
        sorted_related = sorted(e for e in related if e in linkable and e != entity_name)

        fm: dict[str, object] = {
            "type": entity_type,
            "zone": "memory",
            "first_seen": first_seen,
            "last_updated": last_updated,
            "facts_hash": facts_hash,
            "source_count": len(facts),
            "synthesized": True,
        }
        if pinned_rows:
            fm["manual"] = True
        if aliases:
            fm["aliases"] = aliases
        if sorted_related:
            fm["links"] = [f"[[{e}]]" for e in sorted_related]

        frontmatter = yaml.dump(fm, default_flow_style=False, sort_keys=False).strip()

        lines: list[str] = [
            f"---\n{frontmatter}\n---",
            "",
            f"# {entity_name}",
            "",
            "## Summary",
            sections["summary"],
            "",
            "## Current State",
            sections["current_state"],
        ]

        # Deterministic Pinned Notes — verbatim manual=1 /note rows, never LLM-rewritten
        if pinned_rows:
            lines.extend(["", "## Pinned Notes"])
            for r in pinned_rows:
                src = sorted(r.get("source_event_ids") or [])
                tag = src[0][:8] if src else "manual"
                lines.append(f"- {r['fact'].strip()} (source: {tag}, {WikiCompiler._fact_date(r)})")

        if sections["history"]:
            lines.extend(["", "## Key Decisions & History", sections["history"]])

        lines.extend(["", "## Related", ""])
        for name in sorted_related:
            lines.append(f"- [[{name}]]")

        return "\n".join(lines).rstrip() + "\n"
