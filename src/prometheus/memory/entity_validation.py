"""Structural entity validation for the memory extractor + wiki linker.

SPRINT MEMORY-1, 2c. A purely STRUCTURAL, domain-agnostic gate: it rejects
candidates that are not plausibly an entity in ANY domain — filenames/paths,
code identifiers, shell/code syntax, and over-long phrases/task-strings —
WITHOUT a content denylist. There is deliberately no hard-coded ``sed`` /
``uv`` / ``pytest`` list: that would bake one user's (coding) domain into
every install and be useless for a non-coding agent. Bare command words are
structurally indistinguishable from valid short names and are intentionally
left for the human to triage.

Rejections are appended to an inspectable quarantine log (never silently
dropped) so the gate is auditable and tunable. The thresholds below are
module constants on purpose — they are the per-install tuning surface.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus.config.paths import get_config_dir

log = logging.getLogger(__name__)

# --- Tunables (per-install tuning surface) ---------------------------------
MAX_ENTITY_WORDS = 6   # entity names are short; > this ⇒ a phrase / task string
MAX_ENTITY_CHARS = 80

# File extensions that mark a token as a filename. These are FILE extensions,
# NOT domain TLDs — ``.ai`` / ``.io`` / ``.com`` are intentionally absent so
# domains like ``claude.ai`` stay valid entities.
_KNOWN_FILE_EXTS = (
    r"py|pyc|js|mjs|cjs|ts|tsx|jsx|md|markdown|txt|rst|json|ya?ml|toml|ini|cfg|"
    r"conf|sh|bash|zsh|fish|rs|go|c|cc|cpp|cxx|h|hpp|java|rb|php|pl|swift|kt|scala|"
    r"sql|csv|tsv|parquet|log|db|sqlite|srt|vtt|html?|css|scss|sass|xml|svg|lock|"
    r"gguf|safetensors|bin|png|jpe?g|gif|webp|pdf|zip|tar|gz|whl|docx?|xlsx?|pptx?"
)
_FILE_EXT_RE = re.compile(rf"\.({_KNOWN_FILE_EXTS})$", re.IGNORECASE)

# Bare known-extension mentions such as ".doc", ".srt file", ".pdf file".
# Anchored strictly to _KNOWN_FILE_EXTS so dotted technology names such as
# ".NET" are never flagged.
_BARE_EXT_RE = re.compile(rf"^\.(?:{_KNOWN_FILE_EXTS})(?:\s+file)?$", re.IGNORECASE)

# Bare IPv4 address literal (network address, not a durable entity).
_IP_ADDR_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

# Probe/process numeric identifiers such as "1861770.1781106000724" or long
# opaque integer IDs (>= 7 digits). Short hardware numbers like "3090" / "4090"
# are intentionally untouched.
_NUMERIC_ID_RE = re.compile(r"^(?:\d{5,}(?:\.\d+)+|\d{7,})$")

# Domain-agnostic synthetic test, eval, smoke-probe, and harness-task phrases
# that must never become entity pages.
_TEST_EVAL_ENTITY_RE = re.compile(
    r"(?:"
    r"\bre-key\s+probe\b|"
    r"\bpaste-marker\b|"
    r"\bsmoke\s+(?:test|probe)\b|"
    r"\bstep-\d+\s+smoke\b|"
    r"\b(?:eval|bench|test)\s+fixture\b|"
    r"\b(?:parity\s+proof|proof\s+verification)\b|"
    r"^(?:run|pass|keep|maintain|verify)\s+(?:the\s+)?(?:full\s+)?(?:green\s+)?(?:test\s+)?suite\b|"
    r"^(?:full\s+(?:test\s+)?|test\s+)suite(?:\s+(?:must\s+pass|pass(?:es|ing)?|status|requirement|verification|execution|validation))?$|"
    r"^(?:find\s+and\s+)?fix\s+(?:all\s+)?(?:validation\s+)?(?:test\s+)?regressions?\b|"
    r"^\d+\s+tests?$"
    r")",
    re.IGNORECASE,
)

# Empty-conversation / extraction-meta chatter anchored strictly to the
# extractor's own narration of empty input or its own prompt — never matching
# real owner preferences ("prefers interacting with the assistant by voice")
# or reported speech ("said there are no facts worth remembering in standups").
_EMPTY_CONVO_FACT_RE = re.compile(
    r"(?:"
    r"^(?:the\s+)?user\s+provided\s+no\s+(?:conversational|substantive|specific)\s+(?:content|information)\b|"
    r"^(?:the\s+)?user\s+has\s+not\s+provided\s+any\s+(?:specific|substantive|conversational)\s+(?:information|content)\b|"
    r"^(?:the\s+)?user\s+has\s+provided\s+(?:no\s+(?:substantive|conversational)\s+content|(?:a\s+series\s+of\s+)?empty\s+messages?)\b|"
    r"^(?:the\s+)?user\s+provided\s+(?:a\s+series\s+of\s+)?empty\s+messages?\b|"
    r"^(?:there\s+(?:is|are|was|were)\s+)?no\s+(?:substantive|conversational)\s+content\s+(?:in\s+the\s+messages|to\s+extract)\b|"
    r"^(?:there\s+(?:are|were)\s+)?no\s+facts\s+(?:worth\s+remembering|to\s+extract)\b|"
    r"^(?:the\s+)?user\s+is\s+(?:currently\s+)?interacting\s+with\s+the\s+(?:memory\s+extraction\s+system|assistant)\s*\.?$|"
    r"^(?:the\s+)?user\s+provided\s+a\s+system-internal\s+instruction\b"
    r")",
    re.IGNORECASE,
)

# Synthetic test and probe-harness fact text. Deliberately omits real owner
# engineering terms like "bakeoff" and "eval harness".
_TEST_EVAL_FACT_RE = re.compile(
    r"(?:"
    r"\bre-key\s+probe\b|"
    r"\bpaste-marker\b|"
    r"\bstep-\d+\s+smoke\b|"
    r"\bsynthetic\s+(?:probe|fixture|eval)\b|"
    r"\bmimicking\s+a\s+\w+\s+tool\s+call\s+without\s+actually\s+executing\s+it\b|"
    r"\bfinding\s+and\s+fixing\s+a\s+regression\s+in\s+the\s+test\s+suite\s+without\s+modifying\s+any\s+tests\b"
    r")",
    re.IGNORECASE,
)

# A lowercase snake_case token (e.g. ``timestamp_ms``, ``ensure_text_type``).
# Mixed-case ``en_GB`` and uppercase ``COVID_19`` deliberately do NOT match.
_CODE_IDENT_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")

# Shell / code metacharacters. ``#``/``@``/``%``/``^``/``+``/``~`` are excluded
# so legitimate names like ``C#``, ``C++``, ``@handle`` survive.
_METACHAR_RE = re.compile(r"[|&;$<>`*(){}\[\]=\\]")


# --- Per-install allow-list (the rescue hatch) -----------------------------
# Ships EMPTY in the repo — no domain baked into a public checkout. The user
# seeds their own gitignored ``~/.prometheus/entity_allowlist.txt`` (one name
# per line; ``#`` comments allowed) with the handful of REAL entities that are
# structurally indistinguishable from junk (e.g. ``llama.cpp``). The structural
# gate drops aggressively; the quarantine log surfaces what dropped; the user
# allow-lists back the few genuine ones. Repo ships machinery, never contents.
_allowlist_cache: set[str] | None = None


def _default_allowlist_path() -> Path:
    return get_config_dir() / "entity_allowlist.txt"


def load_allowlist(path: Path | None = None) -> set[str]:
    """Load the per-install entity allow-list (lowercased). Absent → empty.

    Failures are logged, never raised — a missing/unreadable allow-list must
    not break extraction.
    """
    target = path or _default_allowlist_path()
    names: set[str] = set()
    try:
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    names.add(s.lower())
    except OSError:
        log.warning("Could not read entity allow-list at %s", target, exc_info=True)
    return names


def get_allowlist() -> set[str]:
    """Process-cached allow-list. Call :func:`reset_allowlist_cache` after edits."""
    global _allowlist_cache
    if _allowlist_cache is None:
        _allowlist_cache = load_allowlist()
    return _allowlist_cache


def reset_allowlist_cache() -> None:
    """Drop the cached allow-list (for tests, or after editing the file)."""
    global _allowlist_cache
    _allowlist_cache = None


def classify_entity(name: str | None, *, allowlist: set[str] | None = None) -> str | None:
    """Return a rejection reason if *name* is structurally not a valid entity.

    Returns ``None`` when the candidate is acceptable. Deterministic — no
    network, no embeddings, no domain denylist. Reasons (checked in order):
    ``empty``, ``too_long``, ``path``, ``filename``, ``ip_address``,
    ``numeric_id``, ``code_syntax``, ``code_identifier``,
    ``test_or_eval_artifact``, ``phrase_too_long``.
    """
    if name is None:
        return "empty"
    s = name.strip()
    if not s:
        return "empty"
    al = allowlist if allowlist is not None else get_allowlist()
    if s.lower() in al:
        return None  # explicitly rescued by the per-install allow-list
    if len(s) > MAX_ENTITY_CHARS:
        return "too_long"
    if "/" in s or "\\" in s:
        return "path"
    if _FILE_EXT_RE.search(s) or _BARE_EXT_RE.match(s):
        return "filename"
    if _IP_ADDR_RE.match(s):
        return "ip_address"
    if _NUMERIC_ID_RE.match(s):
        return "numeric_id"
    if _METACHAR_RE.search(s):
        return "code_syntax"
    if _CODE_IDENT_RE.search(s):
        return "code_identifier"
    if _TEST_EVAL_ENTITY_RE.search(s):
        return "test_or_eval_artifact"
    if len(s.split()) > MAX_ENTITY_WORDS:
        return "phrase_too_long"
    return None


def classify_fact(
    entity_name: str | None,
    fact: str | None,
    *,
    manual: bool = False,
    allowlist: set[str] | None = None,
) -> str | None:
    """Return a rejection reason if *(entity_name, fact)* is empty-conversation
    or synthetic test/probe junk.

    Manual ``/note`` facts (``manual=True``) are explicitly authored by the
    operator and are never rejected here. Deliberately does NOT apply the
    structural ``filename`` / ``code_identifier`` gate so existing facts about
    dotted technology names (e.g. ``llama.cpp``, ``Node.js``, ``Vue.js``,
    ``.NET``) are never retroactively flagged as fact junk.
    """
    if manual:
        return None
    if fact is None or not fact.strip():
        return "empty_fact"
    entity_text = (entity_name or "").strip()
    al = allowlist if allowlist is not None else get_allowlist()
    if entity_text and entity_text.lower() not in al:
        if _IP_ADDR_RE.match(entity_text):
            return "ip_address"
        if _NUMERIC_ID_RE.match(entity_text):
            return "numeric_id"
        if _TEST_EVAL_ENTITY_RE.search(entity_text):
            return "test_or_eval_artifact"
    if _EMPTY_CONVO_FACT_RE.search(fact.strip()):
        return "empty_conversation"
    if _TEST_EVAL_FACT_RE.search(fact):
        return "test_or_eval_artifact"
    return None


def is_valid_entity(name: str | None) -> bool:
    """True iff *name* passes the structural entity gate."""
    return classify_entity(name) is None


def is_valid_fact(
    entity_name: str | None,
    fact: str | None,
    *,
    manual: bool = False,
) -> bool:
    """True iff *(entity_name, fact)* passes both entity and fact junk filters."""
    return classify_fact(entity_name, fact, manual=manual) is None


def _default_quarantine_path() -> Path:
    return get_config_dir() / "memory-quarantine.log"


def _default_junk_archive_path() -> Path:
    return get_config_dir() / "memory-quarantine-archive.jsonl"


def _append_owner_only_line(target: Path, line: str) -> None:
    """Append *line* to *target*, creating/tightening the file as owner-only (0600)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _atomic_rewrite_owner_only(target: Path, lines: list[str]) -> None:
    """Atomically replace *target* with *lines* under mode 0600."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target))
        os.chmod(str(target), 0o600)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def archive_dropped_fact(
    fact: dict[str, Any],
    reason: str,
    *,
    context: str = "",
    source_event_ids: list[str] | None = None,
    path: Path | None = None,
) -> None:
    """Append a full lossless JSON record for a fact dropped by the junk filter.

    Junk-filtered facts are archived rather than discarded so an operator can
    audit false positives and recover any entry. Secrets are redacted before
    writing and the file is owner-only (0600). Best-effort: I/O failures are
    logged loudly and never raise.
    """
    from prometheus.security.log_redaction import redact_secrets

    target = path or _default_junk_archive_path()
    try:
        raw_fact = fact.get("fact")
        raw_entity = fact.get("entity_name")
        raw_rel = fact.get("relationship")
        record = {
            "archived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reason": reason,
            "context": context,
            "entity_type": fact.get("entity_type"),
            "entity_name": redact_secrets(raw_entity) if isinstance(raw_entity, str) else raw_entity,
            "relationship": redact_secrets(raw_rel) if isinstance(raw_rel, str) else raw_rel,
            "fact": redact_secrets(raw_fact) if isinstance(raw_fact, str) else raw_fact,
            "confidence": fact.get("confidence"),
            "tags": fact.get("tags", []),
            "source_event_ids": list(source_event_ids or fact.get("source_event_ids") or []),
        }
        _append_owner_only_line(target, json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        log.warning("Could not write junk fact archive at %s", target, exc_info=True)


def purge_archived_junk_facts(
    purged_message_ids: Iterable[str],
    *,
    archive_path: Path | None = None,
    log_path: Path | None = None,
) -> int:
    """Remove archived junk records whose ``source_event_ids`` overlap *purged_message_ids*.

    Rewrites ``memory-quarantine-archive.jsonl`` atomically (mode 0600) so a
    purged chat leaves zero trace of rejected facts on disk. Also removes any
    corresponding extractor lines (same reason, entity, and timestamp window)
    from ``memory-quarantine.log`` atomically (mode 0600). Returns the number
    of archive records removed.
    """
    purged_set = {str(mid) for mid in purged_message_ids if mid}
    if not purged_set:
        return 0

    target = archive_path or _default_junk_archive_path()
    if not target.exists():
        return 0

    kept_lines: list[str] = []
    removed_meta: list[tuple[float | None, str, str]] = []
    removed = 0
    for raw_line in target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except ValueError:
            kept_lines.append(raw_line)
            continue
        sources = rec.get("source_event_ids") if isinstance(rec, dict) else None
        if isinstance(sources, list) and any(str(s) in purged_set for s in sources):
            removed += 1
            arch_ts: float | None = None
            raw_ts = rec.get("archived_at")
            if isinstance(raw_ts, str):
                try:
                    arch_ts = datetime.fromisoformat(raw_ts).timestamp()
                except ValueError:
                    arch_ts = None
            removed_meta.append(
                (arch_ts, str(rec.get("reason") or ""), repr(str(rec.get("entity_name") or "")))
            )
            continue
        kept_lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

    if removed == 0:
        return 0

    _atomic_rewrite_owner_only(target, kept_lines)

    # Also scrub matching extractor entries from the sibling quarantine log so
    # rejected entity names (e.g. file paths) from a purged chat leave no trace.
    qlog = log_path or target.with_name("memory-quarantine.log")
    if qlog.exists() and removed_meta:
        log_kept: list[str] = []
        log_changed = False
        for raw_line in qlog.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True):
            parts = raw_line.rstrip("\r\n").split("\t")
            matched = False
            if len(parts) >= 4 and parts[3] == "extractor":
                log_ts: float | None = None
                try:
                    log_ts = datetime.fromisoformat(parts[0]).timestamp()
                except ValueError:
                    log_ts = None
                for arch_ts, reason, entity_repr in removed_meta:
                    if parts[1] == reason and parts[2] == entity_repr:
                        if arch_ts is None or log_ts is None or abs(log_ts - arch_ts) <= 2.0:
                            matched = True
                            break
            if matched:
                log_changed = True
            else:
                log_kept.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")
        if log_changed:
            _atomic_rewrite_owner_only(qlog, log_kept)

    return removed


def count_archived_junk_facts(path: Path | None = None) -> int:
    """Return the number of archived dropped-fact records in the JSONL archive."""
    target = path or _default_junk_archive_path()
    if not target.exists():
        return 0
    try:
        with target.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        log.warning("Could not read junk fact archive at %s", target, exc_info=True)
        return 0


def quarantine(
    name: str,
    reason: str,
    *,
    context: str = "",
    path: Path | None = None,
) -> None:
    """Append a rejected entity candidate to the inspectable quarantine log.

    Tab-separated: ``<iso-utc>\\t<reason>\\t<name>\\t<context>`` (owner-only
    0600; full fact text lives exclusively in ``memory-quarantine-archive.jsonl``
    so chat purges can remove it cleanly). Failure to write is logged loudly
    but never raises — quarantining must not break the extraction pass.
    """
    target = path or _default_quarantine_path()
    try:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        line = f"{ts}\t{reason}\t{name!r}"
        if context:
            line += f"\t{context}"
        _append_owner_only_line(target, line + "\n")
    except OSError:
        log.warning("Could not write entity quarantine log at %s", target, exc_info=True)
