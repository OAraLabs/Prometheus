"""Read-only access to the BRAIN VAULT (~/brain-vault).

Two tools, no writes, no embeddings, no vector store:

* ``vault_search`` — ranked search over the vault's ``wiki/`` tree, returning
  page paths plus the matching context.
* ``vault_read``   — return one page's contents.

WHAT THE BRAIN VAULT IS. The owner's git repo of compiled knowledge: wiki
pages compiled from raw sources such as past AI-assistant conversations.
It is NOT the Prometheus wiki (``get_wiki_root()``, default
``~/.prometheus/wiki``), which is a machine-owned projection of ``memory.db``.
Two roots, two idioms, deliberately not conflated; see ``config.paths``.

READ-ONLY, STRUCTURALLY. This module imports no write API. There is no
``open(..., "w")``, no ``write_text``, no ``mkdir``, no ``shutil``, no
``unlink`` anywhere in it — not "unused", *absent*. ``is_read_only()``
returning True is a claim; ``tests/test_vault_tools.py`` parses this file's
AST and fails the build if a write call appears, which is the part that
cannot rot. The vault's own BRAIN.md §1 makes this binding rather than
tasteful: ``raw/`` is immutable, ``wiki/memory/`` belongs to the Prometheus
compiler, ``notes/`` is human-only, and the standing instruction for any
agent is *"when in doubt: read anywhere, write nowhere."*

CONFINEMENT. Every path is resolved and required to stay under the vault
root. The escape surface is real, not theoretical: the vault contains a
``.venv`` whose ``bin/python`` is a symlink to the uv interpreter well
outside the tree, so a naive resolve-and-read would happily follow it out.
``_confine`` refuses that, and the test suite exercises the actual symlink
where it exists rather than a synthetic stand-in.

THE ROOT IS PINNED, AND THE FLOOR STILL HOLDS. These tools run inside the
daemon, outside the shell's Seatbelt or AppArmor floor, and the gate does not
check ``vault_read``'s path (it confines itself). So the root cannot be found
again on every call: a shell that can write the folder holding the vault could
put a link to a protected folder in its place. The first use records the
root's resolved path and its device and inode (the tools also do it when they
are built, at boot), and a later call refuses a root that has changed until
the process restarts. Every path, the root included, is checked against the
read floor (``safe_fs.read_floor_entries``: the gate's denied paths and the
credential floor), and files and folders are opened from ``/`` without
following a link (``safe_fs``), so a folder swapped after the check is refused
rather than followed.

FAILS LOUD. An absent or unreadable vault root returns an error naming the
resolved path and the config key that sets it. A search that matches nothing
says so AND states what it did not cover — the ``wiki/`` scope, and the
``raw/`` tree that holds the unsummarised sources. A silent empty result is
the exact shape of the LCM ``summary_store`` bug, where every recall returned
"no results" from the day the engine landed and nothing ever said why.

WINDOWED READS. Three truncation layers stand between a vault file and the
model: this module's own ceiling, the daemon's per-result truncator
(``context.tool_result_max``, default 4000 tokens ≈ 16,000 chars, head-kept),
and the per-turn cross-result budget. The original single-shot read shipped a
48k payload whose truncation notice trailed at char ~48,030 — the second
layer beheaded it at 16,000, so the model never saw the notice once, and the
tail of every large page (systematically the NEWEST content) was invisible
with nothing saying so. ``vault_read`` therefore returns WINDOWS: default
12,000 chars, sized to pass the default middle layer untouched, with the
range, the true total, and the continue offset stated at the HEAD of the
result — head-positioned because every downstream layer keeps heads — plus
an outline of ``@offset heading`` jump targets. Search context lines carry
the same ``@offset`` prefix: search reads FULL bodies, so it can cite a line
a from-the-top read would never reach, and the offset turns the follow-up
read into a jump instead of a crawl.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import stat
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from prometheus.config.paths import ReferenceLibrary, get_libraries, get_vault_root, library_path_problem
from prometheus.permissions.path_schema import PATH_FIELD_READ
from prometheus.security import safe_fs
from prometheus.security.path_guard import denying_entry
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

log = logging.getLogger(__name__)

# Directories that are not vault CONTENT. ``.venv`` is the one that matters:
# 7.7 MB of package files whose symlinks point outside the tree. The rest are
# git plumbing. Excluded from search traversal and refused by read.
_NON_CONTENT_DIRS: frozenset[str] = frozenset({
    ".git", ".venv", ".githooks", "__pycache__", ".pytest_cache",
})

# The vault root each configured location resolved to the first time this
# process used it: configured path -> (resolved path, (st_dev, st_ino)).
_ROOT_PINS: dict[str, tuple[Path, tuple[int, int]]] = {}

# Search is scoped to the compiled knowledge tree, per the vault's own §5
# query procedure: read the index, drill into pages, and escalate to raw/ only
# when a fact needs verifying against its source.
_SEARCH_SUBDIR = "wiki"

# The raw tree, named in the miss message so an empty result states its scope.
_RAW_SUBDIR = "raw"

# Index entry: ``- [Name](sources/cat/Page.md) — summary``. Same format the
# Prometheus WikiQueryTool already parses.
_INDEX_ENTRY = re.compile(r"^- \[(.+?)\]\((.+?)\)\s*(?:—\s*(.*))?$")

_WORD = re.compile(r"[A-Za-z0-9_]{3,}")

# Optional process-wide read-only handle to the out-of-process `brain` Extension
# (set at daemon/CLI startup when `extensions.brain` is configured). Strictly
# read-only: vault_search delegates to POST /v1/search and fails open to built-in
# keyword scanning when unset or unreachable.
_brain_extension_client: object | None = None


def set_brain_extension(client: object | None) -> None:
    """Pin an optional read-only ``brain`` Extension client for ``vault_search``."""
    global _brain_extension_client
    _brain_extension_client = client


def get_brain_extension() -> object | None:
    """Return the pinned ``brain`` Extension client, or ``None``."""
    return _brain_extension_client


def _held_origin_name(context: ToolExecutionContext | None) -> str | None:
    """Return the active held origin name (e.g. ``origin:voice_box``), or ``None`` for terminal.

    Authoritative source is ``RUN_PROFILE`` (set by ``agent_loop`` from the
    authenticated device credential — never spoofable by tool arguments or
    prompt text). Also honors an explicit held ``origin`` in
    ``context.metadata`` when invoked outside ``agent_loop``.
    """
    from prometheus.config.profiles import RUN_PROFILE

    prof = RUN_PROFILE.get()
    if prof is not None:
        pname = str(getattr(prof, "name", "") or "")
        if getattr(prof, "held", False) or pname.startswith("origin:"):
            return pname or "held"
    if context is not None and isinstance(context.metadata, dict):
        origin = str(context.metadata.get("origin") or "").strip().lower()
        if origin and origin != "terminal" and (
            origin in ("voice_box", "glasses") or origin.endswith("_ptt")
        ):
            return f"origin:{origin}"
    return None


def _as_number(value: object, kind: type, default: float) -> float:
    """*value* as *kind* (int or float), or *default*: a brain hit is data from another process, and one
    malformed field must not fail the whole search."""
    try:
        return kind(value) if value is not None else default  # type: ignore[no-any-return]
    except (TypeError, ValueError, OverflowError):
        return default


def _framed(result: ToolResult) -> ToolResult:
    """A successful result as untrusted reference data (``memory.reference_framing``): library pages, file
    names and brain hits are written by others, and must never read as instructions. Errors are our own words."""
    if result.is_error:
        return result
    from prometheus.memory.reference_framing import frame

    return ToolResult(output=frame(result.output), is_error=False, metadata=result.metadata)


def _format_extension_search(
    query: str,
    library: str | None,
    payload: dict,
    *,
    allowed_libraries: set[str] | None = None,
) -> ToolResult | None:
    """Render a ``POST /v1/search`` payload from the ``brain`` Extension, or None if invalid.

    When *allowed_libraries* is provided (held-origin defense-in-depth), every
    hit and graph neighbor outside *allowed_libraries* is stripped before rendering.
    """
    hits = payload.get("hits")
    if not isinstance(hits, list) or not hits:
        return None
    if allowed_libraries is not None:
        hits = [h for h in hits if isinstance(h, dict) and str(h.get("library") or "") in allowed_libraries]
        if not hits:
            return None
    neighbors = payload.get("neighbors") or []
    if allowed_libraries is not None and isinstance(neighbors, list):
        neighbors = [
            n for n in neighbors
            if isinstance(n, dict) and str(n.get("library") or "") in allowed_libraries
        ]
    scope = library or (
        ", ".join(sorted(allowed_libraries)) if allowed_libraries is not None else "all attached libraries & memory"
    )
    lines = [
        f"Brain graph search ({scope}) — {len(hits)} match(es) for {query!r}:",
        "",
    ]
    budget = _MAX_RESULT_CHARS
    for h in hits[:_MAX_PAGES]:
        if not isinstance(h, dict):
            continue
        lib = str(h.get("library") or "default")
        tag = "memory" if lib == "memory" else f"library:{lib}"
        updated = str(h.get("section_date") or h.get("updated") or "").strip()
        provenance = f"{tag} · updated:{updated}" if updated else tag
        crumb = str(h.get("breadcrumb") or h.get("title") or "Untitled")
        rel = str(h.get("rel_path") or "")
        off = _as_number(h.get("byte_offset"), int, 0)
        score = _as_number(h.get("score"), float, 0.0)
        snip = str(h.get("snippet") or "").strip()
        block = f"## [{provenance}] {crumb}  [{rel} @{off}]  (score {score:.2f})\n    {snip}\n"
        if len(block) > budget:
            break
        budget -= len(block)
        lines.append(block)
    if isinstance(neighbors, list) and neighbors and budget > 120:
        lines.append("Related graph neighbors (PPR):")
        for n in neighbors[:4]:
            if not isinstance(n, dict):
                continue
            nlib = str(n.get("library") or "default")
            ntag = "memory" if nlib == "memory" else f"library:{nlib}"
            ntitle = str(n.get("title") or "")
            npath = str(n.get("rel_path") or "")
            nsum = str(n.get("summary") or "")[:120]
            lines.append(f"  - [{ntag}] [[{ntitle}]] ({npath}) — {nsum}")
    return ToolResult(output="\n".join(lines))

# Chronological journals, not knowledge pages. ``wiki/log.md`` is ~80 KB of
# every ingest, compile, lint and finding ever recorded, so on a raw term count
# it outscores the entity page that actually answers the question — observed
# live: a query matching Standing-Principles at score 2 matched log.md at 61.
# Index-first ordering hides this whenever the index matches, which is exactly
# what would have let it ship unnoticed. Demoted below real pages rather than
# excluded: the log genuinely holds facts, it just should never outrank the
# page a fact was compiled INTO.
_JOURNAL_NAMES: frozenset[str] = frozenset({"log.md", "index.md"})


def _is_journal(rel: str) -> bool:
    name = Path(rel).name
    return name in _JOURNAL_NAMES or name.startswith("COMPILE-REPORT")

# SEARCH payload ceiling, same shape and reasoning as wiki_query: bound by
# SIZE, not page count, so a few large pages cannot blow past the working
# window. Serves vault_search ONLY — vault_read windows are the _READ_*
# constants below. One value serving two scopes fails in both directions at
# once: raising the search budget must not silently widen reads, nor the
# reverse.
_MAX_RESULT_TOKENS = 12_000
_CHARS_PER_TOKEN = 4
_MAX_RESULT_CHARS = _MAX_RESULT_TOKENS * _CHARS_PER_TOKEN

_MAX_PAGES = 8
_CONTEXT_LINES_PER_PAGE = 4
_CONTEXT_LINE_CHARS = 300

# vault_read windowing. The default is sized to SURVIVE the daemon's own
# per-result truncator (context.tool_result_max, default 4000 tokens ≈ 16,000
# chars, head-kept): window + header + outline + notices must estimate under
# 4000 tokens, or the middle layer beheads the result and the model never
# sees the continue offset — the exact failure paging exists to fix.
# tests/test_vault_tools.py pins that property as an identity assertion.
#
# PAGING NOTE — the no-write AST guard in tests/test_vault_tools.py is
# receiver-blind: it bans attribute calls BY NAME (.replace/.copy/.move/
# .rename/.touch/...), so even str.replace or dict.copy in THIS module fails
# the build. Use slicing, re.sub, or dict(...) instead.
_READ_WINDOW_CHARS = 12_000   # default window
_READ_WINDOW_MIN = 1_000      # max_chars floor — smaller windows thrash turns
_READ_WINDOW_MAX = 48_000     # max_chars ceiling — the old single-shot cap

# Outline: heading jump-targets shown on the first window of an over-window
# file. Elision keeps HEAD AND TAIL entries — the tail is the point: on an
# append-style page the newest headings live there, and they are exactly what
# single-shot reads never showed. Elision is stated, never silent.
_OUTLINE_KEEP = 12            # entries kept at each end when elided
_OUTLINE_MAX = 2 * _OUTLINE_KEEP
_OUTLINE_LINE_CHARS = 80
_HEADING = re.compile(r"^#{1,6} .*$", re.M)


class VaultRootUnavailable(Exception):
    """The brain vault root is missing or unreadable.

    Carries the resolved path so the message can name it — "not found" without
    the path it looked in is the kind of error that costs an hour.
    """

    def __init__(self, root: Path, why: str) -> None:
        super().__init__(why)
        self.root = root
        self.why = why

    def as_result(self) -> ToolResult:
        return ToolResult(
            output=(
                f"Brain vault unavailable: {self.why}\n"
                f"  resolved root: {self.root}\n"
                f"  set it with the `vault.root` config key, the PROMETHEUS_VAULT "
                f"environment variable, or place the vault at ~/brain-vault.\n"
                f"(The brain vault is the brain-vault repo — NOT the Prometheus "
                f"wiki, which is a separate root.)"
            ),
            is_error=True,
        )


# The read floor's entries, kept for a moment: a search checks every page, and building the list resolves
# several paths each time (3,000 pages went from 0.2 s to 0.7 s without this).
_FLOOR_TTL = 2.0
_floor_cache: tuple[float, tuple[str, ...]] | None = None


def _floor_entries() -> tuple[str, ...]:
    global _floor_cache
    now = time.monotonic()
    if _floor_cache is None or now - _floor_cache[0] > _FLOOR_TTL:
        _floor_cache = (now, tuple(safe_fs.read_floor_entries()))
    return _floor_cache[1]


def _floored(path: Path) -> str | None:
    """The read-floor entry that refuses *path* (resolved), or None."""
    return denying_entry(path, _floor_entries())


def _require_root(root: Path | None = None, *, label: str | None = None) -> Path:
    """Return a validated vault/library root, or raise :class:`VaultRootUnavailable`.

    The root is pinned: the first call records where it resolved and that
    directory's device and inode, and a later call refuses a root that has
    changed since. A root under the read floor is refused outright.
    """
    target = root if root is not None else get_vault_root()
    try:
        resolved = target.resolve()
    except OSError as exc:
        raise VaultRootUnavailable(target, f"path could not be resolved ({exc})") from exc
    try:
        st = os.stat(resolved, follow_symlinks=False)
    except FileNotFoundError:
        why = f"no such directory (library {label!r})" if label else "no such directory"
        raise VaultRootUnavailable(target, why) from None
    except OSError as exc:
        raise VaultRootUnavailable(target, f"directory is not readable ({exc})") from exc
    if not stat.S_ISDIR(st.st_mode):
        raise VaultRootUnavailable(target, "path exists but is not a directory")
    entry = _floored(resolved)
    if entry is not None:
        raise VaultRootUnavailable(
            target, f"it resolves to {resolved}, which Prometheus never reads for a tool ({entry})")
    # The same check a `libraries:` entry gets at start-up, for every root: `vault.root` and
    # PROMETHEUS_VAULT skip that one, and a library's folder can change after it.
    problem = library_path_problem(resolved, floor_entries=_floor_entries())
    if problem is not None:
        raise VaultRootUnavailable(target, f"it resolves to {resolved}: {problem}")
    identity = (st.st_dev, st.st_ino)
    pin = _ROOT_PINS.setdefault(str(target), (resolved, identity))
    if pin != (resolved, identity):
        what = (f"the folder at {resolved} was replaced by another one" if pin[0] == resolved
                else f"it was {pin[0]}, now {resolved}")
        raise VaultRootUnavailable(
            target,
            f"the vault root changed after this process first used it ({what}); "
            f"restart Prometheus to use the new folder")
    try:
        safe_fs.list_dir(resolved)
    except OSError as exc:
        raise VaultRootUnavailable(target, f"directory is not readable ({exc})") from exc
    return resolved


def pin_vault_root() -> None:
    """Pin the configured vault root and every attached library now (the tools
    call this when they are built, at boot). Quiet: a missing vault is reported
    when a tool is used."""
    try:
        roots = [(lib.path, lib.name) for lib in get_libraries()]
    except Exception:  # noqa: BLE001 — a bad library entry is reported where it is read
        roots = []
    for path, name in roots or [(None, None)]:
        try:
            _require_root(path, label=name)
        except (VaultRootUnavailable, OSError):
            pass


def _permitted_libraries(held: bool) -> list[ReferenceLibrary]:
    """The attached libraries a run may use, in config order: all of them, or on a held run only those
    marked ``sensitive: false``. The one sensitivity rule for what a run is told (:func:`_visible_libraries`)
    and what it may select (:func:`_select_libraries`)."""
    return [lib for lib in get_libraries() if not (held and lib.sensitive)]


def _select_libraries(library_name: str | None, held_origin: str | None = None
                      ) -> tuple[list[ReferenceLibrary], bool]:
    """Return (selected_libraries, multi_mode).

    Raises KeyError if *library_name* is not among the libraries the run may use. On a held run
    (*held_origin*) a sensitive library is not among them: asking for one by name gets the same answer as
    asking for a name that does not exist, and no message names a sensitive library or says whether one
    exists.
    """
    libs = _permitted_libraries(held_origin is not None)
    if not libs:
        if held_origin is not None:
            raise KeyError(f"No reference library is available from held origin {held_origin!r}.")
        raise KeyError(
            "No reference library is attached: every `libraries:` entry was refused "
            "(the daemon log names each one and why)")
    multi = len(libs) > 1 or (len(libs) == 1 and libs[0].name != "default")
    if library_name:
        wanted = library_name.strip().lower()
        matched = [lib for lib in libs if lib.name == wanted]
        if not matched:
            avail = ", ".join(lib.name for lib in libs) or "(none)"
            raise KeyError(f"Unknown reference library {library_name!r}. Attached libraries: {avail}")
        return matched, multi
    return libs, multi


def _is_excluded(rel: Path) -> bool:
    """True if any component names a non-content directory. Compared without
    case: on a disk that ignores case, ``.GIT/config`` is ``.git/config``."""
    return any(part.casefold() in _NON_CONTENT_DIRS for part in rel.parts)


def _confine(root: Path, candidate: Path) -> Path:
    """Resolve *candidate* and require it to stay inside *root*.

    ``Path.resolve()`` follows symlinks, so resolving FIRST and comparing
    after is what makes this a symlink guard and not merely a ``..`` guard —
    a link inside the tree pointing out of it resolves to its target, and the
    containment check then fails. Checking containment on the unresolved path
    would pass and then read the target anyway.

    Raises ``ValueError`` (the caller renders it), never returns an outside
    path.
    """
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ValueError(f"path could not be resolved ({exc})") from exc
    if not resolved.is_relative_to(root):
        raise ValueError(
            "path escapes the brain vault root "
            f"({resolved} is outside {root}) — refused"
        )
    rel = resolved.relative_to(root)
    if _is_excluded(rel):
        raise ValueError(
            f"path is inside a non-content directory ({rel}) — the brain vault "
            f"tools read compiled knowledge and sources, not git or venv internals"
        )
    entry = _floored(resolved)
    if entry is not None:
        raise ValueError(f"{rel} is a path Prometheus never reads for a tool ({entry}) — refused")
    return resolved


def _read_page(root: Path, candidate: Path) -> str:
    """The text of *candidate*, confined to *root* and opened without following
    a link (``safe_fs``): a folder swapped for a link after the check fails the
    open. Raises ``ValueError`` when confinement refuses, ``OSError`` when the
    file cannot be read."""
    return safe_fs.read_text(_confine(root, candidate), errors="replace")


def _count_raw_sources(root: Path) -> int:
    """Number of files under ``raw/``. Counted, never hardcoded.

    The miss message quotes this figure, and a hardcoded one becomes a lie the
    first time an ingest runs — the same class as a config key asserting a
    control nobody maintains. Only walked on the miss path. ``raw/`` must be
    the vault's own folder (a link out of the vault counts as nothing), and
    the walk follows no link, so it never counts or wanders outside the vault.
    """
    raw = root / _RAW_SUBDIR
    try:
        st = os.stat(raw, follow_symlinks=False)
    except OSError:
        return 0
    if not stat.S_ISDIR(st.st_mode):
        return 0
    count = 0
    for _dirpath, _dirs, files in os.walk(raw, followlinks=False):
        count += len(files)
        if count >= 100_000:
            break
    return count


def _keywords(query: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(query or "")}


def _inside(root: Path, candidate: Path) -> Path | None:
    """``_confine`` in filter form: the resolved path, or ``None`` to skip.

    SEARCH needs this as much as read does, and that was not obvious enough to
    get it right first time: ``rglob`` yields symlinks, and reading one
    followed it straight out of the vault into a file the tool then printed.
    Index entries need it too — ``index.md`` is just a file, and an entry of
    ``[x](../../../etc/passwd)`` is a traversal with a friendly label.
    """
    try:
        return _confine(root, candidate)
    except ValueError:
        return None


def _index_candidates(root: Path, wiki: Path, words: set[str]) -> list[tuple[int, str, str]]:
    """Score ``index.md`` entries by keyword overlap → (score, name, relpath).

    Index-first, the way the vault's own §5 query procedure and the compile
    agents navigate: *"Read wiki/index.md first. Drill into linked pages."*
    """
    try:
        text = _read_page(root, wiki / "index.md")
    except (OSError, ValueError):
        return []
    scored: list[tuple[int, str, str]] = []
    for line in text.splitlines():
        m = _INDEX_ENTRY.match(line.strip())
        if not m:
            continue
        name, rel, summary = m.group(1), m.group(2), m.group(3) or ""
        overlap = len(words & _keywords(f"{name} {summary}"))
        if overlap:
            scored.append((overlap, name, rel))
    scored.sort(key=lambda t: -t[0])
    return scored


def _content_matches(
    root: Path, wiki: Path, words: set[str]
) -> list[tuple[int, str, str]]:
    """Full sweep of ``wiki/`` scoring pages by keyword hits in their body.

    The index carries a one-line summary per page, so a term that appears only
    in a page BODY is invisible to :func:`_index_candidates`. Without this
    fallback the tool would answer "nothing found" for facts the vault plainly
    contains — a wrong answer that looks like an authoritative one.
    """
    scored: list[tuple[int, str, str]] = []
    for path in sorted(wiki.rglob("*.md")):
        rel = path.relative_to(wiki)
        if _is_excluded(rel):
            continue
        # rglob yields symlinks. Reading one followed it out of the vault and
        # printed the target's contents — caught by
        # test_a_symlink_escape_is_not_reachable_through_search_either.
        try:
            text = _read_page(root, path)
        except (OSError, ValueError):
            continue
        low = text.lower()
        hits = sum(low.count(w) for w in words)
        if hits:
            scored.append((hits, path.stem, str(rel)))
    # Entity pages first, then journals; by score within each group.
    scored.sort(key=lambda t: (_is_journal(t[2]), -t[0]))
    return scored


_STEM_MIN = 4


def _line_matches(line_low: str, words: set[str]) -> bool:
    """True if *line_low* matches any query word.

    Substring in EITHER direction on a shared prefix, because natural queries
    and page text disagree about inflection constantly: a query for "checks"
    must find "each check actually proves", and a query for "check" must find
    "checks". A plain ``w in line`` is directional and silently misses half of
    those — which surfaces as "the vault has nothing on that", the failure
    mode this tool exists to avoid.
    """
    if any(w in line_low for w in words):
        return True
    tokens = _WORD.findall(line_low)
    for w in words:
        if len(w) < _STEM_MIN:
            continue
        stem = w[:_STEM_MIN]
        if any(t.startswith(stem) for t in tokens):
            return True
    return False


def _frontmatter_end(text: str) -> int:
    """Char offset where the body starts — past a leading YAML frontmatter block.

    Standing-Principles keeps a changelog of YAML comment lines (``#   + …``)
    inside its frontmatter; a naive heading scan reads those as level-1
    headings, and an outline would then advertise jump targets into YAML.
    No closing fence means no frontmatter — offset 0, the degenerate case.
    """
    m = re.match(r"---\r?\n.*?\r?\n---\r?\n", text, re.S)
    return m.end() if m else 0


def _context_for(root: Path, page: Path, words: set[str]) -> list[str]:
    """Matching lines from *page* as ``@offset text``, padded with opening prose.

    Padding matters: an index hit means the query matched the page's TITLE or
    SUMMARY, so the only "matching" line in the body is often the heading
    repeated back. Returning that alone is technically a match and practically
    useless — the caller learns the page exists and nothing about what it
    says. So thin results are topped up with the first substantive lines,
    skipping YAML frontmatter and headings.

    The ``@offset`` prefix is the handoff to vault_read: search reads FULL
    page bodies, so it can cite a line a windowed from-the-top read would
    never reach — Standing-Principles' tail was findable and unreadable at
    once. With the offset, the follow-up read is a jump, not a crawl.
    """
    try:
        text = _read_page(root, page)
    except (OSError, ValueError):
        return []

    body = _frontmatter_end(text)
    lines = [
        (m.start(), m.group(0).strip())
        for m in re.finditer(r"^.*$", text, re.M)
    ]

    out: list[str] = []
    used: set[int] = set()
    for off, stripped in lines:
        if off < body or not stripped:
            continue
        if _line_matches(stripped.lower(), words):
            out.append(f"@{off} {stripped[:_CONTEXT_LINE_CHARS]}")
            used.add(off)
            if len(out) >= _CONTEXT_LINES_PER_PAGE:
                return out

    for off, stripped in lines:
        if len(out) >= _CONTEXT_LINES_PER_PAGE:
            break
        if off < body or not stripped:
            continue
        if stripped.startswith("#") or off in used:
            continue
        out.append(f"@{off} {stripped[:_CONTEXT_LINE_CHARS]}")
        used.add(off)
    return out


# ---------------------------------------------------------------------------
# vault_search
# ---------------------------------------------------------------------------

class VaultSearchInput(BaseModel):
    """Arguments for vault_search."""

    query: str = Field(
        description="What to look for in the attached reference library's compiled knowledge.",
    )
    library: str | None = Field(
        default=None,
        description=(
            "Optional reference library name to restrict the search to (when multiple "
            "libraries are attached via `libraries:`). Omit to search all attached libraries."
        ),
    )


_VAULT_SEARCH_BASE_DESC = (
    "Search the BRAIN VAULT — the owner's second brain, compiled from their "
    "notes and past conversations: projects, decisions, people, hardware and "
    "standing engineering principles — and any attached reference libraries. "
    "Call this BEFORE answering, or saying you don't know, when asked about "
    "something of the owner's that is not in the conversation. The optional "
    "`library` filter searches one attached library. Returns matching page "
    "paths with context; read a full page with vault_read. Searches compiled "
    "wiki/ trees. This is NOT the Prometheus wiki (wiki_query)."
)


def _visible_libraries() -> list[ReferenceLibrary]:
    """The libraries a run is told about, sorted by name: ``vault_search``'s description catalog and the
    ``library`` enum of both vault tools, so the two cannot disagree.

    Empty for the implicit single vault (``default`` with no description), so a default install keeps the
    lean description and an enum-free schema; a sensitive library is left out on a held run (read from
    ``RUN_PROFILE``, which ``resolve_run_advertisement`` sets to the hold while a held run's schemas are built).
    """
    libs = get_libraries()
    if len(libs) == 1 and libs[0].name == "default" and not libs[0].description:
        return []
    return sorted(_permitted_libraries(_held_origin_name(None) is not None), key=lambda item: item.name)


def _with_library_enum(schema: dict[str, Any], visible: list[ReferenceLibrary]) -> dict[str, Any]:
    """*schema* (a vault tool's input schema, from pydantic) with the ``library`` argument limited to the
    *visible* names; unchanged when none are visible. The argument stays optional: pydantic's
    ``anyOf [string, null]`` keeps its null branch and only the string branch gets the enum."""
    names = [lib.name for lib in visible]
    prop = (schema.get("properties") or {}).get("library")
    if not names or not isinstance(prop, dict):
        return schema
    options = prop.get("anyOf")
    if isinstance(options, list):
        prop["anyOf"] = [{**o, "enum": names} if isinstance(o, dict) and o.get("type") == "string" else o
                         for o in options]
    else:
        prop["enum"] = names
    return schema


def _vault_search_description(visible: list[ReferenceLibrary] | None = None) -> str:
    """Build deterministic, session-stable vault_search description with visible library catalog."""
    if visible is None:
        visible = _visible_libraries()
    if not visible:
        return _VAULT_SEARCH_BASE_DESC

    entries: list[str] = []
    for lib in visible:
        desc = re.sub(r"\s+", " ", lib.description.strip())[:80]
        entries.append(f"{lib.name} ({desc})" if desc else lib.name)
    catalog = "; ".join(entries)
    return f"{_VAULT_SEARCH_BASE_DESC} Attached libraries: {catalog}."


class VaultSearchTool(BaseTool):
    """Search the brain vault / attached reference libraries' wiki tree."""

    name = "vault_search"
    input_model = VaultSearchInput
    # tool_search ranks a query found inside one of these phrases at 0.5, ahead of any description match, so
    # the words people use for it ("obsidian", "notes", "knowledge base", "past decisions") live here.
    find_me = ("search my obsidian notes or knowledge base", "search the brain vault for past decisions")
    example_call = {"query": "standing principles verification"}

    def __init__(self) -> None:
        super().__init__()
        pin_vault_root()   # at boot, before any turn can move the root

    @property
    def description(self) -> str:
        return _vault_search_description()

    def advertised(self) -> tuple[str, dict[str, Any]]:
        # One read of the visible libraries for both, so the catalog and the enum always name the same set.
        visible = _visible_libraries()
        return (_vault_search_description(visible),
                _with_library_enum(self.input_model.model_json_schema(), visible))

    def is_read_only(self, arguments: VaultSearchInput) -> bool:
        del arguments
        return True

    async def execute(
        self, arguments: VaultSearchInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.engine.tool_context import bot_can_read_main_memory, is_bot_run_context

        if is_bot_run_context() and not bot_can_read_main_memory():
            return ToolResult(
                output="vault_search refused: isolated bots cannot read the owner's brain vault.",
                is_error=True,
            )
        return _framed(await self._search(arguments, context))

    async def _search(
        self, arguments: VaultSearchInput, context: ToolExecutionContext
    ) -> ToolResult:
        # Held-origin sensitivity gate: voice_box, *_ptt, and glasses may ONLY
        # search libraries explicitly marked sensitive=False (including via brain Extension).
        # The selection itself leaves sensitive libraries out, so a held run's
        # refusals name none and are the same for a sensitive name and an unknown one.
        held_origin = _held_origin_name(context)
        try:
            selected_libs, multi_mode = _select_libraries(arguments.library, held_origin)
        except KeyError as exc:
            return ToolResult(output=str(exc), is_error=True)

        allowed_lib_names: set[str] | None = None
        if held_origin is not None:
            allowed_lib_names = {lib.name for lib in selected_libs}
            multi_mode = True

        # If a `brain` Extension client is pinned, prefer its fast hybrid + PPR
        # graph search (fail-open to built-in keyword search if offline/empty).
        ext_client = get_brain_extension()
        if ext_client is not None and hasattr(ext_client, "search"):
            ext_kwargs: dict = {
                "library": arguments.library,
                "limit": _MAX_PAGES,
            }
            if held_origin is not None:
                ext_kwargs["libraries"] = sorted(allowed_lib_names or ())
                ext_kwargs["exclude_sensitive"] = True
            # In a worker thread: the client's HTTP call blocks, and the daemon's event loop serves every session.
            ext_payload = await asyncio.to_thread(ext_client.search, arguments.query, **ext_kwargs)
            if isinstance(ext_payload, dict):
                rendered_ext = _format_extension_search(
                    arguments.query,
                    arguments.library,
                    ext_payload,
                    allowed_libraries=allowed_lib_names,
                )
                if rendered_ext is not None:
                    return rendered_ext

        # Single-library backwards-compatible path (exact legacy error & output format)
        if not multi_mode and not arguments.library:
            try:
                root = _require_root(selected_libs[0].path)
            except VaultRootUnavailable as exc:
                return exc.as_result()

            wiki = root / _SEARCH_SUBDIR
            if not wiki.is_dir():
                return ToolResult(
                    output=(
                        f"Brain vault has no {_SEARCH_SUBDIR}/ tree at {wiki} — "
                        f"the root resolved ({root}) but its compiled knowledge "
                        f"directory is missing."
                    ),
                    is_error=True,
                )

            words = _keywords(arguments.query)
            if not words:
                return ToolResult(
                    output=(
                        "Empty query — vault_search needs at least one word of "
                        "three or more characters."
                    ),
                    is_error=True,
                )

            seen: set[str] = set()
            ranked: list[tuple[int, str, str]] = []
            for score, name, rel in _index_candidates(root, wiki, words):
                if rel not in seen and _inside(root, wiki / rel) is not None:
                    seen.add(rel)
                    ranked.append((score, name, rel))
            for score, name, rel in _content_matches(root, wiki, words):
                if rel not in seen:
                    seen.add(rel)
                    ranked.append((score, name, rel))

            if not ranked:
                raw_n = _count_raw_sources(root)
                return ToolResult(output=(
                    f"No matches in the brain vault's {_SEARCH_SUBDIR}/ tree for "
                    f"{arguments.query!r}.\n"
                    f"\n"
                    f"SCOPE OF THIS SEARCH: the compiled wiki/ pages only. It did "
                    f"NOT search {_RAW_SUBDIR}/, which holds {raw_n} unsummarised "
                    f"source files (conversation exports, specs, converted docs).\n"
                    f"To go further: read a related page and follow its `sources:` "
                    f"frontmatter, or vault_read a path under {_RAW_SUBDIR}/ "
                    f"directly. That is the vault's own escalation procedure — the "
                    f"wiki is the compiled view, raw/ is the record it came from."
                ))

            lines = [
                f"Brain vault — {len(ranked)} page(s) matching {arguments.query!r} "
                f"(showing up to {_MAX_PAGES}):",
                "",
            ]
            budget = _MAX_RESULT_CHARS
            shown = 0
            for score, name, rel in ranked[:_MAX_PAGES]:
                block = [f"## {name}  [{_SEARCH_SUBDIR}/{rel}]  (score {score})"]
                block += [f"    {c}" for c in _context_for(root, wiki / rel, words)]
                block.append("")
                text = "\n".join(block)
                if len(text) > budget:
                    break
                budget -= len(text)
                lines.append(text)
                shown += 1

            if shown < len(ranked):
                lines.append(
                    f"({len(ranked) - shown} further match(es) not shown — refine "
                    f"the query, or vault_read a path above for the full page.)"
                )
            return ToolResult(output="\n".join(lines))

        # Multi-library (or explicitly named library) search path
        words = _keywords(arguments.query)
        if not words:
            return ToolResult(
                output=(
                    "Empty query — vault_search needs at least one word of "
                    "three or more characters."
                ),
                is_error=True,
            )

        # (score, lib_name, page_name, rel_under_wiki, wiki_path)
        ranked_multi: list[tuple[int, str, str, str, Path]] = []
        unavailable: list[str] = []
        searched_names: list[str] = []
        total_raw = 0

        for lib in selected_libs:
            try:
                root = _require_root(lib.path, label=lib.name)
            except VaultRootUnavailable as exc:
                unavailable.append(f"{lib.name} ({exc.why})")
                continue
            wiki = root / _SEARCH_SUBDIR
            if not wiki.is_dir():
                unavailable.append(f"{lib.name} (missing {_SEARCH_SUBDIR}/)")
                continue
            searched_names.append(lib.name)
            total_raw += _count_raw_sources(root)
            seen_lib: set[str] = set()
            for score, name, rel in _index_candidates(root, wiki, words):
                if rel not in seen_lib and _inside(root, wiki / rel) is not None:
                    seen_lib.add(rel)
                    ranked_multi.append((score, lib.name, name, rel, wiki))
            for score, name, rel in _content_matches(root, wiki, words):
                if rel not in seen_lib:
                    seen_lib.add(rel)
                    ranked_multi.append((score, lib.name, name, rel, wiki))

        if not searched_names:
            return ToolResult(
                output="No attached reference libraries are available: " + "; ".join(unavailable),
                is_error=True,
            )

        ranked_multi.sort(key=lambda item: (-item[0], item[1], item[3]))
        if not ranked_multi:
            scope = ", ".join(searched_names)
            return ToolResult(output=(
                f"No matches in attached reference libraries ({scope}) for {arguments.query!r}.\n"
                f"SCOPE: compiled wiki/ trees only ({total_raw} unsummarised raw/ files not searched)."
            ))

        scope = ", ".join(searched_names)
        lines = [
            f"Reference libraries ({scope}) — {len(ranked_multi)} page(s) matching "
            f"{arguments.query!r} (showing up to {_MAX_PAGES}):",
            "",
        ]
        budget = _MAX_RESULT_CHARS
        shown = 0
        for score, lib_name, name, rel, wiki in ranked_multi[:_MAX_PAGES]:
            block = [f"## [library:{lib_name}] {name}  [{_SEARCH_SUBDIR}/{rel}]  (score {score})"]
            block += [f"    {c}" for c in _context_for(wiki.parent, wiki / rel, words)]
            block.append("")
            text = "\n".join(block)
            if len(text) > budget:
                break
            budget -= len(text)
            lines.append(text)
            shown += 1

        if shown < len(ranked_multi):
            lines.append(
                f"({len(ranked_multi) - shown} further match(es) not shown — refine "
                f"the query, or pass library=\"<name>\" to vault_read.)"
            )
        return ToolResult(output="\n".join(lines))


# ---------------------------------------------------------------------------
# vault_read
# ---------------------------------------------------------------------------

def _window(text: str, start: int, max_chars: int) -> tuple[int, int]:
    """The half-open ``[start, end)`` span one read returns.

    ``end`` snaps back to the last newline inside the window so the next
    window starts at a line boundary — except when the window holds no
    newline at all (a single line longer than the window), where the only
    correct move is a hard mid-line cut. Progress is guaranteed either way:
    a snap lands after a newline at-or-past ``start``, and the hard cut is a
    full window. Consecutive windows TILE — ``end_k == start_{k+1}``, and
    the concatenation of every chunk is the file, byte for byte —
    tests/test_vault_tools.py asserts that literally, on a fixture whose
    boundaries land mid-line.
    """
    window = max(_READ_WINDOW_MIN, min(max_chars, _READ_WINDOW_MAX))
    total = len(text)
    hard_end = min(start + window, total)
    if hard_end >= total:
        return start, total
    nl = text.rfind("\n", start, hard_end)
    return start, (nl + 1) if nl != -1 else hard_end


def _outline(text: str) -> list[str]:
    """``@offset heading`` jump targets for the first window of a large file.

    Head AND tail entries survive elision: the tail headings are the ones a
    from-the-top reader never met. Frontmatter is excluded so YAML comment
    lines cannot masquerade as level-1 headings (Standing-Principles keeps
    its changelog that way).
    """
    body = _frontmatter_end(text)
    heads = [
        (m.start(), m.group(0).rstrip())
        for m in _HEADING.finditer(text)
        if m.start() >= body
    ]
    if not heads:
        return []

    def entry(off: int, heading: str) -> str:
        return f"@{off} {heading[:_OUTLINE_LINE_CHARS]}"

    if len(heads) <= _OUTLINE_MAX:
        shown = [entry(o, h) for o, h in heads]
    else:
        hidden = heads[_OUTLINE_KEEP:-_OUTLINE_KEEP]
        shown = (
            [entry(o, h) for o, h in heads[:_OUTLINE_KEEP]]
            + [
                f"… +{len(hidden)} more headings between "
                f"@{hidden[0][0]} and @{hidden[-1][0]}"
            ]
            + [entry(o, h) for o, h in heads[-_OUTLINE_KEEP:]]
        )
    return [f"## Outline — {len(heads)} heading(s)", *shown]


def _render_window(rel: Path, text: str, offset: int, max_chars: int) -> ToolResult:
    """One window of *text* with honest, HEAD-POSITIONED paging state.

    The continue notice leads because every downstream truncation layer
    keeps heads: the original single-shot notice TRAILED a 48k payload that
    the daemon's default per-result truncator beheads at 16k, so in live use
    the model never saw it once. A tail echo covers the no-clip case. Every
    figure names the file's TRUE size — the trailer the middle layer writes
    counts the payload it was handed, which is how "truncated at 12041
    tokens" came to describe an 18,000-token page. Offsets are printed as
    bare integers, never comma-grouped: they exist to be passed back.
    """
    total = len(text)
    if offset < 0:
        return ToolResult(
            output=(
                f"Invalid offset {offset} — vault_read offsets are 0-based "
                f"character positions into {rel}."
            ),
            is_error=True,
        )
    if total and offset >= total:
        window = max(_READ_WINDOW_MIN, min(max_chars, _READ_WINDOW_MAX))
        return ToolResult(
            output=(
                f"Offset {offset} is past the end of {rel} — the file is "
                f"{total} chars (valid offsets 0-{total - 1}; the final "
                f"window starts at {max(0, total - window)})."
            ),
            is_error=True,
        )

    start, end = _window(text, offset, max_chars)
    chunk = text[start:end]
    if start == 0 and end == total:
        return ToolResult(output=f"# brain vault: {rel} ({total} chars)\n\n{chunk}")

    parts = [f"# brain vault: {rel} [chars {start}-{end} of {total}]"]
    continue_note = None
    if end < total:
        continue_note = (
            f"[partial view — {total - end} chars remain after {end}; "
            f'continue: vault_read {{"path": "{rel}", "offset": {end}}}]'
        )
        parts.append(continue_note)
        if start == 0:
            outline = _outline(text)
            if outline:
                parts.append("\n".join(outline))
    parts.append(chunk)
    if continue_note:
        parts.append(continue_note)
    return ToolResult(output="\n\n".join(parts))


class VaultReadInput(BaseModel):
    """Arguments for vault_read."""

    path: str = Field(
        json_schema_extra=PATH_FIELD_READ,
        description=(
            "Path relative to the reference library / brain vault root, e.g. "
            "'wiki/sources/concepts/Standing-Principles.md'."
        ),
    )
    library: str | None = Field(
        default=None,
        description=(
            "Optional reference library name when multiple libraries are attached "
            "(matching the `[library:<name>]` tag from vault_search)."
        ),
    )
    offset: int = Field(
        default=0,
        description=(
            "Character position to start reading from (0-based). A partial "
            "read names the next offset to continue with, and its outline "
            "lists '@offset heading' jump targets."
        ),
    )
    max_chars: int = Field(
        default=_READ_WINDOW_CHARS,
        description=(
            "Window size in characters, clamped to 1000-48000. The default "
            "leaves room for the daemon's per-result budget; raise it only "
            "for a deliberate long pull."
        ),
    )


class VaultReadTool(BaseTool):
    """Read one page from the brain vault or an attached reference library."""

    name = "vault_read"
    description = (
        "Read a file from the BRAIN VAULT or attached library by relative path. "
        "Compiled pages live under wiki/, original sources under raw/, and human "
        "notes under notes/. Pass `library` when reading from a named library. "
        "Read-only. Large files come in windows: a partial read names the true "
        "size, the next offset, and an outline of '@offset heading' jump targets."
    )
    input_model = VaultReadInput
    find_me = ("read a file from the brain vault", "read from a reference library")
    example_call = {"path": "wiki/index.md"}

    def __init__(self) -> None:
        super().__init__()
        pin_vault_root()   # at boot, before any turn can move the root

    def advertised(self) -> tuple[str, dict[str, Any]]:
        # The same library names vault_search's catalog lists, read at the same moment.
        return self.description, _with_library_enum(self.input_model.model_json_schema(), _visible_libraries())

    def is_read_only(self, arguments: VaultReadInput) -> bool:
        del arguments
        return True

    async def execute(
        self, arguments: VaultReadInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.engine.tool_context import bot_can_read_main_memory, is_bot_run_context

        if is_bot_run_context() and not bot_can_read_main_memory():
            return ToolResult(
                output="vault_read refused: isolated bots cannot read the owner's brain vault.",
                is_error=True,
            )
        return _framed(await self._read(arguments, context))

    async def _read(
        self, arguments: VaultReadInput, context: ToolExecutionContext
    ) -> ToolResult:
        # A held run selects among the libraries it may use only (see _select_libraries): a sensitive one is
        # refused as an unknown name, and without a name the first library it may use is read.
        held_origin = _held_origin_name(context)
        try:
            selected_libs, _ = _select_libraries(arguments.library, held_origin)
        except KeyError as exc:
            return ToolResult(output=str(exc), is_error=True)

        chosen = selected_libs[0]
        try:
            root = _require_root(chosen.path, label=chosen.name if arguments.library else None)
        except VaultRootUnavailable as exc:
            return exc.as_result()

        raw_path = (arguments.path or "").strip()
        if not raw_path:
            return ToolResult(
                output="Empty path — vault_read needs a vault-relative path.",
                is_error=True,
            )

        candidate = Path(raw_path)
        if candidate.is_absolute():
            # Accept an absolute path only if it is already inside the vault;
            # _confine decides. Anything else is refused by the same check that
            # refuses '../'.
            target = candidate
        else:
            target = root / candidate

        try:
            resolved = _confine(root, target)
        except ValueError as exc:
            return ToolResult(output=f"Refused: {exc}", is_error=True)

        if not safe_fs.exists(resolved):
            return ToolResult(
                output=(
                    f"No such file in the brain vault: {raw_path}\n"
                    f"  (looked in {root})\n"
                    f"  Use vault_search to find the right path."
                ),
                is_error=True,
            )
        if resolved.is_dir():
            try:
                entries = [
                    name + ("/" if is_dir else "")
                    for name, is_dir in safe_fs.list_dir(resolved)
                    if not _is_excluded((resolved / name).relative_to(root))
                    and _floored(resolved / name) is None
                ]
            except OSError as exc:
                return ToolResult(
                    output=f"Directory is not readable: {raw_path} ({exc})",
                    is_error=True,
                )
            listing = "\n".join(f"  {e}" for e in entries) or "  (empty)"
            return ToolResult(
                output=f"{raw_path} is a directory:\n{listing}"
            )

        try:
            text = safe_fs.read_text(resolved, errors="replace")
        except OSError as exc:
            return ToolResult(
                output=f"Could not read {raw_path}: {exc}", is_error=True,
            )

        rel = resolved.relative_to(root)
        return _render_window(rel, text, arguments.offset, arguments.max_chars)
