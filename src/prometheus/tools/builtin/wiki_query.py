"""Tool for querying the Prometheus wiki to answer knowledge questions."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from pydantic import BaseModel, Field

from prometheus.config.paths import get_wiki_root
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

log = logging.getLogger(__name__)

# Minimum thresholds for filing a query result back to the wiki
_MIN_PAGES_FOR_FILEBACK = 2
_MIN_CONTENT_LEN_FOR_FILEBACK = 200

# Bound the returned payload by SIZE, not just page count, so a few large pages
# can't blow past the model's working window. Expressed in tokens (the
# meaningful unit) with a coarse char proxy — no tokenizer dependency. Survey
# range: 24-32K tokens. (The index.md write-path growth is carved out to Phase 4.)
_MAX_RESULT_TOKENS = 28_000
_CHARS_PER_TOKEN = 4  # coarse English/markdown proxy
_MAX_RESULT_CHARS = _MAX_RESULT_TOKENS * _CHARS_PER_TOKEN
_PAYLOAD_NOTICE_RESERVE = 200  # chars reserved for the bounded-view notice


def _safe_filename(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", name)[:80]


def _page_is_manual(page_path: Path) -> bool:
    """True if a page's frontmatter carries the manual marker (Phase 4b).

    Reads only the frontmatter head, not the whole page.
    """
    try:
        with open(page_path, encoding="utf-8") as fh:
            head = fh.read(512)
    except OSError:
        return False
    return bool(re.search(r"(?m)^manual:\s*true\b", head))


class WikiQueryInput(BaseModel):
    """Arguments for wiki_query."""

    query: str = Field(description="Knowledge question to answer from the wiki.")


class WikiQueryTool(BaseTool):
    """Search the Prometheus wiki to answer knowledge questions.

    Reads index.md, finds relevant entity pages, and returns their
    content.  If the answer spans multiple pages and is substantial,
    it is filed back to ``wiki/queries/`` so future queries can find it
    directly (compounding knowledge loop).
    """

    name = "wiki_query"
    description = (
        "Search the Prometheus wiki for answers to knowledge questions. "
        "Returns relevant wiki page content. Substantial multi-page "
        "answers are saved to wiki/queries/ for future reference."
    )
    input_model = WikiQueryInput
    find_me = ("search the wiki", "answer a question from the wiki")

    def __init__(self, *, files_back: bool = True) -> None:
        # False under memory.extraction.enabled: false. Filing back writes the
        # question asked into the wiki, which is learning from the chat.
        self.files_back = files_back
        if not files_back:
            self.description = (
                "Search the Prometheus wiki for answers to knowledge questions. "
                "Returns relevant wiki page content."
            )

    def is_read_only(self, arguments: WikiQueryInput) -> bool:
        del arguments
        return not self.files_back  # filing back writes query result pages

    async def execute(
        self, arguments: WikiQueryInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.engine.tool_context import active_bot_memory_scope, is_bot_run_context

        in_bot = is_bot_run_context()
        bot_scope = active_bot_memory_scope() if in_bot else None

        if in_bot:
            if bot_scope is None:
                return ToolResult(output="No relevant wiki pages found for this query.")
            roots: list[tuple[Path, bool]] = []
            safe_bot_wiki = bot_scope.safe_path(bot_scope.wiki_dir)
            if safe_bot_wiki is not None:
                roots.append((safe_bot_wiki, False))
            if bot_scope.can_read_main_memory:
                roots.append((get_wiki_root(), True))
        else:
            roots = [(get_wiki_root(), True)]

        def _confined_wiki_file(root_dir: Path, rel: str) -> Path | None:
            """Resolve *rel* strictly inside *root_dir* (blocks absolute paths, `..`, and escaping symlinks)."""
            raw_p = Path(rel)
            if raw_p.is_absolute():
                return None
            try:
                root_resolved = root_dir.resolve()
                candidate = (root_dir / raw_p).resolve()
                candidate.relative_to(root_resolved)
                if not candidate.is_file():
                    return None
                return candidate
            except (OSError, ValueError, RuntimeError):
                return None

        existing_roots: list[tuple[Path, Path, bool]] = []
        for r, is_main in roots:
            idx_path = _confined_wiki_file(r, "index.md")
            if idx_path is not None and not (r / "index.md").is_symlink():
                existing_roots.append((r, idx_path, is_main))
        if not existing_roots:
            if in_bot:
                return ToolResult(output="No relevant wiki pages found for this query.")
            return ToolResult(
                output="Wiki not found. Run wiki_compile first to build the wiki.",
                is_error=True,
            )

        query_words = set(arguments.query.lower().split())

        # Score each entry across the allowed root(s) by keyword overlap.
        # Confine every index entry to its root_dir BEFORE reading or inspecting it.
        scored: list[tuple[int, str, Path, bool]] = []
        for root_dir, idx_path, is_main in existing_roots:
            try:
                index_text = idx_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for line in index_text.splitlines():
                m = re.match(r"^- \[(.+?)\]\((.+?)\)\s*(?:—\s*(.*))?$", line)
                if not m:
                    continue
                name, rel_path, summary = m.group(1), m.group(2), m.group(3) or ""
                entry_words = set((name + " " + summary).lower().split())
                overlap = len(query_words & entry_words)
                if overlap > 0:
                    safe_page = _confined_wiki_file(root_dir, rel_path)
                    if safe_page is not None:
                        scored.append((overlap, name, safe_page, is_main))

        if not scored:
            return ToolResult(output="No relevant wiki pages found for this query.")

        # Manual-flagged pages get FIRST claim on the bounded slots (ranked
        # ahead of ambient pages), then by keyword overlap. This is priority
        # WITHIN the size budget below — not an exemption from it.
        scored.sort(
            key=lambda t: (_page_is_manual(t[2]), t[0]),
            reverse=True,
        )
        top = scored[:5]

        # Resolve which of the top-ranked entries actually have page files.
        candidates: list[tuple[str, Path, bool]] = [
            (name, page_path, is_main) for _score, name, page_path, is_main in top
        ]

        if not candidates:
            return ToolResult(output="Found index entries but page files are missing.")

        # Bound the payload by size. Include pages in rank order until the next
        # would exceed the budget; if the highest-ranked page alone exceeds it,
        # include it truncated with an explicit marker. A small reserve keeps
        # the prepended notice within the total budget.
        page_budget = _MAX_RESULT_CHARS - _PAYLOAD_NOTICE_RESERVE
        separator = "\n\n---\n\n"
        content_parts: list[str] = []
        used = 0
        truncated = False
        read_any_main = False
        for name, page_path, is_main in candidates:
            try:
                page_text = page_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            block = f"### {name}\n{page_text}"
            sep_cost = len(separator) if content_parts else 0
            if used + sep_cost + len(block) <= page_budget:
                content_parts.append(block)
                used += sep_cost + len(block)
                read_any_main = read_any_main or is_main
            elif not content_parts:
                marker = "\n\n[truncated: page exceeds the wiki_query size budget]"
                keep = max(0, page_budget - len(marker))
                content_parts.append(block[:keep] + marker)
                truncated = True
                read_any_main = read_any_main or is_main
                break
            else:
                break

        pages_read = len(content_parts)
        pages_available = len(candidates)
        combined = separator.join(content_parts)

        # Tell the model this is a bounded view — it never sees the dropped
        # pages or the truncated tail otherwise.
        notice = (
            f"[wiki_query: {pages_read} of {pages_available} relevant page(s), "
            f"bounded to ~{_MAX_RESULT_TOKENS // 1000}K tokens"
            + ("; top page truncated" if truncated else "")
            + "]"
        )
        output = f"{notice}\n\n{combined}"

        # File-back: save substantial multi-page results to queries/.
        # B-2 / B-3: bots NEVER file back into the owner's main wiki; an isolated
        # bot may file back only into its own wiki_dir.
        if (
            self.files_back
            and pages_read >= _MIN_PAGES_FOR_FILEBACK
            and len(combined) >= _MIN_CONTENT_LEN_FOR_FILEBACK
        ):
            if in_bot:
                if bot_scope is not None and not read_any_main:
                    safe_wiki = bot_scope.safe_path(bot_scope.wiki_dir)
                    safe_queries = bot_scope.safe_path(bot_scope.wiki_dir / "queries")
                    if safe_wiki is not None and safe_queries is not None:
                        self._file_back(safe_wiki, arguments.query, combined)
            else:
                self._file_back(get_wiki_root(), arguments.query, combined)

        return ToolResult(output=output)

    @staticmethod
    def _file_back(wiki_root: Path, query: str, content: str) -> None:
        """Write the query-result note to ``wiki/queries/``.

        Does NOT touch ``index.md``. The compiler is the sole writer of the
        index and enumerates ``queries/`` into the ``## Queries`` section on its
        next regenerate (``WikiCompiler._regenerate_index``). A query-time index
        append made index.md a two-writer artifact that compile then fought and
        overwrote (the same smell #53 fixed for links).
        """
        queries_dir = wiki_root / "queries"
        queries_dir.mkdir(parents=True, exist_ok=True)

        safe = _safe_filename(query)
        query_path = queries_dir / f"{safe}.md"

        today = time.strftime("%Y-%m-%d", time.localtime())
        page_text = (
            f"---\ntype: query\ndate: {today}\nquery: \"{query}\"\n---\n\n"
            f"# {query}\n\n{content}\n"
        )
        query_path.write_text(page_text, encoding="utf-8")

        log.info("WikiQueryTool: filed query result to %s", query_path)
