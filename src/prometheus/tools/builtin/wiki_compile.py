"""Tool for on-demand wiki compilation from extracted memory facts."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

if TYPE_CHECKING:
    from prometheus.memory.store import MemoryStore
    from prometheus.memory.wiki_compiler import WikiCompiler

log = logging.getLogger(__name__)

# Module-level singletons (set by daemon.py at startup)
_wiki_compiler: WikiCompiler | None = None
_memory_store: MemoryStore | None = None


def set_wiki_compiler(compiler: WikiCompiler, store: MemoryStore) -> None:
    """Register the global WikiCompiler so the tool can access it."""
    global _wiki_compiler, _memory_store  # noqa: PLW0603
    _wiki_compiler = compiler
    _memory_store = store


class WikiCompileInput(BaseModel):
    """Arguments for wiki_compile."""

    entity_name: str | None = Field(
        default=None,
        description="Compile only facts about this entity. Omit to compile all uncompiled facts.",
    )


class WikiCompileTool(BaseTool):
    """Compile recent memory facts into wiki pages on demand."""

    name = "wiki_compile"
    description = (
        "Compile extracted memory facts into the Prometheus wiki. "
        "Pass an entity_name to compile facts for a single entity, "
        "or omit it to compile all facts since the last compilation."
    )
    input_model = WikiCompileInput
    find_me = ("compile facts into the wiki", "update a wiki page")

    async def execute(
        self, arguments: WikiCompileInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.engine.tool_context import active_bot_memory_scope, is_bot_run_context

        if is_bot_run_context():
            bot_scope = active_bot_memory_scope()
            if bot_scope is None:
                return ToolResult(
                    output="wiki_compile refused: bot memory namespace is unavailable; bots may never write main wiki.",
                    is_error=True,
                )
            safe_db = bot_scope.safe_path(bot_scope.memory_db, must_be_file=True)
            safe_wiki = bot_scope.safe_path(bot_scope.wiki_dir)
            if safe_db is None or safe_wiki is None:
                return ToolResult(
                    output="wiki_compile refused: bot memory/wiki path escapes bot workspace.",
                    is_error=True,
                )
            if not safe_db.exists():
                return ToolResult(output="No new facts to compile.")
            from prometheus.memory.store import MemoryStore
            from prometheus.memory.wiki_compiler import WikiCompiler

            bot_store = MemoryStore(safe_db)
            try:
                bot_compiler = WikiCompiler(
                    bot_store,
                    wiki_root=safe_wiki,
                    allow_bot_id=bot_scope.bot_id,
                )
                watermark = bot_compiler.get_watermark()
                if arguments.entity_name:
                    facts = bot_store.search_memories(entity=arguments.entity_name, limit=200)
                else:
                    facts = bot_store.search_memories(limit=500)
                facts = [f for f in facts if f.get("timestamp", 0) > watermark]
                if not facts:
                    return ToolResult(output="No new facts to compile.")
                bot_compiler.compile(facts)
                return ToolResult(output=f"Compiled {len(facts)} facts into the bot wiki.")
            finally:
                bot_store.close()

        if _wiki_compiler is None or _memory_store is None:
            return ToolResult(
                output="WikiCompiler not initialised. Is the daemon running?",
                is_error=True,
            )

        watermark = _wiki_compiler.get_watermark()

        # Query MemoryStore for facts newer than the watermark
        if arguments.entity_name:
            facts = _memory_store.search_memories(
                entity=arguments.entity_name, limit=200
            )
            # Filter to only facts after watermark
            facts = [f for f in facts if f.get("timestamp", 0) > watermark]
        else:
            # Get all memories after watermark — use a broad search
            facts = _memory_store.search_memories(limit=500)
            facts = [f for f in facts if f.get("timestamp", 0) > watermark]

        if not facts:
            return ToolResult(output="No new facts to compile.")

        _wiki_compiler.compile(facts)

        return ToolResult(
            output=f"Compiled {len(facts)} facts into the wiki."
        )
