"""Tests for WikiSynthesizer and AutoDreamEngine wiki_synthesis integration.

100% synthetic fixtures, zero personal or external vault data.
"""

from __future__ import annotations

from pathlib import Path
from typing import AsyncIterator

import pytest
import yaml

from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.memory.store import MemoryStore
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiStreamEvent,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.sentinel.autodream import AutoDreamEngine
from prometheus.sentinel.signals import SignalBus
from prometheus.sentinel.wiki_synthesizer import WikiSynthesizer


class _StubProvider(ModelProvider):
    """Deterministic stub provider recording every synthesis request."""

    def __init__(self, responses: list[str] | None = None, *, raise_exc: bool = False) -> None:
        self._responses = list(responses or [])
        self._raise_exc = raise_exc
        self.calls: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest) -> AsyncIterator[ApiStreamEvent]:
        self.calls.append(request)
        if self._raise_exc:
            raise RuntimeError("local model offline")
        text = self._responses.pop(0) if self._responses else (
            "## Summary\n"
            "Synthesized overview describing the system architecture and purpose.\n\n"
            "## Current State\n"
            "- Runs locally with deterministic storage.\n"
            "- Integrates cleanly with CompanionClient.\n\n"
            "## Key Decisions & History\n"
            "- Switched to modular plugin layout.\n"
        )
        yield ApiTextDeltaEvent(text=text)
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(role="assistant", content=[TextBlock(text=text)]),
            usage=UsageSnapshot(input_tokens=100, output_tokens=80),
            stop_reason="end_turn",
        )


def _seed(store: MemoryStore) -> None:
    store.persist_memory("task", "CoreEngine", "Runs on local hardware with SQLite storage.", 0.9, source_event_ids=["evt-0001"])
    store.persist_memory("task", "core-engine", "Connects directly to CompanionClient for UI.", 0.9, source_event_ids=["evt-0002"])
    store.persist_memory(
        "task",
        "CoreEngine",
        "NEVER auto-deploy without manual verification.",
        1.0,
        source_event_ids=["evt-note1"],
        manual=True,
    )
    store.persist_memory("tool", "CompanionClient", "Desktop client for CoreEngine.", 0.9, source_event_ids=["evt-0003"])
    store.persist_memory("tool", "CompanionClient", "Supports dark and light themes.", 0.9, source_event_ids=["evt-0004"])


@pytest.mark.asyncio
async def test_synthesize_dirty_skips_unchanged_and_preserves_pinned_notes(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    _seed(store)
    wiki_root = tmp_path / "wiki"

    # LLM output intentionally OMITS the pinned operator note to prove deterministic injection
    llm_out = (
        "## Summary\n"
        "CoreEngine is a local runtime backed by SQLite and paired with CompanionClient.\n\n"
        "## Current State\n"
        "- Runs locally with SQLite storage.\n"
        "- Connects to CompanionClient for desktop UI.\n\n"
        "## Key Decisions & History\n"
        "- Adopted local-first storage.\n"
    )
    provider = _StubProvider([llm_out, llm_out])
    synth = WikiSynthesizer(
        store=store,
        provider=provider,
        model="local-9b",
        wiki_root=wiki_root,
        max_pages_per_cycle=5,
    )

    res1 = await synth.synthesize_dirty()
    assert set(res1.synthesized) == {"CoreEngine", "CompanionClient"}
    assert res1.skipped_clean == 0
    assert res1.failed == []
    assert len(provider.calls) == 2

    page_path = wiki_root / "projects" / "CoreEngine.md"
    assert page_path.is_file()
    text = page_path.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    fm = yaml.safe_load(parts[1])
    assert fm["zone"] == "memory"
    assert fm["synthesized"] is True
    assert fm["manual"] is True
    assert len(fm["facts_hash"]) == 64
    assert "core-engine" in fm["aliases"]
    assert "[[CompanionClient]]" in fm["links"]

    # Pinned note was injected verbatim by code despite LLM omitting it
    assert "## Pinned Notes" in text
    assert "NEVER auto-deploy without manual verification." in text
    assert "- [[CompanionClient]]" in text
    assert (wiki_root / "index.md").is_file()

    # Second run on unchanged memory.db makes ZERO LLM calls
    res2 = await synth.synthesize_dirty()
    assert res2.synthesized == []
    assert res2.skipped_clean == 2
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_validation_failure_and_outage_preserve_existing_page(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.persist_memory("task", "CoreEngine", "Initial fact one.", 0.9, source_event_ids=["e1"])
    store.persist_memory("task", "CoreEngine", "Initial fact two.", 0.9, source_event_ids=["e2"])
    wiki_root = tmp_path / "wiki"
    existing_path = wiki_root / "projects" / "CoreEngine.md"
    existing_path.parent.mkdir(parents=True)
    existing_path.write_text("# CoreEngine\n\nExisting valid page content.\n", encoding="utf-8")

    # 1. Malformed output (missing required headings / leaked frontmatter)
    bad_provider = _StubProvider(["---\ntype: injected\n---\nshort"])
    synth_bad = WikiSynthesizer(store=store, provider=bad_provider, wiki_root=wiki_root)
    res_bad = await synth_bad.synthesize_dirty()
    assert res_bad.synthesized == []
    assert res_bad.failed == ["CoreEngine"]
    assert existing_path.read_text(encoding="utf-8") == "# CoreEngine\n\nExisting valid page content.\n"

    # 2. Provider exception fails open and keeps existing page intact
    down_provider = _StubProvider(raise_exc=True)
    synth_down = WikiSynthesizer(store=store, provider=down_provider, wiki_root=wiki_root)
    res_down = await synth_down.synthesize_dirty()
    assert res_down.synthesized == []
    assert res_down.failed == ["CoreEngine"]
    assert existing_path.read_text(encoding="utf-8") == "# CoreEngine\n\nExisting valid page content.\n"


@pytest.mark.asyncio
async def test_budget_cap_and_early_abort(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    for idx in range(4):
        name = f"Service{idx}"
        store.persist_memory("task", name, f"{name} handles job queue {idx}.", 0.9, source_event_ids=[f"e{idx}a"])
        store.persist_memory("task", name, f"{name} writes metrics.", 0.9, source_event_ids=[f"e{idx}b"])

    wiki_root = tmp_path / "wiki"
    provider = _StubProvider()
    synth = WikiSynthesizer(store=store, provider=provider, wiki_root=wiki_root, max_pages_per_cycle=2)

    # Budget cap limits cycle to 2 pages
    res = await synth.synthesize_dirty()
    assert len(res.synthesized) == 2
    assert len(provider.calls) == 2

    # Cooperative abort stops before synthesizing remaining pages
    res_abort = await synth.synthesize_dirty(should_continue=lambda: False)
    assert res_abort.aborted_early is True
    assert res_abort.synthesized == []
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_autodream_runs_wiki_synthesis_phase(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    _seed(store)
    wiki_root = tmp_path / "wiki"
    provider = _StubProvider()
    synth = WikiSynthesizer(store=store, provider=provider, wiki_root=wiki_root, max_pages_per_cycle=2)

    bus = SignalBus()
    engine = AutoDreamEngine(bus, wiki_synthesizer=synth, config={"wiki_synthesis_enabled": True})
    results = await engine.run_cycle()

    phases = {r.phase: r for r in results}
    assert "wiki_synthesis" in phases
    assert phases["wiki_synthesis"].error is None
    assert phases["wiki_synthesis"].summary["pages_synthesized"] == 2
    assert (wiki_root / "projects" / "CoreEngine.md").is_file()


@pytest.mark.parametrize("provider, sentinel_cfg, refused", [
    ("llama_cpp", {}, False),                                          # local: starts
    ("anthropic", {}, True),                                           # hosted: refused by default
    ("anthropic", {"wiki_synthesis_allow_hosted": True}, False),       # the owner allowed it
    ("anthropic", {"wiki_synthesis_allow_hosted": "true"}, True),      # only a literal true counts
    (None, {}, True),                                                  # unknown provider counts as hosted
])
def test_wiki_synthesis_refuses_a_hosted_main_provider_unless_allowed(provider, sentinel_cfg, refused) -> None:
    from prometheus.sentinel.wiki_synthesizer import wiki_synthesis_refusal

    why = wiki_synthesis_refusal(provider, sentinel_cfg)
    assert (why is not None) is refused
    if refused:
        assert "wiki_synthesis_allow_hosted" in why


def test_the_daemon_checks_the_hosted_rule_before_it_builds_the_synthesizer() -> None:
    """The daemon's sentinel wiring builds no WikiSynthesizer when the refusal says no, and logs the reason."""
    import inspect

    import prometheus.daemon as daemon

    src = inspect.getsource(daemon)
    refusal_at = src.index("wiki_synthesis_refusal(")
    build_at = src.index("wiki_synthesizer = WikiSynthesizer(")
    assert refusal_at < build_at
    between = src[refusal_at:build_at]
    assert "logger.warning" in between and "_wiki_refusal is None" in between
