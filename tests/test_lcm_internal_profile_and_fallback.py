"""Regression tests for dedicated compaction summarizer profile and fallback.

Covers:
1. Decoupled internal profile (`off` / `low` / `on` / undecided `""`) for
   ContextCompactor, LCMSummarizer, and LlamaCppProvider payload generation.
2. Independent `max_tokens` and `timeout_seconds` enforced via `asyncio.wait_for`.
3. Slow or failing summaries fall back deterministically (zero LLM calls)
   instead of stalling or killing the active turn, across both ContextCompactor
   and LCMCompactor (including circuit-breaker-open and cascade paths).
4. Active user turn survives end-to-end inside `run_loop` when compaction's
   summarizer times out on an over-window conversation.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from prometheus.context.compactor import ContextCompactor
from prometheus.context.summarizer_profile import (
    DEFAULT_SUMMARIZER_MAX_TOKENS,
    DEFAULT_SUMMARIZER_THINKING,
    DEFAULT_SUMMARIZER_TIMEOUT_SECONDS,
    EXTRACTIVE_FALLBACK_TAG,
    SummarizerProfile,
    extractive_fallback_summary,
)
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.stream_events import AssistantTurnComplete
from prometheus.engine.usage import UsageSnapshot
from prometheus.memory.lcm_compaction import LCMCompactor
from prometheus.memory.lcm_conversation_store import LCMConversationStore
from prometheus.memory.lcm_summarize import LCMSummarizer
from prometheus.memory.lcm_summary_store import LCMSummaryStore
from prometheus.memory.lcm_types import CompactionConfig, MessagePart
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.providers.llama_cpp import LlamaCppProvider
from prometheus.tools.base import ToolRegistry


class _RecordingProvider(ModelProvider):
    """Records requests and optionally sleeps, raises, or returns a reply."""

    def __init__(
        self,
        *,
        text: str = "compact summary",
        delay: float = 0.0,
        fail: bool = False,
    ) -> None:
        self.requests: list[ApiMessageRequest] = []
        self._text = text
        self._delay = delay
        self._fail = fail

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._fail:
            raise RuntimeError("backend summary failure")
        yield ApiTextDeltaEvent(text=self._text)
        yield ApiMessageCompleteEvent(
            message=ConversationMessage(
                role="assistant",
                content=[TextBlock(text=self._text)],
            ),
            usage=UsageSnapshot(input_tokens=50, output_tokens=20),
            stop_reason="stop",
        )


def _long_history(n_turns: int = 16) -> list[ConversationMessage]:
    msgs: list[ConversationMessage] = []
    for i in range(n_turns):
        msgs.append(
            ConversationMessage.from_user_text(
                f"Turn {i}: deploy_port={8000 + i} config=/etc/app/service_{i}.yaml "
                + ("context detail " * 40)
            )
        )
        msgs.append(
            ConversationMessage(
                role="assistant",
                content=[TextBlock(text=f"Ack turn {i}: verified /etc/app/service_{i}.yaml " + ("ok " * 40))],
            )
        )
    return msgs


# ── Profile modes (off / low / on / undecided) ──────────────────────────────


def test_profile_default_leaves_thinking_undecided():
    profile = SummarizerProfile.from_config({})
    assert profile.thinking == DEFAULT_SUMMARIZER_THINKING == ""
    assert profile.max_tokens == DEFAULT_SUMMARIZER_MAX_TOKENS == 1024
    assert profile.timeout_seconds == DEFAULT_SUMMARIZER_TIMEOUT_SECONDS == 45.0
    assert profile.request_overrides() == (None, None)


def test_profile_modes_decouple_from_session_provider_payload():
    # Session provider has thinking ENABLED (suppress_thinking=False).
    llama = LlamaCppProvider(base_url="http://unit.test", suppress_thinking=False)

    # Mode "off": suppresses thinking even though session provider has it ON.
    off_sup, off_budget = SummarizerProfile(thinking="off", max_tokens=512).request_overrides(512)
    assert (off_sup, off_budget) == (True, None)
    off_payload = llama._build_request_payload(
        ApiMessageRequest(
            model="local",
            messages=[ConversationMessage.from_user_text("summarize")],
            max_tokens=512,
            suppress_thinking=off_sup,
            reasoning_budget=off_budget,
        )
    )
    assert off_payload["chat_template_kwargs"]["enable_thinking"] is False
    assert "thinking_budget_tokens" not in off_payload

    # Mode "low": keeps thinking ON with a tight bounded reasoning budget.
    low_sup, low_budget = SummarizerProfile(thinking="low", max_tokens=512).request_overrides(512)
    assert low_sup is False
    assert low_budget == 256
    low_payload = llama._build_request_payload(
        ApiMessageRequest(
            model="local",
            messages=[ConversationMessage.from_user_text("summarize")],
            max_tokens=512,
            suppress_thinking=low_sup,
            reasoning_budget=low_budget,
        )
    )
    assert "chat_template_kwargs" not in low_payload
    assert low_payload["thinking_budget_tokens"] == 256

    # Mode "on": explicitly enables thinking even on a suppressed session provider.
    llama_suppressed = LlamaCppProvider(base_url="http://unit.test", suppress_thinking=True)
    on_sup, on_budget = SummarizerProfile(thinking="on", max_tokens=1024).request_overrides(1024)
    assert (on_sup, on_budget) == (False, None)
    on_payload = llama_suppressed._build_request_payload(
        ApiMessageRequest(
            model="local",
            messages=[ConversationMessage.from_user_text("summarize")],
            max_tokens=1024,
            suppress_thinking=on_sup,
            reasoning_budget=on_budget,
        )
    )
    assert "chat_template_kwargs" not in on_payload
    assert "thinking_budget_tokens" not in on_payload


def test_context_compactor_applies_dedicated_profile():
    provider = _RecordingProvider(text="short summary")
    compactor = ContextCompactor.from_config(
        {
            "compaction": {
                "enabled": True,
                "protect_recent_turns": 2,
                "summarizer_thinking": "low",
                "summarizer_max_tokens": 384,
                "summarizer_timeout_seconds": 12.0,
            },
            "context": {"effective_limit": 2000},
        },
        provider=provider,
        model="local-27b",
        detected_limit=2000,
    )
    assert compactor is not None

    out = asyncio.run(compactor.apply(_long_history(10), session_id="s-profile"))
    assert len(out) < 20
    assert provider.requests
    req = provider.requests[0]
    assert req.suppress_thinking is False
    assert req.reasoning_budget is not None and req.reasoning_budget <= 192
    assert req.max_tokens <= 384


def test_lcm_summarizer_applies_dedicated_profile():
    provider = _RecordingProvider(text="lcm leaf summary")
    summarizer = LCMSummarizer(
        provider,
        model="local-27b",
        thinking="off",
        max_tokens=300,
        timeout_seconds=10.0,
    )
    summary = asyncio.run(
        summarizer.summarize_messages([MessagePart(role="user", content="hello world")])
    )
    assert summary == "lcm leaf summary"
    assert len(provider.requests) == 1
    req = provider.requests[0]
    assert req.suppress_thinking is True
    assert req.reasoning_budget is None
    assert req.max_tokens == 300


# ── Timeout & failure fallback (never kills the turn) ───────────────────────


def test_slow_compactor_summary_times_out_and_falls_back_without_killing_turn():
    """End-to-end: an over-window conversation hits a slow summarizer; the
    dedicated timeout aborts the summary, substitutes a compact deterministic
    extractive summary, and the user turn completes cleanly."""

    class _SlowSummaryFastTurnProvider(ModelProvider):
        provider_name = "llama_cpp"

        def __init__(self) -> None:
            self.summary_calls = 0
            self.turn_calls = 0

        async def stream_message(self, request: ApiMessageRequest):
            if request.suppress_tools and request.tool_choice == "none":
                self.summary_calls += 1
                await asyncio.sleep(5.0)  # way slower than 1.0s summarizer timeout
                yield ApiTextDeltaEvent(text="too late")
                return
            self.turn_calls += 1
            yield ApiTextDeltaEvent(text="Turn succeeded after fallback compaction.")
            yield ApiMessageCompleteEvent(
                message=ConversationMessage(
                    role="assistant",
                    content=[TextBlock(text="Turn succeeded after fallback compaction.")],
                ),
                usage=UsageSnapshot(input_tokens=800, output_tokens=20),
                stop_reason="stop",
            )

    provider = _SlowSummaryFastTurnProvider()
    compactor = ContextCompactor(
        provider=provider,
        model="local-27b",
        effective_limit=2200,
        detected_limit=2200,
        protect_recent_turns=2,
        summarizer_thinking="off",
        summarizer_max_tokens=256,
        summarizer_timeout_seconds=0.1,
    )
    # Override the floor so our unit test finishes in ~0.1s instead of 1.0s.
    compactor._summarizer_profile = SummarizerProfile(
        thinking="off", max_tokens=256, timeout_seconds=0.1
    )

    ctx = LoopContext(
        provider=provider,
        model="local-27b",
        system_prompt="You are a test.",
        max_tokens=256,
        tool_registry=ToolRegistry(),
        compactor=compactor,
    )
    messages = _long_history(12)

    async def _run():
        return [ev async for ev, _ in run_loop(ctx, messages)]

    events = asyncio.run(_run())
    completes = [e for e in events if isinstance(e, AssistantTurnComplete)]
    assert provider.summary_calls == 1
    assert provider.turn_calls == 1
    assert len(completes) == 1
    assert completes[0].stop_reason is None
    assert "Turn succeeded" in completes[0].message.text


def test_lcm_compactor_falls_back_on_timeout_and_circuit_breaker(tmp_path: Path):
    db = tmp_path / "lcm.db"
    conv = LCMConversationStore(db)
    sums = LCMSummaryStore(db)
    for i in range(12):
        conv.add_message(
            "s1",
            MessagePart(
                role="user" if i % 2 == 0 else "assistant",
                content=f"msg {i} path=/srv/app_{i}.py status=OK",
                session_id="s1",
                turn_index=i,
            ),
        )

    slow_provider = _RecordingProvider(delay=2.0)
    summarizer = LCMSummarizer(
        slow_provider,
        model="local-27b",
        max_retries=0,
        thinking="off",
        max_tokens=256,
        timeout_seconds=1.0,
    )
    summarizer._profile = SummarizerProfile(
        thinking="off", max_tokens=256, timeout_seconds=0.05
    )
    cfg = CompactionConfig(
        fresh_tail_count=2,
        compaction_batch_size=4,
        summarizer_max_tokens=256,
    )
    compactor = LCMCompactor(conv, sums, summarizer, cfg)

    result = asyncio.run(compactor.compact("s1"))
    assert result.messages_compacted == 10
    assert result.summaries_created >= 3
    leaves = sums.get_leaf_summaries("s1")
    assert len(leaves) >= 3
    assert all(EXTRACTIVE_FALLBACK_TAG in node.summary_text for node in leaves)
    assert any("/srv/app_0.py" in node.summary_text for node in leaves)


def test_extractive_fallback_preserves_high_signal_lines_within_budget():
    lines = [
        "user: Deploy order_service to port=9443 using /etc/order/prod.yaml",
        "assistant: " + ("generic filler prose " * 80),
        "assistant: ERROR code=E_CONN_42 on /var/log/order.log",
        "user: Confirmed final release_tag=v2.4.1",
    ]
    summary = extractive_fallback_summary(lines, max_tokens=160, reason="timed out")
    assert EXTRACTIVE_FALLBACK_TAG in summary
    assert "port=9443" in summary
    assert "v2.4.1" in summary
    assert "E_CONN_42" in summary
