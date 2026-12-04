"""Output framing — the answer's WORDING is keyed off origin, in the system layer (Phase 2b).

The far side is the provider's system prompt through the REAL run_loop:

* a glasses turn defaults to HUD framing (4-5 scannable lines, no markdown,
  "open Beacon for detail"); a voice_box / PTT turn defaults to spoken (tts);
* the envelope's ``output_mode`` hint switches the wording style — and ONLY
  the wording: the advertised tool set is identical either way;
* an unknown hint falls back to the origin's default, never widens anything;
* terminal gets no framing; the person's message is never prefixed with
  formatting instructions;
* the envelope validates the hint's vocabulary and refuses it by name.
"""

from __future__ import annotations

import asyncio

from prometheus.__main__ import create_tool_registry
from prometheus.context.prompt_assembler import held_system_prompt
from prometheus.engine.agent_loop import LoopContext, run_loop
from prometheus.engine.messages import ConversationMessage, TextBlock
from prometheus.engine.usage import UsageSnapshot
from prometheus.permissions.origins import (
    capability_profile,
    framed_profile,
    output_framing,
)
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
    ModelProvider,
)
from prometheus.speech.envelope import EnvelopeRefused, parse_envelope


class _RecordingProvider(ModelProvider):
    def __init__(self) -> None:
        self.requests: list[ApiMessageRequest] = []

    async def stream_message(self, request: ApiMessageRequest):
        self.requests.append(request)
        msg = ConversationMessage(role="assistant", content=[TextBlock(text="ok")])
        yield ApiTextDeltaEvent(text="ok")
        yield ApiMessageCompleteEvent(message=msg, usage=UsageSnapshot(), stop_reason="stop")


def _drive(profile) -> _RecordingProvider:
    provider = _RecordingProvider()
    context = LoopContext(
        provider=provider, model="test", system_prompt="OWNER PROMPT — must not leak", max_tokens=64,
        tool_registry=create_tool_registry({}), session_id="voice:dev:g2",
        profile_resolver=(lambda *a, _p=profile: _p) if profile is not None else None,
    )

    async def _run():
        async for _e, _u in run_loop(context, [ConversationMessage.from_user_text("what's on today")]):
            pass

    asyncio.run(_run())
    return provider


# ── the policy function ──────────────────────────────────────────────────────

def test_glasses_default_is_hud_and_the_rest_default_to_tts():
    assert "heads-up display" in output_framing("glasses")
    assert "4-5" in output_framing("glasses")
    assert "open Beacon for detail" in output_framing("glasses")
    for origin in ("voice_box", "android_ptt", "ios_ptt"):
        assert "SPOKEN" in output_framing(origin), origin


def test_the_hint_switches_wording_only():
    assert "SPOKEN" in output_framing("glasses", "tts")
    assert "heads-up display" in output_framing("voice_box", "hud")
    # capability sets are identical whichever hint rides
    for origin in ("voice_box", "glasses", "android_ptt", "ios_ptt"):
        base = capability_profile(origin)
        for mode in (None, "hud", "tts", "bogus"):
            framed = framed_profile(origin, mode)
            assert framed.tools == base.tools, (origin, mode)
            assert framed.held and framed is not base


def test_an_unknown_hint_falls_back_to_the_origins_default():
    assert output_framing("glasses", "bogus") == output_framing("glasses")
    assert output_framing("voice_box", None) == output_framing("voice_box")


def test_terminal_and_unknown_origins_get_no_framing():
    assert output_framing("terminal") == ""
    assert output_framing(None) == ""
    assert output_framing("made-up") == ""
    assert framed_profile("terminal") is None


# ── the far side: the provider's system prompt ───────────────────────────────

def test_a_glasses_turns_system_prompt_carries_hud_framing():
    provider = _drive(framed_profile("glasses"))
    prompt = provider.requests[0].system_prompt
    assert "heads-up display" in prompt
    assert "open Beacon for detail" in prompt
    assert "OWNER PROMPT" not in prompt          # the owner's prompt never leaks to a held run


def test_the_tts_hint_reaches_a_glasses_turns_system_prompt():
    provider = _drive(framed_profile("glasses", "tts"))
    prompt = provider.requests[0].system_prompt
    assert "SPOKEN" in prompt
    assert "heads-up display" not in prompt


def test_framing_never_changes_the_advertised_tools():
    hud = _drive(framed_profile("glasses", "hud"))
    tts = _drive(framed_profile("glasses", "tts"))
    assert {t["name"] for t in hud.requests[0].tools} == {t["name"] for t in tts.requests[0].tools}


def test_the_persons_message_is_not_a_formatting_instruction():
    """The transcript stays the person's words: no [Voice mode] / formatting prefix is injected
    into the user message by the framing layer."""
    provider = _drive(framed_profile("glasses"))
    user_texts = [b.text for m in provider.requests[0].messages if m.role == "user"
                  for b in (m.content if isinstance(m.content, list) else [])
                  if isinstance(b, TextBlock)]
    assert user_texts and all("heads-up" not in t and "SPOKEN" not in t for t in user_texts)


def test_held_system_prompt_appends_framing_after_the_default():
    profile = framed_profile("glasses")
    text = held_system_prompt(profile)
    assert "restricted profile" in text          # the held default still leads
    assert "heads-up display" in text
    assert text.index("restricted profile") < text.index("heads-up display")


# ── the envelope validates the hint ──────────────────────────────────────────

def _wake_body(**extra) -> dict:
    import base64
    return {"event": "wake", "node_id": "g2", "audio_base64": base64.b64encode(b"\x01\x00" * 100).decode(),
            **extra}


def test_the_envelope_accepts_the_two_modes_and_absence():
    assert parse_envelope(_wake_body(output_mode="hud")).output_mode == "hud"
    assert parse_envelope(_wake_body(output_mode="tts")).output_mode == "tts"
    assert parse_envelope(_wake_body()).output_mode is None


def test_the_envelope_refuses_an_unknown_mode_by_name():
    try:
        parse_envelope(_wake_body(output_mode="markdown"))
        raise AssertionError("must refuse")
    except EnvelopeRefused as exc:
        assert exc.kind == "bad_output_mode"


def test_output_mode_is_not_origin():
    """The hint parses; an origin field is still refused by name — the two must never mix."""
    try:
        parse_envelope(_wake_body(output_mode="hud", origin="terminal"))
        raise AssertionError("must refuse")
    except EnvelopeRefused as exc:
        assert exc.kind == "origin_not_a_field"