# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/engine/stream_events.py
# License: MIT
# Modified: renamed imports (openharness → prometheus)

"""Events yielded by the query engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from prometheus.engine.usage import UsageSnapshot
from prometheus.engine.messages import ConversationMessage


@dataclass(frozen=True)
class AssistantTextDelta:
    """Incremental assistant text."""

    text: str


@dataclass(frozen=True)
class AssistantTurnComplete:
    """Completed assistant turn."""

    message: ConversationMessage
    usage: UsageSnapshot
    #: Why the LOOP ended the turn (``turns.forced_stop_reason``: the #356
    #: context pre-flight, the iteration cap, ...); None when the model chose
    #: to stop. A worker reports a non-None one as not finished.
    stop_reason: str | None = None
    #: The model that ANSWERED this round: what the server reported, else the
    #: fallback that served it, else the model the round asked for. None on an
    #: ending the loop wrote itself, where no model answered.
    served_model: str | None = None


@dataclass(frozen=True)
class ProviderDegraded:
    """A terminal provider failure was served by the fallback instead (SPRINT-provider-fallback).

    Yielded so NON-CHAT clients learn the fact too. The chat surface already sees the degrade as
    text — the wrapper emits a notice delta and it lands in stored history — but a client that
    renders tool activity or status without reading reply prose would otherwise show a normal
    answer from a model nobody chose.

    `requested_model` is what the caller asked for and `served_model` is what actually answered;
    they are separate fields on purpose. Collapsing them is what made "why did my model change?"
    unanswerable and is the reason fallback was kept out of the router's decision path.
    """

    requested_model: str
    served_model: str
    provider_name: str
    reason: str


@dataclass(frozen=True)
class PicturesUnseen:
    """The person's new pictures went to the model in words, because it can't see them (``engine/pictures.py``).

    Yielded ahead of the reply, once per picture, for a surface that shows the chat: *notice* is the sentence for the
    person. The model was told in its own message.
    """

    notice: str


@dataclass(frozen=True)
class RoundDiscarded:
    """The round whose text was just streamed is DISCARDED (#772).

    Emitted when the degenerate-output guard drops a round: its visible text
    already went out as ``AssistantTextDelta`` events, but it is not part of
    the turn and is never saved. A consumer that accumulates streamed text
    (the web bridge's reply bubble, push summary and interrupt fallback)
    drops everything since the last completed round. Consumers that cannot
    retract (a terminal) may ignore it.
    """

    reason: str  # the guard test that fired: "control_bytes" | "letter_ratio"


@dataclass(frozen=True)
class DriftNotice:
    """The divergence check said "diverged" on several evaluations in a row: tell the person, once per turn.

    Only on a local route. It stops nothing: the turn carries on, and the person decides (the chat's Stop, or
    nothing). ``text`` is the one plain line to show; ``consecutive`` is how many evaluations in a row diverged
    when it was sent. Never added to the conversation: the model does not read it. Consumers that do not know it
    ignore it.
    """

    text: str
    consecutive: int


@dataclass(frozen=True)
class ToolExecutionStarted:
    """The engine is about to execute a tool."""

    tool_name: str
    tool_input: dict[str, Any]
    # Stable id correlating this start to its ToolExecutionCompleted — the
    # ToolUseBlock id (``toolu_<hex>``) the model assigned. Defaulted so older
    # construction sites keep working.
    tool_use_id: str = ""


@dataclass(frozen=True)
class ToolExecutionCompleted:
    """A tool has finished executing."""

    tool_name: str
    output: str
    is_error: bool = False
    # Same id as the matching ToolExecutionStarted (see above).
    tool_use_id: str = ""


StreamEvent = (
    AssistantTextDelta
    | AssistantTurnComplete
    | ToolExecutionStarted
    | ToolExecutionCompleted
)
