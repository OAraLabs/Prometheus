"""Abstract model provider interface.

Replaces OpenHarness's SupportsStreamingMessages Protocol (which was coupled to
anthropic.AsyncAnthropic) with a proper ABC that any provider can implement.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from prometheus.engine.messages import ConversationMessage
from prometheus.engine.usage import UsageSnapshot


@dataclass(frozen=True)
class ApiMessageRequest:
    """Input parameters for a model invocation."""

    model: str
    messages: list[ConversationMessage]
    system_prompt: str | None = None
    max_tokens: int = 4096
    tools: list[dict[str, Any]] = field(default_factory=list)
    # Per-call override for the provider's thinking-suppression default.
    # ``None`` (the default) means "use provider's configured default" —
    # currently True for LlamaCppProvider. Set to ``False`` to opt a call
    # back INTO chain-of-thought (e.g. a task that wants reasoning_content).
    suppress_thinking: bool | None = None
    # Per-call no-tools turn (Sprint B / Piece 2 — chat mode): when True the model is offered
    # NO tools. run_loop empties the tool schema (prompt + payload) AND providers drop any
    # tool-calling grammar (the llama.cpp GBNF) so the turn is structurally tool-free at every
    # tier, not just tool-free-in-practice. Default False = today's behavior, untouched.
    suppress_tools: bool = False
    # Per-call tool_choice (force-search): "auto" | "none" | "required" | {"tool": "<name>"}.
    # Generalizes suppress_tools (none == suppress) into a four-state lever the provider
    # translates per tier — local GBNF grammar SELECTION, cloud native tool_choice. Default
    # "auto" = today's agent path. See prometheus.api.tool_choice.
    tool_choice: Any = "auto"
    # The context window the caller budgeted this request for, in tokens; None
    # when it did not size one. A server that loads its window per request
    # (Ollama's ``options.num_ctx``) is asked for exactly this, so the window
    # served is the window budgeted. Every other provider ignores it.
    context_window: int | None = None
    # A short call Prometheus makes for itself (a title, a summary, memory, a
    # picture's description) rather than a turn somebody waits on. Its answer
    # limit is small, so a model that thinks first can spend all of it and
    # answer nothing: vLLM, LM Studio, TensorFold and a plain OpenAI-style
    # server are asked not to think (``providers.thinking``). llama.cpp and
    # Ollama already are, by ``suppress_thinking``.
    side_call: bool = False
    # Only for the questions that find out what a model does with the switch
    # (``providers.thinking_check``): "on", "off", or "default" to send nothing
    # about it. Wins over the setting and every flag above.
    thinking: str | None = None


@dataclass(frozen=True)
class ApiTextDeltaEvent:
    """Incremental text produced by the model."""

    text: str


@dataclass(frozen=True)
class ApiMessageCompleteEvent:
    """Terminal event containing the full assistant message."""

    message: ConversationMessage
    usage: UsageSnapshot
    stop_reason: str | None = None
    # Count of tool-call entries the provider DROPPED because they arrived
    # structurally empty (no function name) — the malformed_empty guard at
    # the parse boundary. The agent loop uses this to give the model
    # structured feedback instead of silently ending the turn.
    dropped_malformed: int = 0
    # What the server said actually served this call, echoed in its own
    # response (`{"model": ...}` on both the buffered and streaming shapes).
    # Ground truth per call, as opposed to the name the caller requested at
    # construction time — which for six out-of-daemon harnesses is a config
    # string that stopped matching reality when the server was swapped.
    # None for providers that do not echo one; callers must tolerate that.
    served_model: str | None = None
    # Ids of the tool_use blocks whose arguments did not read as a JSON object
    # (the block carries ``{}`` in their place), plus the reply's last call when
    # the output limit stopped the reply before any of its arguments arrived.
    # The loop never runs these: it answers each with an error saying the call
    # was cut off at the output limit, or that its arguments were not valid
    # JSON. Before, the ``{}`` went to the tool, which answered "Field
    # required", and the model, never told it had run out of room, sent the
    # same oversized call again.
    unreadable_tool_calls: tuple[str, ...] = ()
    # Of those, the file each was for, by id, where the arguments got that far:
    # a later call for the same file makes a cut one good, another file's does not.
    unreadable_targets: dict[str, str] = field(default_factory=dict)
    # What this call asked about thinking and the server took: False for none,
    # True for some; None when nothing was asked, or the client does not say.
    thinking_asked: bool | None = None
    # The server sent thinking that this client keeps off the message (llama.cpp).
    thought_apart: bool = False


ApiStreamEvent = ApiTextDeltaEvent | ApiMessageCompleteEvent

# What each wire calls a reply the output limit stopped: OpenAI-shape servers
# (the compatible clouds, llama.cpp, Ollama) say "length", Anthropic says
# "max_tokens". Not every server says it: DashScope reported "tool_calls" on
# five qwen3.8-max replies cut at 4096 inside a write_file call (2026-10-15), so
# the loop also counts output tokens at the cap as a stop at the limit.
OUTPUT_LIMIT_STOPS = frozenset({"length", "max_tokens"})


def reads_as_object(raw_arguments: object) -> bool:
    """Do a tool call's streamed arguments read as a JSON object?

    A dict already is one (Ollama's native shape). Empty or whitespace counts:
    a finished call with no arguments streams nothing and means ``{}``.
    """
    if isinstance(raw_arguments, dict):
        return True
    if raw_arguments is None:
        return True
    if not isinstance(raw_arguments, str):
        return False
    if not raw_arguments.strip():
        return True
    try:
        return isinstance(json.loads(raw_arguments), dict)
    except json.JSONDecodeError:
        return False


class ModelProvider(ABC):
    """Abstract base class for all model providers.

    Concrete implementations: StubProvider (llama.cpp/OpenAI-compatible),
    OllamaProvider, etc.
    """

    supports_vision: bool = False
    # Whether the served model takes pictures: True, False, or None when nobody has said. ``supports_vision`` is
    # False for both of the last two (it is permission to SEND an image block); this one tells a model that
    # cannot see from one that was never asked, so only the first is not tried.
    can_see: bool | None = None
    # Whether a message already in OpenAI's form (a dict) can be handed over as it is. False: this provider writes
    # its own form, and takes ``ConversationMessage`` only.
    takes_openai_messages: bool = True
    api_enforced_structure: bool = False
    # The registry key that builds this provider ("anthropic", "ollama", ...).
    # The loop reads it to tell the router which provider just failed, so every
    # concrete class sets it; the OpenAI-compatible class, which serves many
    # keys, sets it per instance.
    provider_name: str = ""
    # What the served chat template does with tools — DETECTED by
    # ``detect_tool_template`` on the local providers (llama.cpp ``/props``,
    # ollama ``/api/show``), an ``adapter.tier.ToolTemplate``; None until a
    # probe ran. It decides the adapter tier for a model the registry does not
    # list (WP-X.28). Same posture as ``supports_vision``: recorded, not assumed.
    tool_template: Any = None
    # The route's own ``max_tokens`` from its config entry (slash_commands.<name>,
    # a router.fallback entry), or None when it sets none. Not sent as is: the
    # loop's output-cap resolver ranks it below a per-model override and clamps
    # it to the model's maximum (providers/output_caps.py).
    route_max_tokens: int | None = None
    # ``thinking:`` from the client's own config entry, None when it sets none
    # (``providers.thinking``). Read for every request, so a change the owner
    # makes in the app counts from the next message on.
    configured_thinking: str | None = None

    @property
    def thinking_server(self) -> str:
        """The name the thinking switch knows this client's server by; "" where there is no such switch (a cloud)."""
        return ""

    async def detect_vision(self) -> bool:
        """Probe whether the provider supports vision. Override in subclasses."""
        return False

    async def can_see_now(self) -> bool | None:
        """:attr:`can_see`, where a provider that DETECTED a no asks its server again first: it may have been
        restarted with a model that sees since then. No answer leaves the no. Changes nothing but ``can_see``."""
        return self.can_see

    def picture_refused(self) -> None:
        """The server refused a picture, though :attr:`supports_vision` says to send them. A provider that can ask
        its server again (:meth:`can_see_now`) keeps that as a no until the server says otherwise. Any other is sent
        the next message's pictures again: nothing would tell it that they are welcome."""

    @abstractmethod
    async def stream_message(
        self, request: ApiMessageRequest
    ) -> AsyncIterator[ApiStreamEvent]:
        """Stream a model response, yielding text deltas then a final complete event."""
