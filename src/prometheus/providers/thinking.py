"""Whether a model thinks before it answers: the owner's setting, what is sent for it, and what the server makes of it.

The setting is ``thinking: auto | on | off``, one per server of the owner's (``model.thinking`` for the main model,
``backends.<name>.thinking`` for a saved machine). ``auto`` is what each engine was sent before there was a setting.
Short calls Prometheus makes for itself are always asked not to think. :func:`wanted` is the one place that decides.

There is no one field for it on servers that speak OpenAI's chat format. vLLM, TensorFold and llama.cpp read ``chat_template_kwargs``; LM Studio reads only
``reasoning_effort``; each answers 200 and keeps thinking when it gets just the field it does not read (measured
2026-12-31). So both are sent together.

A server may refuse a field it does not know. Then that field alone is dropped and the other stays, in the order of
``STEPS``: dropping both at once would turn thinking back on with nobody told.

Whether the switch works on a model is found out by looking at answers (``providers.thinking_check``), and kept here.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import httpx

log = logging.getLogger(__name__)

AUTO, ON, NEVER = "auto", "on", "off"
#: The old ``suppress_thinking: true`` on an engine that did not read it: chats don't think, coding runs are as before.
CHATS_OFF = "chats_off"
SETTINGS = (AUTO, ON, NEVER)

OFF: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
SWITCHED_ON: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": True}}

#: What is tried, in order, until the server takes it.
Steps = tuple[tuple[str, ...], ...]
STEPS: Steps = (
    ("chat_template_kwargs", "reasoning_effort"),
    ("chat_template_kwargs",),
    ("reasoning_effort",),
    (),
)
ON_STEPS: Steps = (("chat_template_kwargs",), ())

#: The refusal is about a field: it names one of ours, or says in general that a field is not known.
_NAMES_A_FIELD = re.compile(
    r"reasoning|think|chat_template|extra (?:input|field|param|key)"
    r"|(?:unknown|unrecogni[sz]ed|unexpected|unsupported|additional) (?:\w+ )?(?:field|param|argument|key|propert)",
    re.IGNORECASE,
)
#: The refusal is about something else, which leaving a field out cannot help.
_SOMETHING_ELSE = re.compile(
    r"context (?:length|size|window)|tokens|exceed|too (?:long|large|big|many)|image|picture|vision|multi-?modal"
    r"|(?:not|failed|unable|cannot|can't|no)\b.{0,40}\b(?:load|found|exist|memory)", re.IGNORECASE)


#: What a side call gets on top where thinking can't be turned off, so that an answer still fits behind the thinking.
ROOM_TO_THINK = 1_024


def parse_setting(value: Any) -> str | None:
    """``thinking:`` as written; None when it is not there. YAML reads a bare ``on`` or ``off`` as true or false."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return ON if value else NEVER
    word = str(value).strip().lower()
    if word not in SETTINGS:
        raise ValueError(f"thinking must be auto, on or off, not {str(value)[:40]!r}")
    return word


def written_setting(section: Mapping[str, Any]) -> str | None:
    """A section's ``thinking``. A word that is none of the three counts as not there, and the daemon still starts."""
    try:
        return parse_setting(section.get("thinking"))
    except ValueError as exc:
        log.error("%s; using auto", exc)
        return None


def setting_from_config(config: Mapping[str, Any]) -> str | None:
    """A provider config's ``thinking``, else what the old ``suppress_thinking`` means on an engine that never read it."""
    new = written_setting(config)
    if new is not None or config.get("suppress_thinking") is None:
        return new
    return CHATS_OFF if config.get("suppress_thinking") else ON


def server_key(provider: str, base_url: str) -> str:
    """One name for a server however its address is written: with or without a last ``/`` or ``/v1``."""
    url = base_url.rstrip("/")
    return f"{provider} {url.removesuffix('/v1').rstrip('/')}"


def wanted(setting: str | None, request: Any) -> bool | None:
    """Ask for thinking (True), for none (False), or send what the engine was always sent (None).

    In this order: the check's own questions, side calls, a flag on one run (``--suppress-thinking``), the setting. A
    coding run sends ``suppress_thinking=False`` for "as this engine does by default", so that is no wish of its own.
    """
    if request.thinking is not None:
        return {ON: True, NEVER: False}.get(request.thinking)
    if request.side_call or request.suppress_thinking is True or setting == NEVER:
        return False
    if setting == ON:
        return True
    return False if setting == CHATS_OFF and request.suppress_thinking is None else None


def off_fields(names: tuple[str, ...]) -> dict[str, Any]:
    """The request fields *names* stand for, as new objects."""
    return {name: dict(OFF[name]) if isinstance(OFF[name], dict) else OFF[name] for name in names}


def refusal_kind(exc: httpx.HTTPStatusError) -> str:
    """``"field"`` when the server says a field is the trouble, ``"unclear"`` when it does not say what is, else ``""``."""
    if exc.response.status_code not in (400, 422):
        return ""
    try:
        body = exc.response.text
    except Exception:  # noqa: BLE001 - an unread body says nothing
        body = ""
    if _NAMES_A_FIELD.search(body):
        return "field"
    return "" if _SOMETHING_ELSE.search(body) else "unclear"


# ── what is known about each model ───────────────────────────────────────────

WORKS, ALWAYS_ON, ALWAYS_OFF, REFUSED, UNKNOWN = "works", "always_on", "always_off", "refused", "unknown"


@dataclass(frozen=True)
class Switch:
    """Does the switch work on one model of one server? *default*: does it think when it is asked for nothing."""

    result: str = UNKNOWN
    default: bool | None = None
    checked_at: float | None = None
    reason: str = "no_reply_yet"


_known: dict[tuple[str, str], Switch] = {}
_lock = threading.Lock()


def switch_of(server: str, model: str) -> Switch:
    return _known.get((server, model)) or Switch()


def record(server: str, model: str, switch: Switch) -> None:
    with _lock:
        _known[(server, model)] = replace(switch, checked_at=time.time())


def drop(server: str, model: str) -> None:
    with _lock:
        _known.pop((server, model), None)


#: Who used each server last, when, for a server that does not say what it has in memory.
_last_use: dict[str, tuple[str, float]] = {}


def note_use(server: str, model: str) -> None:
    _last_use[server] = (model, time.monotonic())


def last_use(server: str) -> tuple[str, float]:
    """The model a server was last asked for, and how many seconds ago. ("", inf) for a server not used yet."""
    model, at = _last_use.get(server, ("", float("-inf")))
    return model, time.monotonic() - at


def thought(message: Any) -> bool:
    """Is there thinking in this reply? Also as plain text, which is where vLLM leaves it without a thinking parser."""
    from prometheus.engine.messages import ThinkingBlock

    if any(isinstance(b, ThinkingBlock) and b.thinking.strip() for b in message.content):
        return True
    text = message.text
    if "</think>" in text:
        return bool(text.split("</think>")[0].replace("<think>", "").strip())
    return text.lstrip().startswith("<think>") and bool(text.replace("<think>", "").strip())


def _not_about_the_tag(text: str) -> bool:
    """A chat can be about ``</think>``. Real thinking comes first in the reply, and the tag that ends it ends or begins
    a line. Often only that one is there, because the prompt already holds the first."""
    before, tag, after = text.strip().partition("</think>")
    first = before.startswith("<think>") or "<think>" not in before
    return not tag or (first and (before.endswith("\n") or after.startswith("\n")))


def saw_thinking(server: str, model: str, message: Any, *, apart: bool = False) -> None:
    """A reply that was asked not to think: when it did all the same, the switch does not turn this model off.
    *apart*: the server sent thinking that is not on the message."""
    if not apart and not (thought(message) and _not_about_the_tag(message.text)):
        return
    known = switch_of(server, model)
    if known.result not in (ALWAYS_ON, REFUSED):
        log.warning("%s thinks although it was asked not to (%s)", model or "The model", server.split(" ")[0])
        record(server, model, Switch(ALWAYS_ON, True, reason=""))


def room_for(server: str, model: str, request: Any) -> int:
    """More reply tokens for a side call to a model that will think anyway."""
    return ROOM_TO_THINK if request.side_call and switch_of(server, model).result in (ALWAYS_ON, REFUSED) else 0


# ── cloud models ─────────────────────────────────────────────────────────────
# A cloud service is sent no field to turn thinking off, so a model there that thinks spends a side call's small limit
# (a title asks for 24 tokens) before the answer's first word. Its side calls get ROOM_TO_THINK more, and nothing else
# in the request changes.

#: Cloud models that think on every call Prometheus makes, as their makers' own pages say (read 2027-01-01).
#: Moonshot: K3 always thinks. Kimi Code: its K3 models refuse thinking off. Google: reasoning can't be turned off on
#: Gemini 3 or 4, and gemini-2.5-pro is now answered by gemini-3.8-flash. Z.ai: glm-5.4 always thinks. Alibaba:
#: qwen4-max thinks unless asked not to. OpenAI: gpt-6.2-sol refuses ``reasoning_effort: none``.
CLOUD_THINKERS: dict[str, re.Pattern[str]] = {
    "kimi": re.compile(r"(?:kimi-)?k3(?:[.-].*)?"),
    "gemini": re.compile(r"gemini-(?:[34](?:\.\d+)?-.+|helium.*|2\.5-pro.*)"),
    "glm": re.compile(r"glm-5\.4"),
    "qwen": re.compile(r"qwen4-max"),
    "openai": re.compile(r"gpt-6\.2-sol"),
}

#: (server, model) pairs on a cloud service whose replies have carried thinking, for the process.
_cloud_thinks: set[tuple[str, str]] = set()


def cloud_thinks(provider: str, server: str, model: str) -> bool:
    """Does this cloud model think on every call: its maker says so, or one of its replies has?"""
    pattern = CLOUD_THINKERS.get(provider)
    return bool(pattern and pattern.fullmatch(model.strip().lower())) or (server, model) in _cloud_thinks


def saw_cloud_thinking(server: str, model: str, message: Any) -> None:
    """A cloud reply that carried thinking: the model's side calls get room from now on."""
    if (server, model) in _cloud_thinks or not thought(message):
        return
    with _lock:
        _cloud_thinks.add((server, model))
    log.info("%s thinks before it answers (%s); its side calls get %d more reply tokens",
             model or "The model", server.split(" ")[0], ROOM_TO_THINK)


def cloud_room_for(provider: str, server: str, model: str, request: Any) -> int:
    """More reply tokens for a side call to a cloud model that thinks on every call."""
    return ROOM_TO_THINK if request.side_call and cloud_thinks(provider, server, model) else 0


class Taken:
    """Which of the fields each model's server takes, learned from its refusals. One per wish, for the process."""

    def __init__(self, think: bool) -> None:
        self.think = think
        self.steps = ON_STEPS if think else STEPS
        self._step: dict[tuple[str, str], int] = {}

    def step(self, server: str, model: str) -> int:
        return self._step.get((server, model), 0)

    def forget(self, server: str, model: str) -> None:
        self._step.pop((server, model), None)

    def fields(self, step: int) -> dict[str, Any]:
        return {name: dict(SWITCHED_ON[name]) for name in self.steps[step]} if self.think else off_fields(self.steps[step])

    def learn(self, server: str, model: str, step: int) -> None:
        """*server* refused the steps before *step*, naming a field, and answered this one."""
        if self._step.get((server, model), 0) == step:
            return
        self._step[(server, model)] = step
        name, switch = model or "its model", "on" if self.think else "off"
        if self.steps[step]:
            log.info("%s refuses a field that turns thinking off for %s; asking with %s from now on",
                     server.split(" ")[0], name, self.steps[step][0])
            return
        log.warning("%s refuses every field that turns thinking %s for %s%s", server.split(" ")[0], switch, name,
                    "" if self.think else ", so its titles, summaries and memory calls may think first")
        if not self.think:
            record(server, model, Switch(REFUSED, reason=""))


ASK_OFF, ASK_ON = Taken(think=False), Taken(think=True)


def forget_everything() -> None:
    """Back to a process that has met no server. For tests."""
    _known.clear()
    _last_use.clear()
    ASK_OFF._step.clear()
    ASK_ON._step.clear()
