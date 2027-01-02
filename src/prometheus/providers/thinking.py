"""Asking a model not to think first, on servers that speak OpenAI's chat format.

There is no one field for it. vLLM, TensorFold and llama.cpp read ``chat_template_kwargs``; LM Studio reads only
``reasoning_effort``; each answers 200 and keeps thinking when it gets just the field it does not read (measured
2026-12-31). So both are sent together.

A server may refuse a field it does not know. Then that field alone is dropped and the other stays, in the order of
``STEPS``: dropping both at once would turn thinking back on with nobody told.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

log = logging.getLogger(__name__)

OFF: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}

#: What is tried, in order, until the server takes it.
STEPS: tuple[tuple[str, ...], ...] = (
    ("chat_template_kwargs", "reasoning_effort"),
    ("chat_template_kwargs",),
    ("reasoning_effort",),
    (),
)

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


class ThinkingOff:
    """Which of the fields each model's server takes. One per client, learned from its refusals."""

    def __init__(self) -> None:
        self._step: dict[str, int] = {}

    def step(self, model: str) -> int:
        return self._step.get(model, 0)

    def learn(self, model: str, step: int, server: str) -> None:
        """*server* refused the steps before *step*, naming a field, and answered this one."""
        if self._step.get(model, 0) == step:
            return
        self._step[model] = step
        if STEPS[step]:
            log.info("%s refuses a field that turns thinking off for %s; asking with %s from now on",
                     server, model or "its model", STEPS[step][0])
        else:
            log.warning("%s refuses every field that turns thinking off for %s, so its titles, summaries and memory "
                        "calls may think first", server, model or "its model")
