"""Finds out whether the thinking switch works on a model, by asking it three short questions and looking at the answers.

A server that ignores a field answers 200 and thinks anyway, so "not refused" proves nothing. The questions are the
same one three times: with nothing said about thinking, with thinking off, and with it on. They go through the client
the chats use, so what is tried is what a chat sends.

**It never wakes a machine, loads a model or pushes one out of memory.** It runs

* for a main model on llama.cpp, vLLM or TensorFold once that server says its one model is there, unless it runs on a
  saved machine;
* for every other server after the first real reply, for the model that just answered, and only while that model is
  still the one in memory (:func:`in_memory`).

Only the daemon runs it (:func:`start`). Results are in ``providers.thinking``, by server and model.

Source: novel code for Prometheus, 2027-01-01.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection
from contextlib import aclosing
from typing import Any

import httpx

from prometheus.providers.base import OUTPUT_LIMIT_STOPS, ApiMessageCompleteEvent, ApiMessageRequest
from prometheus.providers.thinking import (
    ALWAYS_OFF,
    ALWAYS_ON,
    ASK_OFF,
    ASK_ON,
    REFUSED,
    UNKNOWN,
    WORKS,
    Switch,
    drop,
    last_use,
    record,
    switch_of,
    thought,
)

log = logging.getLogger(__name__)

QUESTION = "What is 17 plus 4? Answer with the number only."
MAX_TOKENS = 64
#: For one question. A busy server answers it after what it is doing now.
TIMEOUT_S = 90.0
#: How often a server that was not up yet with the daemon is looked at, and for how long. After that a reply does it.
LOOK_S, LOOKS = 15.0, 120
#: How often a model is asked again, after further replies, when nothing could be told from its answers.
TRIES = 3
#: How long after a reply a server that does not say what is loaded still has it. Ollama unloads after five minutes.
STILL_THERE_S = 240.0

#: These load one model when they start.
ONE_MODEL = frozenset({"llama_cpp", "vllm", "tensorfold"})


def may_ask(provider: Any) -> bool:
    """One of the owner's own servers? Nobody else's is sent a made-up question."""
    if not getattr(provider, "thinking_server", ""):
        return False
    own = getattr(provider, "is_own_server", None)
    return bool(own()) if callable(own) else True


async def in_memory(provider: Any, model: str) -> bool | None:
    """Does the server have *model* loaded now? None when it can't be told. Only reads; loads nothing."""
    kind, root = provider.thinking_server.split(" ", 1)
    path = {"ollama": "/api/ps", "lm_studio": "/api/v0/models"}.get(kind, "/v1/models")
    from prometheus.providers.backend_settings import maybe_pin_async_client
    from prometheus.user_agent import with_user_agent

    bearer = getattr(provider, "_resolve_bearer", None)
    headers = {"Authorization": f"Bearer {bearer()}"} if callable(bearer) else dict(getattr(provider, "_auth", None) or {})
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(headers), follow_redirects=False) as client:
            maybe_pin_async_client(client)
            resp = await client.get(root + path)
            resp.raise_for_status()
            body = resp.json()
            rows = [r for r in body.get("models" if kind == "ollama" else "data") or [] if isinstance(r, dict)]
    except Exception as exc:  # noqa: BLE001 - down, or still loading
        log.debug("what %s has loaded could not be read (%s)", kind, type(exc).__name__)
        return False
    if kind == "ollama":
        return any(r.get("name") in (model, f"{model}:latest") for r in rows)
    if kind == "lm_studio":
        return any(r.get("state") == "loaded" and model in ("", r.get("id")) for r in rows)
    mine = [r for r in rows if r.get("id") == model] or (rows if len(rows) == 1 else [])
    if kind not in ONE_MODEL or not mine:
        return None
    # A program in front of several servers, and llama.cpp's own router, list models they would have to load.
    status = mine[0].get("status")
    if isinstance(status, dict):
        return status.get("value") == "loaded"
    alone = len(rows) == 1 and mine[0].get("owned_by") != "llama-swap"
    return True if alone or kind == "vllm" else None


class _OtherModel(Exception):
    """Another model of the same server was used meanwhile, so asking on could load this one again."""


async def _ask(provider: Any, model: str, think: str) -> tuple[bool | None, bool | None]:
    """(did it think, what was asked and taken). "Did it think" is None when it can't be told: a reply that is cut
    off without a sign of thinking is either thinking aloud or a model that talks too much."""
    from prometheus.engine.messages import ConversationMessage, TextBlock

    if last_use(provider.thinking_server)[0] not in ("", model):
        raise _OtherModel
    request = ApiMessageRequest(
        model=model, messages=[ConversationMessage(role="user", content=[TextBlock(text=QUESTION)])],
        max_tokens=MAX_TOKENS, thinking=think)
    async with asyncio.timeout(TIMEOUT_S), aclosing(provider.stream_message(request)) as events:  # type: ignore[type-var]
        async for event in events:
            if isinstance(event, ApiMessageCompleteEvent):
                seen: bool | None = event.thought_apart or thought(event.message)
                if not seen and (event.stop_reason in OUTPUT_LIMIT_STOPS or not event.message.text.strip()):
                    seen = None
                return seen, event.thinking_asked
    return None, None


def verdict(nothing: bool | None, off: bool | None, on: bool | None, off_taken: bool) -> Switch:
    """What the three answers mean. Thinking was seen (True), was not there (False), or can't be told (None)."""
    if off:
        return Switch(ALWAYS_ON if off_taken else REFUSED, True, reason="")
    if off is None:
        return Switch(UNKNOWN, nothing, reason="unclear")
    if nothing is False and on is False:
        return Switch(ALWAYS_OFF, False, reason="")
    return Switch(WORKS, nothing is not False, reason="")


async def check(provider: Any, model: str) -> Switch:
    """Ask the three questions now and keep what they say. The caller has made sure that *model* is loaded."""
    from prometheus.engine import pause

    server = provider.thinking_server
    before = switch_of(server, model)
    if pause.current() is not None:
        return before
    for taken in (ASK_OFF, ASK_ON):
        taken.forget(server, model)   # it may take now what it refused before
    try:
        nothing, _ = await _ask(provider, model, "default")
        off, asked = await _ask(provider, model, "off")
        on, _ = await _ask(provider, model, "on") if not off else (None, None)
        found = verdict(nothing, off, on, asked is False)
    except Exception as exc:  # noqa: BLE001 - a question nobody answered is recorded, never fatal
        log.info("the thinking check of %s got no answer (%s)", model or "the model", type(exc).__name__)
        found = Switch(reason="no_answer")
    if found.result == UNKNOWN and before.result != UNKNOWN:
        return before   # nothing new about a model that was answered for
    record(server, model, found)
    log.info("Thinking switch of %s (%s): %s", model or "the model", server.split(" ")[0], found.result)
    return found


class _Checks:
    def __init__(self) -> None:
        self._running: dict[str, asyncio.Task[Any]] = {}     # one at a time per server
        self._tries: dict[tuple[str, str], int] = {}
        self._served: dict[tuple[str, str], str] = {}        # who really answered when it was last checked

    def after_reply(self, provider: Any, model: str, served: str | None) -> None:
        if not may_ask(provider):
            return
        server = provider.thinking_server
        key = (server, model)
        if served and self._served.setdefault(key, served) != served:
            drop(server, model)          # another model answers under this name now
            self._tries.pop(key, None)
            self._served[key] = served
        if switch_of(server, model).result != UNKNOWN or self._tries.get(key, 0) >= TRIES:
            return
        if (running := self._running.get(server)) is not None and not running.done():
            return
        self._tries[key] = self._tries.get(key, 0) + 1
        self._running[server] = asyncio.create_task(self._look(provider, model), name="thinking-check")

    async def _look(self, provider: Any, model: str) -> None:
        try:
            there = await in_memory(provider, model)
            if there or (there is None and last_use(provider.thinking_server)[0] == model):
                await check(provider, model)
        except Exception:  # noqa: BLE001 - a check that could not run is run after another reply
            log.warning("the thinking check could not run", exc_info=True)

    async def at_start(self, provider: Any, model: str) -> None:
        """Wait until the main model's server has its one model, and ask then."""
        for _ in range(LOOKS):
            if switch_of(provider.thinking_server, model).result != UNKNOWN:
                return
            if await in_memory(provider, model):
                self._tries[(provider.thinking_server, model)] = 1
                await check(provider, model)
                return
            await asyncio.sleep(LOOK_S)


# Set in the daemon only: a terminal chat or a coding worker is over before anybody reads the answer.
_CHECKS: _Checks | None = None


def start(provider: Any, model: str, saved: Collection[str] = ()) -> asyncio.Task[Any] | None:
    """Turn the checks on, and look at the main model where that loads nothing. The task of that look, or None.

    *saved* names the servers of the owner's saved machines. Nothing looks at those before a first real reply, also
    not when the main model runs on one."""
    global _CHECKS
    _CHECKS = _Checks()
    server = getattr(provider, "thinking_server", "")
    if may_ask(provider) and server.split(" ")[0] in ONE_MODEL and server not in saved:
        return asyncio.create_task(_CHECKS.at_start(provider, model), name="thinking-check-at-start")
    return None


def stop() -> None:
    global _CHECKS
    _CHECKS = None


def after_reply(provider: Any, model: str, served: str | None = None) -> None:
    """A turn ended with this model's answer. Nothing waits for the check, and nothing that goes wrong in it is felt."""
    if _CHECKS is None:
        return
    try:
        _CHECKS.after_reply(provider, model, served)
    except Exception:  # noqa: BLE001 - never worth a turn
        log.debug("the thinking check could not be started", exc_info=True)


async def check_again(provider: Any, model: str) -> tuple[Switch, str]:
    """The owner asked for it now. ``(result, why it was not done)``; the second is "" when it was done."""
    from prometheus.engine import pause

    server = provider.thinking_server
    known = switch_of(server, model)
    if not may_ask(provider):
        return known, "not_home"
    if pause.current() is not None:
        return known, "paused"
    there = await in_memory(provider, model)
    if there is None:
        used, ago = last_use(server)
        there = used == model and ago < STILL_THERE_S
    if not there:
        return known, "not_loaded"
    found = await check(provider, model)
    return found, found.reason
