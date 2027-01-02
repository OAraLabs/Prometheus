"""Says when a server has given its model less room than Prometheus needs, and when it left text out unasked.

LM Studio loads a model when it is first used, and with a small context window unless the owner sets another: 8,192
tokens (2026-12-31), where Prometheus's own instructions and tools take about 8,000. Then the first reply is empty, or
every message is refused as "too long" with advice that cannot help. And when a chat is bigger than the window, LM
Studio drops the oldest messages and answers as if it had read them. So setup, ``oara doctor`` and the chat say it, in
the same words. How LM Studio loads a model stays the owner's to set.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from prometheus.providers.local_probe import MIN_WINDOW

_LM_STUDIO = "In LM Studio, set the model's context length to {need:,} or more and load it again"
_OTHERS = "Start it with a context window of {need:,} or more"
#: LM Studio reported less than this share of what was sent, or this much less than it usually does in the same chat.
READ_TOO_LITTLE = 0.5
LESS_THAN_USUAL = 0.8
#: Below this many tokens the estimate is too rough to say so.
WORTH_COMPARING = 8_000


def _label(provider: str) -> str:
    from prometheus.providers.backends import ENGINE_NAMES

    return ENGINE_NAMES.get(provider, "The model server") if provider != "openai_compatible" else "The model server"


def small_window_text(provider: str, window: int | None) -> str:
    """What is wrong and what to do about it, or "" for a window that will do.

    Ollama loads whatever window a request asks for, so what it has loaded now is no limit.
    """
    if not window or window >= MIN_WINDOW or provider == "ollama":
        return ""
    todo = _LM_STUDIO if provider == "lm_studio" else _OTHERS
    return (f"{_label(provider)} loaded this model with {window:,} tokens of context, and Prometheus needs "
            f"{MIN_WINDOW:,}. {todo.format(need=MIN_WINDOW)}.")


NOT_LOADED_TEXT = (
    "LM Studio has not loaded a model yet, and the context length it usually gives one is too small for Prometheus. "
    f"Set the model's context length to {MIN_WINDOW:,} or more in LM Studio before you chat."
)


def read_too_little(provider: str, read: int, sent: int, usual: float = 0.0) -> bool:
    """Does it look as if LM Studio cut this chat? *sent* is an estimate, *usual* the share it read of it before.

    Only a suspicion: text with long runs of spaces or dashes also counts for less than it is estimated at. So the window
    is read again before anything is claimed (:func:`would_fit`).
    """
    return (provider == "lm_studio" and read > 0 and sent >= WORTH_COMPARING
            and read < sent * max(READ_TOO_LITTLE, usual * LESS_THAN_USUAL))


def would_fit(window: int | None, sent: int, usual: float = 0.0) -> bool:
    """All of it fits in *window*, so nothing was left out."""
    return bool(window) and sent * max(1.0, usual) < (window or 0) * 0.9


def left_out_text(read: int, sent: int) -> str:
    return (f"LM Studio read only about {read:,} of the {sent:,} tokens it was sent and left out the rest without "
            "saying so, so this answer may have missed things. Start a new chat, or give the model a bigger context length.")


def setup_note(config: Mapping[str, Any]) -> str:
    """What setup prints about the main server's window; "" when there is nothing to do. Never stops setup."""
    try:
        return "\n".join(text for name, good, text in rows({"model": config.get("model") or {}}) if not good)
    except Exception:  # noqa: BLE001
        return ""


def rows(config: Mapping[str, Any], *, timeout: float = 3.0) -> list[tuple[str, bool, str]]:
    """``(server, good, what to say)`` for the main server and each saved home machine that answers. Only reads."""
    import asyncio

    from prometheus.providers.backends import BackendRegistry

    registry = BackendRegistry.from_config(config)
    registry.timeout_s = timeout
    out: list[tuple[str, bool, str]] = []
    for name, status in asyncio.run(registry.probe_all(force=True)).items():
        if not status.ok:
            continue
        if status.n_ctx:
            wrong = small_window_text(status.provider, status.n_ctx)
            out.append((name, not wrong, wrong or f"{status.n_ctx:,} tokens"))
        elif status.provider == "lm_studio":
            out.append((name, False, NOT_LOADED_TEXT))
    return out
