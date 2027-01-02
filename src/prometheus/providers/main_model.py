"""Which model a side call on the main provider is sent with.

LCM summaries and GEPA variants go to the main provider. Their config keys (``context.summary_model``,
``learning.gepa_model``) defaulted to ``default``, and that word was sent as the model's name. llama.cpp ignores the
name, so nobody noticed; vLLM looks it up and answers 404 for a model it does not serve, and so do Ollama and the
cloud APIs. Such a call is now sent the model a primary chat turn is sent, read at each call, so it is the
name the chat sends at that moment. A key that names a model still wins.

Nothing in the daemon changes that name while it runs: a new main model applies at the next start, and a server that
starts serving another model is reported, not followed (``daemon._model_identity_loop``). If that changes, side calls
follow without another change here.

Source: novel code for Prometheus, 2026-12-31.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

#: A model name, or something that gives the current one when asked.
ModelSource = str | Callable[[], str]

#: What a side-call key says when it means the main model: the template writes ``default``, and blank means the same.
_MEANS_MAIN = frozenset({"", "default"})


def named_model(value: object) -> str:
    """The model a side-call key names, or ``""`` when it means the main model (unset, blank or ``default``)."""
    name = str(value or "").strip()
    return "" if name in _MEANS_MAIN else name


def model_now(source: ModelSource | None) -> str:
    """The name *source* gives now: a string as it is, a callable asked."""
    if callable(source):
        source = source()
    return str(source or "")


def live_main_model(router: Any, fallback: str) -> Callable[[], str]:
    """The model a primary chat turn is sent with, read at each call.

    That is the router's ``primary_model`` (``ModelRouter._route_primary``), set when the router is built. A session
    moved to another model (``/claude``, ``/4090``) keeps the router's primary as it is, and side calls stay on the
    main provider, so they keep its model. *fallback* is the loop's own model, for a process with no router.
    """

    def _now() -> str:
        name = getattr(router, "primary_model", None) if router is not None else None
        return str(fallback if name is None else name)

    return _now
