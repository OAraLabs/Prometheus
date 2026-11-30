"""``GET /api/hello`` — the credential-free answer to "is there a Prometheus here, and what is it called".

A phone on the home network has no token and no address, so this is the first thing it can ask, and so
the most exposed route the daemon has. It therefore tells a stranger as little as it can and still be
useful: EXACTLY seven fields (``HELLO_FIELDS``), the same seven the mDNS TXT record carries
(``hello_txt``), so the two cannot drift and an eighth has to be argued for in review. The seventh, ``ic``, is one
small integer: the highest identity-challenge version this daemon speaks (``web/identity_challenge.py``), so a phone
can require v2 for an unpinned pairing before it sends anything. ``0`` in setup mode, which has no challenge route. A hint only: a relay can edit it, so the client
enforces the version on the challenge ANSWER, never on this. Never in it:
addresses, the OS, user names, the model, uptime, session or device counts, whether anyone is paired.

Two applications serve it, the configured daemon (``web/server.py``) and setup mode
(``web/setup_server.py``), and a client must not need to know which one it reached, so both build the
answer here. What the route does for itself, because it is public and the bearer gate does not apply:

* refuse a request that carries an ``Origin`` header (a web page; this is for apps), with no CORS
  headers on the refusal;
* limit each TCP peer to ``HELLO_PER_MINUTE`` requests (never ``X-Forwarded-For``: the caller writes it);
* send ``Cache-Control: no-store``, and never write to disk.

``fp`` is a display hint and ``pair`` says what a client can really do next, so it is never optimistic:
``approve`` only when the request routes are served, ``code`` in setup mode, ``token`` when only the API
token pairs a device, ``none`` when the daemon has no token at all.

Contract: docs/PAIRING-APPROVAL-API.md, section 3.2.

Source: novel code for Prometheus, 2026-10-08.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from prometheus.config.display_name import DEFAULT_NAME, clean_label, display_name
from prometheus.config.instance_key import instance_fingerprint
from prometheus.version import package_version
from prometheus.web.identity_challenge import HIGHEST_VERSION
from prometheus.web.source_limits import SourceLimiter

if TYPE_CHECKING:
    from fastapi import Request
    from fastapi.responses import JSONResponse

#: The answer, and the TXT record, are exactly these keys.
HELLO_FIELDS = ("v", "name", "agent", "fp", "pair", "tls", "ic")

#: Requests per minute per TCP peer.
HELLO_PER_MINUTE = 60
#: Requests per minute from all RELAYED peers together (``tailscale serve``, web/tailscale_serve.py): what still
#: bounds a local process forging a new tailnet address per request. A direct caller never counts toward it.
HELLO_CEILING_PER_MINUTE = 600
_WINDOW_SECONDS = 60.0

_NO_STORE = {"Cache-Control": "no-store"}


def new_limiter() -> SourceLimiter:
    """A limiter at the CURRENT ``HELLO_PER_MINUTE`` and ceiling (read here, so a test can change them)."""
    return SourceLimiter(HELLO_PER_MINUTE, _WINDOW_SECONDS, ceiling=HELLO_CEILING_PER_MINUTE)


def pair_mode(*, setup_mode: bool, auth_on: bool, approval: bool = False, code: bool = False) -> str:
    """What a client can do to join this daemon: ``approve``, ``code``, ``token`` or ``none``."""
    if setup_mode:
        return "code"
    if not auth_on:
        return "none"
    if approval:
        return "approve"
    if code:
        return "code"
    return "token"


def _agent_name(config: Mapping[str, Any] | None) -> str:
    system = config.get("system") if isinstance(config, Mapping) else None
    name = clean_label(system.get("name")) if isinstance(system, Mapping) else ""
    return name or DEFAULT_NAME


def build_hello(
    config: Mapping[str, Any] | None,
    *,
    setup_mode: bool = False,
    auth_on: bool = True,
    approval: bool = False,
    tls: bool = False,
) -> dict[str, Any]:
    """The seven fields. *config* is ``None`` in setup mode, where there is none yet.

    *approval* is whether this daemon serves ``POST /api/pair/requests``: the caller knows (the route is
    registered and ``pairing.requests_enabled`` is on), so hello says what is true rather than guessing.
    """
    return {
        "v": package_version(),
        "name": display_name(dict(config) if isinstance(config, Mapping) else None),
        "agent": _agent_name(config),
        "fp": instance_fingerprint(),
        "pair": pair_mode(setup_mode=setup_mode, auth_on=auth_on, approval=approval),
        "tls": bool(tls),
        "ic": 0 if setup_mode else HIGHEST_VERSION,
    }


def hello_txt(hello: Mapping[str, Any]) -> dict[str, str]:
    """The mDNS TXT dictionary for a hello answer: the same seven keys, every value a string.

    Raises :class:`ValueError` for a key outside ``HELLO_FIELDS`` or a missing one, so a field added to
    hello and not argued for here cannot reach the network by the other route.
    """
    extra = sorted(set(hello) - set(HELLO_FIELDS))
    missing = sorted(set(HELLO_FIELDS) - set(hello))
    if extra or missing:
        raise ValueError(f"unexpected hello fields {extra}, missing {missing}")
    return {
        key: (("1" if hello[key] else "0") if key == "tls" else str(hello[key]))
        for key in HELLO_FIELDS
    }


def hello_response(
    request: "Request",
    limiter: SourceLimiter,
    payload: Callable[[], dict[str, Any]],
) -> "JSONResponse":
    """The whole route: refuse a browser, limit the peer, answer with ``payload()``."""
    return guarded_response(request, limiter, lambda: (200, payload()))


def guarded_response(
    request: "Request",
    limiter: SourceLimiter,
    answer: Callable[[], tuple[int, dict[str, Any]]],
) -> "JSONResponse":
    """Hello's guard for any credential-free route: refuse a browser, limit the peer, then answer with
    ``answer()``'s ``(status, body)``. Never cached. The identity challenge shares it, and hello's limiter."""
    from fastapi.responses import JSONResponse

    if request.headers.get("origin"):
        return JSONResponse(
            status_code=400,
            content={"error": "browser_not_allowed",
                     "detail": "this route is for apps, not for a web page"},
            headers=_NO_STORE,
        )
    from prometheus.web.tailscale_serve import came_through_serve

    peer = request.client.host if request.client else "unknown"
    decision = limiter.check(peer, relayed=came_through_serve(request) is not None)
    if not decision.allowed:
        return JSONResponse(
            status_code=429,
            content={"error": "rate_limited", "reason": "hello",
                     "retry_after_seconds": decision.retry_after},
            headers={**_NO_STORE, "Retry-After": str(decision.retry_after)},
        )
    status, content = answer()
    return JSONResponse(content, status_code=status, headers=_NO_STORE)
