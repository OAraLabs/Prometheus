"""The Kimi (Moonshot) model catalog in one place: the current family, the default, what Moonshot is retiring, and
the request fields the K3 family refuses.

Read 2027-01-01 from Moonshot's own pages (platform.moonshot.ai redirects to platform.kimi.ai):

- platform.kimi.ai/docs/models: the current models are kimi-k3.2-flash, kimi-k3.1-pro, kimi-k3.1-pro-highspeed and
  kimi-k3 ("previous-generation flagship"). kimi-k2.6, kimi-k2.7-code and kimi-k2.7-code-highspeed are "No longer
  available to newly registered users; users registered before November 1 can continue using it. Deprecation
  expected in late December 2026."
- platform.kimi.ai/docs/pricing/chat: the prices below, every K3 model has a 1,048,576-token window, and "We plan to
  retire all K2 series models by the end of December 2026."
- platform.kimi.ai/docs/api/models-overview: on every K3 model temperature (1.0), top_p (0.95), n (1) and both
  penalties (0) are fixed, "passing any other value returns an error, so do not pass it explicitly"; ``thinking`` is
  "Not supported"; ``reasoning_effort`` takes only the levels in :data:`REASONING_EFFORTS`.
- platform.kimi.ai/docs/api/errors: a model that is "retired, non-existent, or not accessible to the current
  account" is answered 404 ``resource_not_found_error``, "Not found the model … or Permission denied".

Every other site that names a Kimi model as a default (the registry, the /kimi preset and its picker, setup, the CLI's
fast path) imports it from here, and tests/test_kimi_models.py holds them to it. Like ``anthropic_models`` it imports
nothing from Prometheus.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlsplit

# ── The current family ─────────────────────────────────────────────────────────────────────────────────────────
KIMI_FLASH = "kimi-k3.2-flash"
KIMI_PRO = "kimi-k3.1-pro"
KIMI_PRO_HIGHSPEED = "kimi-k3.1-pro-highspeed"
KIMI_K3 = "kimi-k3"
#: Newest first; the default first of all.
KIMI_CURRENT: tuple[str, ...] = (KIMI_FLASH, KIMI_PRO, KIMI_PRO_HIGHSPEED, KIMI_K3)

# ── The default ────────────────────────────────────────────────────────────────────────────────────────────────
# What /kimi, ``model.provider: kimi`` with no model, setup and the CLI's fast path use. K3.2 Flash: the price nearest
# to the kimi-k2.6 it replaces ($0.30/$1.20 per Mtok against $0.95/$4.00; K3.1 Pro is $2/$10), tool calls, the same
# 1M window as the rest of K3, and Moonshot builds it for many short agent steps. K3.1 Pro is one pick away.
KIMI_DEFAULT = KIMI_FLASH

# ── Retiring and retired ───────────────────────────────────────────────────────────────────────────────────────
# Closed to accounts made since 2026-11-01, and due to be retired by the end of December 2026. Never offered and never
# a default; the price table keeps them, so old usage rows still cost out.
KIMI_RETIRING: dict[str, str] = {
    "kimi-k2.6": "2026-12-31",
    "kimi-k2.7-code": "2026-12-31",
    "kimi-k2.7-code-highspeed": "2026-12-31",
}
# Already gone: Moonshot answers a request naming one with 404 "model not found" (changelog, 2026-05 and 2026-08).
KIMI_RETIRED: frozenset[str] = frozenset({
    "kimi-k2.5", "kimi-latest", "kimi-thinking-preview",
    "kimi-k2-0905-preview", "kimi-k2-0711-preview", "kimi-k2-turbo-preview",
    "kimi-k2-thinking", "kimi-k2-thinking-turbo",
    "moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k", "moonshot-v1-auto",
    "moonshot-v1-8k-vision-preview", "moonshot-v1-32k-vision-preview", "moonshot-v1-128k-vision-preview",
})

#: Moonshot's own API hosts: international and China (separate keys).
MOONSHOT_HOSTS: frozenset[str] = frozenset({"api.moonshot.ai", "api.moonshot.cn"})

# ── Request fields the K3 family refuses ───────────────────────────────────────────────────────────────────────
#: Fixed on every K3 model: any value but the fixed one is an error, so none is sent.
FIXED_FIELDS: tuple[str, ...] = ("temperature", "top_p", "n", "presence_penalty", "frequency_penalty")
#: Ways of turning thinking off: Moonshot's own ``thinking`` ("Not supported" on K3, which always thinks) and the two
#: that ``providers/thinking.py`` sends to a local server. None of them can turn K3's thinking off.
THINKING_OFF_FIELDS: tuple[str, ...] = ("thinking", "chat_template_kwargs", "enable_thinking")
#: The ``reasoning_effort`` levels each K3 model takes. Anything else ("none", which asks for no thinking) is refused.
REASONING_EFFORTS: dict[str, frozenset[str]] = {
    KIMI_FLASH: frozenset({"low", "medium", "high", "xhigh", "max"}),
    KIMI_PRO: frozenset({"low", "high", "max"}),
    KIMI_PRO_HIGHSPEED: frozenset({"low", "high", "max"}),
    KIMI_K3: frozenset({"low", "high", "max"}),
}


def _bare(model: str | None) -> str:
    return (model or "").strip().lower()


def is_k3(model: str | None) -> bool:
    """Is *model* one of Moonshot's K3 models, as their API names it (``kimi-k3``, ``kimi-k3.2-flash``, ...)?"""
    name = _bare(model)
    return name == KIMI_K3 or name.startswith(KIMI_K3 + ".") or name.startswith(KIMI_K3 + "-")


def drop_refused_fields(payload: dict[str, Any]) -> tuple[str, ...]:
    """Take out of *payload*, in place, every field its K3 model refuses. Returns the names taken out, () if none.

    Keyed on the model the request names, so it holds on every route that can reach one: the kimi provider, an
    ``openai_compatible`` address pointed at Moonshot, a side call, and a thinking setting asking for "off".
    """
    model = _bare(str(payload.get("model") or ""))
    if not is_k3(model):
        return ()
    dropped = [name for name in (*FIXED_FIELDS, *THINKING_OFF_FIELDS) if name in payload]
    effort = payload.get("reasoning_effort")
    levels = REASONING_EFFORTS.get(model, REASONING_EFFORTS[KIMI_K3])
    if effort is not None and effort not in levels:
        dropped.append("reasoning_effort")
    for name in dropped:
        payload.pop(name, None)
    return tuple(dropped)


def is_moonshot(provider_name: str | None, base_url: str | None) -> bool:
    """Does a request from this provider go to Moonshot's own API?"""
    if provider_name == "kimi":
        return True
    try:
        host = (urlsplit(base_url or "").hostname or "").lower()
    except ValueError:
        return False
    return host in MOONSHOT_HOSTS


def is_gone(model: str | None) -> bool:
    """A model Moonshot has retired, or is retiring."""
    name = _bare(model)
    return name in KIMI_RETIRING or name in KIMI_RETIRED


def _when(model: str) -> str:
    if _bare(model) in KIMI_RETIRING:
        return ("Moonshot closed the K2 models to accounts made since 1 November 2026, and was due to retire them "
                "at the end of December 2026")
    return "Moonshot has retired it"


def replacement_text(model: str) -> str:
    """What someone with *model* saved should do, in one paragraph. *model* is one :func:`is_gone` says yes to."""
    return (
        f"{model} is no longer available: {_when(model)}. Switch to {KIMI_DEFAULT}: pick it in the model list or "
        f"send /kimi {KIMI_DEFAULT} in this chat, and set slash_commands.kimi.model (or model.model, if Kimi is the "
        f"main model) to {KIMI_DEFAULT} in prometheus.yaml. {KIMI_PRO} is there for harder work."
    )


def saved_model_note(model: str | None) -> str:
    """A line for whoever just chose *model*, or "" when it is not one Moonshot is retiring or has retired."""
    if not model or not is_gone(model):
        return ""
    return f"Note: {replacement_text(model)}"


# Moonshot's wording for a model it will not serve. Its documented 404 says "Not found the model ... or Permission
# denied"; a 400 or 403 must also name the model, and a key's own model access policy is a different refusal.
_NOT_SERVED = re.compile(r"not found the model|no longer (?:available|offered|supported)|deprecated|retired"
                         r"|not (?:available|supported|offered) (?:to|for)", re.IGNORECASE)
_KEY_POLICY = re.compile(r"access policy", re.IGNORECASE)


def refuses_a_gone_model(model: str | None, status: int, body: str) -> bool:
    """Is this error Moonshot refusing *model* because it is retired, or closed to this account?

    Only for a model :func:`is_gone` names. A 404 from the chat endpoint is always about the model (the path is
    fixed). A 400 or 403 counts only when its message names the model and says it is not served, so an IP allowlist
    (403), a key's model access policy (403) or a bad request stays what it is.
    """
    if not is_gone(model) or status not in (400, 403, 404):
        return False
    if status == 404:
        return True
    try:
        data = json.loads(body) if body else None
    except ValueError:
        data = None
    err = data.get("error") if isinstance(data, dict) else None
    message = str(err.get("message") or "") if isinstance(err, dict) else ""
    return (_bare(model) in message.lower() and bool(_NOT_SERVED.search(message))
            and not _KEY_POLICY.search(message))


def config_warnings(config: dict[str, Any] | None) -> list[str]:
    """One sentence per place *config* saves a Kimi model Moonshot is retiring or has retired."""
    cfg = config or {}
    found: list[tuple[str, str]] = []
    model_section = cfg.get("model") or {}
    if isinstance(model_section, dict) and model_section.get("provider") == "kimi":
        found.append(("model.model", str(model_section.get("model") or "")))
    kimi = (cfg.get("slash_commands") or {}).get("kimi") or {}
    if isinstance(kimi, dict):
        found.append(("slash_commands.kimi.model", str(kimi.get("model") or "")))
        for listed in kimi.get("models") or ():
            found.append(("slash_commands.kimi.models", str(listed)))
    return [f"{where} is {model}: {replacement_text(model)}" for where, model in found if is_gone(model)]
