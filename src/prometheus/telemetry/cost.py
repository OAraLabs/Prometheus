"""CostTracker — per-model token cost tracking for cloud API providers.

Tracks input/output tokens and calculates costs based on per-model
pricing tables. Reports session and cumulative costs.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

# Pricing per million tokens (input, output) — USD.
#
# Standard tier (non-batch, non-cached, non-fast-mode). For batch discounts
# (50% off both sides on Anthropic) and prompt-caching multipliers (0.1×–2×
# on Anthropic), see the provider's pricing page. The values below are the
# "default" rate a per-call CostTracker.record() should multiply tokens by.
#
# Anthropic entries verified 2026-05-25 against
# docs.anthropic.com/en/docs/about-claude/pricing. Pre-4.6 aliases resolve
# server-side to the dated snapshot; both forms are listed for clarity so
# whichever string the caller passes through resolves to the same price.
#
# Gemini 2.5 Pro: Google now serves it as gemini-3.8-flash, at 3.8-flash
# rates (aistudio.google.com/docs/deprecations, read 2027-01-01), so its row
# below is 3.8-flash's. Its own $1.25 / $10 (≤200k) rate no longer applies.
#
# OpenAI and xAI entries pre-date this verification pass. The OpenAI
# (openai.com/api/pricing) and xAI (docs.x.ai/docs/models, x.ai/api)
# pricing pages were unreachable (HTTP 403) or no longer list grok-3,
# so existing values are left intact rather than re-asserted with
# guesswork. See PR #19's "Drive-by findings" for follow-up.
PRICING: dict[str, tuple[float, float]] = {
    # ── OpenAI — verified 2026-09-21 from developers.openai.com/api/docs/pricing
    "gpt-6-astra": (10.00, 50.00),                  # current flagship; no tool calls over Chat Completions
    "gpt-5.6-sol": (4.00, 20.00),
    "gpt-5.6-terra": (2.00, 12.00),
    "gpt-5.6-luna": (0.20, 1.20),                   # /gpt default — cheap + fast, current generation
    "gpt-5.5": (5.00, 30.00),
    "gpt-5.4-mini": (0.75, 4.50),
    # Shut down 2026-12-11; OpenAI names gpt-6-luna as the replacement (deprecations page, read 2027-01-01). Still
    # offered until saved choices of a removed model are handled (router/model_router.py); kept for history.
    "gpt-5-nano": (0.05, 0.40),
    # gpt-4o and gpt-4o-mini shut down 2027-01-14; OpenAI names gpt-6-luna as the replacement (deprecations page,
    # read 2027-01-01). gpt-4o was the /gpt default until 2026-09. Kept for history.
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3-mini": (1.10, 4.40),                        # not on the 2026-09 pricing page; kept for history
    # GPT-6 — developers.openai.com/api/docs/models/{id} and /pricing, read 2027-01-01: 1,050,000 window, 128,000
    # output each. Priced so a configured one bills, NOT offered: none has had a real tool-call test over Chat
    # Completions, the only API Prometheus speaks to OpenAI, and the docs say gpt-6-luna calls tools there only with
    # reasoning_effort none (never sent) and gpt-6.1-terra only over Responses. Cached input is $0.01 / $0.05 /
    # $0.10 / $0.40 in this order; this table has no column for it. Past 272K input tokens: LONG_PROMPT_PRICING.
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.3-astra": (8.00, 40.00),
    # ── Anthropic — verified 2026-09-21 from
    #    platform.claude.com/docs/en/about-claude/pricing; the 5.5 family and
    #    the retired labels 2026-11-30. Retired models stay so old usage rows
    #    still cost out (providers/anthropic_models.CLAUDE_RETIRED).
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    # The 5.6 models — platform.claude.com/docs/en/models/overview and the
    # model pages, read 2027-01-01. Cache reads are $0.20 (Opus) and $0.10
    # (Sonnet) per Mtok; this table has no column for them, so a cached prompt
    # is billed here at the input rate.
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    # Haiku 5.5 is $0.10/$0.50 up to a 100K-token prompt and $0.50/$2.50 past
    # it: the upper tier is LONG_PROMPT_PRICING, applied per call.
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.00, 25.00),                 # #533: was MISSING while PRESET_MODEL_CHOICES offered it → billed $0
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),               # PR #19: was (15.00, 75.00) — pricing dropped to match Opus 4.5+
    "claude-opus-4-5": (5.00, 25.00),               # added PR #19; deprecated, retires 2027-01-22
    "claude-opus-4-1-20250805": (15.00, 75.00),     # RETIRED; kept for history
    # Sonnet 5 is CHEAPER than Sonnet 4.6, which is why it cannot inherit a
    # prefix match from one: the launch "introductory" $2/$10 became the
    # standard price (the scheduled 2026-09-01 rise to $3/$15 did not happen).
    "claude-sonnet-5": (2.00, 10.00),               # #533: was MISSING while PRESET_MODEL_CHOICES offered it → billed $0
    # OpenRouter bills per token at the rate its own catalog lists, under ITS ids (vendor/model). This is the setup
    # default (providers/registry.CLOUD_DEFAULTS["openrouter"]); $2 / $10 per Mtok is the recorded catalog entry
    # (tests/fixtures/provider_key_checks/openrouter_default_model.json, GET /api/v1/models, 2026-10-11). Credit
    # purchases carry a separate card fee that is not per-token and is not modelled here. Any OTHER OpenRouter model
    # is unpriced until it is listed, which the tracker says out loud (billing mode `unknown`).
    "anthropic/claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-4-5": (3.00, 15.00),             # RETIRED; kept for history (alias, added PR #19)
    "claude-sonnet-4-5-20250929": (3.00, 15.00),    # RETIRED; kept for history (dated Sonnet 4.5, PR #19)
    "claude-sonnet-4-20250514": (3.00, 15.00),      # RETIRED; kept for history (Sonnet 4)
    "claude-haiku-4-5": (1.00, 5.00),               # alias — added PR #19
    "claude-haiku-4-5-20251001": (1.00, 5.00),      # PR #19: was (0.80, 4.00) — pricing increased on GA
    # Gemini — verified 2026-09-21 from ai.google.dev/gemini-api/docs/pricing.
    # Flat approximation of a tiered schedule (service tier / input modality /
    # prompt length): these are the standard tier, text input.
    "gemini-2.5-flash": (0.30, 2.50),
    # Google now serves gemini-2.5-pro as gemini-3.8-flash, at 3.8-flash rates (aistudio.google.com/docs/deprecations,
    # read 2027-01-01). It was $1.25 / $10, which under-bills what is served now.
    "gemini-2.5-pro": (1.50, 7.50),
    # Their replacements — verified 2026-11-23 from aistudio.google.com/docs/pricing, standard tier.
    "gemini-3.5-flash-lite": (0.30, 2.50),
    # From 2027-01-01 (aistudio.google.com/docs/models, read 2027-01-01); it was $0.75 / $3.75 through 2026-12-31.
    # Cached input is $0.15; this table has no column for it.
    "gemini-3.8-flash": (1.50, 7.50),
    # The stable Gemini 4 models (aistudio.google.com/docs/models and the model pages, read 2027-01-01): 1,048,576
    # window, 65,536 output, function calling. Reasoning cannot be turned off, and reasoning_effort "minimal" is a 400
    # on carbon, neon and hydrogen; a cloud Gemini is sent no reasoning field (providers/openai_compat.py).
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-helium": (1.50, 7.50),
    # xAI (not re-verified — docs.x.ai no longer lists grok-3)
    "grok-3": (3.00, 15.00),
    "grok-3-mini": (0.30, 0.50),
    # grok-4.x — verified 2026-12-02 from the docs.x.ai model pages (they redirect to docs.grok.com): the rate under
    # 200K prompt tokens; the 200K-and-above rate is in LONG_PROMPT_PRICING. Under the SuperGrok subscription the
    # marginal cost is $0 anyway — this is the telemetry cost column for API-key usage. Was a $3/$15 placeholder.
    "grok-4.3": (1.25, 2.50),
    "grok-4.5": (2.00, 6.00),
    "grok-4.7": (2.00, 6.00),
    # ── DeepSeek — verified 2026-09-21 from api-docs.deepseek.com/quick_start/pricing
    #
    # DeepSeek prices on two axes this table has no column for: cache hit/miss,
    # and a time-of-day off-peak discount. These are the PEAK, CACHE-MISS rates
    # — the undiscounted list price, matching this table's stated "standard
    # tier" convention. Off-peak (UTC 16:30–00:30) is roughly half.
    #
    # The previous values, (0.14, 0.28) and (0.435, 0.87), were 2026-07 research
    # and were wrong by 4x on output. They under-billed for two months.
    "deepseek-flash": (0.30, 1.20),                 # current name
    "deepseek-v4-flash": (0.30, 1.20),              # legacy alias, still accepted upstream — must price identically
    "deepseek-v4-pro": (1.32, 3.96),                # reasoning flagship
    # ── Moonshot / Kimi — 2026-07 research, not re-verified in #533
    "kimi-k2.6": (0.95, 4.00),
    # ── Z.ai / GLM — verified 2026-09-21 from docs.z.ai/guides/overview/pricing
    "glm-5.3": (1.40, 4.40),                        # current flagship — same price as the 5.2 it replaces
    # glm-5.4: $1.4 / $4.4, cached input $0.26 (docs.z.ai/guides/overview/pricing and /guides/llm/glm-5.4, read
    # 2027-01-01); this table has no column for cached input.
    "glm-5.4": (1.40, 4.40),
    "glm-5.3-flash": (0.15, 0.50),
    "glm-5.3-flashx": (0.37, 1.25),
    "glm-5.2": (1.40, 4.40),                        # superseded, still listed and still priced — kept for history
    # ── Xiaomi MiMo — verified 2027-01-01 from mimo.mi.com/docs/en-US/price/pay-as-you-go
    "mimo-v2.6-pro": (0.435, 0.87),                 # same row as the v2.5-pro it replaces
    "mimo-v2.6-flash": (0.14, 0.28),
    # Retired 2026-10-21; Xiaomi names mimo-v2.6-pro as its replacement (routed there from 2026-10-14, per
    # mimo.mi.com/docs/en-US/updates/deprecate, read 2027-01-01). Kept for history.
    "mimo-v2.5-pro": (0.435, 0.87),
    # ── Alibaba Qwen — the international (Singapore) pay-as-you-go endpoint,
    #    which is what CLOUD_DEFAULTS["qwen"] points at.
    #
    # help.aliyun.com/en/model-studio/model-pricing lists Singapore in CNY
    # (qwen3.8-max: 14.988 in / 44.965 out; qwen3.8-flash: 1.094 / 3.427). These
    # USD figures are Alibaba's separately-published USD list price, which is
    # what a USD-billed account is charged; the CNY page corroborates them at the
    # prevailing rate rather than defining them. Verify at first live use.
    #
    # NOT a contradiction of billing_for()'s "qwen3.8-max has no per-million
    # price": that is true of the TOKEN PLAN, a flat subscription on a different
    # host. A row here prices pay-as-you-go usage; SUBSCRIPTION_HOST_MARKERS
    # still overrides it to `subscription` when the box is pointed at a plan.
    "qwen3.8-max": (2.00, 6.00),
    "qwen3.8-flash": (0.15, 0.47),                  # was 0.48; model-pricing page, read 2027-01-01
    # The /qwen default since 2027-01-01. $1.5 / $4.5 for a prompt of 0 to 1M tokens, its whole window
    # (help/en/model-studio/qwen4-max and model-pricing, international, read 2026-11-23 and again 2027-01-01).
    "qwen4-max": (1.50, 4.50),
    # $0.4 / $1.6 for a prompt up to 256K tokens (model-pricing page, read 2027-01-01). The page's rate above 256K
    # was not recorded, so a longer prompt is billed here at this rate; LONG_PROMPT_PRICING needs that rate first.
    "qwen3.7-plus": (0.40, 1.60),
    "qwen3.7-max": (2.50, 7.50),                    # superseded by 3.8-max, which is cheaper
}


log = logging.getLogger(__name__)

# Models already warned about, so a busy loop does not print the same line thousands of times.
# Deliberately process-lifetime and unbounded: the set is one string per DISTINCT model, and a
# daemon that saw enough distinct unknown models to matter has a much louder problem.
_unpriced_seen: set[str] = set()


# ── Billing mode ─────────────────────────────────────────────────────────────────────────────
# A zero cost has FOUR different meanings, and a dashboard that renders them identically lies by
# omission. The distinction exists because of a concrete case: `qwen3.8-max` carried 89M tokens —
# 57% of everything this box ever spent — through an Alibaba Token Plan, a flat subscription with
# a credit allowance. It has no per-million price and never will, so "unpriced" was never the
# right label for it either.
#
#   local        — our own hardware; there is no bill and never was
#   subscription — a cloud model on a flat plan; the TOKENS are real, the marginal cost is not
#                  per-token, so a dollar column is the wrong question for it
#   metered      — priced per token; $0.00 here means genuinely no usage
#   unknown      — we do not know, which is a gap to close rather than a zero to display
#
# The rule for the UI follows from this: only `metered` may render a dollar figure. The others
# render their reason.

BillingMode = str  # 'local' | 'subscription' | 'metered' | 'unknown'

# Hosts that bill by subscription rather than per token. Matched against the provider's RESOLVED
# base_url, so this reflects how the box is actually configured rather than a guess from a name.
# (Alibaba's Token Plan and Coding Plan, the GLM Coding Plan and Kimi Code: every subscription plan in
# providers/plans.py, which tests/test_provider_plans.py holds this list to.)
SUBSCRIPTION_HOST_MARKERS: tuple[str, ...] = (
    "token-plan.", "coding-intl.", "api.z.ai/api/coding/", "api.kimi.ai/coding/",
)

# Hosts that resell other vendors' models per token under `vendor/model` ids. For a call served from one, a slash in
# the name is the vendor prefix, NOT a path: without this the usual `anthropic/claude-...` id read as "served from a
# local model file" and real spend was reported as free local traffic.
METERED_GATEWAY_MARKERS: tuple[str, ...] = ("openrouter.ai", "router.huggingface.co")


# Models whose price rises past a prompt size: model -> (the largest prompt, in tokens, still at the PRICING rate,
# the (input, output) per-Mtok price for a prompt above it). Applied per call, where the prompt size is known
# (CostTracker.record); a total over many calls (the /api/usage rollup) can only use the PRICING rate.
LONG_PROMPT_PRICING: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
    # OpenAI: above 272K input tokens, each GPT-6 model costs 2x input and 1.5x output (pricing page, read 2027-01-01).
    "gpt-6-luna": (272_000, (0.20, 0.75)),
    "gpt-6.1-terra": (272_000, (2.00, 7.50)),
    "gpt-6.2-sol": (272_000, (4.00, 15.00)),
    "gpt-6.3-astra": (272_000, (16.00, 60.00)),
    # xAI: a prompt of 200K tokens AND ABOVE is billed at the higher rate (docs.x.ai model pages, read 2026-12-02);
    # the threshold here is "more than", so 199,999.
    "grok-4.3": (199_999, (2.50, 5.00)),
    "grok-4.5": (199_999, (4.00, 12.00)),
    "grok-4.7": (199_999, (4.00, 12.00)),
}


def price_for(model: str, prompt_tokens: int | None = None) -> tuple[float, float] | None:
    """The (input, output) per-Mtok price for *model*, or None if unpriced.

    THE one price lookup. It existed in three hand-copied forms — the tracker's
    record loop, ``billing_for``'s membership test, and ``_price_for`` inside
    the ``/api/usage`` route — which meant "is this model priced?" could be
    answered three ways. Anything that asserts pricing coverage has to call
    THIS, not re-implement the prefix rule, or the assertion and the code can
    agree with each other while both being wrong.

    Exact match first, then longest-prefix (so ``gpt-4o-2024-05-13`` finds
    ``gpt-4o``). Longest wins because the table now holds overlapping families:
    a plain ``startswith`` scan over an unordered dict would let ``gpt-5.6``
    match a request for ``gpt-5.6-luna`` only by luck of iteration order.

    ``prompt_tokens``, when the caller knows one call's prompt size, selects a
    model's long-prompt rate (:data:`LONG_PROMPT_PRICING`) past its threshold.
    """
    key = model if model in PRICING else ""
    if not key:
        for candidate in PRICING:
            if model.startswith(candidate) and len(candidate) > len(key):
                key = candidate
    if not key:
        return None
    tier = LONG_PROMPT_PRICING.get(key)
    if tier is not None and prompt_tokens is not None and prompt_tokens > tier[0]:
        return tier[1]
    return PRICING[key]


def billing_for(model: str, base_url: str | None = None) -> tuple[BillingMode, str]:
    """Classify how a model's tokens are paid for. Returns (mode, human reason).

    Structural before nominal: a filesystem path is local no matter what it is called, because
    that fact cannot be wrong. A name-based guess can be, and mislabelling local traffic as
    metered would invent a bill that does not exist.
    """
    name = (model or "").strip()
    if not name:
        return "unknown", "no model recorded on the row"
    gateway = bool(base_url) and any(marker in str(base_url) for marker in METERED_GATEWAY_MARKERS)
    # A real path or a .gguf is local wherever it is served from. A bare slash is only a path when the host is not a
    # gateway that names its models vendor/model.
    if name.endswith(".gguf") or name.startswith("/") or ("/" in name and not gateway):
        return "local", "served from a local model file"
    if base_url and any(marker in base_url for marker in SUBSCRIPTION_HOST_MARKERS):
        # #474 / #468: name the MATCHED MARKER, not the host. The reason string
        # is persisted output — it is returned as `billing_reason` from
        # /api/usage to any authenticated client, and printed by
        # scripts/backfill_billing_mode.py to a terminal, shell history and any
        # transcript the output is pasted into. The resolved base_url is a real
        # infrastructure identifier (account-scoped, region-scoped); the marker
        # (`token-plan.`, `coding-intl.`) is a codebase constant already
        # committed in this file that carries the entire meaning. Redact to it.
        marker = next(m for m in SUBSCRIPTION_HOST_MARKERS if m in base_url)
        return "subscription", f"flat plan (resolved host matches {marker!r})"
    if price_for(name) is not None:
        return "metered", "priced per token"
    return "unknown", "no pricing entry and no configured plan — classify it in PRICING or BILLING"


def billing_host_of(provider: object) -> str | None:
    """The bare HOST a provider talks to, or None if it does not expose one.

    TRANSIENT. The return value is classified (a billing mode, or a home address
    or not: ``providers/locality.py``) and then
    dropped — it is never stored on a row, never returned by ``/api/usage``,
    and must not become either. The conventions do not allow a real
    infrastructure identifier in anything that persists, and a telemetry
    database is copied between machines like any other file.

    Host only — no scheme, no path, no query string, so that a value which
    reaches a log line on the way past still cannot carry a credential
    (Gemini's ``?key=``); ``api/turn_errors.py`` keeps ``_URL_QUERY_RE`` for
    the same reason on the error path.

    Reads the private ``_base_url`` because that is where every provider in this
    repo actually keeps it (``OpenAICompatProvider``, ``LlamaCppProvider``); the
    public spelling is checked first so a future provider can expose one.
    Returns None rather than guessing — an unknown host is a recordable fact and
    a fabricated one is not.
    """
    raw = getattr(provider, "base_url", None) or getattr(provider, "_base_url", None)
    if not isinstance(raw, str) or not raw.strip():
        return None
    rest = raw.split("//", 1)[-1]
    host = rest.split("/", 1)[0].split("?", 1)[0].strip()
    return host or None


def matched_subscription_marker(base_url: str | None) -> str | None:
    """Which SUBSCRIPTION_HOST_MARKERS entry the URL matched, or None.

    #468: this is the persistable HALF of the billing evidence. The marker is
    a codebase constant committed in this file — nothing can be connected to
    using one — while the host it matched inside is an account-scoped
    infrastructure identifier that must not persist. A row stamped
    (``subscription``, ``token-plan.``) can be re-evaluated if that marker's
    meaning is ever revised, which a bare mode cannot.

    What it does NOT recover: a marker ADDED later cannot re-classify rows
    from the host it newly matches — those rows were stamped ``unknown`` at
    the time and the thing that would identify them is precisely the
    identifier we are declining to keep. That is the residue, and it is the
    right residue to accept.
    """
    if not base_url:
        return None
    return next((m for m in SUBSCRIPTION_HOST_MARKERS if m in base_url), None)


def billing_stamp_full(
    model: str | None, provider: object
) -> tuple[str | None, str | None]:
    """``(billing_mode, billing_marker)`` for a call ABOUT TO BE RECORDED.

    The marker is the matched ``SUBSCRIPTION_HOST_MARKERS`` entry (or None
    when the verdict did not come from a host marker — local/metered/unknown
    rows carry the mode alone). Never raises, same contract as
    :func:`billing_stamp`: a row that cannot be labelled is written
    unlabelled rather than lost.
    """
    try:
        # Structural before nominal, as billing_for says, one level up: a
        # provider that serves from a box you own is local whatever the model
        # is called. A blank config name or an Ollama name:tag is neither a
        # path nor a priced name, and came out `unknown` (WP-X.21 T9).
        from prometheus.providers.registry import LOCAL_PROVIDERS

        if getattr(provider, "provider_name", None) in LOCAL_PROVIDERS:
            return "local", None
        host = billing_host_of(provider)
        url = f"//{host}" if host else None
        # Host and path, transient like the host: a plan that shares its host with pay as you go (the GLM Coding
        # Plan on api.z.ai) is told apart only by its path. Never the query (Gemini's ``?key=``); only the matched
        # marker is persisted.
        raw = getattr(provider, "base_url", None) or getattr(provider, "_base_url", None)
        if url and isinstance(raw, str):
            from urllib.parse import urlsplit

            path = urlsplit(raw.strip()).path
            if path and any(m in f"{url}{path}/" for m in SUBSCRIPTION_HOST_MARKERS):
                url = f"{url}{path}/"
        mode, _reason_withheld = billing_for(model or "", url)
        marker = matched_subscription_marker(url) if mode == "subscription" else None
        return mode, marker
    except Exception:  # noqa: BLE001 — never break a call to label it
        return None, None


def provider_id_of(provider: object) -> str | None:
    """The provider id a call is going through, for a row ABOUT TO BE RECORDED.

    The id ``GET /api/providers/keys`` lists as ``services[].id`` (``claude``, ``gpt``, ``qwen``) when the live
    provider's registry name is the one a catalog preset builds, so a phone can join a usage row to the key card it
    was paid through. A provider no preset builds keeps its registry name (``llama_cpp``, ``ollama``, ``openrouter``,
    ``stub``): still the id the call went through, never a host. None when the object names no provider.

    Read from the provider object the call used, never from configuration: configuration says where the model
    would go if it were called now, and that moves under history's feet.
    """
    try:
        name = getattr(provider, "provider_name", None)
    except Exception:  # noqa: BLE001 — never break a call to label it
        return None
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    try:
        from prometheus.router.model_router import OVERRIDE_PRESETS

        key = next((k for k, preset in OVERRIDE_PRESETS.items() if preset.get("provider") == name), None)
        if key is None:
            return name
        # A registry name is shared by every endpoint that speaks its protocol (any OpenAI-compatible host is an
        # ``openai`` provider). Name the key card only when this object points at that card's own hosts: its
        # default endpoint or one of its plans. Elsewhere (a third-party or self-hosted base_url) the registry
        # name stays, so a row is never joined to a card it was not paid through. An object that exposes no
        # endpoint keeps the card (the native providers build their own default).
        raw = getattr(provider, "base_url", None) or getattr(provider, "_base_url", None)
        if not isinstance(raw, str) or not raw.strip():
            return key
        hosts = _card_hosts(name, key)
        # A card with no listed host (the native Anthropic provider builds its own default) cannot be checked: keep it.
        return key if not hosts or _host_of(raw) in hosts else name
    except Exception:  # noqa: BLE001
        return name


def _host_of(url: str) -> str:
    from urllib.parse import urlsplit

    return (urlsplit(url.strip()).hostname or "").lower()


def _card_hosts(registry_name: str, card: str) -> set[str]:
    """The hosts a key card's calls go to: the registry's default endpoint and every plan endpoint for that card."""
    from prometheus.providers.plans import plans_for
    from prometheus.providers.registry import CLOUD_DEFAULTS

    hosts = {_host_of(str((CLOUD_DEFAULTS.get(registry_name) or {}).get("base_url") or ""))}
    hosts |= {_host_of(p.endpoint) for p in plans_for(card)}
    return {h for h in hosts if h}


def plan_id_of(provider_id: str | None, provider: object) -> str | None:
    """The plan in force for this call: a ``providers/plans.py`` plan id, ``"custom"`` or ``"workspace"``, or None.

    Matched from the endpoint the live provider object was built against, the same object that is about to be
    paid through, so a plan changed after the call cannot rewrite which plan it was. The endpoint is read only to be
    matched and is then dropped: what returns is an id from a fixed list (a workspace host answers ``"workspace"``,
    one on no list ``"custom"``), never a host or a URL. None for a provider without plans, and None when the
    provider does not expose its endpoint: ``plan_for_endpoint`` reads an empty endpoint as the default plan, which
    would be a guess.
    """
    if not provider_id:
        return None
    try:
        from prometheus.providers.plans import plan_for_endpoint, plans_for

        if not plans_for(provider_id):
            return None
        raw = getattr(provider, "base_url", None) or getattr(provider, "_base_url", None)
        if not isinstance(raw, str) or not raw.strip():
            return None
        return plan_for_endpoint(provider_id, raw)
    except Exception:  # noqa: BLE001 — never break a call to label it
        return None


def provider_plan_stamp(provider: object) -> tuple[str | None, str | None]:
    """``(provider id, plan id)`` for a call ABOUT TO BE RECORDED. Never raises; see the two helpers."""
    provider_id = provider_id_of(provider)
    return provider_id, plan_id_of(provider_id, provider)


def billing_stamp(model: str | None, provider: object) -> str | None:
    """The ``billing_mode`` for a call ABOUT TO BE RECORDED.

    The write-time counterpart of :func:`billing_for`, which classifies at READ
    time from whatever the configuration happens to say now. That read-time
    answer is correct only for as long as the configuration does not move, and
    it moved: a flat-plan host swapped for a metered one reclassifies every
    historical row that model ever wrote.

    Never raises — a telemetry row that cannot be stamped is written unstamped,
    which readers report as inferred. Losing the row would be worse than losing
    the label.

    The host that produced the answer is deliberately NOT returned. See
    :func:`billing_host_of` — it exists only long enough to be classified.
    """
    # Delegates to billing_stamp_full so the mode and the marker can never
    # be computed by two drifting copies of the classification.
    mode, _marker = billing_stamp_full(model, provider)
    return mode


@dataclass
class UsageRecord:
    """A single token usage entry.

    ``billing_mode`` is why ``cost_usd`` is what it is, carried on the row
    rather than re-derived by each reader. A bare ``cost_usd`` of 0.0 is
    ambiguous across three of the four modes — local (no bill exists),
    subscription (the bill is not per-token) and unknown (we could not price
    it) all land on the same float, and only one of them is "free". Readers
    that see the rows get the distinction here; readers that see only the
    rollup get it from :meth:`CostTracker.to_dict`.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timestamp: float
    billing_mode: BillingMode = "unknown"


class CostTracker:
    """Track token usage and costs across a session."""

    def __init__(self, *, unavailable_reason: str | None = None) -> None:
        # Set when nothing can feed this tracker (telemetry off: its usage seam
        # is the only feed). report() then says so instead of a $0.00 that
        # would read as "no cloud usage".
        self._unavailable_reason = unavailable_reason
        self._records: list[UsageRecord] = []
        self._total_cost: float = 0.0
        self._total_input: int = 0
        self._total_output: int = 0
        # Tokens this tracker could NOT price, kept apart from the priced totals.
        # Folding them in would be the bug: the sum would look like a complete
        # answer while covering an unstated fraction of the traffic.
        self._unpriced_input: int = 0
        self._unpriced_output: int = 0
        self._unpriced_models: set[str] = set()

    @property
    def records(self) -> tuple[UsageRecord, ...]:
        """The recorded rows, each carrying its own ``billing_mode``."""
        return tuple(self._records)

    def record(
        self, model: str, input_tokens: int, output_tokens: int, *, billing_mode: str | None = None,
    ) -> float:
        """Record a usage event. Returns the cost in USD.

        ``billing_mode`` is the stamp the telemetry seam already computed from the LIVE provider
        (:func:`billing_stamp_full`). When given it is used as is; the name-only derivation below is the fallback for
        a caller with no provider in hand, and it cannot tell a vendor-prefixed gateway id from a file path.

        The return value stays a float, and stays 0.0 for anything not metered,
        because callers and stored history read it as one. The fact that a 0.0
        can mean three different things is carried alongside it —
        ``UsageRecord.billing_mode`` per row, and the ``unpriced_*`` /
        ``cost_is_complete`` keys on :meth:`to_dict` for the rollup — rather
        than by changing this signature underneath every existing reader.
        """
        pricing = price_for(model, prompt_tokens=input_tokens)

        # ONE classification, driving both the number and the label. Computing
        # "is this free?" separately from "what did it cost?" is how the two
        # drift: billing_for() already knows that a .gguf path bills nothing and
        # an unrecognised name bills unknown, and it is the same function
        # /api/usage classifies unstamped history with.
        mode = billing_mode or billing_for(model)[0]

        if pricing is None:
            # LOUD, once per model. Returning 0.0 quietly is its own defect, separate from the
            # missing price row: `qwen3.8-max` carried 57% of every token this box ever spent and
            # priced at $0.00 for months without a single line of output saying so. Whatever the
            # right answer for a given model is — a price, a subscription, or "local" — silence
            # is never it, and without this the NEXT model added repeats the same disappearance.
            #
            # Only `unknown` is a gap. A local model has no bill and a flat-plan
            # model has no per-token price; warning about either would train the
            # reader to ignore the line, which costs us the one case that matters.
            if mode == "unknown":
                self._unpriced_input += input_tokens
                self._unpriced_output += output_tokens
                self._unpriced_models.add(model)
                if model not in _unpriced_seen:
                    _unpriced_seen.add(model)
                    log.warning(
                        "cost: no pricing entry for model %r — %d input + %d output tokens are "
                        "being counted at $0.00. Add it to PRICING, or classify it in "
                        "SUBSCRIPTION_HOST_MARKERS so the zero is a stated fact rather than a gap.",
                        model,
                        input_tokens,
                        output_tokens,
                    )
            cost = 0.0
        else:
            input_price, output_price = pricing
            cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000

        record = UsageRecord(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            timestamp=time.time(),
            billing_mode=mode,
        )
        self._records.append(record)
        self._total_cost += cost
        self._total_input += input_tokens
        self._total_output += output_tokens
        return cost

    @property
    def total_cost(self) -> float:
        return self._total_cost

    @property
    def total_input_tokens(self) -> int:
        return self._total_input

    @property
    def total_output_tokens(self) -> int:
        return self._total_output

    @property
    def total_tokens(self) -> int:
        return self._total_input + self._total_output

    @property
    def unpriced_tokens(self) -> int:
        """Tokens spent on models with no PRICING row — NOT included in the cost."""
        return self._unpriced_input + self._unpriced_output

    @property
    def cost_is_complete(self) -> bool:
        """Does ``total_cost`` actually account for every token recorded?"""
        return not self._unpriced_models

    def report(self) -> str:
        """Human-readable cost report for the /status command.

        This string is the ONLY cost surface most users ever see (Telegram,
        Slack and Discord all render it through gateway/commands.py). A dollar
        figure here that silently excludes part of the traffic is the same lie
        /api/usage was fixed to stop telling, so the unpriced share is stated
        inline rather than left for a log line nobody is tailing.
        """
        if self._unavailable_reason:
            return f"Cost: unavailable ({self._unavailable_reason})"
        if not self._records:
            return "Cost: $0.00 (no cloud API usage)"

        line = (
            f"Session cost: ${self._total_cost:.4f} "
            f"({self._total_input:,} input + {self._total_output:,} output tokens)"
        )
        if self._unpriced_models:
            names = ", ".join(sorted(self._unpriced_models))
            line += (
                f"\n  ⚠ excludes {self.unpriced_tokens:,} tokens with no price on file "
                f"({names}) — the total above is NOT the whole bill"
            )
        return line

    def to_dict(self) -> dict[str, Any]:
        """Structured cost data.

        ``cost_is_complete`` is the key that makes ``total_cost_usd`` safe to
        render: false means the figure covers only part of the traffic, and the
        ``unpriced_*`` keys say how much and which models. A client that ignores
        them is exactly as correct as it was before; one that reads them can
        state coverage instead of implying it.
        """
        return {
            "total_cost_usd": round(self._total_cost, 6),
            "total_input_tokens": self._total_input,
            "total_output_tokens": self._total_output,
            "records": len(self._records),
            "unpriced_input_tokens": self._unpriced_input,
            "unpriced_output_tokens": self._unpriced_output,
            "unpriced_models": sorted(self._unpriced_models),
            "cost_is_complete": self.cost_is_complete,
        }


# ── module-level handle (audit H/T3: make cost accounting actually accumulate) ──
# The daemon registers a CostTracker here ONLY for cloud providers. The agent
# loop's per-LLM-call usage rows all flow through one seam —
# ``ToolCallTelemetry.record_subsystem_run`` (written by ``LLMCallEnvelope``) —
# which feeds this handle, so cost covers every entry point (telegram / web /
# autonomous), not one gateway. None on the local box, where the feed is a
# no-op and ``report()`` honestly says "$0.00 (no cloud API usage)".
_cost_tracker_handle: CostTracker | None = None


def set_cost_tracker_handle(tracker: CostTracker | None) -> None:
    """Register (or clear) the process-wide cost tracker the telemetry seam feeds."""
    global _cost_tracker_handle
    _cost_tracker_handle = tracker


def get_cost_tracker_handle() -> CostTracker | None:
    return _cost_tracker_handle
