"""Bots: ongoing personas packaged from Prometheus's own open primitives (WP-X.48).

A Bot is NOT a second runtime. It is a declarative package over Prometheus's
single runtime and security gate (soul, toolset profile, model/plan, workspace,
memory namespace, routines, spend/turn limits, and additive-only critical rules)
that can run either:

* ``deployment: light`` — inside the shared Prometheus daemon with strict per-bot
  grant scoping, isolated memory/wiki namespaces, and Pause Everything coverage.
* ``deployment: heavy`` — as its own dedicated Prometheus instance using the exact
  same manifest schema.
"""

from __future__ import annotations

from prometheus.bots.manifest import (
    BotExtraCritical,
    BotLimits,
    BotManifest,
    BotManifestError,
    BotMemoryNamespace,
    BotModelSpec,
    BotRoutineSpec,
    check_unattended_plan_eligibility,
    load_bot_manifest,
    parse_bot_manifest,
)
from prometheus.bots.runtime import (
    BotBudgetExceededError,
    BotMessagingRefusedError,
    BotRegistry,
    BotRunGuard,
    BotSpendLedger,
    assert_no_bot_to_bot_message,
)

__all__ = [
    "BotBudgetExceededError",
    "BotExtraCritical",
    "BotLimits",
    "BotManifest",
    "BotManifestError",
    "BotMemoryNamespace",
    "BotMessagingRefusedError",
    "BotModelSpec",
    "BotRegistry",
    "BotRoutineSpec",
    "BotRunGuard",
    "BotSpendLedger",
    "assert_no_bot_to_bot_message",
    "check_unattended_plan_eligibility",
    "load_bot_manifest",
    "parse_bot_manifest",
]
