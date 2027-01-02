#!/usr/bin/env python3
"""Prometheus daemon — main entry point for always-on operation.

Source: Novel code for Prometheus Sprint 6.
Starts Telegram adapter, cron scheduler, heartbeat, and memory extractor.
Signal handling for graceful shutdown.

Usage:
    python -m prometheus.scripts.daemon --telegram-only --debug
    python scripts/daemon.py --config config/prometheus.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import logging.handlers
import os
import signal
import sys
from pathlib import Path
from typing import Any

import yaml

from prometheus.banner import show_banner
from prometheus.config.paths import (
    get_config_dir,
    get_logs_dir,
    resolve_vault_root,
    resolve_wiki_root,
    set_vault_root,
    set_wiki_root,
)
from prometheus.context.environment import git_head_sha
from prometheus.context.origin_fetch import fetcher_from_config
from prometheus.engine.agent_loop import AgentLoop
from prometheus.config.divergence import warn_on_divergence
from prometheus.config.shipped_defaults import (
    resolve_max_tool_iterations,
    resolve_max_tool_iterations_cloud,
    resolve_max_turns,
)
from prometheus.gateway.archive_writer import ArchiveWriter
from prometheus.gateway.config import Platform, PlatformConfig
from prometheus.gateway.cron_scheduler import run_scheduler_loop
from prometheus.gateway.heartbeat import Heartbeat
from prometheus.gateway.platform_base import GatewaySubsystemRegistry
from prometheus.gateway.telegram import TelegramAdapter
from prometheus.infra.doctor import yaml_error_summary
from prometheus.providers.registry import ProviderRegistry
from prometheus.__main__ import (
    create_adapter,
    create_divergence_detector,
    create_model_router,
    create_security_gate,
    create_tool_registry,
    watch_tool_calls,
)
from prometheus.telemetry.tracker import TELEMETRY_OFF_NOTE, ToolCallTelemetry
from prometheus.tools.base import ToolRegistry
from prometheus.web.bind import BindError, app_install_lan_guard, resolve_bind
from prometheus.engine.fallback import build_fallback_target
from prometheus.providers.output_caps import OutputCaps

logger = logging.getLogger("prometheus.daemon")

DEFAULT_SYSTEM_PROMPT = (
    "You are Prometheus, a sovereign AI agent. You have access to tools for "
    "file operations, shell commands, and cron job management. Be concise and helpful."
)


#: What the daemon falls back to when it cannot read a config — named once,
#: because every message from :func:`load_config` has to say it. This is not a
#: subsystem shrugging at an optional section: it is the whole system.
_DAEMON_SUBSTITUTING = (
    "documented defaults for EVERY subsystem (model, gateway, security, "
    "learning, sentinel)"
)


def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load prometheus.yaml — the read every other subsystem inherits.

    Search order is :func:`prometheus.config.defaults.config_search_paths`,
    the same one the CLI and ``doctor`` use: explicit path, then the
    repo-local ``config/prometheus.yaml``, then
    ``$PROMETHEUS_CONFIG_DIR/prometheus.yaml``.

    ⚠ THE REPO-LOCAL CANDIDATE USED TO BE ``Path("config/prometheus.yaml")``
    — relative to the PROCESS WORKING DIRECTORY, not to the installed source.
    So the daemon's entire configuration depended on where it was launched
    from. Measured, same install, one `cd` apart::

        cwd=<checkout>    daemon -> loaded    __main__ -> loaded
        cwd=<parent>      daemon -> NOTHING   __main__ -> loaded

    That is the #361 defect wearing different clothes: a config path that is
    right by accident of environment rather than by construction. It has not
    been live — the systemd unit pins ``WorkingDirectory=%h/prometheus-deploy``
    AND passes ``--config``, so both halves were belt-and-braces — but it is
    the one read where a miss means booting the whole system on defaults, and
    "not live" is a property of a unit file that anyone can edit.

    Nothing is silent any more. The four states go through
    :func:`config.load.load_config_file` (#360), so an EMPTY config file is
    MALFORMED with a ledger row rather than ``{}`` — the state this function
    could not express, because ``yaml.safe_load(fh) or {}`` renders "your
    config is empty" and "you have no config" as the same value, and the
    empty case logged nothing at all.

    A named-but-missing ``--config`` is UNREADABLE (an error): a caller that
    named a file wants that file. Finding nothing on the searched path is
    ABSENT (legitimate), because a caller that named nothing is entitled to
    defaults — as long as it is on the record that it got them.

    AN ERROR STATE REFUSES THE BOOT (``ConfigReadError``), and that is a
    deliberate exception to ``config/load.py``'s "never raises" rule. That
    rule is right for a subsystem shrugging at one optional section; this is
    not that read. ``main()`` already refuses to half-start twice over — an
    explicit ``--config`` that does not exist exits 1, and no config anywhere
    enters setup mode rather than "the old dead end" of booting on defaults.
    A config that EXISTS and does not parse is the same situation, so it gets
    the same answer instead of a third one.

    Nothing here is a loosening: an unparseable config already killed the boot
    (``yaml.YAMLError`` propagated out of the old body). What changes is the
    EMPTY file, which ``yaml.safe_load(fh) or {}`` turned into ``{}`` with no
    log line at all — the whole system on defaults, silently, because "your
    config is empty" and "you have no config" rendered as the same value.

    ⚠ AND IT IGNORED EVERY ENV OVERRIDE THE CLI HONOURS, until 2026-09-09.
    This function searched and read correctly and then never called
    ``apply_env_overrides``, so ``PROMETHEUS_MODEL``,
    ``PROMETHEUS_PERMISSION_MODE``, ``PROMETHEUS_TRUST_LEVEL`` and every
    ``*_FILE`` secret worked under ``oara`` and were silently dead under
    ``oara daemon`` — a security knob dark on the surface that matters. The
    body now delegates to :func:`config.load.load_config_resolved`, which is
    the ONE implementation both entry points use; the only difference left
    between them is the ``strict`` flag.
    """
    from prometheus.config.load import load_config_resolved

    return load_config_resolved(
        config_path, subsystem="daemon",
        substituting=_DAEMON_SUBSTITUTING, strict=True,
        strict_action="boot the daemon",
    )


def _require(load, error_states, exc_type) -> dict[str, Any]:
    """Return the loaded config, or refuse the boot on an error state.

    ``load_config_file`` has already logged the state and written the ledger
    row by the time this runs, so the exception carries the operator-facing
    sentence and nothing is reported twice.
    """
    if load.state in error_states:
        raise exc_type(
            f"prometheus.yaml is unusable ({load.state}): {load.detail}. "
            f"Refusing to boot the daemon on {_DAEMON_SUBSTITUTING} — fix the "
            f"file, or run `oara setup` to regenerate it."
        )
    return load.data


def _sentinel_enabled(sentinel_config: dict[str, Any]) -> bool:
    """PR-B ruling, shape A (absence → permissive): an ABSENT
    ``sentinel.enabled`` no longer STARTS the subsystem.

    The old read was ``.get("enabled", True)`` — deleting the key launched
    an autonomous background subsystem, the exact ``allowed_chat_ids``
    empty-means-allow-all shape #219 fixed at the gateway. An autonomous
    subsystem is opted INTO, never inherited from a missing line.

    The shipped template sets ``sentinel.enabled: false`` — and has since
    the initial commit — so SENTINEL is OFF on every fresh install and
    this ruling did not change that. (This docstring claimed the opposite
    when the ruling landed in #325: it said the template shipped ``true``,
    which would have made absence the only case that moved. The template
    has never said ``true``.) What the ruling changes is a hand-written
    config that OMITS the key: it used to start the subsystem, and now
    gets a WARNING naming the line to write.
    """
    if "enabled" not in sentinel_config:
        logger.warning(
            "sentinel.enabled is ABSENT from config — SENTINEL stays OFF. "
            "Write `sentinel.enabled: true` to start it. The shipped "
            "template sets it false, so OFF is the fresh-install default "
            "too. Before this ruling an absent key STARTED the subsystem."
        )
        return False
    return bool(sentinel_config.get("enabled"))


# PR-B ruling, shape B (absence → silently disabled): gates whose readers
# fail closed. Fail-closed is kept — a missing line must not start a web
# server or an exporter — but the operator who believes the template's
# value is in force gets told at boot instead of discovering it from an
# absent subsystem weeks later (compaction.enabled already bit exactly
# this way: config-dark since birth).
#
# Each entry carries the value the TEMPLATE ships, because it is NOT the
# same for all three: web and compaction ship true, trajectory_export
# ships false. The warning used to assert "the shipped template sets it
# true" for every entry, which was wrong for the exporter — it told the
# operator to switch on something the template deliberately leaves off.
# TestShapeB pins these against the template so they cannot drift again.
# Entries: (section, key, effective-when-absent, value shipped by template).
_ABSENT_GATE_WARNINGS: tuple[tuple[str, str, str, bool], ...] = (
    ("web", "enabled", "the web API does not start", True),
    ("trajectory_export", "enabled", "no trajectory export runs", False),
)


def _follow_shipped_compaction(config: dict[str, Any]) -> bool:
    """An absent ``compaction.enabled`` follows the template (true) at boot; True when it did.

    No longer shape B. Every config Prometheus itself wrote until now left the section out (setup mode's
    configure, ``oara setup --fast``, the interactive wizard), so "absent" was never the operator's choice: it was
    our writer's omission, and those installs ran with no compactor. Unlike a web server or an exporter, the compactor
    starts nothing and reaches nothing; it keeps a turn inside the model's window. The file is not edited: an explicit
    ``false`` is a decision and stays off, quietly.
    """
    section = config.get("compaction")
    if isinstance(section, dict) and "enabled" in section:
        return False
    logger.warning(
        "compaction.enabled is ABSENT from config — following the shipped template: the context compactor is ON. "
        "Write `compaction.enabled: true` to say so, or `false` to turn it off.")
    config["compaction"] = {**(section if isinstance(section, dict) else {}), "enabled": True}
    return True


def _warn_absent_gating_keys(config: dict[str, Any]) -> None:
    for section, key, effect, shipped in _ABSENT_GATE_WARNINGS:
        if key not in (config.get(section) or {}):
            logger.warning(
                "%s.%s is ABSENT from config — it fails CLOSED: %s. The "
                "shipped template sets it %s; write the key to say what "
                "you mean.",
                section, key, effect, "true" if shipped else "false",
            )


def _delegation_chain_enabled(config: Any) -> bool:
    """blackboard.delegation_chain.enabled — literal true only, ships false."""
    if not isinstance(config, dict):
        return False
    section = config.get("blackboard")
    if not isinstance(section, dict):
        return False
    chain = section.get("delegation_chain")
    if not isinstance(chain, dict):
        return False
    return chain.get("enabled", False) is True


def _delegation_acting(config: Any) -> str | None:
    """The acting agent's identity for the daemon's own turns, or None.

    None when the feature is off. When on: the config's agent name
    (system.name, the assistant's own name) prefixed ``agent:`` — a stable
    identity, not a model name. A surface with a richer identity (a
    subagent spawner, an ACP driver) sets its own on the context it builds.
    """
    if not _delegation_chain_enabled(config):
        return None
    sys_cfg = config.get("system")
    raw_name = sys_cfg.get("name", "Prometheus") if isinstance(sys_cfg, dict) else "Prometheus"
    name = str(raw_name or "Prometheus")
    return f"agent:{name}"


def _delegation_grantor(config: dict[str, Any]) -> str | None:
    """Who granted the daemon's own turns: the owner. None when off."""
    if not _delegation_chain_enabled(config):
        return None
    return "owner"


def build_tool_registry(
    security_cfg: dict[str, Any] | None = None, *, memory_extraction: bool = True,
) -> ToolRegistry:
    """Create the tool registry with all builtin tools (same as CLI).

    Reuses create_tool_registry() from __main__ so daemon and CLI
    always have the same tool set. WikiCompileTool and WikiQueryTool
    are unconditionally registered by ``create_tool_registry`` (see
    ``__main__.py:188-189``) — no daemon-specific addition needed.
    """
    if security_cfg is None:
        security_cfg = {}
    return create_tool_registry(security_cfg, memory_extraction=memory_extraction)


async def _detect_loaded_model_with_retry(
    provider: Any,
    *,
    attempts: int = 5,
    sleep=asyncio.sleep,
) -> str | None:
    """Probe ``detect_loaded_model`` with linear backoff before giving up.

    The model server frequently co-boots with the daemon, so a single probe can
    race it. Audit #7: a boot-time miss previously stranded a stale model name
    until the next restart. Retries ``attempts`` times (1s, 2s, … between tries)
    and returns the detected id, or None if every attempt fails. ``sleep`` is
    injectable so tests don't actually wait.
    """
    detected: str | None = None
    for attempt in range(1, attempts + 1):
        detected = await provider.detect_loaded_model()
        if detected:
            return detected
        if attempt < attempts:
            logger.info(
                "Model detection attempt %d/%d failed (server unreachable); "
                "retrying in %ds",
                attempt, attempts, attempt,
            )
            await sleep(attempt)
    return detected


def build_daemon_telemetry(config: dict[str, Any]) -> ToolCallTelemetry | None:
    """The daemon's one tracker — or None when ``infrastructure.telemetry_enabled``
    is false, registered process-wide either way.

    Off means NO tracker (ruled 2026-10-02), the same as the CLI and the coding
    entry point: every consumer guards None, and a tracker that "writes nothing"
    would need that check in every writer, forever. The off flag is recorded
    beside the handle so /health and /events can say "off" rather than
    "not wired — restart".
    """
    from prometheus.telemetry.tracker import (
        set_telemetry_handle,
        set_telemetry_off,
        telemetry_enabled,
    )

    telemetry = ToolCallTelemetry() if telemetry_enabled(config) else None
    set_telemetry_off(telemetry is None)
    set_telemetry_handle(telemetry)
    if telemetry is None:
        logger.info(
            "Telemetry: off (infrastructure.telemetry_enabled: false) — no "
            "telemetry.db writes; /health, /events, the activity feed, the "
            "trajectory exporter, GEPA and cloud cost are unavailable",
        )
    return telemetry


def _wire_skill_creator(
    agent_loop: AgentLoop,
    provider: Any,
    *,
    model_name: str,
    learning_config: dict[str, Any],
    telemetry: Any = None,
) -> Any:
    """Build the daemon's SkillCreator and gate its post-task hook on config.

    Until 2026-08-03 the daemon constructed SkillCreator directly, so
    ``learning.auto_skill_creation`` had no reader anywhere and
    ``learning.skill_min_tool_calls`` never left prometheus.yaml — the
    template promised knobs the live path ignored (survey
    audits/20260803T215431Z-skillcreator-quality-gate-survey.md §1).

    ``auto_skill_creation: false`` skips ONLY the hook registration. The
    instance is still built and returned: teacher escalation drafts and
    record-a-skill trace uploads share it, and neither is "auto" creation.

    Returns None only when construction fails; every caller already
    tolerates a missing SkillCreator from the import-failure days.
    """
    try:
        from prometheus.learning.skill_creator import SkillCreator
        from prometheus.skills.similarity import resolve_dedupe_threshold
        skill_creator = SkillCreator(
            provider,
            model=model_name,
            min_tool_calls=int(learning_config.get("skill_min_tool_calls", 3)),
            telemetry=telemetry,
            # The near-duplicate gate's cosine (#591). Until this line the key
            # had no reader here, so the gate was always the calibrated
            # default whatever the config said.
            dedupe_threshold=resolve_dedupe_threshold(learning_config),
        )
    except Exception as exc:
        logger.warning("SkillCreator not available: %s", exc)
        return None

    if not learning_config.get("auto_skill_creation", True):
        logger.info(
            "SkillCreator post-task hook disabled (learning.auto_skill_creation: "
            "false); instance kept for teacher escalation and record-a-skill"
        )
        return skill_creator

    agent_loop.add_post_task_hook(skill_creator.maybe_create)
    logger.info("SkillCreator wired to agent loop post-task hook")
    return skill_creator


def gateway_owner_warnings(config: dict | None) -> list[str]:
    """One startup WARNING per enabled chat gateway with no owner named, each naming the key to set.

    Same answer as ``oara doctor`` (gateway/owners.py). A pure function so the startup path is testable without
    running the daemon.
    """
    from prometheus.gateway.owners import ownerless_gateways

    return [f"{gap.gateway} gateway: {gap.message}. {gap.fix}" for gap in ownerless_gateways(config)]


def telegram_gateway_decision(
    gateway_config: dict[str, Any] | None,
    token: str,
) -> tuple[bool, str | None]:
    """Whether to start the Telegram gateway, and why not when the answer is no.

    EXTRACTED SO IT CAN BE TESTED AT ALL. It was an inline boolean inside
    ``run_daemon``, and ``run_daemon`` cannot be driven from a test — it builds
    the entire subsystem graph. A mutation that neutered the refusal branch
    (``if False and ...``) therefore survived the whole suite: the second layer
    (``PlatformConfig.chat_allowed``) still denied every message, so nothing
    went red while the daemon happily started an unrestricted gateway that
    silently ignored everyone. That is §3b's defence-in-depth variant — the
    better the layering, the more reliably a disabled control is masked by its
    neighbour.

    Returning the REASON rather than a bare bool is what makes the refusal
    observable. A silently dead gateway is indistinguishable from a working
    control (§2c).
    """
    from prometheus.config.shipped_defaults import (
        resolve_allowed_chat_ids,
        resolve_telegram_enabled,
    )

    if not token:
        return False, None                      # nothing configured; not a refusal
    if not resolve_telegram_enabled(gateway_config):
        return False, None                      # explicitly (or by default) off
    if not resolve_allowed_chat_ids(gateway_config):
        return False, (
            "Telegram gateway NOT started: gateway.telegram_enabled is on and a "
            "token is present, but gateway.allowed_chat_ids is empty or absent. "
            "An empty allowlist used to mean 'allow every chat', which exposes "
            "an agent with shell access to anyone who finds the bot. Add your "
            "chat id to gateway.allowed_chat_ids (find it with @userinfobot), "
            "or set gateway.telegram_enabled: false to silence this."
        )
    return True, None


#: The ONE sentence describing what a config_pin does. The boot WARNING, the
#: doctor line and the /api/status payload all render this exact string. An
#: operator who greps the log and an operator who reads a surface must not have
#: to reconcile two descriptions of one mechanism.
CONFIG_PIN_EFFECT = "Corrected in memory; the config file is left as written."

#: Deliberately `config_pins`, never bare "pins". Beacon already uses "pin" for
#: SKILL pins in the same UI, and a second unrelated meaning of the word on an
#: adjacent screen is a name collision waiting to be misread.
CONFIG_PINS_FILENAME = "config_pins.yaml"


def read_config_pins(pins_path: Path) -> dict:
    """The pinned values, or {} when no pin file exists. Read-only.

    Exists so doctor and the REST surfaces can answer "is anything pinned?"
    without importing the correction path or re-implementing the parse.

    Logs ONLY when a pin file exists but cannot be read — that case must not be
    confused with "nothing pinned", which is what the empty return says. The
    happy path is silent, so a caller can poll this without filling the log.
    """
    if not pins_path.is_file():
        return {}
    try:
        with pins_path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:
        # A pin file that exists and cannot be read is NOT "nothing pinned".
        # Returning {} silently told every surface the operator had pinned
        # nothing, which is the reading they would act on.
        #
        # WHY the exception is not logged whole: str(YAMLError) quotes the
        # document. PyYAML interpolates what it read into `problem`, so a value
        # written as `!SECRET` or `*SECRET` is echoed back — in full for the
        # tag, up to the first ":" for the alias. This file holds credentials
        # inline, log redaction matches WHOLE tokens only, and a value quoted
        # back inside a sentence is not one. yaml_error_summary keeps the class
        # name and both mark positions, which is what an operator needs to find
        # the line — the same control #627 gave doctor's copy of this message.
        # For an OSError the summary is its class name: errno prose varies by
        # platform and can carry a path fragment.
        logger.error(
            "config_pins: UNREADABLE — %s exists but could not be read "
            "(%s); reporting NO pins. Drift correction is not running.",
            pins_path, yaml_error_summary(exc),
        )
        return {}


#: Keys corrected at the most recent boot, and the pins in force. Populated by
#: apply_config_pins so a surface can report drift WITHOUT re-reading the file
#: and WITHOUT re-running the comparison — the surface must describe what
#: actually happened at boot, not recompute a fresh opinion (CROSS-CUTTING §12:
#: the runtime auto-detects, the record must follow).
#: Distinguishes "this key is not in the config" from "its value is falsy".
#: ``.get(p, {})`` collapsed the two, which is why a pin could not correct
#: either of them.
_PIN_MISSING = object()

CONFIG_PINS_STATE: dict = {"path": None, "pins": {}, "drifted": []}


def apply_config_pins(config: dict, pins_path: Path) -> list[str]:
    """Apply pinned config values IN MEMORY. Returns the dotted keys that drifted.

    ⚠ THIS DELIBERATELY DOES NOT WRITE THE CONFIG FILE.

    It used to. Correcting one pinned key rewrote the WHOLE file via
    ``yaml.dump``, which drops every comment and reformats everything else.
    That already happened on the live box: the shipped template carries 430
    comment lines and the deployed config carried 0 — including the blocks
    explaining that ``denied_paths`` does not cover bash, and that
    ``bash_confinement`` defaults to ``off`` so the floor is not in force
    until switched on. The file an operator opens to learn what a key means
    had been silently emptied of meaning by a routine correction.

    The write was never load-bearing. The daemon runs on ``config``, the dict
    mutated below; the disk write only made the file agree afterwards.

    The consequence, stated rather than hidden: the file and the running
    config now DISAGREE persistently whenever a pin is in force. That is more
    honest than before. The file shows what the operator wrote; the pin
    surfaces show what is enforced. Previously the file silently agreed, so
    the disagreement was invisible — which is how a pin restored
    ``model.model: gemma4-26b`` on every boot for six weeks while the rig
    served Qwen, and nobody could see it in the file.

    Removing this write also removes the SECOND writer of prometheus.yaml.
    ``SecurityGate._rewrite_config_grants`` documents its atomicity argument
    on the premise that "there is one writer process" — a premise this
    function was quietly falsifying.
    """
    CONFIG_PINS_STATE.update({"path": str(pins_path), "pins": {}, "drifted": []})
    if not pins_path.is_file():
        logger.info("config_pins: none active (no %s)", pins_path)
        return []
    pins = read_config_pins(pins_path)
    CONFIG_PINS_STATE["pins"] = dict(pins)

    drifted: list[str] = []
    for dotpath, expected in pins.items():
        if expected is None:
            continue
        parts = str(dotpath).split(".")
        # ⚠ THE WALK USES A SENTINEL, and the guard below tests it explicitly.
        # This read `val.get(p, {})` and then `if val and ...`, so a pin could
        # not correct the two cases most worth pinning: a key that is ABSENT
        # (the walk produced a falsy {}) and a value that is FALSY — False, 0,
        # "", []. Pinning `telegram_enabled: true` against a config that had
        # deleted the key, or set it false, did nothing at all, while
        # /health went on reporting the pin as active. A mechanism that
        # reports itself working and is not is worse than no mechanism.
        val: Any = config
        for p in parts:
            val = val.get(p, _PIN_MISSING) if isinstance(val, dict) else _PIN_MISSING
            if val is _PIN_MISSING:
                break
        if val is _PIN_MISSING or str(val) != str(expected):
            logger.warning(
                "CONFIG DRIFT DETECTED: %s = %s (pinned: %r). %s",
                dotpath,
                "<absent>" if val is _PIN_MISSING else repr(val),
                expected, CONFIG_PIN_EFFECT,
            )
            obj = config
            for p in parts[:-1]:
                obj = obj.setdefault(p, {})
            obj[parts[-1]] = expected
            drifted.append(str(dotpath))

    # ALWAYS log, drift or not. Previously the only evidence a pin existed was
    # the WARNING above, which fires only WHEN it acts — so absence of a
    # warning was indistinguishable from absence of the mechanism, and a pin
    # restored the wrong model on every boot for six weeks unnoticed.
    logger.info(
        "config_pins: %d active from %s (%s); drift corrected this boot: %s",
        len(pins), pins_path, ", ".join(sorted(pins)) or "none",
        ", ".join(drifted) if drifted else "none",
    )
    CONFIG_PINS_STATE["drifted"] = list(drifted)
    return drifted


async def _model_identity_loop(
    provider: Any, config_model: str, interval: float
) -> None:
    """Keep asking the backend which model it is serving, and say so when it
    disagrees with the configured name.

    THE ASYMMETRY THIS CLOSES. ``budget.py`` already treats the backend as the
    source of truth for one property: the server-reported ``n_ctx`` overrides
    the configured ``effective_limit`` for the local model. The mechanism was
    written, agreed with, and applied — to the context WINDOW. It was never
    applied to the model's IDENTITY, which stayed a config string detected
    once at boot. So the same daemon believes the backend about how big the
    window is and believes the config about what is answering.

    ⚠ THE CONFIG VALUE IS A HINT. It is used before the first successful
    detection and whenever the backend is unreachable — never as an assertion
    that outranks the server. A local rig is meant to be swapped freely; a
    label that can only be corrected by a restart is model-ASSUMED, not
    model-agnostic.

    ⚠ EVERY OBSERVED DISAGREEMENT WARNS, not just the first. That is
    deliberate and it is the whole point: a config pin held
    ``model.model: gemma4-26b`` while the rig served Qwen for SIX WEEKS, and
    the reason nobody noticed is that the disagreement was silent. A warning
    that fires once at boot is a warning you scroll past; one that keeps
    firing is one you fix. The cost is a log line per interval while a
    disagreement persists, which is the correct price for the thing that cost
    six weeks.

    This OBSERVES and REPORTS. It does not rewrite the running label — see
    ``run_daemon``'s note on why that is deliberately a follow-on.
    """
    while True:
        try:
            await asyncio.sleep(interval)
            detected = await provider.detect_loaded_model()
            if detected is None:
                # Unreachable. The last known name stands — detect_loaded_model
                # already logged the failure, and inventing a fallback here
                # would be the config silently winning again.
                continue
            if config_model and detected != config_model:
                logger.warning(
                    "MODEL LABEL DISAGREES WITH THE BACKEND: config says %r, "
                    "the server is serving %r. The backend is authoritative; "
                    "the config value is a hint. Anything keyed on the "
                    "configured name (context model_overrides, the telemetry "
                    "`model` column, /api/status) is reporting the hint, not "
                    "the truth.", config_model, detected,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("model identity probe failed", exc_info=True)


def loop_ceiling_divergence(agent_loop: Any, loop_context: Any) -> list[tuple]:
    """Fields where the two loop constructions carry different ceilings.

    Returns ``[(field_name, agent_loop_value, loop_context_value), ...]`` --
    empty when they agree. Pure and module-level so the invariant can be TESTED
    rather than only executed at boot inside a 1600-line startup function.

    Compares the AgentLoop's stored values (which it copies into the LoopContext
    it builds per run, agent_loop.py:3944-3945) against the separately-built
    web/Beacon LoopContext. ``getattr`` with a sentinel rather than direct
    attribute access: a RENAMED private attribute must surface as a divergence,
    not as an AttributeError that takes the daemon down at boot.
    """
    _MISSING = object()
    pairs = (
        ("max_tool_iterations", "_max_tool_iterations"),
        ("max_tool_iterations_cloud", "_max_tool_iterations_cloud"),
        ("max_turns", "_max_turns"),
    )
    out = []
    for ctx_field, loop_attr in pairs:
        a = getattr(agent_loop, loop_attr, _MISSING)
        b = getattr(loop_context, ctx_field, _MISSING)
        if a is _MISSING or b is _MISSING or a != b:
            out.append((
                ctx_field,
                None if a is _MISSING else a,
                None if b is _MISSING else b,
            ))
    return out


def loop_tool_metadata_divergence(agent_loop: Any, loop_context: Any) -> list[str]:
    """Tool-metadata keys one loop construction carries and the other does not.

    The ``agent`` tool finds its spawner in the tool metadata, and so does the printing-press tool its
    registry. #761 attached both to the AgentLoop only, so Beacon (the separately-built LoopContext) never
    had a spawner. Empty when the two carry the same keys. Pure and module-level, like
    :func:`loop_ceiling_divergence`, so it can be tested without running the daemon.
    """
    a = set(getattr(agent_loop, "_tool_metadata", None) or {})
    b = set(getattr(loop_context, "tool_metadata", None) or {})
    return sorted(a ^ b)


def _loaded_config_path(explicit: str | None) -> str | None:
    """The config file ``load_config`` read, as a path, or ``None`` when it read none.

    ``find_config_file`` IS the search ``load_config`` uses (``config_search_paths``), so the two cannot
    name different files.
    """
    from prometheus.web.setup_server import find_config_file

    found = find_config_file(explicit)
    return str(found) if found is not None else None


def _log_nondumpable_state(log: logging.Logger = logger) -> None:
    """Log the outcome of :func:`make_nondumpable` once logging is configured."""
    from prometheus.security import nondumpable as _nondumpable

    if _nondumpable.STATE == "set":
        log.info("Daemon process is non-dumpable: another same-user process cannot inspect it")
    elif _nondumpable.STATE.startswith("skipped"):
        log.warning(
            "Daemon process remains dumpable (%s): same-user processes can inspect "
            "/proc/<pid>/environ and /proc/<pid>/mem (see security/nondumpable.py)",
            _nondumpable.STATE,
        )
    elif _nondumpable.STATE.startswith("failed"):
        log.warning(
            "Could not make the daemon process non-dumpable (%s): the process-hardening "
            "layer is not active on this host (see security/nondumpable.py)",
            _nondumpable.STATE,
        )


async def run_daemon(args: argparse.Namespace) -> bool:
    """Main async entry point — start all subsystems."""
    config = load_config(args.config)
    model_config = config.get("model", {})
    gateway_config = config.get("gateway", {})
    security_config = config.get("security", {})
    # The agent's own working folder: the first workspace root when the daemon's folder (its deploy clone,
    # or "/" under launchd) is outside every root. The daemon itself stays where it is; hooks, MCP servers
    # and scheduled jobs keep starting there. See context/workspace.default_work_folder.
    from prometheus.context.workspace import default_work_folder as _default_work_folder

    _work_folder = _default_work_folder(security_config)
    _agent_cwd = _work_folder or Path.cwd()
    if _work_folder is not None:
        logger.info("Agent working folder: %s (the first workspace root; the daemon runs in %s, outside every root)",
                    _work_folder, Path.cwd())

    # ── Pause everything (engine/pause.py), read FIRST ──────────────────
    # Before any gateway, scheduler, timer or turn exists: a daemon that was paused comes back paused, and an
    # unreadable pause file means paused. Only a person resumes it.
    from prometheus.engine import pause as _pause_mod

    _pause_mod.install(_pause_mod.PauseState())
    if (_paused_at_boot := _pause_mod.current()) is not None:
        from datetime import datetime as _dt

        logger.warning("Prometheus is PAUSED (since %s, by %s%s): nothing will run until a person resumes it",
                       _dt.fromtimestamp(_paused_at_boot.since).strftime("%Y-%m-%d %H:%M"), _paused_at_boot.by,
                       f", {_paused_at_boot.reason}" if _paused_at_boot.reason else "")

    # ── Launch-env secret-name snapshot (F1c macOS confinement) ─────────
    # Snapshot ONLY secret-shaped variable NAMES (never values) from the true
    # initial launch environment (_STARTUP_ENV if main() called
    # snapshot_startup_env() before setup mode; otherwise live os.environ before
    # load_env_file()). On macOS, KERN_PROCARGS2 exposes only initial execve envp.
    from prometheus.security.env_scrub import record_launch_env_secrets
    _launch_secret_names = record_launch_env_secrets(
        _STARTUP_ENV if _STARTUP_ENV is not None else os.environ
    )
    if _launch_secret_names and sys.platform == "darwin":
        logger.warning(
            "Launch environment contained %d secret-shaped variable(s) (%s); "
            "move secrets to ~/.config/prometheus/env and unset them from the launch environment",
            len(_launch_secret_names),
            ", ".join(_launch_secret_names),
        )

    # ── Env file (Onboarding Phase 0) ───────────────────────────────────
    # Under systemd the unit's EnvironmentFile= already populated these;
    # run bare, `oara daemon` loads the same file so tokens/keys
    # behave identically either way (setdefault — real env always wins).
    # This MUST run before the wiki/vault roots are resolved below: both
    # resolvers consult environment variables (PROMETHEUS_VAULT among them),
    # and loading the file after resolution meant a bare `oara daemon`
    # pinned the default roots while systemd pinned the configured ones —
    # two boots of the same config disagreeing about where the vault is.
    from prometheus.config.env_file import get_env_file_path, load_env_file
    _env_loaded = load_env_file()
    if _env_loaded:
        logger.info(
            "Loaded %d variable(s) from %s", _env_loaded, get_env_file_path()
        )
    # Set in main(), before logging existed; said here, once, with the outcome.
    _log_nondumpable_state(logger)

    # ── Listen address (--bind > PROMETHEUS_WEB_BIND > web.bind > 0.0.0.0) ──
    # Resolved here, after the env file is loaded (so a PROMETHEUS_WEB_BIND kept
    # there counts) and BEFORE anything is started or bound. An invalid value
    # raises BindError and refuses the boot: it must never degrade to a wider
    # address. Deliberately outside the try/except that guards the web bridge
    # below — that block turns a failure into "Web bridge not available" and
    # carries on, which for a bad bind would be exactly the wrong answer.
    # `getattr`: callers that build their own Namespace predate the flag.
    web_bind = resolve_bind(config, flag=getattr(args, "bind", None))
    # The Mac app: plain HTTP on the LAN only if the owner opted in (web/bind.py app_install_lan_guard).
    web_bind = app_install_lan_guard(web_bind, config)

    # ── Wiki root ───────────────────────────────────────────────────────
    # Resolved ONCE here and pinned process-wide; every consumer reads it back
    # through get_wiki_root() and none keeps a fallback. Before this, nine
    # sites derived the path independently and three ignored
    # PROMETHEUS_CONFIG_DIR entirely (the web bridge and both Telegram
    # surfaces), which split the wiki in two under a non-default config dir.
    wiki_root = resolve_wiki_root(config)
    set_wiki_root(wiki_root)
    logger.info("Wiki root resolved to %s", wiki_root)

    # ── Brain vault root ────────────────────────────────────────────────
    # A SECOND, separate root: the brain-vault repo, read-only. Pinned the same
    # way and for the same reason as the wiki root above — the vault tools are
    # registered with no arguments and resolve it inside execute().
    # Deliberately NOT the Prometheus wiki: log both so a misconfiguration
    # that points one at the other is visible in the first ten lines of a boot
    # rather than inferred later from odd search results.
    vault_root = resolve_vault_root(config)
    set_vault_root(vault_root)
    logger.info("Brain vault root resolved to %s (read-only)", vault_root)
    from prometheus.config.paths import resolve_libraries, set_libraries
    _library_errors: list[str] = []
    _attached_libs = resolve_libraries(config, errors=_library_errors)
    for _why in _library_errors:
        logger.error("Reference library not attached: %s", _why)
    set_libraries(_attached_libs)
    if len(_attached_libs) > 1 or (_attached_libs and _attached_libs[0].name != "default"):
        logger.info(
            "Reference libraries attached (read-only): %s",
            ", ".join(f"{lib.name}={lib.path}" for lib in _attached_libs),
        )
    if vault_root == wiki_root:
        logger.warning(
            "Brain vault root and Prometheus wiki root are THE SAME PATH (%s) "
            "— they are different corpora with different owners; check "
            "vault.root / wiki.root", vault_root,
        )

    # ── Vault format marker (Foundation Spec 1.1) ───────────────────────
    # A vault written by a newer format than this build reads refuses the
    # boot outright; a vault from before markers existed follows
    # vault.format_check (off | warn | refuse, default warn) and is adopted
    # only by an explicit `oara vault adopt`, never silently. An
    # absent vault stays a non-error, same stance as the tools.
    from prometheus.config.vault_marker import check_vault_marker, enroll_node
    _format_check = (config.get("vault") or {}).get("format_check", "warn")
    _vault_marker = check_vault_marker(vault_root, mode=_format_check)

    # ── Node + instance identity (Foundation Spec Part 3) ───────────────
    # The node keypair is minted at first run and inert until something
    # opts into using it (spec rule 4); the instance UUID rides the vault
    # marker and is pinned here so /api/status answers without re-reading
    # the vault per poll. Against an adopted vault the local node
    # self-enrolls — the human who ran `vault adopt` is the approval until
    # the fleet's explicit enrollment step exists (spec 3.6).
    from prometheus.config.node_identity import (
        ensure_node_identity,
        set_instance_id,
    )
    _node = ensure_node_identity()
    logger.info("Node identity: %s…", _node.pubkey[:12])
    set_instance_id(_vault_marker.instance_id if _vault_marker else None)
    if _vault_marker is not None:
        import platform as _platform
        enroll_node(vault_root, _node.pubkey, label=_platform.node() or "node")

    # ── Instance key (pairing contract, section 7.3) ─────────────────────
    # The P-256 key beside the node key that GET /api/hello fingerprints and a later TLS
    # certificate is made from. Made here, never on a request: hello is unauthenticated and
    # a GET must not write to disk. A file that cannot be loaded is reported and left alone;
    # hello then advertises no fingerprint rather than the daemon refusing to start.
    from prometheus.config import local_pairing
    from prometheus.config.instance_key import ensure_instance_key, fingerprint_of
    instance_fp = ""
    try:
        instance_fp = fingerprint_of(ensure_instance_key())
        logger.info("Instance key: fp %s", instance_fp)
    except Exception:
        logger.warning(
            "Instance key unavailable: GET /api/hello will advertise no fingerprint until "
            "node/instance.key is a loadable P-256 key (it is never regenerated in place)",
            exc_info=True)
    # Same-Mac pairing (the app install only): pair.fp beside pair.secret says what hello says, so Beacon can
    # check it is talking to this daemon before it sends the secret. "" removes an earlier one.
    local_pairing.publish_fingerprint(instance_fp)

    # ── Instance certificate (pairing PR 5) ──────────────────────────────
    # Self-signed over the instance key, so the TLS handshake's SPKI is the key hello fingerprints
    # (docs/design/lan-tls-pr5.md). Made at boot, re-issued over the same key near expiry, served
    # only in home-network mode (web/tls.py). Without it nothing is served on the home network.
    from prometheus.config.instance_cert import ensure_instance_certificate
    instance_cert_ok = False
    if instance_fp:
        try:
            ensure_instance_certificate()
            instance_cert_ok = True
        except Exception:
            logger.warning(
                "Instance certificate unavailable: the home network gets no TLS listener, and so "
                "nothing is served on it", exc_info=True)

    # ── Boot-SHA staleness signal ───────────────────────────────────────
    # The repo HEAD at process start is the identity of the code THIS process
    # loaded. /api/status, /health, and the heartbeat compare it against the
    # live tree HEAD to surface "merged-but-dark" — new code on disk the
    # running process isn't executing. "unknown" off a git checkout.
    boot_sha = git_head_sha()
    logger.info("Boot SHA: %s", boot_sha)

    # ── Config drift guard (opt-in) ─────────────────────────────────────
    # Users can create ~/.prometheus/config_pins.yaml to pin critical
    # config values. If a pinned value drifts, the daemon corrects it
    # IN MEMORY. It does NOT rewrite the config file — see
    # apply_config_pins for why.
    #
    # Example ~/.prometheus/config_pins.yaml:
    #   model.provider: llama_cpp
    #   model.base_url: http://<gpu-host>:8080
    #
    # If the file doesn't exist, no checking happens — users who run
    # Ollama, Anthropic, etc. are unaffected.
    apply_config_pins(config, get_config_dir() / "config_pins.yaml")

    # An absent compactor switch follows the template (every config our own writers made lacked it), then the
    # PR-B shape-B ruling: absent gates that fail closed say so at boot.
    _follow_shipped_compaction(config)
    _warn_absent_gating_keys(config)
    # Keyframes are pictures of the owner's screen: a hosted vision model is announced at boot.
    from prometheus.learning.video_ingest.destination import warn_if_hosted as _warn_video_frames_hosted
    _warn_video_frames_hosted(config)
    # Phase C: the config analogue of deploy_guard.sh's staleness check.
    # _warn_absent_gating_keys covers a key that is MISSING; this covers a key
    # that is PRESENT and quietly overrides the shipped default. Both are
    # silence, and the second is what let the live config pin a cloud
    # iteration ceiling below the shipped default with /health green, the
    # tree clean and the deploy guard passing. Warns; never refuses.
    warn_on_divergence(config)
    # WP-X.33: a GEPA key that was renamed is otherwise silently ignored, and
    # the reference deployment's config still sets it. Warned whether GEPA is
    # enabled or not.
    from prometheus.learning.gepa import warn_renamed_keys
    warn_renamed_keys(config)

    # Sprint 15 GRAFT: scoped daemon lock — prevent duplicate instances
    from prometheus.gateway.status import acquire_daemon_lock, release_daemon_lock
    lock_ok, lock_reason = acquire_daemon_lock()
    if not lock_ok:
        logger.error("Cannot start daemon: %s", lock_reason)
        sys.exit(1)

    # Archive writer
    archive = ArchiveWriter()
    archive.archive_event("daemon_start", {"args": daemon_start_args(args)})

    # Write daemon start time for uptime tracking
    import time as _time
    uptime_path = Path(get_config_dir()) / ".daemon_started"
    uptime_path.write_text(str(_time.time()), encoding="utf-8")

    # Model provider — ProviderRegistry handles all provider types
    provider = ProviderRegistry.create(model_config)

    # Detect actual loaded model from the server (local providers only).
    # Retries a few times so a model server that co-boots with the daemon
    # isn't missed and stranded on a stale name (audit #7).
    config_model = model_config.get("model", "qwen3.5-32b")
    if hasattr(provider, "detect_loaded_model"):
        detected = await _detect_loaded_model_with_retry(provider)
        model_name = detected or config_model
        if detected:
            model_config["model"] = detected
            if config_model and detected != config_model:
                # Loud from the first observation, not merely recorded.
                logger.warning(
                    "MODEL LABEL DISAGREES WITH THE BACKEND at boot: config "
                    "says %r, the server is serving %r. Taking the server's "
                    "answer — the config value is a HINT, used before "
                    "detection and when the backend is unreachable.",
                    config_model, detected,
                )
        else:
            logger.warning(
                "Model detection failed after retries; falling back to the "
                "config HINT %s. This is the one case where the config wins, "
                "and only because there is nothing to ask.", config_model,
            )
        # Keep asking. Detection used to run exactly once, so swapping the
        # model on the backend left the label wrong indefinitely — a restart
        # was the only way to correct it, which is model-ASSUMED rather than
        # model-agnostic. 0 disables.
        identity_interval = float(
            model_config.get("identity_probe_interval_seconds", 300)
        )
        if identity_interval > 0:
            asyncio.create_task(
                _model_identity_loop(provider, config_model, identity_interval)
            )
    else:
        model_name = config_model
        prov_str = str(model_config.get("provider") or "")
        kind_label = "Cloud" if ProviderRegistry.is_cloud(prov_str) else "Local"
        logger.info("%s provider: %s, model: %s", kind_label, model_config.get("provider"), model_name)

    # Thinking-suppression capability probe. MEASURED, never assumed.
    #
    # ``model.suppress_thinking`` is a chat-template kwarg, and a template
    # that does not know the key ignores it silently — 200 OK, normal-looking
    # completion, reasoning channel still running and still eating the output
    # budget. Whether it works was previously unreadable from the code, the
    # config and the logs alike, and on 2026-08-17 that produced a confident
    # wrong root-cause report. So the daemon now measures it at boot and says
    # so, once, whatever the answer.
    #
    # `off` skips it. `warn` (default) logs. `refuse` makes an unsupported
    # model a startup failure — for operators who would rather not run than
    # run with the reasoning channel silently live.
    # NOTE the provider is asked whether suppression is on, not the config.
    # A second `model_config.get("suppress_thinking", ...)` here would be a
    # second reader of one setting — and would have demanded a real template
    # key for it, quietly undoing #246, which left it commented-out precisely
    # because absent already means true.
    verify_mode = str(model_config.get("verify_thinking_suppression", "warn")).lower()
    if verify_mode != "off" and hasattr(provider, "verify_thinking_suppression"):
        status, detail = await provider.verify_thinking_suppression()
        line = "thinking suppression: %s — %s (model=%s)"
        if status == "unsupported":
            logger.error(line, status.upper(), detail, model_name)
            logger.error(
                "  The reasoning channel is LIVE despite suppress_thinking. "
                "Expect turns that spend their whole budget thinking and "
                "return empty content. Set model.suppress_thinking: false to "
                "stop claiming otherwise, or serve a model whose template "
                "honours it."
            )
            if verify_mode == "refuse":
                raise RuntimeError(
                    f"thinking suppression unsupported for {model_name} and "
                    f"model.verify_thinking_suppression is 'refuse': {detail}"
                )
        elif status == "unknown":
            # Never reported as a pass — see the probe's own docstring.
            logger.warning(line, status.upper(), detail, model_name)
        else:
            logger.info(line, status, detail, model_name)
        if status in ("supported", "unsupported") and (_server := getattr(provider, "thinking_server", "")):
            # It answers what the app asks about the switch as well (providers/thinking_check.py).
            from prometheus.providers import thinking
            thinking.record(_server, model_name, thinking.Switch(
                thinking.WORKS if status == "supported" else thinking.ALWAYS_ON, True, reason=""))

    # Context size detection. The value is CONSUMED (passed to the compactor
    # below), not just logged — it used to be logged only, so a config
    # `effective_limit` that outlived a model swap silently won. That is how a
    # server reporting n_ctx=32768 came to be budgeted at 72000: prompts were
    # built 2.2x larger than the server could hold, leaving no room to
    # generate, and every turn returned empty.
    detected_ctx_size: int | None = None
    if hasattr(provider, "detect_context_size"):
        detected_ctx_size = await provider.detect_context_size()
        if detected_ctx_size:
            logger.info("Server context size: %d tokens", detected_ctx_size)

    # KV cache type. RECORDED, never set: Prometheus does not launch
    # llama-server, so claiming to govern the cache type would be a lie about
    # what this harness controls — hence no config key for it. Recording it is
    # what makes a gym A/B comparing q8_0 against f16 KV attributable after
    # the fact. Never inferred and never defaulted to f16: an unrecorded run
    # must stay distinguishable from a confirmed-f16 one.
    detected_kv_cache: dict[str, Any] | None = None
    if hasattr(provider, "detect_kv_cache_types"):
        detected_kv_cache = await provider.detect_kv_cache_types()
        logger.info(
            "Server KV cache: k=%s v=%s (%s — %s)",
            detected_kv_cache.get("k") or "unknown",
            detected_kv_cache.get("v") or "unknown",
            detected_kv_cache.get("source"),
            detected_kv_cache.get("detail"),
        )

    # Vision detection
    if hasattr(provider, "detect_vision"):
        has_vision = await provider.detect_vision()
        if has_vision:
            logger.info("Vision: enabled (multimodal)")
        else:
            logger.info("Vision: not available")
            vision_capable = ("gemma", "llava", "qwen-vl", "pixtral", "minicpm-v")
            if any(v in model_name.lower() for v in vision_capable):
                logger.info(
                    "Hint: %s supports vision. Restart llama.cpp with "
                    "--mmproj to enable image analysis.",
                    model_name,
                )

    # Chat-template tool calling. DETECTED, never assumed (WP-X.28): what the
    # served template renders decides the adapter tier for a model the
    # registry does not list; the registry keeps precedence for the ones it
    # does, and a template that cannot be read leaves the tier at 'full' —
    # said so on the boot line create_adapter logs. Same posture as vision
    # and the context size above: the backend is asked, and its answer is
    # recorded as what it is (native / not native / unknown).
    tool_template: Any = None
    from prometheus.providers.openai_compat import OpenAICompatProvider
    if isinstance(provider, OpenAICompatProvider):
        # vLLM, LM Studio, TensorFold and the like publish no template: they
        # are asked by trying a call, in the background (watch_tool_calls,
        # below), because boot never waits for a model to answer. A cloud
        # service is never asked.
        if provider.is_own_server():
            from prometheus.providers.tool_check import NOT_ASKED_YET
            tool_template = NOT_ASKED_YET
    elif hasattr(provider, "detect_tool_template"):
        tool_template = await provider.detect_tool_template(model_name)
        logger.info(
            "Chat template tool calling: %s (%s)",
            {True: "native", False: "not native", None: "unknown"}[tool_template.native],
            tool_template.evidence,
        )

    # Backend registry — every local inference box this install knows about
    # (the primary as `local` + `backends:` in config), probed once here in
    # parallel and bounded by its own timeout, so a dead box costs one timeout
    # and never blocks boot. From here on the catalog, /api/status, /backends
    # (and, in later PRs, the router and Anatomy) read THIS table; nothing else
    # probes a backend.
    from prometheus.providers.backends import PRIMARY_NAME, BackendRegistry, set_registry
    backend_registry = BackendRegistry.from_config(config)
    set_registry(backend_registry)
    try:
        await asyncio.wait_for(
            backend_registry.probe_all(), timeout=backend_registry.timeout_s + 2.0,
        )
    except Exception as exc:  # noqa: BLE001 — a probe failure is a recorded state, not a boot failure
        logger.warning("Backend registry: boot probe did not finish cleanly: %s", exc)
    logger.info("%s", backend_registry.render_table())

    # Adopt the primary local server's probed model (when model.model was left blank
    # to mean "ask the server") and context window for engines like vllm / lm_studio /
    # openai_compatible that are probed via BackendRegistry rather than provider methods.
    local_st = backend_registry.status(PRIMARY_NAME)
    if local_st is not None and local_st.ok:
        if detected_ctx_size is None and local_st.n_ctx:
            detected_ctx_size = local_st.n_ctx
            logger.info("Server context size: %d tokens", detected_ctx_size)
        if not str(model_config.get("model") or "").strip() and local_st.model:
            model_name = local_st.model
            model_config["model"] = local_st.model
            if hasattr(provider, "_model") and not getattr(provider, "_model", ""):
                provider._model = local_st.model

    # Where each context window came from, said once at boot: a WARNING for a
    # window that is a guess and for an override no served model matches
    # (audit 2026-10-16: both were silent). /api/status carries the result.
    from prometheus.context.window_report import report_at_startup
    from prometheus.providers.registry import LOCAL_PROVIDERS
    try:
        report_at_startup(
            config, local_model=model_name, detected_limit=detected_ctx_size,
            registry=backend_registry,
            # Every local server has a window to detect; a cloud primary has none.
            local_server=(getattr(provider, "provider_name", "") in LOCAL_PROVIDERS
                          or hasattr(provider, "detect_context_size")),
        )
    except Exception:  # noqa: BLE001 — a report must never stop a boot
        logger.warning("context window report failed", exc_info=True)

    # Telemetry — shared instance for AgentLoop and SENTINEL digest, or None
    # when infrastructure.telemetry_enabled is false.
    # Wired BEFORE build_tool_registry so per-tool registration failures
    # (Phase 2 — see prometheus.tools.registration.try_register) land in
    # ``subsystem_runs`` and surface to /health on the very first startup.
    # Sprint 4 A3: also exposed to gateway/commands.py for the /health command.
    telemetry = build_daemon_telemetry(config)

    # Pillars shadow seam (hooks/1.0, observe-only). Off by default: when
    # pillars.shadow.enabled is not explicitly true, the seam module is not
    # imported — no thread, no subprocess, no hook_calls table.
    #
    # When a pillar program IS configured (pillars.shadow.command), both loops
    # get a ShadowSlot instead of the bare seam, so the Pillars settings API
    # (web/pillars_routes.py) can switch it on and off without a restart; each
    # turn leases whatever seam is current when it starts (pillars/live.py).
    # With no command there is nothing the API could ever turn on (that is a
    # config-file change and a restart), so the loops get the plain value as
    # before: None, or the result of a build that refuses without a command.
    shadow_seam = None
    _shadow_initial = None
    _shadow_build_failed = False
    _pillars_cfg = config.get("pillars")
    _shadow_cfg = _pillars_cfg.get("shadow") if isinstance(_pillars_cfg, dict) else None
    if isinstance(_shadow_cfg, dict) and _shadow_cfg.get("enabled") is True:
        try:
            from prometheus.pillars.shadow import build_shadow_seam

            _shadow_initial = build_shadow_seam(config)
        except Exception:
            logger.warning("pillars.shadow: failed to initialize seam; continuing without it", exc_info=True)
            _shadow_initial = None
        _shadow_build_failed = _shadow_initial is None
    if isinstance(_shadow_cfg, dict) and _shadow_cfg.get("command"):
        from prometheus.pillars.live import ShadowSlot

        shadow_seam = ShadowSlot(_shadow_initial)
        if _shadow_build_failed:
            shadow_seam.build_problem = "It could not be started. The Prometheus log says why."
    else:
        shadow_seam = _shadow_initial

    # Cost tracker for cloud providers
    cost_tracker = None
    if ProviderRegistry.is_cloud(model_config.get("provider", "")):
        from prometheus.telemetry.cost import CostTracker, set_cost_tracker_handle
        # Telemetry's usage seam is its only feed: with telemetry off, $0.00
        # would be a claim, so /status says "unavailable" instead.
        cost_tracker = CostTracker(
            unavailable_reason=TELEMETRY_OFF_NOTE if telemetry is None else None,
        )
        # Register the process-wide handle so the telemetry usage seam feeds it
        # (audit: was instantiated + reported but never .record()'d → always $0).
        set_cost_tracker_handle(cost_tracker)

    # Repair-pair flywheel: every adapter repair / retry-success /
    # self-correction becomes a training pair in training.db. Local capture
    # defaults ON (recording-only); cloud_golden_capture defaults OFF.
    from prometheus.learning.pair_capture import configure as configure_pair_capture
    configure_pair_capture(config.get("training", {}))

    # ── Packs (Foundation Spec Part 2) ──────────────────────────────────
    # Third-party pack discovery: manifests enforced (pack_api mismatch
    # table, provides-vs-disk integrity), skills QUARANTINED into the
    # SkillDraftStore — unreachable until a human accepts them — and
    # panels recorded for /api/packs (declaration only; Beacon-side
    # loading is deferred). Refusals are per-pack and loud; the daemon
    # boots regardless — third-party content must never keep it down.
    from prometheus.learning.skill_drafts import SkillDraftStore
    from prometheus.packs.loader import load_packs, set_pack_registry
    try:
        set_pack_registry(load_packs(draft_store=SkillDraftStore()))
    except Exception:
        logger.warning(
            "Pack discovery failed — continuing without packs", exc_info=True
        )

    # Tool registry — same tools as CLI mode
    from prometheus.memory.learning_switch import extraction_enabled

    registry = build_tool_registry(
        security_cfg=security_config, memory_extraction=extraction_enabled(config))

    # The blackboard merge tool (experimental, off by default). Registered
    # only when blackboard.merge_tool.enabled is literally true; with it
    # off the tool does not exist in the registry, exactly as today.
    try:
        from prometheus.tools.builtin.bb_merge import BbMergeTool, merge_tool_enabled

        if merge_tool_enabled(config):
            from prometheus.blackboard.pins import MissionPinStore
            from prometheus.config.paths import data_dir_path

            registry.register(
                BbMergeTool(pin_store=MissionPinStore(data_dir_path() / "blackboard_pins.json"))
            )
            logger.info("Blackboard merge tool enabled (experimental)")
    except Exception:
        logger.warning("bb_merge registration failed", exc_info=True)

    # The read floor's state, said ONCE at boot. security.bash_confinement
    # ships "auto", so a host where the AppArmor profile did not verify runs
    # every model-written shell without it — the operator hears that now, at
    # ERROR with the fix, rather than discovering it. The probes are
    # subprocesses, so off the loop; a failure here never stops the boot.
    try:
        from prometheus.security.shell_floor import announce as _announce_floor

        await asyncio.to_thread(_announce_floor)
    except Exception:
        logger.warning("could not report the shell floors at boot", exc_info=True)

    # DynamicToolLoader — deferred loading support
    from prometheus.context.dynamic_tools import DynamicToolLoader
    tool_loader = DynamicToolLoader(registry, config.get("tools", {}).get("deferred_loading"))

    # ── MCP servers (FOUNDATION 2.3a) ───────────────────────────────────
    # The sanctioned third-party tool path, constructed for the DAEMON for
    # the first time — create_mcp_runtime lived only on the CLI path before
    # this, so Telegram/Beacon/cron had never seen an MCP tool. Registered
    # BEFORE the advertisement-baseline log below so its counts stay
    # honest, and before both loop constructions so the two agent loops
    # (daemon.py builds TWO — web/Beacon and telegram/CLI) share one
    # registry state. Import lazy + guarded: prometheus.mcp's __init__
    # eagerly pulls the optional `mcp` SDK.
    mcp_runtime = None
    from prometheus.mcp.store import McpServerStore, merged_server_configs
    if merged_server_configs(config, McpServerStore()):
        # (store.py is SDK-free — this guard still avoids importing the
        # optional mcp package on unconfigured installs.)
        from prometheus.mcp.bootstrap import create_mcp_runtime
        mcp_runtime = await create_mcp_runtime(
            config, registry, tool_loader=tool_loader
        )

    # Computer use — the desktop driver as an Integration (computer-use v1.1).
    # OFF by default: disabled constructs no driver and probes nothing. When
    # enabled, one bounded boot probe records its health (a failure is a
    # recorded state, never a boot failure). It is built AFTER the MCP config
    # is known so the probe can say when an MCP server also runs cua-driver.
    # It registers NOTHING: computer.registered stays 0.
    from prometheus.computer.integration import ComputerIntegration
    computer_integration = ComputerIntegration.from_config(
        config,
        mcp_servers=merged_server_configs(config, McpServerStore()),
    )
    if computer_integration.enabled:
        try:
            await asyncio.wait_for(
                computer_integration.probe(force=True),
                timeout=computer_integration.timeout_s + 2.0,
            )
        except Exception as exc:  # noqa: BLE001 — recorded, not fatal
            logger.warning("Computer use: boot probe did not finish: %s", exc)
        logger.info("Computer use: integration %s",
                    computer_integration.snapshot()["state"])
    # FIRSTLIGHT FL-2b: the advertised baseline gets ONE visible line at
    # boot. Before this, a config with no tools: section advertised zero
    # tools and nothing anywhere said so — the only traces were telemetry
    # rows and per-call "Lucky guess" lines.
    #
    # FL-2u: this counts what the LOADER RESOLVES, not what the config
    # says. The first version read len(config[...]["always_loaded"]) and
    # went stale the moment absence stopped meaning zero — it reported 0
    # while the model was being offered 11 tools. A record that describes
    # the config instead of the runtime is CROSS-CUTTING §12, and the
    # upgrade harness caught it by reading this very line.
    # Under local_catalog "stubs" a deferred run offers every tool (fix 3), so
    # the line says how many go with a full schema and how many as stubs.
    _dl_cfg = config.get("tools", {}).get("deferred_loading") or {}
    _full, _stubs = tool_loader.offered_for_run(True)
    logger.info(
        "Tool advertisement baseline: a deferred run offers %d of %d registered, "
        "%d with a full schema and %d as stubs (deferred mode: %s, local_catalog: %s)",
        len(_full) + len(_stubs),
        len(registry.list_tools()),
        len(_full), len(_stubs),
        _dl_cfg.get("enabled", "auto"), tool_loader.catalog_mode,
    )

    # Sprint 15 wiring fix: daemon was missing adapter, security_gate,
    # model_router, and divergence_detector — all were built but not connected.
    # Phase 2: router now requires primary provider + adapter + model built first.
    adapter = create_adapter(model_config, config.get("adapter"), template=tool_template)
    security_gate = create_security_gate(security_config, getattr(args, "config", None))
    # The door (computer-use v1.1 PR 5): the computer approval channel and the
    # task runner, built ONLY when computer_use.enabled is a literal true.
    # Off, `computer.runner` is None and nothing below changes. Registers
    # NOTHING either way (tests/test_computer_registration_pin.py).
    from prometheus.computer.wiring import wire_computer_use
    from prometheus.config.shipped_defaults import (
        resolve_telegram_owner_ids as _computer_people,
    )
    computer = wire_computer_use(
        config, gate=security_gate, registry=registry,
        # The Telegram owner, the same one who approves tool calls (gateway trust).
        telegram_user_ids=_computer_people(gateway_config),
        integration=computer_integration,
    )
    model_router = create_model_router(config, provider, adapter, model_name)
    # Phase 3: wire the router back into the adapter's RetryEngine so it can
    # consult router.config.escalation_enabled at tool-retry exhaustion and
    # return RetryAction.ESCALATE instead of ABORT.
    if adapter is not None and hasattr(adapter, "retry"):
        adapter.retry.router = model_router

    # Emit one INFO line per /claude /gpt /gemini /xai slash command showing
    # the provider+model it'll route to. Lets the user grep journalctl for
    # "slash_commands" instead of source-archaeology when /claude returns
    # something unexpected.
    from prometheus.router.model_router import log_slash_command_wiring
    log_slash_command_wiring(config, logger)

    # A route that runs with no person waiting on a plan sold for interactive use: warned, never refused.
    from prometheus.providers.plans import unattended_warnings
    for _plan_warnings in unattended_warnings(config).values():
        for _line in _plan_warnings:
            logger.warning("plans: %s", _line)

    divergence_detector = create_divergence_detector(config)

    # Sprint 15 wiring fix: HookExecutor was built but never created in daemon
    hook_executor = None
    try:
        from prometheus.hooks.executor import HookExecutor, HookExecutionContext
        from prometheus.hooks.events import HookEvent
        from prometheus.hooks.loader import load_hook_registry
        # H3: build the registry from the config `hooks:` section instead of an
        # always-empty one. Absent/empty `hooks:` yields an empty registry (no
        # behavior change); a populated section now actually loads + fires.
        hook_registry = load_hook_registry(config.get("hooks", {}) or {})
        hook_executor = HookExecutor(
            registry=hook_registry,
            context=HookExecutionContext(
                cwd=Path.cwd(),
                provider=provider,
                default_model=model_name,
            ),
        )
        _hook_count = sum(
            len(hook_registry.get(ev)) for ev in HookEvent
        )
        if _hook_count:
            logger.info("Hooks: loaded %d hook(s) from config", _hook_count)
    except Exception:
        logger.warning("HookExecutor init failed — hooks disabled", exc_info=True)

    # Sprint 20: LSP orchestrator + diagnostics hook
    lsp_orchestrator = None
    post_result_hooks: list = []
    lsp_config = config.get("lsp", {})
    if lsp_config.get("enabled", False):
        try:
            from prometheus.lsp.orchestrator import LSPOrchestrator
            from prometheus.hooks.lsp_diagnostics import LSPDiagnosticsHook
            from prometheus.tools.builtin.lsp import LSPTool, set_lsp_orchestrator

            lsp_orchestrator = LSPOrchestrator(
                custom_servers=lsp_config.get("servers") or {},
            )
            set_lsp_orchestrator(lsp_orchestrator)
            registry.register(LSPTool())
            logger.info("LSP orchestrator initialised")

            if lsp_config.get("auto_diagnostics", True):
                diag_hook = LSPDiagnosticsHook(
                    orchestrator=lsp_orchestrator,
                    delay_ms=lsp_config.get("diagnostics_delay_ms", 500),
                )
                post_result_hooks.append(diag_hook)
                logger.info("LSP diagnostics hook registered")
        except Exception as exc:
            logger.warning("LSP not available: %s", exc)

    # Helper: regenerate GBNF grammar after tool set changes
    def _update_grammar() -> None:
        if (
            model_config.get("grammar_enforcement", True)
            and hasattr(provider, "set_grammar")
            and adapter is not None
        ):
            grammar = adapter.generate_grammar(registry)
            if grammar:
                provider.set_grammar(grammar)
                # force-search (IGNITION): hand over the grammar SOURCE so per-call
                # required/{tool:X} grammars derive via the same enforcer path.
                if hasattr(provider, "set_grammar_source"):
                    provider.set_grammar_source(adapter.enforcer, registry.to_api_schema())
                logger.info(
                    "GBNF grammar updated (%d tool schemas)",
                    len(registry.list_tools()),
                )

    _update_grammar()

    def _on_tools_changed() -> None:
        """#370 + #369: a registry change between runs (a server added or
        removed over REST) must reach BOTH consumers of the registry —
        the advertised catalog the model sees and the grammar it decodes
        under. Either half alone reproduces a wired-but-uncallable tool."""
        if mcp_runtime is not None:
            from prometheus.mcp.bootstrap import sync_mcp_advertisement

            sync_mcp_advertisement(config, tool_loader, mcp_runtime)
        _update_grammar()

    # SUNRISE: PeriodicNudge — self-reflection prompt every N turns.
    # Optional; ``None`` disables injection in agent loop.
    nudge: object | None = None
    try:
        from prometheus.learning.nudge import PeriodicNudge
        nudge = PeriodicNudge.from_config(args.config)
        if nudge is not None and getattr(nudge, "enabled", False):
            logger.info(
                "PeriodicNudge: enabled (interval=%d turns)",
                getattr(nudge, "interval", 15),
            )
        else:
            nudge = None
    except Exception as exc:
        logger.warning("PeriodicNudge not available: %s", exc)

    # SPRINT-2 WS2: file-mutation verifier — per-turn audit of claimed vs
    # actual filesystem changes. Opt-out via config, on by default.
    fmv: object | None = None
    try:
        from prometheus.hooks.file_mutation_verifier import make_default_verifier
        fmv = make_default_verifier(config)
        if fmv is not None and getattr(fmv, "enabled", False):
            logger.info("FileMutationVerifier: enabled (turn-end audit)")
        else:
            fmv = None
    except Exception as exc:
        logger.warning("FileMutationVerifier not available: %s", exc)

    # Opt-in run-scoped orchestration guards (2nd-failure error-loop hint, failed
    # read-before-edit hint, and fail-open subagent report spill over tool_result_max).
    # Strictly off unless ``orchestration_middleware.enabled: true`` in prometheus.yaml.
    orch_pipeline: object | None = None
    try:
        from prometheus.orchestration.pipeline import make_default_orchestration_pipeline

        orch_pipeline = make_default_orchestration_pipeline(config)
        if orch_pipeline is not None:
            logger.info("OrchestrationMiddlewarePipeline: enabled (run-scoped advisory guards active)")
    except Exception as exc:
        logger.warning("OrchestrationMiddlewarePipeline not available: %s", exc)

    # SPRINT-CONTEXT-COMPACTOR: assembly-time span compaction, behind
    # compaction.enabled (default false → from_config returns None and the
    # loop is untouched). SignalBus late-wired in the SENTINEL block.
    compactor: object | None = None
    try:
        from prometheus.context.compactor import ContextCompactor
        compactor = ContextCompactor.from_config(
            config, provider=provider, model=model_name, telemetry=telemetry,
            detected_limit=detected_ctx_size,
            # Per-backend windows come from the registry, live — a `/4090` turn
            # is budgeted at THAT box's reported n_ctx.
            registry=backend_registry,
        )
        if compactor is not None:
            # Report the RESOLVED budget, not the configured one. This line
            # used to print `_effective_limit` — the raw config number — while
            # the budget actually in force came from limit_for(). During the
            # 2026-08-14 context outage it read "limit=72000" on a box whose
            # server had 32768, which is precisely the wrong thing to tell
            # someone diagnosing an over-budget failure.
            _resolved = compactor.limit_for(model_name)
            _source = (
                "detected" if _resolved == (detected_ctx_size or -1)
                else "config"
            )
            _threshold, _threshold_source = compactor.threshold_for(model_name)
            logger.info(
                "Context compactor ENABLED (limit=%d [%s], cloud_default=%d, "
                "threshold=%d [%s], default %.0f%% of the window)",
                _resolved,
                _source,
                compactor._cloud_default_limit,
                _threshold,
                _threshold_source,
                compactor._threshold_pct * 100,
            )
        else:
            logger.info("Context compactor disabled (compaction.enabled unset)")
    except Exception as exc:
        logger.warning("Context compactor not available: %s", exc)
    # Retired keys still in the config: said once, not ignored in silence (#773).
    try:
        from prometheus.config.retired import retired_key_warnings

        for _retired in retired_key_warnings(config):
            logger.warning("%s", _retired)
    except Exception:
        logger.debug("retired-key check failed", exc_info=True)

    # Agent profile state (selector survey 2026-08-11 → wired). ONE holder
    # every surface shares: profiles.default seeds it, /profile and Beacon's
    # PUT /api/profiles/active mutate it, and BOTH loop constructions resolve
    # through it per run — before this, the filter had no caller and /profile
    # wrote a name nobody read. Degrades to None (= unfiltered advertisement)
    # if the store cannot load; a broken custom YAML must not kill the daemon.
    profile_state = None
    profile_store = None
    try:
        from prometheus.config.profiles import ActiveProfileState, get_profile_store
        profile_store = get_profile_store()
        profile_state = ActiveProfileState(
            profile_store, config.get("profiles", {}).get("default", "full"),
        )
        logger.info("Agent profile active: %s", profile_state.name)
    except Exception as exc:
        logger.warning("profile store unavailable — advertisement unfiltered: %s", exc)

    # Agent loop
    # Item W: per-session workspace. Late-bound closures — the LCM store is
    # constructed further down (lcm_engine), and both loop constructions
    # (this AgentLoop for Telegram/Slack/Discord/CLI, the LoopContext for
    # web/Beacon below) must resolve through the SAME store or a workspace
    # set from Beacon would be invisible on Telegram — the two-loop trap.
    from prometheus.context.prompt_assembler import project_files_section as _project_files_section

    def _session_workspace(session_id: str):
        store = getattr(getattr(agent_loop, "lcm_engine", None), "conversation_store", None)
        if store is None:
            return None
        return store.get_session_workspace(session_id)


    def _project_prompt_for(cwd: str):
        return _project_files_section(config, cwd)

    # The daemon's own directory is its deploy checkout, not a project anyone
    # is working in: its PROMETHEUS.md (~2.7k tokens of Prometheus's developer
    # guide) rode every chat (audit 2026-10-16, fix 6). The boot prompt carries
    # no project files; a session bound to a workspace (/workspace) gets that
    # workspace's own, appended per run, so a session working in the
    # Prometheus repo still reads its PROMETHEUS.md.
    _boot_project_prompt = None

    # File memory (MEMORY.md + USER.md): run_loop re-reads it every run and
    # swaps the boot "# Memory" section by exact substring, so a memory-tool
    # write or a Beacon edit reaches the next turn without a restart. Read
    # ONCE here and passed to every boot prompt build below, so the section
    # both loops are told to look for is the one the prompt carries.
    from prometheus.context.prompt_assembler import _load_memory_and_user
    from prometheus.context.prompt_assembler import memory_section as _memory_section
    from prometheus.context.prompt_assembler import include_infrastructure_in_hosted_prompt

    _boot_memory_content = _load_memory_and_user()
    _boot_memory_prompt = _memory_section(_boot_memory_content)

    # Item 4: per-turn file checkpoints for sessions with a workspace.
    checkpoint_store = None
    from prometheus.checkpoints import FileCheckpointStore, resolve_checkpoints_config
    _cp_cfg = resolve_checkpoints_config(config)
    if _cp_cfg.get("enabled", True):
        try:
            checkpoint_store = FileCheckpointStore(
                Path(get_config_dir()) / "checkpoints", config=config.get("checkpoints") or {},
            )
            logger.info("File checkpoints: ON at %s (keep %s per session, max %s files / %s bytes)",
                        checkpoint_store.root, _cp_cfg["keep_per_session"], _cp_cfg["max_files"], _cp_cfg["max_total_bytes"])
        except Exception:
            logger.error("File checkpoints could not be constructed — turns will have NO undo", exc_info=True)
    else:
        logger.info("File checkpoints: OFF (checkpoints.enabled: false)")

    agent_loop = AgentLoop(
        provider=provider,
        model=model_name,
        cwd=_agent_cwd,
        chosen_work_root=_work_folder,
        # Each request asks for its model's output cap, not one flat 4096 (max_tokens is the default for a
        # model the caps do not know). Built the same way for the web LoopContext below.
        output_caps=OutputCaps.from_config(config),
        workspace_resolver=_session_workspace,
        boot_project_prompt=_boot_project_prompt,
        project_prompt_builder=_project_prompt_for,
        boot_memory_prompt=_boot_memory_prompt,
        memory_prompt_builder=_memory_section,
        checkpoint_store=checkpoint_store,
        # Without this the fallback is INERT: the loop reads context.fallback and nothing
        # ever set it, so every terminal provider failure ended the turn exactly as before.
        fallback=build_fallback_target(model_config, detected_model=model_name, registry=backend_registry),
        profile_resolver=profile_state.get if profile_state else None,
        tool_registry=registry,
        adapter=adapter,
        permission_checker=security_gate,
        hook_executor=hook_executor,
        # The same seam (or live slot) the web bridge's LoopContext gets below: Telegram, Slack, Discord and
        # POST /api/chat turns are observed exactly like Beacon's, and the Pillars switch reaches them too.
        shadow_seam=shadow_seam,
        telemetry=telemetry,
        model_router=model_router,
        divergence_detector=divergence_detector,
        post_result_hooks=post_result_hooks or None,
        max_tool_iterations=resolve_max_tool_iterations(model_config),
        # The DAEMON path was dropping this while __main__.py passed it, so
        # LoopContext.max_tool_iterations_cloud stayed None and
        # _effective_max_tool_iterations fell back to the LOCAL cap for every
        # provider. Live evidence: a grok-4.5 turn stopped at "26/25" with
        # max_tool_iterations_cloud: 50 sitting correctly in the config —
        # the config was right, the daemon just never received it.
        max_tool_iterations_cloud=resolve_max_tool_iterations_cloud(model_config),
        # #774: the ROUND cap, separate from the tool-call caps above.
        max_turns=resolve_max_turns(model_config),
        tool_loader=tool_loader,
        nudge=nudge,
        file_mutation_verifier=fmv,
        orchestration_pipeline=orch_pipeline,
        # Delegation chain (blackboard protocol §10, experimental): who acts
        # and who granted, on every tool_calls row. Off (the shipped default)
        # → None → NULL columns, exactly as before. The daemon's own turns
        # act as the agent the config names; the owner granted them.
        acting_agent=_delegation_acting(config),
        delegated_by=_delegation_grantor(config),
        tool_result_max=config.get("context", {}).get("tool_result_max", 4000),
        # Selector-survey 2026-08-11: the five below had config keys the CLI
        # threaded and the daemon did not — every daemon surface ran on
        # dataclass defaults that coincidentally EQUALLED the live config
        # values (8000/3/False/200/500), so editing the key changed the CLI
        # and silently did nothing here. Same class as max_tool_iterations_cloud
        # above; the parity guard now checks CLI-threaded config kwargs too.
        tool_results_turn_budget=config.get("context", {}).get("tool_results_turn_budget", 8000),
        microcompact_after_turns=config.get("context", {}).get("microcompact_after_turns", 3),
        microcompact_on_cloud=config.get("context", {}).get("microcompact_on_cloud", False),
        infrastructure_in_hosted_prompt=include_infrastructure_in_hosted_prompt(config),
        microcompact_keep_chars=config.get("context", {}).get("microcompact_keep_chars", 200),
        microcompact_keep_chars_no_lcm=config.get("context", {}).get("microcompact_keep_chars_no_lcm", 500),
        compactor=compactor,
    )

    # The `agent` tool reads its spawner from the loop's tool metadata, and nothing ever set it: the tool
    # was offered to the model and always answered "SubagentSpawner not configured" (#761). Attached here,
    # right after the loop exists, the way the printing-press registry is attached further down. The
    # spawner is given the loop's own gate, so a subagent's tool calls are checked like the parent's.
    from prometheus.coordinator.subagent import attach_subagent_spawner
    attach_subagent_spawner(agent_loop)

    # Shared session manager for all gateways
    from prometheus.engine.session import SessionManager
    session_manager = SessionManager()
    # feat/session-rehydrate: opt-in cold-start restore of a session's
    # recent durable history into the live working set (sessions.rehydrate,
    # default false — the compaction.enabled precedent for a new
    # context-shaping behaviour).
    session_manager.rehydrate_enabled = bool(
        (config.get("sessions") or {}).get("rehydrate", False)
    )

    # LCM engine (optional, from Sprint 7)
    #
    # INVARIANT: the LCM engine must be constructed and attached to
    # session_manager/agent_loop BEFORE any gateway adapter starts. A comment
    # here used to say "sessions are created lazily by the gateway on first
    # message, which happens after this point, so this ordering is safe" —
    # that stopped being true once (a) start_polling runs with
    # drop_pending_updates=False, so a Telegram update PENDING at boot is
    # fetched the instant the adapter starts, and (b) #326 made the
    # data-plane handlers block=False, so that first turn detaches
    # immediately. Observed live in production 2026-08-29: adapter started
    # 16:13:14.033, turn started 16:13:14.116, LCM engine initialised
    # 16:13:14.533 — the turn's ChatSession was created via get_or_create
    # with _effective_lcm_engine() → None and the whole conversation ran
    # unpersisted (zero rows in lcm.db, session-title hook no-op'd), while
    # the bot looked perfectly healthy because persistence is best-effort.
    # tests/test_lcm_wired_before_gateway_start.py pins this ordering.
    lcm_engine = None
    try:
        from prometheus.memory.lcm_engine import LCMEngine
        from prometheus.providers.main_model import live_main_model
        from prometheus.tools.builtin.lcm_grep import set_lcm_engine
        # Summaries go to the main provider, so they are sent the main model, read at each call
        # (context.summary_model wins when it names one). They were sent "default", which vLLM refuses.
        lcm_engine = LCMEngine(provider, main_model=live_main_model(model_router, model_name))
        set_lcm_engine(lcm_engine)
        logger.info("LCM engine initialised")
    except Exception as exc:
        logger.warning("LCM engine not available: %s", exc)

    # One-time LCM migration: renumber the duplicate turn_index values older
    # builds wrote (backup first) and install the trigger that refuses a
    # repeated (session_id, turn_index) from then on. Gated by user_version, so
    # every later start is one PRAGMA read. It runs HERE: after the engine has
    # created the tables, and before anything that writes lcm.db is wired to
    # it — the session manager and agent loop just below, then the gateways,
    # the jobs and the compactor. It never raises; a failed migration rolls
    # back and the daemon runs on without the guard.
    # tests/test_lcm_turn_index_unique.py pins this ordering.
    # docs/audits/LCM-TURN-INDEX-DUPLICATES.md §5.3.
    if lcm_engine is not None:
        from prometheus.memory.lcm_turn_index_migration import migrate_turn_index
        migrate_turn_index(lcm_engine.conversation_store.db_path)

    # Wire LCM into the session manager so ChatSession.add_result_messages
    # can persist conversation messages to LCM (PR fix/memory-lcm-full-rewire,
    # 2026-05-26). Must happen before the adapters below start — see the
    # invariant above.
    if lcm_engine is not None:
        session_manager.lcm_engine = lcm_engine
        # Same wiring for the loop itself: run_async reads the attribute
        # per call, so every telegram/CLI/bakeoff turn from here on carries it
        # into its LoopContext and the microcompactor's is_ingested check has
        # a real engine instead of the always-None dead branch.
        agent_loop.lcm_engine = lcm_engine
        # Per-session profile binding: attach the durable lookup now that the store
        # exists. Constructed above, long before this point — without this line the
        # binding is stored and never read, which is the inert-feature shape.
        if profile_state is not None:
            try:
                profile_state.session_lookup = lcm_engine.conversation_store.get_session_profile
                logger.info("Per-session profile binding wired")
            except Exception as exc:
                logger.warning("per-session profile binding unavailable: %s", exc)

    # WP-X.7: every sticky model choice is stored with its session (the
    # conversation store's `session_backends`, by picker key) the moment it is
    # made, from any surface, and CLOUD choices are restored HERE — after the
    # store exists and before any gateway starts, because a Telegram update
    # pending at boot is served the instant its adapter starts (see the LCM
    # ordering note above). Until this, only deploy.sh recorded and re-applied
    # cloud choices, and a plain restart on 2026-09-28 dropped five of them
    # for ~16 hours without a word. Backend choices (`/4090`) are restored
    # further down, where they always were.
    _choice_store = getattr(lcm_engine, "conversation_store", None)
    if (
        model_router is not None
        and _choice_store is not None
        and hasattr(_choice_store, "set_session_backend")
    ):
        from prometheus.router.model_router import (
            restore_cloud_overrides,
            settle_restore,
            store_backed_persister,
        )

        model_router.persist_override = store_backed_persister(_choice_store)
        try:
            _restored, _skipped = restore_cloud_overrides(
                model_router, _choice_store.all_session_backends(), config,
            )
            if _restored or _skipped:
                logger.info(
                    "Cloud model choices restored for %d session(s); %d not restored",
                    _restored, len(_skipped),
                )
            settle_restore(_skipped, _choice_store, telemetry)
        except Exception:  # noqa: BLE001 — restore is a convenience; boot continues on the default
            logger.exception("Cloud model choice restore failed; sessions start on the default model")

    # Collect async tasks to run
    tasks: list[asyncio.Task] = []
    shutdown_event = asyncio.Event()

    # Whether tool calls work on the main model's server, asked by trying one,
    # and asked again after a late start, a restart or a model swap.
    _tool_watch = watch_tool_calls(
        provider, model_name, model_config, config.get("adapter"), model_router, agent_loop)
    if _tool_watch is not None:
        from prometheus.providers.tool_watch import set_main_watch
        set_main_watch(_tool_watch)
        tasks.append(asyncio.create_task(_tool_watch.run_forever()))

    # Whether the thinking switch works on each model. Loads nothing and wakes
    # nothing: the main model is asked at start only on a server that has just
    # the one and is not a saved machine.
    from prometheus.providers import thinking_check
    from prometheus.providers.thinking import server_key
    _saved = {server_key(s.provider, s.base_url) for s in backend_registry.specs() if not s.is_primary}
    if (_thinking_look := thinking_check.start(provider, model_name, _saved)) is not None:
        tasks.append(_thinking_look)

    def _signal_handler() -> None:
        logger.info("Shutdown signal received")
        release_daemon_lock()
        shutdown_event.set()

    # POST /api/restart (Beacon's v0.4 spec, 2.4): the same graceful shutdown, then main() re-execs this
    # process's own command line, so a saved network mode takes effect with nobody touching the machine.
    restart_requested = False

    def _request_restart() -> None:
        nonlocal restart_requested
        logger.info("Restart requested over the API: shutting down, then starting again in this process")
        restart_requested = True
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _signal_handler)

    # SPRINT G1 — gateway-generic subsystem wiring. Every constructed gateway
    # adapter is registered here, and every gateway-facing subsystem is
    # attached through the registry (never to one adapter by name). Adapters
    # registered later replay all earlier attachments, so construction order
    # doesn't matter. Adding a gateway (Discord — G2) = construct + register.
    gateway_registry = GatewaySubsystemRegistry()
    if compactor is not None:
        # The chat apps' /context shows the window the server has now, not the one it had at start.
        compactor.window_listeners.append(
            lambda window: gateway_registry.attach("_detected_context_size", window))
    if cost_tracker is not None:
        gateway_registry.attach("cost_tracker", cost_tracker)

    # Telegram adapter
    telegram: TelegramAdapter | None = None
    telegram_token = gateway_config.get("telegram_token", "") or os.environ.get("PROMETHEUS_TELEGRAM_TOKEN", "")
    from prometheus.config.shipped_defaults import resolve_allowed_chat_ids, resolve_owner_user_ids

    _tg_chat_ids = resolve_allowed_chat_ids(gateway_config)
    # Gateway trust: say plainly which gateway has no owner, and the key that names one.
    for _owner_warning in gateway_owner_warnings(config):
        logger.warning("%s", _owner_warning)

    # ABSENCE IS NOT PERMISSION. This block used to read
    # `gateway_config.get("telegram_enabled", True)`, so a config that merely
    # omitted the key started the public gateway as soon as a token existed —
    # and the adjacent `allowed_chat_ids`, omitted for the same reason, meant
    # "allow every chat". One defect, two key names.
    #
    # The decision lives in telegram_gateway_decision() because an inline
    # boolean here is untestable: run_daemon cannot be driven from a test, and
    # a mutation neutering this branch survived the entire suite.
    _tg_start, _tg_refusal = telegram_gateway_decision(
        gateway_config, telegram_token)
    if _tg_refusal:
        logger.error("%s", _tg_refusal)
    if _tg_start:
        # SPRINT G3: failure-guarded like the Slack/Discord blocks below —
        # a bad token (or Telegram being unreachable) must not kill the
        # daemon; the other gateways and the web surface still come up.
        try:
            # The media/rate fields were previously left to their dataclass
            # defaults here — the same shape as the two-loop defect: a field
            # not passed at the construction site silently takes a default,
            # so the config keys described controls nobody was reading.
            from prometheus.config.shipped_defaults import resolve_media_allowlist

            _media_cfg = (gateway_config.get("media") or {})
            _rate_cfg = (gateway_config.get("rate_limits") or {})
            tg_config = PlatformConfig(
                platform=Platform.TELEGRAM,
                token=telegram_token,
                allowed_chat_ids=_tg_chat_ids,
                owner_user_ids=resolve_owner_user_ids(gateway_config),
                proxy_url=gateway_config.get("proxy_url"),
                max_file_size_mb=_media_cfg.get("max_file_size_mb", 20),
                media_cache_dir=_media_cfg.get("cache_dir"),
                messages_per_minute=_rate_cfg.get("messages_per_minute", 30),
                media_downloads_per_minute=_rate_cfg.get(
                    "media_downloads_per_minute", 10
                ),
                # `... or []` here collapsed ABSENT and EXPLICITLY-EMPTY into
                # the same value, and media_guard reads [] as "no restriction"
                # — so every config predating #141 had NO type filtering on
                # the one surface exposed to the public internet. The resolver
                # keeps the two apart: absent -> the shipped allowlist,
                # `[]` -> the operator's deliberate opt-out.
                allowed_image_types=resolve_media_allowlist(
                    _media_cfg, "allowed_image_types"),
                allowed_audio_types=resolve_media_allowlist(
                    _media_cfg, "allowed_audio_types"),
                allowed_document_types=resolve_media_allowlist(
                    _media_cfg, "allowed_document_types"),
            )
            # Cache quota + free-disk floor (CONVENIENCE guards, fail open).
            from prometheus.gateway.media_cache import configure_cache

            configure_cache(
                max_mb=_media_cfg.get("cache_max_mb", 512),
                free_disk_floor_mb=_media_cfg.get("free_disk_floor_mb", 1024),
            )
            from prometheus.context.prompt_assembler import build_runtime_system_prompt
            from prometheus.skills.loader import skills_for_prompt
            system_prompt = build_runtime_system_prompt(
                cwd=str(_agent_cwd), config=config, project_files=False,
                skills=skills_for_prompt(),
                memory_content=_boot_memory_content,
            )
            telegram = TelegramAdapter(
                config=tg_config,
                agent_loop=agent_loop,
                tool_registry=registry,
                system_prompt=system_prompt,
                model_name=model_name,
                model_provider=model_config.get("provider", "llama_cpp"),
                session_manager=session_manager,
                prometheus_config=config,
                detected_context_size=detected_ctx_size,
            )
            # Same late-wiring pattern as memory_recall: the /profile command
            # mutates THE holder the loops resolve, instead of a per-adapter
            # attribute nothing read.
            telegram.profile_state = profile_state
            telegram.security_config = security_config  # item W: /workspace validation
            gateway_registry.register_adapter(telegram)
            await telegram.start()
            archive.archive_event("telegram_started")
            logger.info("Telegram adapter started")
        except Exception as exc:
            # Redact: python-telegram-bot's InvalidToken message embeds the
            # token itself — never let a token value reach the log.
            logger.error(
                "Failed to start Telegram adapter: %s",
                str(exc).replace(telegram_token, "***"),
            )
            telegram = None

    # Where what is the owner's alone goes when it has no chat of its own: approval prompts for a request raised
    # elsewhere, cron-failure notices and the heartbeat's task notices. Only ever the owner's PRIVATE chat, or
    # nowhere; the old `allowed_chat_ids[0]` took a group whenever one was listed first. One answer for all three.
    from prometheus.config.shipped_defaults import resolve_owner_chat_id
    _owner_chat = resolve_owner_chat_id(gateway_config)

    approval_queue: Any | None = None
    _web_cfg_early = config.get("web") if isinstance(config.get("web"), dict) else {}
    _web_wanted = bool(_web_cfg_early.get("enabled", False))
    approval_cfg = security_config.get("approval_queue", {})
    _web_approval_block: str | None = None
    if approval_cfg.get("enabled", False) and telegram is None and _web_wanted:
        from prometheus.permissions.approval_channel import web_approval_block_reason

        _web_approval_block = await asyncio.to_thread(web_approval_block_reason, config)
        if _web_approval_block is not None:
            logger.warning(
                "Approval queue NOT built for web-only setup: %s",
                _web_approval_block,
            )
    if telegram is not None or (_web_wanted and _web_approval_block is None):
        # Wire approval queue when enabled and at least one safe answering
        # surface is configured: Telegram gateway, or an authenticated
        # web/Beacon control plane whose token the agent's shell cannot read.
        # If web-only and the web bridge later refuses to start (_web_refused)
        # or fails to launch, the queue is torn down fail-closed so no call
        # can ever hang waiting for a surface that does not exist.
        if approval_cfg.get("enabled", False):
            from prometheus.permissions.approval_queue import ApprovalQueue
            approval_queue = ApprovalQueue(
                # The failing-OPEN hop, so it is a constructor argument and
                # not a later assignment. Without it this queue records no
                # grants and writes no resolution rows, while still answering
                # "Approved" -- and for as long as the class existed, this
                # file was the only place on any surface that set it.
                security_gate=security_gate,
                telegram_adapter=telegram,
                # LITERAL on purpose: test_config_defaults_equality (#221) statically
                # parses this line to compare it with the template, and a named
                # constant reads as <no-default> and defeats the guard. Bound to
                # DEFAULT_APPROVAL_TIMEOUT_SECONDS by
                # test_daemon_fallback_matches_the_named_default.
                timeout_seconds=approval_cfg.get("timeout_seconds", 1800),
                default_chat_id=_owner_chat,
            )
            # The failing-CLOSED hop stays late-bound: absent,
            # request_approval returns False and the action is DENIED, which
            # is the safe direction. Its counterpart moved into the
            # constructor above, where absence cannot be silent.
            security_gate._approval_queue = approval_queue
            # Which requests are answered in the app only (push.critical_*; permissions/critical.py).
            from prometheus.permissions.critical import CriticalRules
            approval_queue.critical_rules = CriticalRules.from_config(config)
            gateway_registry.attach("_approval_queue", approval_queue)
            logger.info(
                "Approval queue wired (%s)",
                "Telegram + web/Beacon" if (telegram is not None and _web_wanted)
                else ("Telegram" if telegram is not None else "web/Beacon"),
            )

    # Nothing to answer an approval prompt means every call that needs one is refused in seconds. Say so once, here,
    # where the queue either exists or does not (oara doctor reads the same answer from the config).
    from prometheus.permissions.approval_channel import approval_channel_gap
    _approval_gap = approval_channel_gap(
        config, queue_built=getattr(security_gate, "_approval_queue", None) is not None)
    if _approval_gap is not None:
        logger.warning("Approval queue: %s. %s", _approval_gap.message, _approval_gap.fix)

    if computer.runner is not None:
        # Desktop prompts go to the chat that started the task, and /approve
        # on every gateway sees them alongside the gate-wide queue (which may
        # not exist: it ships off). Off, none of this runs.
        computer.attach_telegram(telegram)
        gateway_registry.attach(
            "_approval_queue",
            computer.approvals_for(approval_queue if "approval_queue" in dir() else None))
        logger.info("Computer use: /computer wired to the gateways")

    # Lifting a device's hold asks a person (permissions/hold_lifts.py): a prompt in the owner's chat, answered
    # with /approve on any gateway or from Beacon, beside tool and desktop prompts. Always built: a hold can be
    # set whatever else is on, and the way out of one must always need a person.
    from prometheus.computer.door import PersonCheck as _HoldPeople
    from prometheus.permissions.approval_queue import ApprovalQueues as _HoldSurface
    from prometheus.permissions.hold_lifts import HoldLiftChannel

    hold_lifts = HoldLiftChannel(
        people=_HoldPeople(telegram_user_ids=_computer_people(gateway_config)),
        security_gate=security_gate, telegram_adapter=telegram, owner_chat_id=_owner_chat,
    )
    _base_surface = approval_queue if "approval_queue" in dir() else None
    if computer.runner is not None:
        _base_surface = computer.approvals_for(_base_surface)
    gateway_registry.attach("_approval_queue", _HoldSurface(_base_surface, hold_lifts))

    # WEAVE-PRESS: Printing Press CLI registry
    press_cfg = config.get("printing_press", {}) or {}
    if press_cfg.get("enabled", False):
        try:
            from prometheus.tools.printing_press import PrintingPressRegistry

            press_registry = PrintingPressRegistry(
                library_path=press_cfg.get("library_path") or None,
            )
            if not press_registry.is_available():
                logger.info(
                    "Printing Press: enabled but no library clone found "
                    "(searched ~/printing-press-library/, /tmp/printing-press-library/)"
                )
            else:
                logger.info(
                    "Printing Press: library at %s (%d CLIs)",
                    press_registry.library_path,
                    len(press_registry.list_available()),
                )
                # Wire the skill registry hot-reload callback. The
                # ToolSearchTool holds the SkillRegistry instance; ask it
                # for a handle and bind the reload to it.
                try:
                    ts = registry.get("tool_search")
                    skill_reg = ts.get_skill_registry() if ts else None
                    if skill_reg is not None and hasattr(
                        skill_reg, "reload_user_skills"
                    ):
                        press_registry.set_reload_callback(
                            skill_reg.reload_user_skills
                        )
                        logger.info("Printing Press: skill hot-reload wired")
                except Exception:
                    logger.debug(
                        "Printing Press: failed to wire skill reload callback",
                        exc_info=True,
                    )
                # Library auto-update on startup (don't block startup on it)
                if press_cfg.get("auto_update_library", False):
                    asyncio.create_task(
                        press_registry.update_library(),
                        name="printing_press_update",
                    )
            # Attach to the agent loop so the bash command-not-found hook
            # can offer suggestions to user-initiated sessions.
            if agent_loop._tool_metadata is None:
                agent_loop._tool_metadata = {}
            agent_loop._tool_metadata["printing_press"] = press_registry
            # And to every gateway adapter for /press commands.
            gateway_registry.attach("_printing_press", press_registry)
        except Exception:
            logger.exception("Printing Press: failed to initialise")

    # Slack adapter
    # Sprint Polish: also reads the nested gateway.slack.* form so the config
    # mirrors gateway.telegram. Old flat keys (slack_bot_token, slack_app_token,
    # slack_channels, slack_enabled) still win when set.
    slack_adapter = None
    slack_nested = gateway_config.get("slack") if isinstance(gateway_config.get("slack"), dict) else {}
    slack_bot_token = (
        gateway_config.get("slack_bot_token", "")
        or (slack_nested or {}).get("bot_token", "")
        or os.environ.get("PROMETHEUS_SLACK_BOT_TOKEN", "")
    )
    slack_app_token = (
        gateway_config.get("slack_app_token", "")
        or (slack_nested or {}).get("app_token", "")
        or os.environ.get("PROMETHEUS_SLACK_APP_TOKEN", "")
    )
    slack_enabled = bool(
        gateway_config.get("slack_enabled", False)
        or (slack_nested or {}).get("enabled", False)
    )
    if slack_bot_token and slack_app_token and slack_enabled:
        try:
            from prometheus.gateway.slack import SlackAdapter
            slack_config = PlatformConfig(
                platform=Platform.SLACK,
                token=slack_bot_token,
                app_token=slack_app_token,
                owner_user_ids=resolve_owner_user_ids(slack_nested),
                allowed_channels=(
                    gateway_config.get("slack_channels")
                    or (slack_nested or {}).get("allowed_channels", [])
                    or []
                ),
            )
            if "system_prompt" not in dir():
                from prometheus.context.prompt_assembler import build_runtime_system_prompt
                from prometheus.skills.loader import skills_for_prompt
                system_prompt = build_runtime_system_prompt(
                    cwd=str(_agent_cwd), config=config, project_files=False,
                    skills=skills_for_prompt(),
                    memory_content=_boot_memory_content,
                )
            slack_adapter = SlackAdapter(
                config=slack_config,
                agent_loop=agent_loop,
                tool_registry=registry,
                system_prompt=system_prompt,
                model_name=model_name,
                model_provider=model_config.get("provider", "llama_cpp"),
                session_manager=session_manager,
                prometheus_config=config,
                # Same detected window the web path receives —
                # one detection, one resolution, so /context and
                # Beacon's panel cannot disagree.
                detected_context_size=detected_ctx_size,
            )
            slack_adapter.profile_state = profile_state
            slack_adapter.security_config = security_config  # item W: /workspace validation
            # SPRINT G1: registering replays every subsystem attached so far
            # (cost tracker, approval queue, printing press, …) onto Slack.
            gateway_registry.register_adapter(slack_adapter)
            await slack_adapter.start()
            archive.archive_event("slack_started")
            logger.info("Slack adapter started (Socket Mode)")
        except ImportError:
            logger.warning(
                "Slack is enabled but slack-bolt is not installed. "
                "Install with: pip install 'prometheus[slack]'"
            )
        except Exception as exc:
            msg = str(exc).replace(slack_bot_token, "***").replace(slack_app_token, "***")
            logger.error("Failed to start Slack adapter: %s", msg)

    # Discord adapter (SPRINT G2) — mirrors the Slack optional-construction
    # block: nested gateway.discord.* config, token via config or env var.
    # No per-subsystem wiring here: register_adapter replays every subsystem
    # attached so far and future attach() calls reach it automatically.
    discord_adapter = None
    discord_nested = gateway_config.get("discord") if isinstance(gateway_config.get("discord"), dict) else {}
    discord_token = (
        (discord_nested or {}).get("token", "")
        or os.environ.get("PROMETHEUS_DISCORD_TOKEN", "")
    )
    discord_enabled = bool((discord_nested or {}).get("enabled", False))
    if discord_token and discord_enabled:
        try:
            from prometheus.gateway.discord import DiscordAdapter
            discord_config = PlatformConfig(
                platform=Platform.DISCORD,
                token=discord_token,
                allowed_guild_ids=[
                    int(g) for g in (discord_nested or {}).get("guild_ids", []) or []
                ],
                allowed_channel_ids=[
                    int(c) for c in (discord_nested or {}).get("channel_ids", []) or []
                ],
                # Discord DM user allowlist (audit P2.4). Threaded here so the
                # config key is LIVE, not config-dark: a new PlatformConfig field
                # no construction site populates is the exact defect class this
                # repository's drift guard cannot see. Empty = any DM (the
                # historical posture, deliberately unchanged by this PR).
                allowed_user_ids=[
                    int(u) for u in (discord_nested or {}).get("user_ids", []) or []
                ],
                # The owner (gateway trust). Empty: the bot application's owner, learned at connect.
                owner_user_ids=resolve_owner_user_ids(discord_nested),
            )
            if "system_prompt" not in dir():
                from prometheus.context.prompt_assembler import build_runtime_system_prompt
                from prometheus.skills.loader import skills_for_prompt
                system_prompt = build_runtime_system_prompt(
                    cwd=str(_agent_cwd), config=config, project_files=False,
                    skills=skills_for_prompt(),
                    memory_content=_boot_memory_content,
                )
            discord_adapter = DiscordAdapter(
                config=discord_config,
                agent_loop=agent_loop,
                tool_registry=registry,
                system_prompt=system_prompt,
                model_name=model_name,
                model_provider=model_config.get("provider", "llama_cpp"),
                session_manager=session_manager,
                prometheus_config=config,
                # Same detected window the web path receives —
                # one detection, one resolution, so /context and
                # Beacon's panel cannot disagree.
                detected_context_size=detected_ctx_size,
            )
            discord_adapter.profile_state = profile_state
            discord_adapter.security_config = security_config  # item W: /workspace validation
            # SPRINT G1 contract: registering replays every subsystem attached
            # so far (cost tracker, approval queue, printing press, …) onto
            # Discord.
            gateway_registry.register_adapter(discord_adapter)
            await discord_adapter.start()
            archive.archive_event("discord_started")
            logger.info("Discord adapter started")
        except ImportError:
            logger.warning(
                "Discord is enabled but discord.py is not installed. "
                "Install with: pip install 'oara-prometheus[discord]'"
            )
        except Exception as exc:
            logger.error(
                "Failed to start Discord adapter: %s",
                str(exc).replace(discord_token, "***"),
            )

    # Heartbeat — also watches background tasks and pushes proactive
    # finish/fail + progress notifications to the user (audit fix #3).
    from prometheus.tasks.manager import get_task_manager
    from prometheus.tasks.store import TaskStore
    tasks_config = config.get("tasks", {})
    # The daemon's own notices (cron failures, task finish/fail): the owner's private chat, or nowhere.
    _notify_chat = _owner_chat
    # Managed tasks: configure the singleton manager with durability (TaskStore)
    # and system-trust command vetting (same SecurityGate as cron/agent). The
    # SignalBus is wired later (after SENTINEL init) so task_completed/_failed
    # can drive re-engagement; notification stays in the heartbeat regardless.
    task_manager = get_task_manager()
    try:
        task_manager.store = TaskStore()
    except Exception:
        logger.warning(
            "TaskStore init failed — tasks will not survive restart", exc_info=True
        )
    task_manager.security_gate = security_gate
    task_manager.default_timeout_seconds = int(
        tasks_config.get("default_timeout_seconds", task_manager.default_timeout_seconds)
    )
    task_manager.poll_initial_interval = float(
        tasks_config.get("poll_initial_interval_seconds", task_manager.poll_initial_interval)
    )
    task_manager.poll_max_interval = float(
        tasks_config.get("poll_max_interval_seconds", task_manager.poll_max_interval)
    )
    # Workers resolve their route against THIS config (tasks/worker_route.py),
    # and the worker-model setting is seeded from it (workers.model).
    try:
        from prometheus.config.defaults import resolve_config_path
        from prometheus.tasks.worker_settings import (
            WorkerModelSetting,
            set_worker_model_setting,
            worker_timeout_seconds,
        )

        task_manager.worker_timeout_seconds = worker_timeout_seconds(config)
        task_manager.child_config_path = str(resolve_config_path(args.config))
        set_worker_model_setting(WorkerModelSetting(config=config))
    except Exception:
        logger.warning("worker route wiring failed — workers resolve the config "
                       "they find", exc_info=True)
    heartbeat = Heartbeat(
        gateway=telegram,
        task_manager=task_manager,
        notify_chat_id=_notify_chat,
        boot_sha=boot_sha,
        # Telemetry v2 outcomes (WP-X.54 T-4): the `abandoned` sweep. None when
        # telemetry is off, and then there is no sweep.
        telemetry=telemetry,
        # Optional: suppress the merged-but-dark nudge inside an operator-armed
        # maintenance window. Empty by default (feature off).
        maintenance_db=(config.get("heartbeat", {}) or {}).get("maintenance_db", ""),
    )
    # Event-loop lag watchdog. Started ONCE here rather than per-turn, so it
    # also samples while the daemon is idle — an idle stall is exactly the
    # case a per-turn timer cannot see, and Beacon terminates the socket at
    # 45s of silence regardless of whether a turn is running.
    from prometheus.engine import loop_watchdog as _loop_watchdog
    watchdog_task = asyncio.create_task(_loop_watchdog.watch(),
                                        name="event-loop-watchdog")
    # Registered for shutdown like every other long-running task. It was the
    # ONE that was not: `tasks` is what the shutdown path cancels and awaits,
    # so the watchdog ran through shutdown, was never awaited, and could log
    # "Task was destroyed but it is pending". Found by ruff F841 — the unused
    # variable was pointing at the missing registration, not at a dead local.
    tasks.append(watchdog_task)

    heartbeat_task = asyncio.create_task(heartbeat.run_forever())
    tasks.append(heartbeat_task)

    # ── The origin refresh behind `deployment.tree_vs_origin` ───────────
    #
    # `origin_main_sha` reads a LOCAL CACHED COPY of origin/main, updated only
    # by a fetch — and on the deploy clone the only thing that fetched was a
    # deploy. So the cache refreshed precisely when the clone became up to
    # date, and the axis could report `in_sync` and nothing else. Measured on
    # production 2026-09-19: the block said `current` with a merged commit
    # unpulled; a bare fetch flipped it to `behind_origin`.
    #
    # This task is the independent refresh. It is registered in `tasks` like
    # every other long-running one so shutdown cancels and awaits it — the
    # watchdog was once the one that was not, and logged "Task was destroyed
    # but it is pending".
    origin_fetcher = fetcher_from_config(config)
    origin_fetch_task = asyncio.create_task(origin_fetcher.run_forever())
    tasks.append(origin_fetch_task)

    # ── Cron command vetting: UNCONDITIONAL ─────────────────────────────
    # Vet cron commands through the SAME SecurityGate as the agent, at system
    # (restricted) trust, before they run unattended (see cron_scheduler).
    #
    # This wiring used to live inside the `if not args.telegram_only:` block
    # below, which made cron's security posture a function of which CHAT
    # SURFACE was enabled — and those are unrelated. `--telegram-only` skips
    # the scheduler loop, but it does NOT stop cron jobs running: the web
    # bridge starts independently (its own `web.enabled` check, same
    # indentation as this block), and POST /api/cron/{name}/run calls
    # execute_job directly. With the gate unwired, cron_scheduler's
    # _get_security_gate() fell back to a lazily-built
    # `SecurityGate.from_config()` — no argument, so DEFAULTS_PATH, which
    # resolves to a file that does not exist, so `sec = {}`.
    #
    # That fails OPEN, not closed. The hardcoded denied_paths floor survives
    # (rm -rf /, /etc writes), but the ten CONFIG-supplied denied_commands do
    # not: measured, `cat /etc/shadow` went DENY -> ALLOW. Wiring the real
    # gate whenever one exists removes the fallback from the live path
    # entirely.
    #
    # Deliberately NOT inside a try/except: security_gate is constructed
    # unconditionally at boot, and a failure to gate cron must take the boot
    # down rather than degrade to an ungated scheduler.
    from prometheus.gateway.cron_scheduler import set_cron_security_gate

    set_cron_security_gate(security_gate)

    # Cron scheduler (skip if --telegram-only). Wire a failure-notification
    # path so cron job failures push a Telegram message — the heartbeat
    # task-watcher only sees BackgroundTaskManager tasks, not cron
    # subprocesses, so without this a failing daily briefing is silent.
    if not args.telegram_only:
        from prometheus.gateway.cron_scheduler import set_cron_notifier
        set_cron_notifier(telegram, _notify_chat)
        # own_signals=False: the daemon owns SIGTERM/SIGINT; the embedded
        # scheduler must not re-register them (FL-1 — last registration
        # wins, and this one was stealing the daemon's shutdown).
        cron_task = asyncio.create_task(run_scheduler_loop(own_signals=False))
        tasks.append(cron_task)
        logger.info(
            "Cron scheduler started (failure notifier %s)",
            "wired" if (telegram is not None and _notify_chat) else "disabled",
        )

    # Memory extractor (optional, from Sprint 5)
    memory_recall = None  # set below when the store comes up; web path reads it
    try:
        from prometheus.memory.learning_switch import start_memory_extraction
        from prometheus.memory.recall import MemoryRecall, RecallConfig, resolve_brain_extension
        from prometheus.memory.store import MemoryStore
        from prometheus.memory.wiki_compiler import WikiCompiler
        from prometheus.tools.builtin.wiki_compile import set_wiki_compiler

        memory_store = MemoryStore()

        # Wiki compiler — auto-compiles after each extraction run
        wiki_compiler = WikiCompiler(store=memory_store, wiki_root=wiki_root)
        set_wiki_compiler(wiki_compiler, memory_store)
        logger.info("Wiki compiler initialised at %s", wiki_compiler.wiki_root)

        # PASSIVE RECALL (MEMORY-3 follow-up): relevant stored facts ride each
        # turn's request-only system prompt — the read half of the extraction
        # pipeline, which was write-only to the model since Sprint 5.
        # Late-assigned onto agent_loop (built long before the store; same
        # pattern as session_manager.lcm_engine above) — run_async reads the
        # attribute per call, so this reaches every subsequent turn.
        recall_cfg = RecallConfig.from_config(config)
        brain_ext = resolve_brain_extension(config, recall_cfg)
        if brain_ext is not None:
            from prometheus.tools.builtin.vault import set_brain_extension
            set_brain_extension(brain_ext)
        if recall_cfg.enabled:
            memory_recall = MemoryRecall(
                store=memory_store,
                config=recall_cfg,
                brain_extension=brain_ext,
            )
            agent_loop.memory_recall = memory_recall
            logger.info(
                "Memory recall wired (max_facts=%d, max_chars=%d, min_confidence=%.2f, brain_extension=%s)",
                recall_cfg.max_facts,
                recall_cfg.max_chars,
                recall_cfg.min_confidence,
                brain_ext.extension_name if brain_ext else "none",
            )
        else:
            logger.info("Memory recall disabled (memory.recall.enabled=false)")

        # memory.extraction.enabled: false builds no extractor at all, so neither
        # the sweep, the pre-compaction flush nor the wiki compile after it runs.
        # The store, the wiki compiler and recall above stay: /note, purge, recall
        # and wiki_query read or write through them.
        _extractor, extractor_task = start_memory_extraction(
            config,
            store=memory_store,
            wiki_compiler=wiki_compiler,
            provider=provider,
            model=model_name,
            telemetry=telemetry,
            lcm_engine=lcm_engine,
        )
        if _extractor is not None:
            extractor = _extractor
        if extractor_task is not None:
            tasks.append(extractor_task)
    except Exception as exc:
        logger.warning("Memory extractor not available: %s", exc)

    # A session's BACKEND choice (`/4090`) is stored like every other choice
    # (the persister is wired above, before the gateways) and restored HERE, at
    # boot, but only onto a box the boot probe found up. A session whose box is
    # down comes back on the primary, said once in the log; a dead pointer is
    # never restored. Placed after the agent loop and its LCM engine exist and
    # after the boot probe, so restore sees real probe results.
    if model_router is not None and _choice_store is not None and hasattr(
        _choice_store, "all_session_backends"
    ):
        try:
            from prometheus.router.model_router import restore_backend_overrides, settle_restore
            restored, skipped = restore_backend_overrides(
                model_router, backend_registry, _choice_store.all_session_backends(), config,
            )
            if restored or skipped:
                logger.info(
                    "Backend overrides restored for %d session(s); %d left on the primary",
                    restored, len(skipped),
                )
            settle_restore(skipped, _choice_store, telemetry)
        except Exception:  # noqa: BLE001 — restore is a convenience; boot continues on the primary
            logger.exception("Backend override restore failed; sessions start on the primary")

    # Infrastructure self-awareness — AnatomyScanner (Sprint 18 ANATOMY)
    anatomy_config = config.get("anatomy", {})
    if anatomy_config.get("enabled", True):
        try:
            from prometheus.infra.anatomy import AnatomyScanner
            from prometheus.infra.anatomy_writer import AnatomyWriter
            from prometheus.infra.project_configs import ProjectConfigStore
            from prometheus.tools.builtin.anatomy import set_anatomy_components

            scanner = AnatomyScanner.from_config(
                config,
                # Model facts come from the registry's probe — one implementation,
                # shared with the catalog and /api/backends; ANATOMY.md gains the
                # backends table. The SSH GPU leg stays the scanner's.
                registry=backend_registry,
            )
            anatomy_writer = AnatomyWriter()
            project_store = ProjectConfigStore()
            set_anatomy_components(scanner, anatomy_writer, project_store, config)

            if anatomy_config.get("scan_on_startup", True):
                state = await scanner.scan()
                anatomy_writer.write(state, project_store.summaries())
                logger.info("Infrastructure scan complete: %s, model=%s",
                            state.hostname, state.model_name)

                # Doctor startup check — log warnings/errors from diagnostics
                doctor_cfg = config.get("doctor", {})
                if doctor_cfg.get("startup_check", True):
                    try:
                        from prometheus.infra.doctor import Doctor
                        doctor = Doctor(config, config_path=args.config)
                        report = await doctor.diagnose(state)
                        for check in report.checks:
                            if check.status == "error":
                                logger.error("Doctor: %s — %s", check.name, check.message)
                                if check.fix:
                                    logger.error("  Fix: %s", check.fix.strip().split("\n")[0])
                            elif check.status == "warning":
                                logger.warning("Doctor: %s — %s", check.name, check.message)
                                if check.fix:
                                    logger.warning("  Fix: %s", check.fix.strip().split("\n")[0])
                        if report.has_errors:
                            logger.error("Doctor: %d error(s) found at startup. Run /doctor for details.",
                                         sum(1 for c in report.checks if c.status == "error"))
                        elif report.has_warnings:
                            logger.warning("Doctor: %d warning(s) at startup. Run /doctor for details.",
                                           sum(1 for c in report.checks if c.status == "warning"))
                        else:
                            logger.info("Doctor: all checks passed")
                    except Exception as exc:
                        logger.debug("Doctor startup check skipped: %s", exc)
        except Exception as exc:
            logger.warning("Anatomy system not available: %s", exc)

    # Learning loop — SkillCreator (auto-generate skills from successful tasks)
    skill_creator = _wire_skill_creator(
        agent_loop,
        provider,
        model_name=model_name,
        learning_config=config.get("learning", {}) or {},
        telemetry=telemetry,
    )

    # Teacher escalation (SPRINT-TEACHER-ESCALATION): cloud-teacher recovery
    # for failed local agent turns. Inert unless escalation.teacher_model is
    # set in config; from_config always returns an engine so /escalations can
    # report the unarmed state. SignalBus is wired later in the SENTINEL
    # block (same late-wire pattern as SkillCreator).
    escalation_engine = None
    try:
        from prometheus.escalation.teacher import TeacherEscalation
        escalation_engine = TeacherEscalation.from_config(
            config,
            telemetry=telemetry,
            skill_creator=skill_creator,
        )
        gateway_registry.attach("escalation_engine", escalation_engine)
        if escalation_engine.is_armed:
            logger.info(
                "Teacher escalation armed: %s (max %d/session)",
                escalation_engine.stats()["teacher"],
                escalation_engine.stats()["max_per_session"],
            )
        else:
            logger.info("Teacher escalation inert (escalation.teacher_model unset)")
    except Exception as exc:
        logger.warning("Teacher escalation not available: %s", exc)

    # Learning loop — SkillRefiner (refine existing skills when execution deviates beneficially)
    try:
        from prometheus.learning.skill_refiner import SkillRefiner
        skill_refiner = SkillRefiner.from_config(
            provider, args.config, telemetry=telemetry
        )
        if skill_refiner is not None:
            # Override model to match the running model_name (from_config can't know it)
            skill_refiner._model = model_name
            agent_loop.add_post_task_hook(skill_refiner.maybe_refine_loaded)
            logger.info("SkillRefiner wired to agent loop post-task hook")
        else:
            logger.info("SkillRefiner: disabled by config (learning.skill_refinement_enabled)")
    except Exception as exc:
        logger.warning("SkillRefiner not available: %s", exc)

    # SENTINEL proactive subsystem (Sprint 9)
    sentinel_config = config.get("sentinel", {})
    if _sentinel_enabled(sentinel_config):
        try:
            from prometheus.sentinel.signals import SignalBus
            from prometheus.sentinel.autodream import AutoDreamEngine
            from prometheus.sentinel.observer import ActivityObserver
            from prometheus.sentinel.wiki_lint import WikiLinter
            from prometheus.sentinel.memory_consolidator import MemoryConsolidator
            from prometheus.sentinel.telemetry_digest import TelemetryDigest
            from prometheus.sentinel.knowledge_synth import KnowledgeSynthesizer
            from prometheus.sentinel.wiki_synthesizer import WikiSynthesizer
            from prometheus.tools.builtin.sentinel_status import set_sentinel_components
            from prometheus.tools.builtin.wiki_lint_tool import (
                set_wiki_linter as set_lint_wiki_linter,
            )
            from prometheus.tools.builtin.sentinel_status import SentinelStatusTool
            from prometheus.tools.builtin.wiki_lint_tool import WikiLintTool

            # SignalBus Persistence sprint: pass the live telemetry handle so
            # emissions land in signal_events synchronously. Falls back to
            # get_telemetry_handle() if omitted, but explicit is clearer.
            signal_bus = SignalBus(telemetry=telemetry)

            # Leaf components
            wiki_linter = WikiLinter(wiki_root=wiki_root)
            set_lint_wiki_linter(wiki_linter)

            mem_consolidator = None
            if "memory_store" in dir():
                mem_consolidator = MemoryConsolidator(
                    memory_store,
                    stale_days=sentinel_config.get("stale_threshold_days", 90),
                    decay_rate=sentinel_config.get("confidence_decay_rate", 0.05),
                )

            # The digest reads telemetry unguarded: with telemetry off it would
            # raise every dream cycle, so it is not built.
            tel_digest = None
            if telemetry is not None:
                try:
                    tel_digest = TelemetryDigest(
                        telemetry,
                        period_hours=sentinel_config.get("digest_lookback_hours", 24),
                    )
                except Exception:
                    logger.debug("SENTINEL: telemetry digest not available")

            knowledge_synth = None
            # Works from facts extracted from chats, so memory.extraction.enabled
            # turns it off as well as its own key.
            from prometheus.memory.learning_switch import insight_synthesis_enabled

            if "memory_store" in dir() and insight_synthesis_enabled(config, sentinel_config):
                knowledge_synth = KnowledgeSynthesizer(
                    store=memory_store,
                    provider=provider,
                    model=model_name,
                    budget_tokens=sentinel_config.get("dream_budget_tokens", 2000),
                    telemetry=telemetry,
                    wiki_root=wiki_root,
                )

            wiki_synthesizer = None
            _wiki_refusal = None
            if (
                "memory_store" in dir()
                and insight_synthesis_enabled(config, sentinel_config)
                and sentinel_config.get("wiki_synthesis_enabled", False)
            ):
                from prometheus.sentinel.wiki_synthesizer import wiki_synthesis_refusal
                from prometheus.telemetry.cost import billing_host_of

                _wiki_refusal = wiki_synthesis_refusal(
                    (config.get("model") or {}).get("provider", "llama_cpp"), sentinel_config,
                    address=billing_host_of(provider))
                if _wiki_refusal is not None:
                    logger.warning("SENTINEL: %s", _wiki_refusal)
            if _wiki_refusal is None and (
                "memory_store" in dir()
                and insight_synthesis_enabled(config, sentinel_config)
                and sentinel_config.get("wiki_synthesis_enabled", False)
            ):
                wiki_synthesizer = WikiSynthesizer(
                    store=memory_store,
                    provider=provider,
                    model=model_name,
                    wiki_root=wiki_root,
                    wiki_compiler=wiki_compiler if "wiki_compiler" in dir() else None,
                    max_pages_per_cycle=sentinel_config.get("wiki_synthesis_max_pages", 3),
                    telemetry=telemetry,
                )

            # Orchestrators
            autodream = AutoDreamEngine(
                signal_bus,
                wiki_linter=wiki_linter,
                memory_consolidator=mem_consolidator,
                telemetry_digest=tel_digest,
                knowledge_synth=knowledge_synth,
                wiki_synthesizer=wiki_synthesizer,
                config=sentinel_config,
            )
            observer = ActivityObserver(
                signal_bus,
                gateway=telegram,
                config=sentinel_config,
            )

            # Wire signal bus into existing subsystems
            heartbeat.signal_bus = signal_bus
            if "extractor" in dir():
                extractor.signal_bus = signal_bus
            # Sprint S1 (visible memory & skills): SkillCreator/SkillRefiner
            # also publish to the bus so the gateways and Beacon can surface
            # skill_created / skill_refined events. The setter pattern lets
            # us delay the wire until after SignalBus is constructed
            # (SkillCreator is wired earlier in the daemon, before this block).
            if skill_creator is not None:
                skill_creator.signal_bus = signal_bus
            # Approval lifecycle push (feat/approval-push): enqueue/approve/
            # deny/expiry flow to the bus so the WS bridge can frame them to
            # connected clients — Beacon learns of a pending approval the
            # moment it exists, not on the next poll. The queue may be None
            # (config gate) — guard like the other late wires.
            if "approval_queue" in dir() and approval_queue is not None:
                approval_queue.signal_bus = signal_bus
            # Desktop prompts reach Beacon the same way (computer-use v1.1).
            computer.attach_signal_bus(signal_bus)
            # And a request to lift a device's hold.
            hold_lifts.signal_bus = signal_bus
            if "skill_refiner" in dir() and skill_refiner is not None:
                skill_refiner.signal_bus = signal_bus
            # SPRINT-TEACHER-ESCALATION: golden traces + escalation events
            # flow through the bus once it exists (engine falls back to a
            # direct telemetry row before this point).
            if escalation_engine is not None:
                escalation_engine.signal_bus = signal_bus
            # SPRINT-CONTEXT-COMPACTOR: compaction events flow through the
            # bus once it exists (the compactor falls back to a direct
            # telemetry row before this point).
            if compactor is not None:
                compactor.signal_bus = signal_bus
            # MemoryTool (hermes_memory_tool) emits memory_updated on
            # MEMORY.md / USER.md writes. Module-level setter matches the
            # tools/builtin/sentinel_status.py pattern.
            try:
                from prometheus.memory.hermes_memory_tool import (
                    set_memory_signal_bus,
                )
                set_memory_signal_bus(signal_bus)
            except Exception:
                logger.debug("memory signal bus wiring skipped", exc_info=True)
            # Sprint S1 Stream 2 + SPRINT G1: every gateway subscribes to
            # skill_created / skill_refined / memory_updated / curator_report
            # for user-facing notifications (default quiet mode). setattr
            # invokes each adapter's signal_bus property setter, which does
            # the actual subscribe.
            gateway_registry.attach("signal_bus", signal_bus)
            # Managed tasks: wire the bus so task_completed/task_failed drive
            # re-engagement. The completion handler injects task results back
            # into the creating session via the shared inject_turn primitive
            # (notification stays in the heartbeat). Re-engagement requires the
            # bus, so it is off when SENTINEL is disabled; notification still works.
            task_manager.signal_bus = signal_bus
            try:
                from prometheus.tasks.completion_handler import TaskCompletionHandler

                from prometheus.tasks.reengage import get_reengage_router

                # Re-engagement goes to the conversation's own surface: a
                # telegram:* chat through Telegram, anything else through the
                # web bridge (set when the web launcher builds it), with or
                # without Telegram configured (#704).
                reengage = get_reengage_router()
                reengage.telegram = (
                    getattr(telegram, "inject_turn", None)
                    if "telegram" in dir() and telegram is not None
                    else None
                )
                task_completion = TaskCompletionHandler(
                    signal_bus=signal_bus,
                    inject_turn=reengage,
                    config=tasks_config,
                )
                await task_completion.start()
                logger.info("TaskCompletionHandler subscribed (managed-task reengage)")
            except Exception:
                logger.warning("TaskCompletionHandler wiring failed", exc_info=True)

            # Start (signal-reactive, no separate tasks needed)
            await observer.start()
            await autodream.start()

            # Wire tool singletons and register
            set_sentinel_components(signal_bus, observer, autodream)
            registry.register(SentinelStatusTool())
            registry.register(WikiLintTool())

            logger.info("SENTINEL proactive subsystem started")
            _update_grammar()  # Regenerate grammar to include SENTINEL tools
        except Exception as exc:
            logger.warning("SENTINEL not available: %s", exc)

    # SUNRISE: GoldenTraceExporter — periodic JSONL export of golden traces.
    # Runs independent of SENTINEL but uses the bus if SENTINEL is up so
    # downstream consumers (e.g. GEPAEngine) can react to fresh exports.
    try:
        trajectory_cfg = config.get("trajectory_export", {})
        # Golden traces come out of telemetry.db: with telemetry off there is
        # nothing to export, and the exporter calls telemetry unguarded.
        if trajectory_cfg.get("enabled", False) and telemetry is None:
            logger.warning(
                "GoldenTraceExporter: not started — trajectory_export.enabled "
                "is true but %s", TELEMETRY_OFF_NOTE,
            )
        if trajectory_cfg.get("enabled", False) and telemetry is not None:
            from prometheus.sentinel.golden_trace_exporter import GoldenTraceExporter
            # The conversation store is what makes an exported trace
            # trainable: telemetry records the tool call, the LCM store holds
            # the conversation that prompted it, and the export rejoins them
            # by session_id. Without it every row is skipped as untrainable.
            try:
                from prometheus.memory.lcm_conversation_store import (
                    LCMConversationStore,
                )
                trace_conv_store = LCMConversationStore()
            except Exception:
                logger.warning(
                    "GoldenTraceExporter: no conversation store — golden "
                    "traces cannot be paired with their context and will be "
                    "skipped", exc_info=True,
                )
                trace_conv_store = None
            golden_exporter = GoldenTraceExporter(
                telemetry=telemetry,
                signal_bus=signal_bus if "signal_bus" in dir() else None,
                config=trajectory_cfg,
                conversation_store=trace_conv_store,
            )
            exporter_task = await golden_exporter.start()
            if exporter_task is not None:
                tasks.append(exporter_task)
                logger.info("GoldenTraceExporter started")
    except Exception as exc:
        logger.warning("GoldenTraceExporter not available: %s", exc)

    # Sprint S1 (visible memory & skills): Curator — periodic consolidation
    # pass over ~/.prometheus/skills/auto/. Two-stage pipeline (deterministic
    # state transitions + LLM-suggested consolidations/prunings). Pinned
    # skills protected. Prunings move files to auto/.archive/ — never delete.
    # Pattern adapted from Hermes agent/curator.py. See
    # prometheus/learning/curator.py for the design notes and divergences.
    try:
        from prometheus.learning.curator import Curator, set_curator
        curator = Curator.from_config(
            provider,
            model=model_name,
            signal_bus=signal_bus if "signal_bus" in dir() else None,
            config=config,
            telemetry=telemetry,
        )
        if curator is not None:
            curator_task = await curator.start()
            if curator_task is not None:
                tasks.append(curator_task)
                logger.info(
                    "Curator: wired (interval=%ds, stale=%dd, archive=%dd)",
                    curator._interval,
                    curator._stale_after_days,
                    curator._archive_after_days,
                )
            # Register the singleton so /curator commands can reach it.
            set_curator(curator)
        else:
            logger.info("Curator: disabled by config (learning.curator_enabled)")
    except Exception as exc:
        logger.warning("Curator not available: %s", exc)

    # Coding-mode Docker sandboxes: sweep containers a crashed or killed run
    # left behind. The config has always described this as happening "on
    # daemon start"; until this call existed it described nothing, and stale
    # containers accumulated until someone noticed by hand.
    try:
        _coding_cfg = config.get("coding", {}) or {}
        if _coding_cfg.get("docker_cleanup_enabled", True):
            from prometheus.coding.sandbox import (
                cleanup_stale_docker_containers,
                docker_available,
            )

            if docker_available():
                _max_age = float(
                    _coding_cfg.get("docker_cleanup_max_age_hours", 24)
                )
                _removed = await asyncio.to_thread(
                    cleanup_stale_docker_containers, max_age_hours=_max_age
                )
                if _removed:
                    logger.info(
                        "Coding sandboxes: removed %d stale container(s) "
                        "older than %.0fh",
                        len(_removed), _max_age,
                    )
    except Exception as exc:
        # Never block startup on housekeeping.
        logger.warning("Coding sandbox cleanup skipped: %s", exc)

    # GRAFT-SYMBIOTE Session A: SymbioteCoordinator (Scout → Harvest → Graft).
    # Tools were registered in create_tool_registry; the coordinator is
    # exposed via prometheus.symbiote.set_coordinator() so the tools and
    # /symbiote Telegram command can find it.
    try:
        symbiote_cfg = config.get("symbiote", {}) or {}
        if symbiote_cfg.get("enabled", False):
            from pathlib import Path as _Path
            from prometheus.symbiote import set_coordinator
            from prometheus.symbiote.coordinator import SymbioteCoordinator
            from prometheus.symbiote.github_search import (
                GitHubClient,
                GitHubSearchTool,
            )
            from prometheus.symbiote.graft import GraftEngine
            from prometheus.symbiote.harvest import HarvestEngine
            from prometheus.symbiote.license_gate import LicenseGate
            from prometheus.symbiote.scout import ScoutEngine
            from prometheus.symbiote.code_scanner import DangerousCodeScanner

            sym_license_gate = LicenseGate()
            sym_scanner = DangerousCodeScanner()
            sym_gh_client = GitHubClient.from_config(symbiote_cfg)
            sym_search_tool = GitHubSearchTool(client=sym_gh_client)
            sym_scout = ScoutEngine(
                github_search=sym_search_tool,
                license_gate=sym_license_gate,
                provider=provider,
                model=symbiote_cfg.get("scout_model", model_name),
            )
            sandbox_dir = _Path(
                symbiote_cfg.get("sandbox_dir", "~/.prometheus/symbiote/sandbox/")
            ).expanduser()
            harvest_dir = _Path(
                symbiote_cfg.get("harvest_dir", "~/.prometheus/symbiote/harvests/")
            ).expanduser()
            sym_harvest = HarvestEngine(
                scanner=sym_scanner,
                license_gate=sym_license_gate,
                provider=provider,
                model=symbiote_cfg.get("harvest_model", model_name),
                max_repo_size_mb=int(symbiote_cfg.get("max_repo_size_mb", 100)),
                file_budget_max=int(symbiote_cfg.get("file_budget_max", 15)),
                file_budget_kb=int(symbiote_cfg.get("file_budget_kb", 50)),
                clone_timeout=int(symbiote_cfg.get("clone_timeout_seconds", 60)),
                sandbox_root=sandbox_dir,
                harvest_root=harvest_dir,
            )
            sym_graft = GraftEngine(scanner=sym_scanner, project_root=Path.cwd())
            sym_db_path = _Path(
                symbiote_cfg.get("sessions_db", "~/.prometheus/symbiote/sessions.db")
            ).expanduser()
            sym_db_path.parent.mkdir(parents=True, exist_ok=True)
            symbiote_coordinator = SymbioteCoordinator(
                scout_engine=sym_scout,
                harvest_engine=sym_harvest,
                graft_engine=sym_graft,
                db_path=sym_db_path,
            )
            set_coordinator(symbiote_coordinator)
            logger.info("SymbioteCoordinator wired (sessions=%s)", sym_db_path)

            # GRAFT-SYMBIOTE Session B: BackupVault + MorphEngine.
            # Attached to the Telegram adapter so /symbiote
            # backup/backups/restore/morph/swap can find them.
            backup_cfg = symbiote_cfg.get("backup", {}) or {}
            morph_cfg = symbiote_cfg.get("morph", {}) or {}
            sym_backup_vault = None
            if backup_cfg.get("enabled", True):
                from prometheus.symbiote.backup_vault import BackupVault
                sym_backup_vault = BackupVault(
                    project_root=Path.cwd(),
                    vault_root=_Path(
                        backup_cfg.get("vault_root", "~/.prometheus/symbiote/backups")
                    ).expanduser(),
                    max_backups=int(backup_cfg.get("max_backups", 10)),
                    include_identity=bool(backup_cfg.get("include_identity", True)),
                    include_config=bool(backup_cfg.get("include_config", True)),
                    exempt_from_retention=set(backup_cfg.get("exempt_from_retention") or []) or None,
                )
                gateway_registry.attach("_backup_vault", sym_backup_vault)
                logger.info("BackupVault wired (vault_root=%s)", sym_backup_vault._vault_root)

            if morph_cfg.get("enabled", False) and sym_backup_vault is not None:
                from prometheus.symbiote.morph import MorphEngine
                manager_override = morph_cfg.get("daemon_manager", "auto")
                manager_override = manager_override if manager_override != "auto" else None
                sym_morph_engine = MorphEngine(
                    backup_vault=sym_backup_vault,
                    project_root=Path.cwd(),
                    candidate_root=_Path(
                        morph_cfg.get("candidate_dir", "~/.prometheus/symbiote/candidate/")
                    ).expanduser(),
                    post_mortem_root=_Path(
                        morph_cfg.get("post_mortem_dir", "~/.prometheus/symbiote/post_mortem/")
                    ).expanduser(),
                    health_check_timeout=int(
                        morph_cfg.get("health_check_timeout_seconds", 60)
                    ),
                    health_check_interval=int(
                        morph_cfg.get("health_check_interval_seconds", 5)
                    ),
                    consecutive_passes_required=int(
                        morph_cfg.get("consecutive_passes_required", 3)
                    ),
                    daemon_manager_override=manager_override,
                    daemon_health_url=morph_cfg.get("daemon_health_url"),
                )
                gateway_registry.attach("_morph_engine", sym_morph_engine)
                logger.info(
                    "MorphEngine wired (manager_override=%s)", manager_override or "auto",
                )
    except Exception as exc:
        logger.warning("SymbioteCoordinator not available: %s", exc)

    # SUNRISE Session B: GEPA — idle-time skill evolution.
    # Requires SENTINEL (signal_bus) to be available. Subscribes to idle
    # signals; runs at most once per gepa_max_frequency_hours after
    # gepa_min_idle_minutes of continuous idle.
    gepa_engine = None
    try:
        learning_cfg = config.get("learning", {}) or {}
        # GEPA's evidence is skill loads in telemetry.db. Handed no tracker it
        # opens that file BY PATH and works on frozen rows — so with telemetry
        # off it is not built at all.
        if learning_cfg.get("gepa_enabled", False) and telemetry is None:
            logger.warning(
                "GEPAEngine: not started — learning.gepa_enabled is true but %s",
                TELEMETRY_OFF_NOTE,
            )
        if (
            learning_cfg.get("gepa_enabled", False)
            and "signal_bus" in dir()
            and telemetry is not None
        ):
            from prometheus.learning.gepa import GEPAOptimizer
            from prometheus.providers.main_model import live_main_model
            from prometheus.sentinel.gepa_engine import GEPAEngine

            evals_cfg = config.get("evals", {}) or {}
            gepa_optimizer = GEPAOptimizer(
                provider=provider,
                # Variants are written by the main provider, so with no
                # learning.gepa_model they are sent the main model, read at each
                # call. They were sent "default", which vLLM refuses.
                main_model=live_main_model(model_router, model_name),
                # Decides whether variants may be generated at all: a hosted
                # provider only with learning.gepa_allow_hosted: true.
                provider_name=model_config.get("provider", "llama_cpp"),
                judge_base_url=evals_cfg.get("judge_base_url"),
                # The pin from_config() already reads. Without it the in-daemon
                # judge graded with whatever its endpoint listed first.
                judge_model=evals_cfg.get("judge_model"),
                telemetry=telemetry,
                config=learning_cfg,
            )
            gepa_engine = GEPAEngine(
                optimizer=gepa_optimizer,
                signal_bus=signal_bus,
                config=learning_cfg,
            )
            await gepa_engine.start()
            # Expose to every gateway adapter so /gepa commands can find it.
            gateway_registry.attach("_gepa_engine", gepa_engine)
            logger.info("GEPAEngine started")
    except Exception as exc:
        logger.warning("GEPAEngine not available: %s", exc)

    # Web bridge (Beacon dashboard backend)
    web_config = config.get("web", {})
    banner_port: int | None = None
    if web_config.get("enabled", False):
        # ── API token bootstrap (Onboarding Phase 0, item 2) ────────────
        # Web-on must not mean open-by-accident: with no token configured
        # anywhere, mint one, persist it to the env file, and print it
        # ONCE. An explicit empty PROMETHEUS_API_TOKEN= stays OPEN
        # (deliberate). Either way the auth state is logged every start.
        from prometheus.config.api_token import (
            describe_web_auth,
            ensure_api_token,
            format_minted_banner,
            warn_if_token_shell_readable,
            web_refused_on_bootstrap_failure,
        )
        # A bootstrap RAISE (unwritable env-file dir → a minted token cannot
        # persist) used to log one ERROR and launch open anyway. Capture it so
        # the decision below can refuse-to-serve instead. See
        # web_refused_on_bootstrap_failure() for why this differs from
        # deliberate-open (an explicit empty token resolves to "" with no raise).
        _token = ""
        _token_bootstrap_failed = False
        try:
            _token, _minted = ensure_api_token(config)
            if _minted:
                print(format_minted_banner(_token), flush=True)
                logger.warning(
                    "web auth: NEW API token generated and saved to %s "
                    "(printed once above — `oara token show` re-prints it)",
                    get_env_file_path(),
                )
        except Exception:
            _token_bootstrap_failed = True
            logger.error("API token bootstrap failed", exc_info=True)
        # The token's LOCATION, not only its presence: web.api_token in prometheus.yaml, a token file outside
        # ~/.config/*/*env, or a moved env file leave it readable by a floored shell. Said loudly at startup.
        # A task, not awaited: the floor probe can take seconds, and the check never raises.
        _token_location_check = asyncio.create_task(warn_if_token_shell_readable(config))

        # Refuse-to-serve: could not establish a token AND none is configured.
        # Serving now would expose the control plane unauthenticated, so the
        # bridge does not bind. Distinct from deliberate-open (an explicit
        # empty token resolves to _token="" with NO exception), which serves
        # open as the operator chose and is reported by describe_web_auth below.
        _web_refused = web_refused_on_bootstrap_failure(
            config, bootstrap_raised=_token_bootstrap_failed
        )
        if _web_refused:
            logger.critical(
                "WEB REFUSED: the API token could not be bootstrapped "
                "(env file at %s is likely unwritable — permissions, full "
                "disk, or a read-only HOME) and no token is configured. "
                "Serving would expose an unauthenticated control plane with "
                "shell-capable tools on all interfaces. Fix the env-file "
                "location or set web.api_token / PROMETHEUS_API_TOKEN "
                "explicitly. The web bridge is NOT starting.",
                get_env_file_path(),
            )
        else:
            logger.info(describe_web_auth(config))
        try:
            from prometheus.web.launcher import launch_web
            from prometheus.engine.agent_loop import LoopContext

            # Build system prompt if not already available
            if "system_prompt" not in dir():
                from prometheus.context.prompt_assembler import build_runtime_system_prompt
                from prometheus.skills.loader import skills_for_prompt
                system_prompt = build_runtime_system_prompt(
                    cwd=str(_agent_cwd), config=config, project_files=False,
                    skills=skills_for_prompt(),
                    memory_content=_boot_memory_content,
                )

            loop_context = LoopContext(
                provider=provider,
                model=model_name,
                cwd=_agent_cwd,
                chosen_work_root=_work_folder,
                fallback=build_fallback_target(model_config, detected_model=model_name, registry=backend_registry),
                system_prompt=system_prompt,
                max_tokens=4096,
                output_caps=OutputCaps.from_config(config),
                acting_agent=_delegation_acting(config),
                delegated_by=_delegation_grantor(config),
                tool_registry=registry,
                # The SAME dict the AgentLoop's tools read, not a copy: the subagent spawner (#761) and the
                # printing-press registry are attached there, and a Beacon turn built without them offered the
                # `agent` tool and always answered "SubagentSpawner not configured". Sharing the object keeps a
                # later attach reaching both loops. Checked at boot by loop_tool_metadata_divergence below.
                tool_metadata=agent_loop._tool_metadata,
                permission_checker=security_gate,
                hook_executor=hook_executor,
                shadow_seam=shadow_seam,
                adapter=adapter,
                telemetry=telemetry,
                model_router=model_router,
                divergence_detector=divergence_detector,
                tool_result_max=config.get("context", {}).get("tool_result_max", 4000),
                # ...and the SEVENTH (selector-survey 2026-08-11) — a NEW
                # geometry the drift guard was structurally blind to: these
                # five had config keys that only __main__.py threaded, so BOTH
                # daemon constructions lacked them EQUALLY and the two-loop
                # comparison saw no drift. Masked further by coincidence: the
                # dataclass defaults equal today's live config values, so
                # behavior matched until the day someone edited the key. The
                # parity guard now also checks CLI-threaded config kwargs
                # against both daemon sites.
                tool_results_turn_budget=config.get("context", {}).get("tool_results_turn_budget", 8000),
                microcompact_after_turns=config.get("context", {}).get("microcompact_after_turns", 3),
                microcompact_on_cloud=config.get("context", {}).get("microcompact_on_cloud", False),
                infrastructure_in_hosted_prompt=include_infrastructure_in_hosted_prompt(config),
                microcompact_keep_chars=config.get("context", {}).get("microcompact_keep_chars", 200),
                microcompact_keep_chars_no_lcm=config.get("context", {}).get("microcompact_keep_chars_no_lcm", 500),
                # Phase 3.5: web bridge is its own session namespace.
                #
                # READ THIS BEFORE "FIXING" IT. This is a ROUTING NAMESPACE that
                # happens to sit in a field called session_id — it is NOT this
                # turn's conversation id, because ONE context is shared by every
                # web session (run_async builds a per-call context; the web path
                # cannot). Readers that want the conversation must use the
                # per-call argument: `session_id or context.session_id`, the
                # idiom already used for the FMV turn key, the ephemeral check
                # and the divergence task id, and named `effective_session_id`
                # in _run_loop.
                #
                # The literal is LOAD-BEARING and must not be changed to None or
                # to a real id: "web" is a member of _USER_SESSION_LITERALS
                # (permissions/checker.py), so origin_from_session_id("web") is
                # USER — while "web:" is NOT in _USER_SESSION_PREFIXES, making
                # origin_from_session_id("web:abc") SYSTEM. That classification
                # decides whether a human counts as present to sanction the next
                # tool call, so swapping this value silently demotes every
                # Beacon turn to the stricter class. Descriptive readers only.
                session_id="web",
                # Sprint 2 (OAra): the web path was the ONLY path without the
                # compactor — AgentLoop.run_async() threads it for telegram/CLI,
                # but this pre-built context never got it, so web/Beacon/Bridge
                # turns could never trigger assembly-time compaction even with
                # compaction.enabled=true. One line, months of config-dark.
                compactor=compactor,
                # PASSIVE RECALL: same compactor lesson — this pre-built
                # context bypasses AgentLoop.run_async, so thread it here or
                # web/Beacon turns silently never recall. None when the
                # extractor block failed or recall is disabled.
                memory_recall=memory_recall,
                # Agent profile: same holder as the AgentLoop path, resolved
                # per run — a Beacon profile switch reaches the next web turn
                # through this pre-built context too, not just telegram/CLI.
                profile_resolver=profile_state.get if profile_state else None,
                # Item W: the same three hooks as the AgentLoop path above.
                workspace_resolver=_session_workspace,
                boot_project_prompt=_boot_project_prompt,
                project_prompt_builder=_project_prompt_for,
                boot_memory_prompt=_boot_memory_prompt,
                memory_prompt_builder=_memory_section,
                checkpoint_store=checkpoint_store,
                # THE SAME LESSON, THIRD TIME (2026-07-31). Everything below is
                # config that AgentLoop threads for telegram/CLI and that this
                # pre-built context silently dropped, so web/Beacon turns ran on
                # dataclass defaults no matter what the config said:
                #   * the iteration caps — Beacon was pinned to the LOCAL 25
                #     even on cloud models, the bug #124 fixed one call site up
                #   * tool_loader — without it deferred loading (#121) is inert
                #     on the web path and /api/tools/deferred cannot report the
                #     effective state ("daemon loop not wired").
                # If you add a LoopContext field that AgentLoop populates, add
                # it HERE too or Beacon quietly won't have it.
                max_tool_iterations=resolve_max_tool_iterations(model_config),
                max_tool_iterations_cloud=resolve_max_tool_iterations_cloud(model_config),
                # #774: the ROUND cap, separate from the tool-call caps above.
                max_turns=resolve_max_turns(model_config),
                tool_loader=tool_loader,
                # ...and the SAME LESSON, FOURTH TIME. `lsp.enabled: true` is
                # live, so this list holds the LSPDiagnosticsHook that appends
                # type errors to every write_file/edit_file result — on
                # telegram/CLI only. Beacon is the primary CODING surface and
                # was the one path that never saw a diagnostic. The hook is
                # stateless (orchestrator + delay; the orchestrator is already
                # a process-wide singleton that web turns reach through
                # LSPTool), so sharing it across concurrent web turns is safe.
                # Costs up to diagnostics_delay_ms per file write, same as the
                # other paths already pay.
                post_result_hooks=post_result_hooks or None,
                # ...and the FIFTH. This one needed the hook fixed first, not
                # just wiring: `fmv` is the one field here that is mutable
                # STATE rather than config, and it held a single flat
                # accumulator with no turn key. Sharing this context across
                # concurrent Beacon turns would have made the first turn to
                # finish report the other's writes as its own — so it was
                # carved out of the parity guard until the accumulator became
                # turn-scoped (run_loop now mints one key per invocation and
                # drops it in a `finally`). The same defect was already live
                # on telegram-vs-cron, which share this instance too.
                file_mutation_verifier=fmv,
                orchestration_pipeline=orch_pipeline,
                # ...and the SIXTH — the first that the field-level parity
                # guard could NOT have caught: the nudge was never a
                # LoopContext field at all, it was injected by
                # AgentLoop.run_async around the loop. Web/Beacon/Bridge
                # bypass run_async, so with learning.nudge_enabled: true in
                # the live config the self-reflection prompt reached
                # telegram/CLI and nothing else. See
                # tests/test_run_async_web_parity.py for the guard that
                # catches this whole class (run_async-only behaviour) rather
                # than just the field-level drift.
                nudge=nudge,
                # ...and the SEVENTH — the first that NEITHER guard could see,
                # because no path passed it: LoopContext.lcm_engine existed
                # only as a dataclass default, so the microcompactor's
                # is_ingested branch was dead code and microcompact_keep_chars
                # was unreachable on every surface. Shared-state analysis (the
                # fmv lesson, applied BEFORE wiring this time): the loop's one
                # consumer (_microcompact_old_results) is read-only —
                # is_ingested → SELECT 1 on a WAL sqlite connection created
                # with check_same_thread=False — synchronous (atomic under the
                # event loop) and holding no per-turn state, so concurrent web
                # turns sharing this instance cannot cross-talk. The same
                # engine already serves concurrent web writes via session
                # persistence (session_manager.lcm_engine) and the REST
                # history routes; this adds a point-read to that established
                # sharing regime. See tests/test_microcompact.py::
                # TestSharedEngineSafety.
                lcm_engine=lcm_engine,
            )

            # SEAL IT. This is THE shared context: one instance, handed to
            # `launch_web` below and read by every Beacon, REST and WebSocket
            # turn for the life of the daemon. Sealing makes a per-run write
            # (provider / adapter / model / backend / system_prompt /
            # pair_pending) raise here instead of silently reaching every
            # other session — the router race, the identity-line leak, the
            # tier bump and the cross-session pair stash were all that write.
            # `run_loop` takes a per-run copy, so nothing on the turn path
            # touches this object; anything that trips the seal has bypassed
            # it and wants fixing, not unsealing.
            loop_context.seal()

            # ── Startup agreement check: the two loops must carry the same
            # iteration ceilings ──────────────────────────────────────────
            #
            # run_daemon() builds the loop TWICE -- AgentLoop above (telegram,
            # CLI) and this LoopContext (web, Beacon) -- and the comment on the
            # max_tool_iterations lines above is a MANUAL instruction to keep
            # them in step. Manual discipline is what produced the bug that
            # comment memorialises: the daemon path once dropped
            # max_tool_iterations_cloud entirely, so a grok-4.5 turn stopped at
            # "26/25" while the config correctly said 50.
            #
            # Both objects are in hand exactly here, so the "they call the same
            # pure function on the same input, therefore they agree" inference
            # becomes a CHECKED INVARIANT. Unconditional -- not gated on a debug
            # flag or a config key -- because a check that only runs when
            # someone remembers to enable it has the same failure mode as the
            # comment it replaces.
            #
            # Loud, not fatal: a mismatch means one surface silently enforces a
            # different ceiling than the other, which is worth paging about, but
            # refusing to boot the web layer over it would take down the daemon
            # for a discrepancy the operator can see and fix in the log.
            _diverged = loop_ceiling_divergence(agent_loop, loop_context)
            if _diverged:
                logger.error(
                    "LOOP CEILING DIVERGENCE — the telegram/CLI loop and the "
                    "web/Beacon loop disagree, so the same request hits a "
                    "different limit depending on which surface it arrives on: "
                    "%s",
                    "; ".join(
                        f"{n}: AgentLoop={a!r} vs LoopContext={b!r}"
                        for n, a, b in _diverged
                    ),
                )
                _tel = telemetry
                if _tel is not None and hasattr(_tel, "record_silent_failure"):
                    try:
                        _tel.record_silent_failure(
                            subsystem="daemon",
                            operation="loop_ceiling_agreement",
                            exc=RuntimeError("loop ceiling divergence"),
                            context={
                                n: {"agent_loop": a, "loop_context": b}
                                for n, a, b in _diverged
                            },
                        )
                    except Exception:
                        logger.debug(
                            "ceiling divergence: telemetry write failed",
                            exc_info=True,
                        )
            _md_diverged = loop_tool_metadata_divergence(agent_loop, loop_context)
            if _md_diverged:
                logger.error(
                    "LOOP TOOL-METADATA DIVERGENCE — the telegram/CLI loop and the web/Beacon loop "
                    "give their tools different metadata, so a tool that needs one of these keys works "
                    "on one surface and fails on the other: %s",
                    ", ".join(_md_diverged),
                )
            if not _diverged:
                logger.info(
                    "Loop ceilings agree across both constructions: "
                    "local=%s cloud=%s",
                    loop_context.max_tool_iterations,
                    loop_context.max_tool_iterations_cloud,
                )

            # Beacon D1 + selector survey: the store AND the active-profile
            # holder are built once, before the AgentLoop — the web layer gets
            # the same objects so GET /api/profiles lists the real profiles
            # and PUT /api/profiles/active mutates the state the loops
            # actually resolve, instead of a cosmetic app.state string.

            api_port = web_config.get("api_port", 8005)
            ws_port = web_config.get("ws_port", 8010)
            # Home network (pairing PR 5): TLS on the LAN, plain HTTP on this machine only. Asked for
            # without a certificate, NOTHING goes on the LAN: plain HTTP is kept on loopback, never
            # put on the home network in TLS's place.
            from prometheus.web.tls import LOOPBACK, decide_lan
            lan = decide_lan(config, web_bind.address, cert_ok=instance_cert_ok)
            lan_tls = lan.plan
            loopback_only: dict[str, str] = {}
            if lan.loopback_only:
                logger.error(
                    "network.home_network is on but there is no instance certificate, so nothing is "
                    "served on the home network: plain HTTP stays on this machine only (%s)", LOOPBACK)
                loopback_only = {"api_host": LOOPBACK, "ws_host": LOOPBACK}
            elif lan.plaintext_lan:
                logger.warning(
                    "network.home_network is on with no instance certificate, and network.allow_plaintext_lan "
                    "is on: the home network is served PLAIN HTTP (tokens and chat readable on the Wi-Fi)")
            # Live recorder: give the web layer the daemon's SkillCreator
            # (signal_bus-wired) and the live SkillRegistry so trace uploads
            # persist through THE auto-skill write path and the running
            # agent picks new skills up via reload_user_skills().
            try:
                ts = registry.get("tool_search")
                web_skill_registry = ts.get_skill_registry() if ts else None
            except Exception:
                web_skill_registry = None

            # The desktop cockpit (computer-use v1.1 PR 6) rides the SignalBus:
            # the binding, every step, the end of a task, thumbnails, and the
            # desktop prompts' push to Beacon. SENTINEL builds the bus, and it
            # ships off, so a daemon with computer use or web-only approvals on
            # and SENTINEL off had NO push channel — Beacon never saw live
            # approval_pending frames. Build a minimal SignalBus here when needed.
            if computer.runner is not None and "signal_bus" not in dir():
                signal_bus = computer.cockpit_bus(telemetry=telemetry)
            elif (
                not _web_refused
                and "approval_queue" in dir()
                and approval_queue is not None
                and "signal_bus" not in dir()
            ):
                from prometheus.sentinel.signals import SignalBus

                signal_bus = SignalBus(telemetry=telemetry)
            if not _web_refused and "signal_bus" in dir() and signal_bus is not None:
                if "approval_queue" in dir() and approval_queue is not None and approval_queue.signal_bus is None:
                    approval_queue.signal_bus = signal_bus
                if hold_lifts.signal_bus is None:
                    hold_lifts.signal_bus = signal_bus

            async def _teardown_web_only_approval_queue(why: str) -> None:
                nonlocal approval_queue
                if telegram is not None or approval_queue is None:
                    return
                old_queue = approval_queue
                security_gate._approval_queue = None
                approval_queue = None
                _fallback_surface = computer.approvals_for(None) if computer.runner is not None else None
                gateway_registry.attach("_approval_queue", _HoldSurface(_fallback_surface, hold_lifts))
                from prometheus.permissions.approval_queue import withdraw_pending_for_shutdown

                await withdraw_pending_for_shutdown([old_queue], why=why)
                _web_gap = approval_channel_gap(config, queue_built=False)
                if _web_gap is not None:
                    logger.warning("Approval queue torn down: %s. %s", _web_gap.message, _web_gap.fix)

            if _web_refused:
                # Token bootstrap failed and nothing is configured: do NOT bind
                # the control plane. The refusal was logged CRITICAL above.
                logger.warning(
                    "Web bridge SKIPPED — refusing to serve an unauthenticated "
                    "control plane (see WEB REFUSED above)."
                )
                # Fail closed: if no Telegram gateway exists either, tear down
                # the approval queue and withdraw any pending requests so calls
                # are denied immediately instead of hanging with no answering surface.
                await _teardown_web_only_approval_queue("web control plane refused to start")
                web_task = None
            else:
                # Re-check after ensure_api_token(): if a first-boot token was
                # just minted into a moved env file (outside ~/.config/*/*env)
                # or resolved empty, tear down the web-only queue fail-closed.
                if telegram is None and "approval_queue" in dir() and approval_queue is not None:
                    from prometheus.permissions.approval_channel import web_approval_block_reason

                    _post_mint_block = (
                        "the web control plane has no API token (deliberately open)"
                        if not _token
                        else await asyncio.to_thread(web_approval_block_reason, config)
                    )
                    if _post_mint_block is not None:
                        logger.warning("Approval queue torn down for web-only setup: %s", _post_mint_block)
                        await _teardown_web_only_approval_queue(_post_mint_block)
                web_task = asyncio.create_task(launch_web(
                    config=config,
                    boot_sha=boot_sha,
                    origin_fetcher=origin_fetcher,
                    signal_bus=signal_bus if "signal_bus" in dir() else None,
                    session_mgr=session_manager,
                    telemetry=telemetry,
                    skill_registry=web_skill_registry,
                    lcm_engine=lcm_engine if "lcm_engine" in dir() else None,
                    agent_loop=agent_loop,
                    approval_queue=approval_queue if "approval_queue" in dir() else None,
                    loop_context=loop_context,
                    profile_store=profile_store,
                    profile_state=profile_state,
                    skill_creator=skill_creator,
                    # None when Telegram is disabled — /api/status then reports
                    # gateway.wired=false rather than a health verdict.
                    gateway_adapter=telegram,
                    # #332: the MCP REST surface manages the LIVE runtime — None
                    # when no servers configured, and the routes then answer
                    # honestly instead of inventing state.
                    mcp_runtime=mcp_runtime,
                    # #370: a server added over REST registers tools after the
                    # boot grammar was generated. Same regeneration SENTINEL
                    # triggers when it registers its tools post-start.
                    on_tools_changed=_on_tools_changed,
                    # Item 4: the checkpoint routes read/restore through the same store.
                    checkpoint_store=checkpoint_store,
                    # A session purge retracts what was learned from the chat. Unbound
                    # when the extractor block failed to come up, and the route says so.
                    memory_store=memory_store if "memory_store" in dir() else None,
                    wiki_compiler=wiki_compiler if "wiki_compiler" in dir() else None,
                    # The window the server actually reported, and the model it
                    # reported it for. Same two values the compactor and the
                    # Telegram /context command are built from, so every surface
                    # answers with one number.
                    detected_context_size=detected_ctx_size,
                    local_model=model_name,
                    detected_kv_cache=detected_kv_cache,
                    backend_registry=backend_registry,
                    computer_integration=computer_integration,
                    computer_runner=computer.runner,
                    hold_lifts=hold_lifts,
                    bind=web_bind.address,
                    bind_source=web_bind.source,
                    # PUT /api/network edits the file THIS daemon read, --config included.
                    config_path=_loaded_config_path(args.config),
                    api_port=api_port,
                    ws_port=ws_port,
                    lan_tls=lan_tls,
                    **loopback_only,
                    request_restart=_request_restart,
                    gateway_registry=gateway_registry,
                ))
            if web_task is not None:
                # M1 fail-closed guard: launch_web runs asynchronously inside
                # web_task, so a bind error or startup exception would bypass
                # the sync `except` below. Tear down a web-only approval queue
                # immediately if web_task exits unexpectedly.
                if telegram is None and "approval_queue" in dir() and approval_queue is not None:
                    def _on_web_task_done(done_task: asyncio.Task) -> None:
                        if done_task.cancelled():
                            return
                        exc = done_task.exception() if not done_task.cancelled() else None
                        why = (
                            f"web control plane failed ({exc})"
                            if exc is not None
                            else "web control plane exited unexpectedly"
                        )
                        logger.warning("Web bridge ended unexpectedly; tearing down web-only approval queue: %s", why)
                        asyncio.create_task(_teardown_web_only_approval_queue(why))

                    web_task.add_done_callback(_on_web_task_done)
                tasks.append(web_task)
                banner_port = api_port
                logger.info(
                    "Web bridge started (REST :%d, WS :%d, listening on %s)",
                    api_port, ws_port, web_bind.describe(),
                )
        except Exception as exc:
            logger.warning("Web bridge not available: %s", exc)
            # Fail closed: if web failed to launch and Telegram is absent,
            # tear down the unanswerable approval queue and withdraw pending calls.
            if telegram is None and "approval_queue" in dir() and approval_queue is not None:
                old_queue = approval_queue
                security_gate._approval_queue = None
                approval_queue = None
                _fallback_surface = computer.approvals_for(None) if computer.runner is not None else None
                gateway_registry.attach("_approval_queue", _HoldSurface(_fallback_surface, hold_lifts))
                from prometheus.permissions.approval_queue import withdraw_pending_for_shutdown

                await withdraw_pending_for_shutdown([old_queue], why=f"web bridge unavailable: {exc}")
                _web_gap = approval_channel_gap(config, queue_built=False)
                if _web_gap is not None:
                    logger.warning("Approval queue torn down: %s. %s", _web_gap.message, _web_gap.fix)

    # The banner says only what is true by now: the port when the web bridge was launched, the
    # model the server reported. Printed here, after the boot logging, so it is the last thing on the
    # terminal before "daemon running". Nothing is printed unless stdout is a terminal.
    show_banner(
        port=banner_port,
        model=model_name,
        backend=model_config.get("provider", "llama_cpp"),
        quiet=getattr(args, "quiet", False),
    )

    # Managed tasks durability: resume file_watch/poll watchers and reap
    # orphaned process tasks left "running" by a previous daemon process, so no
    # zombie rows survive a restart. Unconditional (runs even if SENTINEL/bus is
    # off) — reaping updates the durable store regardless of signal emission.
    try:
        await task_manager.resume_running()
    except Exception:
        logger.warning("Task resume_running failed", exc_info=True)

    logger.info("Prometheus daemon running. Press Ctrl+C to stop.")

    # Wait for shutdown
    await shutdown_event.wait()

    # Graceful shutdown
    logger.info("Shutting down...")
    archive.archive_event("daemon_shutdown")

    # Pending approvals live in this process's memory, and nothing that asked survives it (a restart re-execs, and
    # the workers are reaped on boot). Withdraw them now, while Telegram and the sockets can still say so, so no card
    # waits on screen for an answer that can reach nothing.
    from prometheus.permissions.approval_queue import withdraw_pending_for_shutdown

    await withdraw_pending_for_shutdown([approval_queue if "approval_queue" in dir() else None,
                                         getattr(computer, "channel", None), hold_lifts])

    if lsp_orchestrator:
        await lsp_orchestrator.shutdown_all()

    if mcp_runtime is not None:
        await mcp_runtime.close()

    computer.close()

    if shadow_seam is not None:
        try:
            await asyncio.to_thread(shadow_seam.close)
        except Exception:
            logger.warning("pillars.shadow: error closing the seam", exc_info=True)

    if telegram:
        await telegram.stop()

    if slack_adapter:
        await slack_adapter.stop()

    if discord_adapter:
        await discord_adapter.stop()

    heartbeat.stop()

    for task in tasks:
        task.cancel()

    await asyncio.gather(*tasks, return_exceptions=True)
    logger.info("Prometheus daemon stopped")
    return restart_requested


def release_daemon_lock() -> None:
    """The gateway's daemon lock, released (module level so a re-exec can drop it before the new image takes it)."""
    from prometheus.gateway.status import release_daemon_lock as _release

    _release()


#: The environment at first startup, before the env file is loaded into it (``snapshot_startup_env``).
_STARTUP_ENV: dict[str, str] | None = None


def snapshot_startup_env() -> None:
    """Remember the environment as it was at startup, before ``run_daemon`` loads the env file into it (with
    setdefault: the real environment wins). A restart runs with THIS, so the env file is read again: re-exec'd
    with the current environment, every value from the old file would count as real and a changed one (a rotated
    token, a new key) would never be read."""
    global _STARTUP_ENV
    _STARTUP_ENV = dict(os.environ)
    from prometheus.security.env_scrub import record_launch_env_secrets

    record_launch_env_secrets(_STARTUP_ENV)


def restart_argv() -> list[str]:
    """This process's own command line, interpreter flags included (``sys.orig_argv``), for this interpreter."""
    return [sys.executable, *sys.orig_argv[1:]]


def reexec() -> None:
    """Replace this process with a fresh daemon on the same command line (``POST /api/restart``).

    Called by :func:`main` after ``run_daemon``'s ordinary graceful shutdown, with the environment of first startup
    (:func:`snapshot_startup_env`), so the env file is read again. Same process, so launchd, systemd and
    a terminal all keep it; the instance key is a file, so hello's ``fp`` is the same after it. The daemon lock is
    released first so the new image can take it, and the log handlers are flushed (not closed: a test calls this).
    """
    release_daemon_lock()
    for handler in logging.getLogger().handlers:
        handler.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    env = _STARTUP_ENV if _STARTUP_ENV is not None else dict(os.environ)
    os.execve(sys.executable, restart_argv(), env)


# Log rotation. Deliberately constants rather than config keys: there is no
# `logging:` section in the template, and a knob nobody sets is not worth the
# documented-key surface (tests/support/config_defaults.py pins every config
# read against the shipped default).
_LOG_MAX_BYTES = 64 * 1024 * 1024
_LOG_BACKUPS = 5


def build_parser() -> argparse.ArgumentParser:
    """The daemon's command line. A function so a test can hold it against what the parity traces recorded."""
    parser = argparse.ArgumentParser(description="Prometheus daemon")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to prometheus.yaml"
    )
    parser.add_argument(
        "--telegram-only",
        action="store_true",
        help="Only start Telegram adapter (skip cron scheduler)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Do not print the startup banner (also off: OARA_NO_BANNER=1, "
             "and it is never printed when stdout is not a terminal)",
    )
    parser.add_argument(
        "--bind", metavar="ADDRESS", default=None,
        help="Address the web API and WebSocket bridge listen on (also in "
             "setup mode): 127.0.0.1 for this machine only, or an IPv4/IPv6 "
             "address, or 0.0.0.0 for every interface (the default). Overrides "
             "PROMETHEUS_WEB_BIND and web.bind in prometheus.yaml. An invalid "
             "value refuses to start.",
    )
    return parser


def daemon_start_args(args: argparse.Namespace) -> dict[str, Any]:
    """The arguments the ``daemon_start`` archive event records: ``vars(args)``, except an unset ``--bind`` and ``--quiet``.

    The 12 parity traces record this dict and the CI replay compares the daemon's whole archive against them.
    Adding ``--bind`` added ``bind: null`` to every run, so every trace "changed" while nothing the daemon
    does had. An option that was not given has nothing to record. An explicit ``--bind`` is a fact about the
    run and stays. Every other argument is recorded as it always was, null or not.
    """
    recorded = dict(vars(args))
    if recorded.get("bind") is None:
        recorded.pop("bind", None)
    # Presentation only, like `bind` above: a run without it records what it always recorded.
    if not recorded.get("quiet"):
        recorded.pop("quiet", None)
    return recorded


def main() -> None:
    """CLI entry point."""
    # First thing: harden this process so another same-user process cannot
    # inspect it (Linux; a no-op elsewhere — security/nondumpable.py). Done
    # before anything else so it covers the whole lifetime of the process.
    # Logged by run_daemon once logging exists. A restart's execve resets the
    # flag, and the new image sets it again here.
    from prometheus.security.nondumpable import make_nondumpable
    make_nondumpable()
    # Before anything loads the env file: what a restart re-execs with (POST /api/restart).
    snapshot_startup_env()
    parser = build_parser()
    args = parser.parse_args()

    log_level = logging.DEBUG if args.debug else logging.INFO

    from prometheus.security import install_log_redaction

    # ── A named token file that gives no token: refuse to start ─────────
    # Before setup mode and before the real boot, because both would carry on
    # without it: setup mode would mint a token at the first pairing, and the
    # real daemon would refuse only its web plane and keep running. A
    # container gets the reason in its log and its restart policy instead.
    from prometheus.config.api_token import ApiTokenFileError, token_from_file

    try:
        token_from_file()
    except ApiTokenFileError as exc:
        print(f"Refusing to start: {exc}", file=sys.stderr)
        sys.exit(2)

    # ── Setup mode (Onboarding Phase 1) ─────────────────────────────────
    # No config anywhere → don't half-start on defaults (the old dead
    # end): boot the minimal pairing-only web server instead, so a client
    # (Beacon) can exchange a one-time code for the real API token while
    # the user finishes `oara setup`. Checked BEFORE the file
    # logger below — setup mode must not create ~/.prometheus/logs (or
    # any other ~/.prometheus state).
    from prometheus.web.setup_server import (
        SETUP_COMPLETE,
        find_config_file,
        run_setup_mode,
    )
    if args.config and not Path(args.config).expanduser().is_file():
        # An EXPLICIT --config that doesn't exist is a broken invocation —
        # fail loudly rather than silently falling back to the user config
        # (old behavior) or surprising the operator with setup mode.
        print(f"Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)
    if find_config_file(args.config) is None:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s %(name)s %(levelname)s %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
        )
        install_log_redaction()
        # Setup mode has no config, so no web.bind: --bind > PROMETHEUS_WEB_BIND >
        # 0.0.0.0. Resolved BEFORE the server exists; a bad value never listens.
        from prometheus.web.setup_server import resolve_setup_choice

        try:
            setup_bind = resolve_setup_choice(args.bind)
        except BindError as exc:
            print(f"{exc}", file=sys.stderr)
            sys.exit(2)
        # Nothing is known yet, no model and no confirmed listener: the wordmark alone.
        show_banner(quiet=args.quiet)
        result = run_setup_mode(bind=setup_bind)
        # Phase 2: POST /api/setup/complete exits the serve loop with a
        # restart sentinel. RE-CHECK for config — present now → fall
        # through into the normal daemon boot IN THIS SAME PROCESS (no
        # systemd needed; under systemd a plain exit + Restart= also
        # works, but the fallthrough must work standalone).
        if result != SETUP_COMPLETE:
            sys.exit(result)
        if find_config_file(args.config) is None:
            print(
                "Setup reported complete but no config was found — "
                "run `oara setup` and restart the daemon.",
                file=sys.stderr,
            )
            sys.exit(1)
        logger.info(
            "Setup complete — starting the real daemon in this process."
        )

    # Logging (force=True: after a setup-mode fallthrough the root logger
    # already has the stdout-only handler installed above and basicConfig
    # would otherwise be a silent no-op — the file handler must attach).
    log_dir = get_logs_dir()
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            # Rotating, not plain: an unrotated daemon.log grows without
            # bound (it reached 1.4 GB on a long-lived install), which
            # turns any line the daemon should not have written into
            # permanent on-disk residue rather than something that ages
            # out. 64 MB x 5 caps the directory at ~320 MB while still
            # holding weeks of INFO.
            logging.handlers.RotatingFileHandler(
                log_dir / "daemon.log",
                maxBytes=_LOG_MAX_BYTES,
                backupCount=_LOG_BACKUPS,
                encoding="utf-8",
            ),
        ],
        force=True,
    )
    # SPRINT G3 (#95): httpx logs every request URL at INFO — and the
    # Telegram Bot API puts the bot TOKEN in the URL path
    # (…/bot<token>/getMe), so httpx-at-INFO writes the token into the
    # journal and daemon.log on every Telegram API call. The level gate
    # lives inside install_log_redaction() now, alongside handler-level
    # redaction that also covers the ERROR/traceback paths the gate sits
    # above (httpx puts the URL in HTTPStatusError; telegram.py logs
    # exception strings at ERROR).
    install_log_redaction()

    # A config that exists and does not parse refuses the boot (load_config).
    # Caught here so the operator gets the same one-line refusal the two
    # sibling cases above already give — "Config file not found: …" and setup
    # mode — rather than a traceback. load_config has already logged the state
    # and written the ledger row, so this prints, it does not re-diagnose.
    from prometheus.config.load import ConfigReadError

    try:
        restart = asyncio.run(run_daemon(args))
    except ConfigReadError as exc:
        print(f"{exc}", file=sys.stderr)
        sys.exit(1)
    except BindError as exc:
        # An address we cannot honour is a refusal, not a fallback. Exit 2, like
        # an argparse usage error: the invocation or the config is wrong.
        print(f"{exc}", file=sys.stderr)
        sys.exit(2)
    if restart:
        reexec()


if __name__ == "__main__":
    main()
