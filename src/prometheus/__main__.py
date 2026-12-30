"""Prometheus CLI entry point.

Provides interactive and one-shot modes for running the agent loop,
plus a ``daemon`` subcommand that delegates to ``scripts/daemon.py``.

Usage:
    prometheus                          # interactive REPL
    oara --once "List files"      # single query, then exit
    oara daemon                   # start always-on daemon
    oara daemon --telegram-only   # daemon with Telegram only
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import logging.handlers
import os
import sys
import threading
from pathlib import Path
from typing import Any

from prometheus import __version__
from prometheus.banner import show_banner, write_version
from prometheus.config.paths import get_config_dir, get_data_dir, get_wiki_root
from prometheus.engine.agent_loop import LoopContext, MaxTurnsExhausted, run_loop
from prometheus.memory.learning_switch import extraction_enabled
from prometheus.config.shipped_defaults import (
    resolve_max_tool_iterations,
    resolve_max_tool_iterations_cloud,
    resolve_max_turns,
)
from prometheus.engine.messages import ConversationMessage
from prometheus.engine.stream_events import (
    AssistantTextDelta,
    AssistantTurnComplete,
    ToolExecutionCompleted,
    ToolExecutionStarted,
)
from prometheus.providers.base import ModelProvider
from prometheus.engine.fallback import build_fallback_target
from prometheus.providers.output_caps import OutputCaps

log = logging.getLogger("prometheus")

# Subcommands whose stdout is consumed by scripts, not read by a person.
# Their console logging defaults to WARNING like the chat surfaces do.
# `acp` is here because its stdout is an editor's ACP frame stream: a log
# line on stdout would corrupt the protocol (diagnostics go to stderr).
_QUIET_CONSOLE_COMMANDS: frozenset[str] = frozenset({"token", "acp"})


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load prometheus.yaml with env var overrides applied.

    Config file search order lives in
    :func:`prometheus.config.defaults.config_search_paths` (also documented in
    the README and in config/prometheus.yaml.default):

    1. an explicit ``--config`` path
    2. the repo-local ``config/prometheus.yaml`` (checkout installs)
    3. ``$PROMETHEUS_CONFIG_DIR/prometheus.yaml`` — default
       ``~/.prometheus/prometheus.yaml`` (pip installs; written by
       ``oara setup``)

    Value precedence within the loaded file:
    env vars > secret files > YAML > defaults.
    """
    from prometheus.config.load import load_config_resolved

    # NON-STRICT on purpose. This is the same dict the old body produced for
    # every input — including an empty file, which still yields defaults
    # rather than refusing — but the read STATE is now logged and recorded
    # instead of vanishing into `yaml.safe_load(fh) or {}`. The daemon uses
    # the same function with strict=True, because booting the whole system on
    # substituted defaults is not the same situation as one CLI command
    # tolerating a missing file.
    return load_config_resolved(
        config_path, subsystem="cli",
        substituting="built-in defaults", strict=False,
    )


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

def _worker_permission_prompt(args: Any) -> Any:
    """A spawned worker's approval channel to its parent conversation, or None."""
    if not getattr(args, "worker", False):
        return None
    from prometheus.cli.worker_approval import approval_prompt_from_env

    return approval_prompt_from_env(os.environ)


def _llama_headers(model_cfg: dict[str, Any]) -> dict[str, str]:
    """The key a llama.cpp server started with --api-key needs, as a header; none when it is set nowhere (the
    provider's own build then says which variable is missing)."""
    from prometheus.providers.registry import local_server_headers

    try:
        return local_server_headers(model_cfg)
    except ValueError as exc:
        log.warning("%s; asking the server without a key", exc)
        return {}


def _detect_served_model(model_cfg: dict[str, Any]) -> str | None:
    """The model the configured local server (llama.cpp / TensorFold) reports at /v1/models, or None."""
    import httpx as _httpx
    from prometheus.providers.openai_compat import models_url
    from prometheus.providers.registry import resolve_model_base_url

    if model_cfg.get("provider", "llama_cpp") == "llama_cpp":
        base_url = str(model_cfg.get("base_url", "http://localhost:8080"))
    else:
        # TensorFold's own default (:8080/v1) and TENSORFOLD_BASE_URL live with the other local
        # OpenAI-compatible servers in LOCAL_OPENAI_COMPAT_DEFAULTS; resolve them there.
        base_url = resolve_model_base_url(model_cfg)
    url = models_url(base_url)
    try:
        resp = _httpx.get(url, timeout=10.0, headers=_llama_headers(model_cfg))
        resp.raise_for_status()
        models = resp.json().get("data", [])
        if models:
            detected = models[0].get("id")
            if detected:
                log.info("Detected loaded model: %s", detected)
                return str(detected)
    except Exception as exc:
        log.warning("Could not detect model from %s: %s", url, exc)
    return None


def _detect_model_or_fallback(model_cfg: dict[str, Any], config_model: str) -> str:
    """Query /v1/models to discover the loaded model; fall back to config value."""
    detected = _detect_served_model(model_cfg)
    if detected:
        return detected
    log.info("Using model name from config: %s", config_model)
    return config_model


def create_provider(model_cfg: dict[str, Any]) -> tuple[ModelProvider, str]:
    """Instantiate the model provider from config.  Returns (provider, model_name).

    Delegates to ``ProviderRegistry.create`` — the same factory the daemon
    uses (``daemon.py``, "Model provider — ProviderRegistry handles all
    provider types"). Until 2026-09-01 this function knew three providers
    and treated every other name as llama.cpp: a config saying
    ``provider: openai`` (or gemini, xai, deepseek, kimi, glm, mimo, qwen)
    gave a working ``oara daemon`` and a ``prometheus`` / ``prometheus
    code`` that silently talked to ``localhost:8080``. A stranger who chose
    the cloud path in setup hit exactly that.

    An unknown provider, or a cloud provider with no key, is now a loud
    exit — the registry's message names the valid providers / the missing
    env var — never a fallback to a local server that may not exist.
    """
    from prometheus.providers.registry import CLOUD_DEFAULTS, ProviderRegistry

    provider_name = model_cfg.get("provider", "llama_cpp")
    try:
        provider = ProviderRegistry.create(model_cfg)
    except ValueError as exc:
        print(f"error: model provider {provider_name!r}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    model_name = model_cfg.get(
        "model", CLOUD_DEFAULTS.get(provider_name, {}).get("model", "qwen3.5-32b")
    )
    return provider, model_name


# ---------------------------------------------------------------------------
# Tool registry factory
# ---------------------------------------------------------------------------

def create_tool_registry(
    security_cfg: dict[str, Any], security_gate=None, *, memory_extraction: bool = True,
) -> Any:
    """Build the default tool registry with all builtin tools.

    ``memory_extraction`` is ``memory.extraction.enabled``: False leaves out the
    ``memory`` tool and stops ``wiki_query`` filing questions into the wiki.
    """
    from prometheus.tools.base import ToolRegistry
    from prometheus.tools.builtin import (
        AgentTool,
        AskUserTool,
        AuditQueryTool,
        BashTool,
        DashboardTool,
        DownloadFileTool,
        FileEditTool,
        FileReadTool,
        FileWriteTool,
        GlobTool,
        GrepTool,
        LCMDescribeTool,
        LCMExpandTool,
        LCMExpandQueryTool,
        LCMGrepTool,
        MessageTool,
        NotebookEditTool,
        SentinelStatusTool,
        TTSTool,
        WebFetchTool,
        WebSearchTool,
        YouTubeTranscriptTool,
        WikiCompileTool,
        WikiLintTool,
        WikiQueryTool,
    )
    from prometheus.tools.builtin.cron_create import CronCreateTool
    from prometheus.tools.builtin.cron_delete import CronDeleteTool
    from prometheus.tools.builtin.cron_list import CronListTool

    from prometheus.config.shipped_defaults import (
        resolve_denied_paths, resolve_workspace_root)
    workspace = resolve_workspace_root(security_cfg)
    # Same injection shape as BashTool's workspace: the tools get a
    # RESOLVED value, never the config. grep/glob prune denied paths
    # out of their results — the gate refuses a denied ROOT, this
    # covers a legitimate root that CONTAINS one.
    #
    # ⚠ THE SECOND READER. This one read the raw config while the gate read
    # the resolver, so on a config omitting the key the gate would have been
    # fixed and grep/glob pruning would still have seen []. Two readers of one
    # absence-hostile key, and fixing one is worse than fixing neither —
    # it makes the boundary look repaired while half of it is still inert.
    _denied = resolve_denied_paths(security_cfg)
    registry = ToolRegistry()

    # Funnel (honest-async-promises Layer d): register bash and task_create FIRST
    # and adjacent, so the model always sees task_create right beside bash and
    # routes work that outlives the turn to the managed-task path instead of
    # `nohup … &`. task_create stays on the fault-tolerant try_register (it needs
    # the task manager) so a missing optional dep degrades gracefully rather than
    # breaking the whole registry build.
    from prometheus.tools.registration import try_register
    # security.bash_confinement gates the kernel READ floor for bash. Default
    # "auto": where the AppArmor profile verifies it is "required"; where it
    # does not, bash runs without it and that is said at boot (ERROR, with
    # the fix — shell_floor.announce), in /api/status ("dark"), in doctor and
    # in every call's metadata. Never "required" by default: Prometheus runs
    # on hosts without AppArmor, where that would refuse every bash call. An
    # explicit "off" stays off.
    # security.bash_write_confinement gates the kernel WRITE floor. Default
    # "auto" — unlike the read floor above, this one is attempted by default,
    # because bubblewrap needs no root and the hole it closes is live: the
    # outside-workspace approval reads a tool's file_path, and bash has none.
    # "auto" cannot brick a host that has no bubblewrap (macOS has none); it
    # degrades to the previous behaviour and says so, at ERROR, once per
    # process and in each call's result metadata. "required" refuses instead.
    #
    # The SAME floors go to every other door that runs a model-written shell
    # (task_create's shell and poll tasks, cron jobs): they read what is wired
    # here, so the bash tool and those doors cannot be configured apart.
    # PROCESS-WIDE: pass the process's real security section, never a
    # placeholder — the last registry built is the floor every door uses.
    from prometheus.security.shell_floor import ShellFloor, set_shell_floor
    set_shell_floor(ShellFloor.from_security_config(security_cfg))
    registry.register(BashTool(
        workspace=workspace,
        confinement=security_cfg.get("bash_confinement", "auto"),
        write_confinement=security_cfg.get("bash_write_confinement", "auto"),
        write_allow=security_cfg.get("bash_write_allow") or (),
        allow_ssh=security_cfg.get("bash_allow_ssh", False),
        # Resource ceilings, set in the parent before exec. Defaults chosen
        # ABOVE measured real usage, not below it: the largest file the daemon
        # legitimately writes today is a 1.07 GB install image, with runtime
        # downloads at 0.4-0.7 GB and db snapshots at ~0.16 GB. A limit under
        # real usage would replace one handcuff with another.
        max_file_bytes=int(
            float(security_cfg.get("bash_max_file_gb", 8)) * 1024 ** 3
        ),
        # RLIMIT_NPROC is PER-UID and counts processes that already exist
        # (142 measured at rest here), so this bounds total damage rather than
        # scoping it to the agent. It replaces a fork-bomb regex that matched
        # one exact spelling; it is not equivalent to a PID cgroup.
        #
        # Headroom over protection: against an exponential bomb 2048 and 8192
        # are two doublings apart, while the headroom is what keeps a
        # legitimate parallel build from failing because of browser tabs.
        max_procs=int(security_cfg.get("bash_max_procs", 8192)),
    ))
    try_register(registry, "TaskCreateTool",
                 "prometheus.tools.builtin.task_create", "TaskCreateTool")

    for tool in [
        # Core file/shell tools
        FileReadTool(),
        FileWriteTool(),
        FileEditTool(),
        GrepTool(denied_paths=_denied),
        GlobTool(denied_paths=_denied),
        # Cron
        CronCreateTool(),
        CronDeleteTool(),
        CronListTool(),
        # LCM (long-context memory)
        LCMDescribeTool(),
        LCMExpandTool(),
        LCMGrepTool(),
        LCMExpandQueryTool(),
        # Web + messaging
        WebSearchTool(),
        WebFetchTool(),
        YouTubeTranscriptTool(),
        DownloadFileTool(),
        MessageTool(),
        TTSTool(),
        # Visualization.
        # The bind host is OPERATOR-chosen, never model-chosen: this tool used
        # to bind 0.0.0.0 unconditionally and serve model-authored HTML on
        # every interface. Loopback unless the operator widens it.
        DashboardTool(
            bind_host=security_cfg.get("dashboard_tool_bind_host", "127.0.0.1")
        ),
        NotebookEditTool(),
        # Agent delegation
        AgentTool(),
        AskUserTool(),
        # Wiki + SENTINEL
        WikiCompileTool(),
        WikiQueryTool(files_back=memory_extraction),
        WikiLintTool(),
        SentinelStatusTool(),
    ]:
        registry.register(tool)

    # ToolSearchTool — always loaded, enables deferred tool loading + skill search
    from prometheus.tools.tool_search import ToolSearchTool
    ts = ToolSearchTool()
    ts.set_registry(registry)
    try:
        from prometheus.skills.loader import load_skill_registry
        ts.set_skill_registry(load_skill_registry())
    except Exception as exc:
        # Daemon-reachable (daemon.py delegates here): a corrupt skill file or
        # import error must NOT silently leave skill search dead forever — the
        # MEMORY.md-at-0-bytes failure shape. Log loudly (audit H8).
        log.warning("skill registry load failed — skill search disabled: %s",
                    exc, exc_info=True)
    registry.register(ts)

    # Sprint 11: Audit query tool (requires audit logger from security gate)
    if security_gate and hasattr(security_gate, '_audit') and security_gate._audit:
        registry.register(AuditQueryTool(security_gate._audit))

    # ------------------------------------------------------------------
    # Per-tool fault-tolerant registration (Phase 2 — orphan-tool fix).
    #
    # Previously, several tool groups were wrapped in ``try/except: pass``
    # blocks. A single import failure silently disabled the whole group
    # with no log line and no /health signal. See
    # docs/audits/ORPHAN-TOOLS-AUDIT.md (Phase 1).
    #
    # ``try_register`` from prometheus.tools.registration:
    #   - imports + instantiates + registers each tool independently
    #   - logs INFO on success, WARN with traceback on failure
    #   - writes a row to telemetry.subsystem_runs (subsystem="tool_registration",
    #     operation=<tool_name>) so /health can surface failures
    #   - never raises — the caller below stays linear and readable
    # ------------------------------------------------------------------
    from prometheus.tools.registration import try_register

    # GRAFT-SYMBIOTE Session A: GitHub research + scout/harvest/graft tools.
    # The SYMBIOTE tools route through prometheus.symbiote.get_coordinator(),
    # which the daemon sets at startup if symbiote.enabled is true.
    def _make_github_search_tool():
        from prometheus.symbiote.github_search import GitHubSearchTool, GitHubClient
        return GitHubSearchTool(client=GitHubClient.from_config(None))

    try_register(registry, "GitHubSearchTool",
                 "prometheus.symbiote.github_search", "GitHubSearchTool",
                 factory=_make_github_search_tool)
    try_register(registry, "SymbioteScoutTool",
                 "prometheus.tools.builtin.symbiote_scout", "SymbioteScoutTool")
    try_register(registry, "SymbioteHarvestTool",
                 "prometheus.tools.builtin.symbiote_harvest", "SymbioteHarvestTool")
    try_register(registry, "SymbioteGraftTool",
                 "prometheus.tools.builtin.symbiote_graft", "SymbioteGraftTool")
    try_register(registry, "SymbioteStatusTool",
                 "prometheus.tools.builtin.symbiote_status", "SymbioteStatusTool")

    # Optional tools — don't fail if deps missing
    try_register(registry, "SkillTool",
                 "prometheus.tools.builtin.skill", "SkillTool")
    # Sprint 4 A4: MemoryTool was defined since the initial commit but never
    # registered — root cause of MEMORY.md / USER.md sitting at 0 bytes for
    # weeks per Phase 1 baseline. format_memory_for_prompt() reads these
    # files into every system prompt; without a tool, the agent had no way
    # to write them. See docs/audits/SILENT-FAILURE-AUDIT.md.
    if memory_extraction:
        try_register(registry, "MemoryTool",
                     "prometheus.memory.hermes_memory_tool", "MemoryTool")
    try_register(registry, "TodoWriteTool",
                 "prometheus.tools.builtin.todo_write", "TodoWriteTool")

    # Brain vault (~/brain-vault) — READ ONLY. Registered via try_register so an
    # absent or broken vault surfaces as a WARN + subsystem_runs row rather
    # than a quietly missing capability. Distinct from WikiQueryTool, which
    # reads the Prometheus wiki: different root, different corpus.
    try_register(registry, "VaultSearchTool",
                 "prometheus.tools.builtin.vault", "VaultSearchTool")
    try_register(registry, "VaultReadTool",
                 "prometheus.tools.builtin.vault", "VaultReadTool")

    # AnatomyTool — daemon wires ``set_anatomy_components`` at startup
    # (scripts/daemon.py:550); execute() degrades gracefully when the
    # scanner isn't initialised (e.g. CLI mode). Audit B3 / Phase 1 orphan.
    try_register(registry, "AnatomyTool",
                 "prometheus.tools.builtin.anatomy", "AnatomyTool")

    # Browser — requires optional playwright dependency
    try_register(registry, "BrowserTool",
                 "prometheus.tools.builtin.browser", "BrowserTool")

    # Session tools — require task manager
    try_register(registry, "SessionsListTool",
                 "prometheus.tools.builtin.sessions_list", "SessionsListTool")
    try_register(registry, "SessionsSendTool",
                 "prometheus.tools.builtin.sessions_send", "SessionsSendTool")
    try_register(registry, "SessionsSpawnTool",
                 "prometheus.tools.builtin.sessions_spawn", "SessionsSpawnTool")

    # Task tools — require task manager. (task_create is registered early, beside
    # bash, as the long-running-work funnel — see top of create_tool_registry.)
    try_register(registry, "TaskGetTool",
                 "prometheus.tools.builtin.task_get", "TaskGetTool")
    try_register(registry, "TaskListTool",
                 "prometheus.tools.builtin.task_list", "TaskListTool")
    try_register(registry, "TaskUpdateTool",
                 "prometheus.tools.builtin.task_update", "TaskUpdateTool")
    try_register(registry, "TaskStopTool",
                 "prometheus.tools.builtin.task_stop", "TaskStopTool")
    try_register(registry, "TaskOutputTool",
                 "prometheus.tools.builtin.task_output", "TaskOutputTool")

    # Image generation — free Pollinations.ai endpoint, no API key
    # (backend=dashscope adds paid WAN 2.5, opt-in, DASHSCOPE_API_KEY)
    try_register(registry, "ImageGenerateTool",
                 "prometheus.tools.builtin.image_generate", "ImageGenerateTool")

    # Video generation — Kling 3.0 (CLOUD EXPANSION 2026-07). PAID +
    # dormant-until-keyed: registration is unconditional (same pattern as
    # image_generate — this is the single registry both the CLI and the
    # daemon build via create_tool_registry); without KLING_ACCESS_KEY +
    # KLING_SECRET_KEY the tool returns an actionable error, never bills.
    try_register(registry, "KlingVideoTool",
                 "prometheus.tools.builtin.video_generate", "KlingVideoTool")

    return registry


# ---------------------------------------------------------------------------
# Adapter + Security
# ---------------------------------------------------------------------------

def _registry_lookup(
    model_name: str, *, warn: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """The ``config/model_registry.yaml`` family matching ``model_name``, and a note.

    Returns ``(entry, note)``. ``entry`` is the first family (in file order)
    whose ``match_patterns`` holds a case-insensitive substring of the name,
    with its key under ``"key"``; None when nothing matches. ``note`` says why
    the registry itself could not answer — missing or unreadable — so the
    tier's fallback sentence can name it, and is None otherwise.

    This used to look only at <repo>/config/, three parents up from this
    file, and return False when nothing was there. An installed package has
    no <repo>, so every pip and Homebrew install got "no native tool
    calling" for every model, meaning adapter tier "full", and nothing said
    so. The resolver finds the copy the wheel ships, and a missing registry
    is a WARNING, because it changes the tier. ``warn=False`` is for the
    second read ``create_adapter`` makes for its record: one warning per
    adapter, not two.
    """
    import yaml

    from prometheus.config.model_registry import (
        ModelRegistryNotFound,
        get_model_registry_path,
    )

    try:
        registry_path = get_model_registry_path()
    except ModelRegistryNotFound as exc:
        if warn:
            log.warning(
                "model registry: NOT FOUND (%s). Reporting NO native tool calling "
                "for %r from the registry; unless the served chat template says "
                "otherwise, a local model then gets adapter tier 'full', which may "
                "be wrong", exc, model_name,
            )
        return None, f"the registry file is missing ({exc})"
    try:
        data = yaml.safe_load(registry_path.read_text()) or {}
    except (OSError, yaml.YAMLError) as exc:
        # Returning nothing here means "this model has no known function-calling
        # support", which is also what an unreadable registry produced — so a
        # broken registry looked exactly like an unlisted model. The note tells
        # them apart on the boot line.
        if warn:
            log.warning(
                "model registry: UNREADABLE — cannot read %s (%s: %s); reporting "
                "NO function-calling support for %r from the registry, which may be "
                "wrong", registry_path, type(exc).__name__, exc, model_name,
            )
        return None, f"the registry file is unreadable ({type(exc).__name__})"
    models = data.get("models", {}) if isinstance(data, dict) else {}
    name_lower = (model_name or "").lower()
    for key, meta in (models or {}).items():
        if not isinstance(meta, dict):
            continue
        patterns = meta.get("match_patterns", []) or []
        if any(str(p).lower() in name_lower for p in patterns):
            return {"key": key, **meta}, None
    return None, None


def _has_native_tool_calling(model_name: str) -> bool:
    """Does model_registry.yaml list ``model_name`` with native function calling?"""
    entry, _note = _registry_lookup(model_name)
    if entry is None:
        return False
    fc = (entry.get("capabilities") or {}).get("function_calling") or {}
    return bool(fc.get("supported", False)) and fc.get("requires") is None


def _resolve_adapter_tier(
    provider_name: str, model_name: str, template: Any = None, override: str | None = None,
    *, warn: bool = True,
) -> Any:
    """The tier decision (``adapter.tier.TierDecision``) for a provider + model.

    ``template`` is the served chat template's verdict (``ToolTemplate``) when a
    probe read one — ``detect_tool_template`` on the provider at daemon boot,
    ``_detect_tool_template_or_none`` on the CLI — else None. ``override`` is
    the tier ``adapter.model_tiers`` names for this model, when an entry
    matches (:func:`_model_tier_override`); it wins over every other source.
    """
    from prometheus.adapter.tier import resolve_tier

    entry, note = _registry_lookup(model_name, warn=warn)
    return resolve_tier(
        provider_name=provider_name, model_name=model_name, template=template,
        registry_entry=entry, registry_note=note, override=override,
    )


def _get_adapter_tier(
    provider_name: str, model_name: str, template: Any = None, override: str | None = None,
) -> str:
    """The adapter tier for a provider + model: "off", "light", or "full".

    Override > provider class > registry > chat template > fallback; the
    decision with its reason is ``_resolve_adapter_tier``. THIS function is the
    seam the ladder's tier sweep replaces to force a tier
    (``gym/ladder/tiers.py::forced_adapter_factory``), which is why
    ``create_adapter`` asks it with the two positional arguments that
    replacement takes and passes ``template`` and ``override`` only when
    there is one.
    """
    return _resolve_adapter_tier(provider_name, model_name, template, override).tier


#: What adapter.model_tiers may say for a model. ``auto`` is the same as no entry.
_MODEL_TIER_VALUES = ("auto", "off", "light", "full")


def _yaml_reading(value: Any) -> str:
    """What YAML made of a model_tiers value that is not text, for the refusal."""
    if value is True:
        return "true (a bare on, yes or true)"
    if value is None:
        return "an empty value"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, dict):
        return "a map"
    return f"a {type(value).__name__}"


def _model_tier_override(
    model_name: str, adapter_cfg: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """The tier ``adapter.model_tiers`` names for ``model_name``, and the key that named it.

    Keys match the served model's name the way ``config/model_registry.yaml``
    does — a case-insensitive substring — and the longest matching key wins,
    so ``qwen3.8-27b`` beats ``qwen`` for the 27B. ``auto`` means the entry
    decides nothing. A value that is not one of ``auto``/``off``/``light``/
    ``full`` is refused with its key named and treated as absent: one bad
    entry must not stop the boot, and must not be silently honoured as
    something else. YAML reads a bare ``off`` as false, and false is taken
    as ``off``, the one tier it can mean. Any other value that is not text
    (true from a bare ``on``/``yes``/``true``, a number, an empty value) is
    refused, never guessed at. A non-empty map that matches nothing is said
    once, so a typo in a key is not silent.

    Returns ``(tier, key)``; ``(None, None)`` when nothing decides.
    """
    tiers = (adapter_cfg or {}).get("model_tiers") or {}
    if not isinstance(tiers, dict):
        log.error(
            "adapter.model_tiers must be a map of model-name substring → tier "
            "(auto | off | light | full), not %r; ignoring it", type(tiers).__name__,
        )
        return None, None
    name_lower = (model_name or "").lower()
    best_key: str | None = None
    best_value: str | None = None
    best_len = 0
    for key, value in tiers.items():
        pattern = str(key).lower()
        if not pattern or pattern not in name_lower:
            continue
        if value is False:
            # `qwen: off` unquoted. `is`, not `==`: a 0 is a number, not off.
            tier = "off"
        elif isinstance(value, str):
            tier = value.strip().lower()
        else:
            log.error(
                "adapter.model_tiers[%r] = %r is not a tier name: YAML read it as %s. "
                "Write one of %s; the entry is refused and %r resolves as if it were "
                "absent",
                key, value, _yaml_reading(value), ", ".join(_MODEL_TIER_VALUES), model_name,
            )
            continue
        if tier not in _MODEL_TIER_VALUES:
            log.error(
                "adapter.model_tiers[%r] = %r is not one of %s; the entry is refused "
                "and %r resolves as if it were absent",
                key, value, ", ".join(_MODEL_TIER_VALUES), model_name,
            )
            continue
        if best_key is None or len(pattern) > best_len:
            best_key, best_value, best_len = str(key), tier, len(pattern)
    if best_key is None:
        if tiers:
            log.info(
                "adapter.model_tiers: none of %s matches %r; the tier resolves as usual",
                sorted(str(k) for k in tiers), model_name or "(no model name)",
            )
        return None, None
    if best_value == "auto":
        return None, best_key
    return best_value, best_key


def _log_tier_decision(decision: Any) -> None:
    """One line per adapter built, every tier, saying which source decided."""
    from prometheus.adapter.tier import TIER_SOURCE_TEXT

    where = TIER_SOURCE_TEXT.get(decision.source, decision.source)
    if decision.source == "fallback":
        log.warning(
            "Adapter tier: %s — %s (%s) for %s. Name this model in adapter.model_tiers "
            "(prometheus.yaml), add a config/model_registry.yaml entry for it, or check "
            "that the server renders its chat template's tool calls (llama-server: --jinja).",
            decision.tier, decision.detail, where, decision.decided_for or "(no model name)",
        )
    else:
        log.info(
            "Adapter tier: %s — %s (%s) for %s",
            decision.tier, decision.detail, where, decision.decided_for or "(no model name)",
        )
    if decision.disagreement:
        log.warning("Adapter tier: %s", decision.disagreement)


def create_adapter(
    model_cfg: dict[str, Any],
    adapter_cfg: dict[str, Any] | None = None,
    *,
    template: Any = None,
):
    """Create the model adapter layer with three tiers.

    Tier "off"   — API enforces structure. Passthrough, no validation.
    Tier "light" — Model trained for tool calling on local server.
                   Keep model-specific formatter, GBNF on, validator NONE,
                   max_retries=1, adaptive strictness on.
    Tier "full"  — No native tool calling. Full validation + repair.

    ``template`` is what the served chat template says about tool calling
    (``adapter.tier.ToolTemplate``, from a probe), which decides the tier for a
    model the registry does not list. The decision and its reason are kept on
    the adapter as ``tier_decision`` and logged, every tier, by
    :func:`_log_tier_decision`.
    """
    from prometheus.adapter import ModelAdapter
    from prometheus.adapter.formatter import (
        QwenFormatter,
        GemmaFormatter,
        AnthropicFormatter,
        PassthroughFormatter,
    )
    from prometheus.adapter.tier import TierDecision

    provider_name = model_cfg.get("provider", "llama_cpp")
    model_name = model_cfg.get("model", "")
    acfg = adapter_cfg or {}
    adaptive_kwargs = {
        "adaptive_strictness": acfg.get("adaptive_strictness", False),
        "strictness_threshold": acfg.get("strictness_threshold", 0.8),
        "strictness_window": acfg.get("strictness_window", 100),
        # Phase 4: conservative dict-wrap unwrapping, per tool. Default off.
        "unwrap_tools": acfg.get("unwrap_dict_args") or (),
    }

    # adapter.model_tiers: an operator's word for this model wins over every
    # other source (the registry, the served template, the fallback).
    override, override_key = _model_tier_override(model_name, acfg)

    # The seam decides the tier (see _get_adapter_tier); the resolver explains
    # it. When the two disagree the seam was replaced — a tier sweep forcing a
    # tier — and the record says so rather than claiming a source it was not.
    if template is None and override is None:
        tier = _get_adapter_tier(provider_name, model_name)
    elif override is None:
        tier = _get_adapter_tier(provider_name, model_name, template)
    else:
        tier = _get_adapter_tier(provider_name, model_name, template, override)
    decision = _resolve_adapter_tier(provider_name, model_name, template, override, warn=False)
    if decision.tier != tier:
        decision = TierDecision(
            tier=tier, source="forced",
            detail=(
                f"_get_adapter_tier was replaced and answers {tier}; the resolver "
                f"says {decision.tier} by {decision.source}"
            ),
            call_format=decision.call_format, decided_for=model_name,
        )
    _log_tier_decision(decision)
    if decision.source == "override":
        from prometheus.providers.registry import ProviderRegistry

        cloud = ProviderRegistry.is_cloud(provider_name)
        if tier == "off" and not cloud:
            log.warning(
                "adapter.model_tiers[%r] = off for %s on a LOCAL backend (%s): text "
                "extraction and validation are off, so a tool call the server does not "
                "parse itself is lost. Allowed; make sure this is what you want.",
                override_key, model_name or "(no model name)", provider_name,
            )
        elif tier != "off" and cloud:
            # The loop reads tier "off" as "cloud": the microcompaction of old
            # tool results and deferred tool advertising skip on off and run on
            # every other tier (engine/agent_loop.py, context/dynamic_tools.py).
            # Lifted off "off", a cloud model gets that local-only trimming, and
            # each trim mutates the prefix its prompt cache was built on.
            log.warning(
                "adapter.model_tiers[%r] = %s lifts %s on a CLOUD provider (%s) off tier "
                "off: local-only context trimming then runs on a cloud model and throws "
                "away its prompt cache (tracked as X.41). Allowed; make sure this is what "
                "you want.",
                override_key, tier, model_name or "(no model name)", provider_name,
            )

    if tier == "off":
        formatter = AnthropicFormatter() if provider_name == "anthropic" else PassthroughFormatter()
        adapter = ModelAdapter(formatter=formatter, tier="off", **adaptive_kwargs)
    elif tier == "light":
        # Keep model-specific formatter — the model was trained for a format.
        # A template-decided tier follows the format the template renders;
        # a registry-decided one keeps the name rule it always had.
        if "gemma" in model_name.lower():
            formatter = GemmaFormatter()
        else:
            formatter = QwenFormatter()  # qwen-xml, qwen-json, and the safe default
        adapter = ModelAdapter(formatter=formatter, tier="light", **adaptive_kwargs)
    else:
        # tier == "full"
        if "gemma" in model_name.lower():
            formatter = GemmaFormatter()
        else:
            formatter = QwenFormatter()
        adapter = ModelAdapter(formatter=formatter, strictness="MEDIUM", tier="full", **adaptive_kwargs)
    from prometheus.providers.registry import speaks_openai_wire

    adapter.server_describes_tools = speaks_openai_wire(provider_name)
    adapter.tier_decision = decision
    return adapter


def watch_tool_calls(
    provider: Any, model_name: str, model_cfg: dict[str, Any], adapter_cfg: dict[str, Any] | None,
    model_router: Any, agent_loop: Any = None,
) -> Any:
    """A ``ToolCallWatch`` over the main model's server that keeps the main adapter's tier right, or None.

    None for a provider whose template is read instead (llama.cpp, Ollama) and for anything but the owner's own
    server: those are never sent a test call. The caller runs it in the background; a new tier is used from the next
    turn on.
    """
    from prometheus.providers.openai_compat import OpenAICompatProvider
    from prometheus.providers.tool_watch import ToolCallWatch

    if not isinstance(provider, OpenAICompatProvider) or not provider.is_own_server():
        return None

    def _use(answer: Any, served_name: str) -> None:
        # A blank model name means "whatever is served": the served name then finds the registry entry or the
        # adapter.model_tiers key, as it does when the server is up at boot.
        fresh = create_adapter({**model_cfg, "model": served_name}, adapter_cfg, template=answer)
        current = model_router.primary_adapter
        if fresh.tier == current.tier and type(fresh.formatter) is type(current.formatter):
            current.tier_decision = fresh.tier_decision   # same behaviour, better reason
            return
        model_router.use_primary_adapter(fresh)
        if agent_loop is not None:
            agent_loop.use_adapter(fresh)

    return ToolCallWatch(provider, model_name, on_answer=_use)


def _watch_tool_calls_in_a_thread(*args: Any) -> threading.Thread | None:
    """``watch_tool_calls`` for a terminal chat: a thread of its own, because the prompt blocks the chat's loop while
    a person types. None when there is nothing to watch."""
    watch = watch_tool_calls(*args)
    if watch is None:
        return None
    thread = threading.Thread(target=lambda: asyncio.run(watch.run_forever()), name="tool-call-check", daemon=True)
    thread.start()
    return thread


def _try_tool_call_or_none(provider: Any, model_cfg: dict[str, Any], adapter_cfg: dict[str, Any] | None) -> Any:
    """The test call's verdict for a run nobody is waiting at (a coding run, a worker), else None.

    These runs are long and built once, so they ask first instead of starting on a tier that may be wrong. None too
    when ``adapter.model_tiers`` or the registry already decides: the answer would change nothing.
    """
    from prometheus.providers.openai_compat import OpenAICompatProvider
    from prometheus.providers.tool_check import warn_tool_calls_fail

    if not isinstance(provider, OpenAICompatProvider) or not provider.is_own_server():
        return None
    provider_name, model_name = str(model_cfg.get("provider") or ""), str(model_cfg.get("model") or "")
    override, _ = _model_tier_override(model_name, adapter_cfg or {})
    if _resolve_adapter_tier(provider_name, model_name, None, override, warn=False).source != "fallback":
        return None
    answer = asyncio.run(provider.detect_tool_template(model_name, timeout_s=30.0))
    if answer.native is False:
        warn_tool_calls_fail(answer, model_name)
    return answer


def _detect_tool_template_or_none(model_cfg: dict[str, Any]) -> Any:
    """The served chat template's verdict for a local provider, or None.

    Synchronous, like ``_detect_model_or_fallback`` beside it: the CLI builds
    its components before any event loop runs. llama.cpp answers from
    ``/props``, Ollama from ``/api/show`` for the configured model; a cloud
    provider has no template to read. A server that cannot be asked is a
    recorded fact (``native=None``), never a boot failure.
    """
    import httpx as _httpx

    from prometheus.adapter.tier import ToolTemplate, classify_template
    from prometheus.providers.registry import resolve_model_base_url

    provider = model_cfg.get("provider", "llama_cpp")
    base_url = resolve_model_base_url(model_cfg)
    try:
        if provider == "llama_cpp":
            resp = _httpx.get(f"{base_url}/props", timeout=10.0,
                              headers=_llama_headers(model_cfg))
            resp.raise_for_status()
            props = resp.json()
            props = props if isinstance(props, dict) else {}
            return classify_template(
                chat_template=props.get("chat_template"), caps=props.get("chat_template_caps"),
            )
        if provider == "ollama":
            model = model_cfg.get("model") or ""
            if not model:
                return ToolTemplate(
                    native=None, call_format=None,
                    evidence="no model name to ask ollama /api/show about",
                )
            resp = _httpx.post(
                f"{base_url}/api/show", json={"model": model}, timeout=10.0,
            )
            resp.raise_for_status()
            show = resp.json()
            show = show if isinstance(show, dict) else {}
            return classify_template(
                ollama_capabilities=show.get("capabilities"), ollama_template=show.get("template"),
            )
    except Exception as exc:  # noqa: BLE001 — an unreachable server is recorded, not fatal
        log.warning("Could not read the chat template from %s: %s", base_url or provider, exc)
        return ToolTemplate(
            native=None, call_format=None,
            evidence=f"the server could not be asked ({type(exc).__name__})",
        )
    return None


async def create_mcp_runtime(
    config: dict[str, Any], registry: Any, tool_loader: Any | None = None
) -> Any:
    """Delegate to prometheus.mcp.bootstrap (FOUNDATION 2.3a) — the one
    construction path the daemon now shares, so MCP can never again be
    wired for one entry point and dark on the other.

    The import stays inside the function: prometheus.mcp's package
    __init__ eagerly pulls the optional ``mcp`` SDK, and this module (home
    of create_tool_registry) must import cleanly without it.
    """
    from prometheus.mcp.bootstrap import create_mcp_runtime as _impl
    return await _impl(config, registry, tool_loader=tool_loader)


def create_model_router(
    config: dict[str, Any],
    primary_provider: Any,
    primary_adapter: Any,
    primary_model: str,
):
    """Create the model router (Sprint 10 / GRAFT-ROUTER-WIRE Phase 2).

    Reads the `router:` section from prometheus.yaml. If the deprecated
    `model_router:` key is present, logs a migration warning and runs with
    primary-only routing until the user renames the block.
    """
    from prometheus.router import ModelRouter, load_router_config

    # Phase 2 migration (I3): warn if the deprecated model_router: key is present
    if "model_router" in config:
        log.warning(
            "model_router: config key is deprecated (renamed to router: in "
            "GRAFT-ROUTER-WIRE v3). Your existing rules are not being applied. "
            "Migrate the block manually: rename 'model_router:' to 'router:' "
            "and update the 'rules:' schema if it differs. Running with "
            "primary-only routing until migrated."
        )

    router_config = load_router_config(config)
    return ModelRouter(
        config=router_config,
        primary_provider=primary_provider,
        primary_adapter=primary_adapter,
        primary_model=primary_model,
        make_adapter=lambda cfg, known: create_adapter(cfg, config.get("adapter"), template=known),
    )


def create_divergence_detector(config: dict[str, Any]):
    """Create the divergence detector (Sprint 10)."""
    from prometheus.coordinator.divergence import DivergenceDetector, CheckpointStore
    try:
        store = CheckpointStore()
        return DivergenceDetector(config, checkpoint_store=store)
    except Exception as exc:
        log.warning("Divergence detector not available: %s", exc)
        return None


def create_security_gate(security_cfg: dict[str, Any], config_path: str | None = None):
    """Create the permission checker (Sprint 4 + Sprint 11 audit/exfil)."""
    from prometheus.permissions.audit import AuditLogger, AuditStoreUnavailable
    from prometheus.permissions.checker import SecurityGate, load_configured_grants
    from prometheus.permissions.exfiltration import ExfiltrationDetector

    # Sprint 11: audit logger
    audit_logger = None
    audit_cfg = security_cfg.get("audit", {})
    if audit_cfg.get("enabled", True):
        try:
            audit_logger = AuditLogger.open_for_this_process(get_data_dir() / "security")
        except AuditStoreUnavailable as exc:
            # Fail loudly: a daemon or CLI that would run with no record of what the gate decided stops here.
            log.critical("audit: %s", exc)
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc

    # Sprint 11: exfiltration detector
    from prometheus.config.shipped_defaults import (
        resolve_denied_paths, resolve_workspace_root)

    exfil_detector = None
    exfil_cfg = security_cfg.get("exfiltration", {})
    if exfil_cfg.get("enabled", True):
        exfil_detector = ExfiltrationDetector()

    return SecurityGate(
        mode=security_cfg.get("permission_mode", "default"),
        workspace_root=resolve_workspace_root(security_cfg),
        denied_commands=security_cfg.get("denied_commands"),
        denied_paths=resolve_denied_paths(security_cfg),
        allowed_commands=security_cfg.get("allowed_commands"),
        audit_logger=audit_logger,
        exfiltration_detector=exfil_detector,
        config_path=config_path,
        # Remembered approvals and hand-written rows. Left out, they were written to the file and ignored at every
        # boot (tests/test_configured_grants_survive_a_restart.py).
        grants=load_configured_grants(security_cfg),
    )


# ---------------------------------------------------------------------------
# LCM wiring
# ---------------------------------------------------------------------------

def create_lcm_engine(provider: ModelProvider):
    """Create and wire the LCM engine + tools."""
    try:
        from prometheus.memory.lcm_engine import LCMEngine
        from prometheus.tools.builtin.lcm_grep import set_lcm_engine
        engine = LCMEngine(provider)
        set_lcm_engine(engine)
        return engine
    except Exception as exc:
        log.warning("LCM engine not available: %s", exc)
        return None


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

def build_system_prompt(config: dict[str, Any], memory_content: str | None = None) -> str:
    """Assemble the full system prompt.

    *memory_content* is the file memory to render (None reads it now); the
    REPL passes what it read so run_loop can find that section and refresh it
    every turn.
    """
    try:
        from prometheus.context.prompt_assembler import build_runtime_system_prompt
        skills_list = None
        try:
            from prometheus.skills.loader import load_skill_registry
            sr = load_skill_registry()
            if sr.list_skills():
                skills_list = [{"name": s.name, "description": s.description} for s in sr.list_skills()]
        except Exception:
            pass
        return build_runtime_system_prompt(
            cwd=str(Path.cwd()), config=config, skills=skills_list, memory_content=memory_content,
        )
    except Exception:
        return config.get("gateway", {}).get(
            "system_prompt",
            "You are Prometheus, a sovereign AI agent. Be concise and helpful.",
        )


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

def _interactive_header_lines(context: LoopContext) -> list[str]:
    """The model, provider and adapter tier lines the interactive mode prints.

    The provider line used to print the literal text ``type(provider)`` (an
    f-string without its braces); the tier line is the same decision the
    daemon logs at boot, so a CLI user sees what tier — and why — before the
    first turn.
    """
    lines = [f"Model: {context.model} | Provider: {type(context.provider).__name__}"]
    decision = getattr(context.adapter, "tier_decision", None)
    if decision is not None:
        lines.append(f"Adapter tier: {decision.tier} — {decision.detail}")
    return lines


async def run_interactive(
    context: LoopContext,
    lcm_engine: Any | None,
    session_id: str,
    *,
    voice_mode: bool = False,
    voice_config: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Run an interactive conversation loop with streaming output.

    Voice mode (opt-in via ``--voice`` flag or ``:voice on`` REPL command):
    every turn captures mic audio, transcribes via Whisper, and speaks
    the agent reply via piper. ``:voice`` / ``:v`` does a single voice
    turn from text mode without flipping the sticky flag. ``:text`` or
    ``:voice off`` leaves voice mode. *config* (the loaded prometheus.yaml)
    carries the optional ``stt.url`` / ``tts.url`` remote servers.
    """
    messages: list[ConversationMessage] = []
    voice_config = voice_config or {}
    # Approvals are asked on this terminal, so text the model chose may not
    # steer it. Piped, the text goes out as it always did.
    from prometheus.cli.terminal_approval import printable
    shown = printable if context.owner_present else str

    print(f"Prometheus {__version__} — interactive mode")
    for line in _interactive_header_lines(context):
        print(line)
    if voice_mode:
        print("Voice mode ON. Press Enter to record, ':text' to type instead.")
    else:
        print("Type your message. ':v' for one voice turn, ':voice on' for sticky.")
    print("(Ctrl+D or 'exit' to quit)\n")

    while True:
        # Each turn decides whether THIS reply should be spoken — sticky
        # voice_mode applies always; the per-turn ``:v`` command sets it
        # locally without flipping the sticky flag.
        voice_this_turn = voice_mode
        user_input: str | None = None

        try:
            if voice_mode:
                # In sticky voice mode: a bare Enter triggers recording;
                # typed text is interpreted as a command (exit, :text).
                print(">>> 🎤", flush=True)
                line = sys.stdin.readline()
                if not line:  # EOF
                    print("Goodbye.")
                    break
                line = line.strip().lower()
                if line in ("exit", "quit", "/exit", "/quit"):
                    print("Goodbye.")
                    break
                if line in (":text", ":t", ":voice off"):
                    voice_mode = False
                    print("Switched to text mode.\n")
                    continue
                # Anything else (including empty): start the capture
                from prometheus.cli.voice import cli_voice_capture
                user_input = await cli_voice_capture(config=config)
                if not user_input:
                    continue
            else:
                line = input(">>> ").strip()
                if not line:
                    continue
                lower = line.lower()
                if lower in ("exit", "quit", "/exit", "/quit"):
                    print("Goodbye.")
                    break
                if lower in (":voice", ":v"):
                    from prometheus.cli.voice import cli_voice_capture
                    user_input = await cli_voice_capture(config=config)
                    voice_this_turn = True
                    if not user_input:
                        continue
                elif lower in (":voice on", ":voice mode"):
                    voice_mode = True
                    print(
                        "Voice mode ON. Enter to record, "
                        "':text' to switch back.\n"
                    )
                    continue
                elif lower == ":voice off":
                    # Idempotent — already off
                    print("Voice mode already OFF.\n")
                    continue
                else:
                    user_input = line
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            print("Goodbye.")
            break

        # Ingest to LCM. No turn_index: the store appends each row after every
        # row the session already has. A per-turn counter here gave the user and
        # the assistant row the SAME index (a duplicate under the UNIQUE
        # (session_id, turn_index) index), restarted at 0 for every run, and
        # re-used an index when a failed turn's user row was retried.
        if lcm_engine:
            await lcm_engine.ingest(session_id, "user", user_input)

        messages.append(ConversationMessage.from_user_text(user_input))

        # Stream the response
        response_text = ""
        try:
            async for event, usage in run_loop(context, messages, surface="cli"):
                if isinstance(event, AssistantTextDelta):
                    print(shown(event.text), end="", flush=True)
                    response_text += event.text
                elif isinstance(event, ToolExecutionStarted):
                    print(f"\n[tool] {shown(event.tool_name)}...", flush=True)
                elif isinstance(event, ToolExecutionCompleted):
                    status = "error" if event.is_error else "ok"
                    output_preview = event.output[:200] if event.output else ""
                    print(f"[tool] {shown(event.tool_name)} -> {status}", flush=True)
                    if output_preview:
                        print(f"  {shown(output_preview)}", flush=True)
                elif isinstance(event, AssistantTurnComplete):
                    if event.message.text and not response_text:
                        print(shown(event.message.text), end="", flush=True)
                        response_text = event.message.text
        except MaxTurnsExhausted as cap:
            # #774: a budget stop, not a failure. The turn's rounds are already
            # on ``messages`` (run_loop appends in place) and stay there, so the
            # next prompt continues from them; only the note is new.
            print(f"\n{shown(cap.notice)}\n")
            if lcm_engine:
                await lcm_engine.ingest(session_id, "assistant", cap.notice)
                await lcm_engine.maybe_compact(session_id)
            continue
        except Exception as exc:
            print(f"\n[error] {shown(str(exc))}")
            # Remove the last user message so we can retry
            if messages and messages[-1].role == "user":
                messages.pop()
            continue

        print()  # newline after response

        # Ingest assistant response to LCM
        if lcm_engine and response_text:
            await lcm_engine.ingest(session_id, "assistant", response_text)
            await lcm_engine.maybe_compact(session_id)

        # Voice output — speak the reply if this turn was voice-flagged
        # (sticky voice_mode OR per-turn ``:v``). Silent fallback if
        # piper isn't installed or the model path is bad.
        if voice_this_turn and response_text:
            try:
                from prometheus.cli.voice import cli_voice_speak
                await cli_voice_speak(response_text, voice_config, config)
            except Exception as exc:
                log.debug("Voice playback failed: %s", exc)


# ---------------------------------------------------------------------------
# Coding mode (SPRINT-coding-mode v2) — one sandboxed iterate-to-green run
# ---------------------------------------------------------------------------

# Worktree per run (coding.worktree_per_run): enabled when explicitly set to
# `true` in config (still ships `false` by default). Cleanup, WIP preservation,
# detached-commit preservation, linked-worktree git plumbing, and count/disk
# caps are enforced by prometheus.coding.worktrees.
_WORKTREE_PER_RUN_AVAILABLE = True


def _worktree_per_run_enabled(coding_cfg: dict[str, Any]) -> bool:
    """Whether this coding run uses a per-run git worktree."""
    if coding_cfg.get("worktree_per_run", False) is True and not _WORKTREE_PER_RUN_AVAILABLE:
        print(
            "warning: coding.worktree_per_run is disabled in this release and is ignored; "
            "this run uses a full clone",
            file=sys.stderr,
        )
        return False
    return coding_cfg.get("worktree_per_run", False) is True


def run_coding_task(args) -> int:
    """`oara code` — clone, run the session, print the JSON report.

    Deliberately minimal construction compared to chat mode: the coding
    session pins its provider (no router/model fallback mid-run — that
    would confound the acceptance metric), builds its own tool registry
    around the sandbox, and writes its own system prompt. Thinking is ON
    by default (the addendum's #1 lever), overridable via
    --suppress-thinking for ablation runs.
    """
    import json as _json
    import time as _time
    from dataclasses import asdict
    from uuid import uuid4 as _uuid4

    from prometheus.coding.sandbox import clone_repo_for_sandbox
    from prometheus.coding.session import CodingSession, CodingTask

    config = load_config(args.config)

    # coding.enabled is the master switch, and it now actually switches.
    # It shipped in prometheus.yaml.default documented as "enabled: false"
    # and NOTHING read it: not this path, not POST /api/code. An operator
    # who set it false — or who simply took the shipped default — got a
    # coding mode that ran anyway. A documented key with a false default
    # that gates nothing is worse than no key at all, because it answers
    # "is this off?" with a confident yes.
    if not (config.get("coding", {}) or {}).get("enabled", False):
        print(_json.dumps({
            "ok": False,
            "error": "coding mode is disabled",
            "detail": (
                "coding.enabled is false (its shipped default). Coding runs "
                "execute model-authored commands against a clone of your "
                "repo, so they are opt-in. Set `coding.enabled: true` in "
                "prometheus.yaml to allow them."
            ),
        }))
        return 2

    model_cfg = dict(config.get("model", {}))
    provider, model_name = create_provider(model_cfg)
    # The served model's real name, asked for the way the daemon and the
    # interactive CLI already ask for it. Until now this path built its
    # adapter from the config's HINT alone — blank on the shipped template
    # and on the deployed daemon — so every coding run matched no registry
    # family and ran at adapter tier full, with its tools written into the
    # prompt, while a chat turn on the same server ran at light with them
    # native (WP-X.28; the coding_run golden recorded it, every request with
    # model ""). The name reaches the adapter, the session and every
    # telemetry row of the run. An unreachable server keeps the hint, as the
    # CLI does; Ollama serves the name it is asked for, so nothing to detect.
    _code_provider = model_cfg.get("provider", "llama_cpp")
    if _code_provider in ("llama_cpp", "tensorfold"):
        model_name = _detect_model_or_fallback(model_cfg, model_name)
        model_cfg["model"] = model_name
    elif _code_provider in ("vllm", "lm_studio", "openai_compatible") and not str(model_cfg.get("model") or "").strip():
        served_code = _detect_served_model(model_cfg)
        if served_code:
            model_name = served_code
            model_cfg["model"] = served_code
            if hasattr(provider, "_model") and not getattr(provider, "_model", ""):
                provider._model = served_code
    # And the served template's verdict, read the way the interactive CLI reads
    # it, so a model the registry does not list (Bonsai, Ornith) resolves its
    # tier here exactly as it does for a chat turn.
    adapter = create_adapter(
        model_cfg, config.get("adapter"),
        template=(
            _detect_tool_template_or_none(model_cfg)
            or _try_tool_call_or_none(provider, model_cfg, config.get("adapter"))
        ),
    )

    from prometheus.telemetry.tracker import telemetry_enabled

    telemetry = None
    if telemetry_enabled(config):
        try:
            from prometheus.telemetry.tracker import ToolCallTelemetry
            telemetry = ToolCallTelemetry()
        except Exception:
            pass

    task_id = args.task_id or f"c{_uuid4().hex[:8]}"
    # The CONTAINER name is derived from this id (`_container_id_for_task`), and
    # `--task-id` comes from the caller. Two runs with the same id therefore
    # addressed the SAME container — the second either failed to create it or
    # attached to the first run's, with the first run's clone still mounted.
    #
    # The task id stays exactly as given: it names the branch (`coding/<id>`)
    # and every report field, and callers correlate on it. What gets a
    # uniqueness guarantee is the SANDBOX INSTANCE id, which is what needs one.
    # A caller may reuse a task id deliberately (a retry of the same logical
    # task) and should still get a clean container.
    sandbox_instance_id = f"{task_id}-{_uuid4().hex[:8]}"
    sandbox_parent = args.sandbox_parent or str(
        get_data_dir().parent / "coding"
    )
    clone_name = f"{task_id}-{int(_time.time())}"
    # coding.sandbox_type is read HERE because this is the only construction
    # site for a coding run's sandbox. A backend selected in config but not
    # threaded to this call is a setting that silently does nothing.
    coding_cfg = config.get("coding", {}) or {}
    sandbox_backend = str(coding_cfg.get("sandbox_type", "process"))
    # Worktree per run (blackboard protocol §5, opt-in): the run gets its own
    # linked worktree of the source repo, removed when the run completes (after
    # preserving any uncommitted work or detached commits). Off (the shipped
    # default) keeps the full-clone behavior exactly as before.
    worktree_per_run = _worktree_per_run_enabled(coding_cfg)
    # A worktree shares the source's refs; two runs on one source must not
    # share a checkout OR a branch name. The clone path already tolerates a
    # reused task id (its own clone, its own refs); the worktree path makes
    # the per-run branch unique the same way the sandbox instance id is.
    branch_suffix = f"-{_uuid4().hex[:8]}" if worktree_per_run else ""
    run_branch = f"coding/{task_id}{branch_suffix}"
    # The model's commands in this run (code_run, and the acceptance command
    # that runs its code) go behind the bash tool's floors — the security
    # section of THIS config, not whatever a default path search finds.
    from prometheus.security.shell_floor import ShellFloor, set_shell_floor
    set_shell_floor(ShellFloor.from_security_config(config.get("security")))
    try:
        sandbox = clone_repo_for_sandbox(
            args.repo,
            sandbox_parent,
            name=clone_name,
            backend=sandbox_backend,
            task_id=sandbox_instance_id,
            network_isolation=bool(coding_cfg.get("network_isolation", False)),
            image=coding_cfg.get("docker_image") or None,
            worktree=worktree_per_run,
            worktree_kind="run",
            max_worktrees=int(coding_cfg.get("worktree_max_count", 16)),
            max_worktree_disk_mb=int(coding_cfg.get("worktree_max_disk_mb", 4096)),
        )
    except Exception as exc:
        # A requested-but-unavailable backend raises rather than degrading, so
        # this abandons the run instead of executing it under weaker
        # confinement than the operator asked for.
        print(_json.dumps({
            "task_id": task_id, "status": "failed_abandoned",
            "reason": f"sandbox setup failed (backend={sandbox_backend!r}): {exc}",
        }))
        return 1

    session = CodingSession(
        provider=provider,
        model=model_name,
        # A coding run writes whole files: it needs its model's output cap most of all.
        output_caps=OutputCaps.from_config(config),
        sandbox=sandbox,
        task=CodingTask(
            task_id=task_id,
            description=args.task_description,
            acceptance_command=args.acceptance_command,
        ),
        adapter=adapter,
        telemetry=telemetry,
        # Precedence: explicit CLI flag > config > built-in default. Without
        # the config leg, coding.max_iterations and
        # coding.max_task_duration_minutes were near-twins of these flags
        # that nothing read — a config that looks tunable and is not.
        max_rounds=(
            args.max_rounds
            if args.max_rounds is not None
            # PR-B shape-C ruling: fallbacks match the SHIPPED template
            # (50 / 120), which is the operator-visible contract — the old
            # 30 / 20 made the documented numbers fiction whenever the key
            # was absent, which the live config (keys commented out) made
            # the NORMAL state.
            else int(coding_cfg.get("max_iterations", 50))
        ),
        max_wall_seconds=float(
            args.max_wall_seconds
            if args.max_wall_seconds is not None
            else float(coding_cfg.get("max_task_duration_minutes", 120)) * 60.0
        ),
        suppress_thinking=True if args.suppress_thinking else False,
        control_dir=args.control_dir,
        training_config=config.get("training") or {},
        # Telemetry v2: the run every episode's turn belongs to. The instance
        # id, not the task id, which a caller may reuse (audit Q2).
        coding_run_id=sandbox_instance_id,
        branch_suffix=branch_suffix,
        worktree_source_repo=Path(args.repo).resolve() if worktree_per_run else None,
    )
    # A coding run must ALWAYS emit a JSON report and a verdict exit code —
    # an uncaught exception mid-run (a model-output edge case, a provider
    # hiccup) otherwise leaves a caller with exit 1 and no report to read.
    # Emit a structured failed report instead; the traceback goes to stderr
    # for forensics.
    try:
        report = asyncio.run(session.run())
        payload = asdict(report)
        payload["sandbox_root"] = str(sandbox.root)
        print(_json.dumps(payload, indent=2))
        return 0 if report.status == "success" else 1
    except Exception as exc:  # noqa: BLE001 — reported, not swallowed
        import traceback as _tb
        _tb.print_exc()
        print(_json.dumps({
            "task_id": task_id,
            "status": "failed_error",
            "reason": f"uncaught {type(exc).__name__}: {exc}",
            "sandbox_root": str(sandbox.root),
        }, indent=2))
        return 1
    finally:
        # ALWAYS RELEASE THE SANDBOX. `Sandbox.close()` existed on the
        # interface and was called from NOWHERE in src/ — verified by grep.
        # For ProcessSandbox it is a documented no-op; for DockerSandbox it is
        # the only thing that stops the container. Every docker-backed run
        # therefore left a sleeping container with the jail clone still
        # bind-mounted, until the daemon restarted.
        #
        # In `finally` rather than after the success path: the failure paths
        # are exactly when a container is most likely to be left behind, and
        # they are the two that returned early.
        #
        # Never raises. A cleanup failure must not replace the run's verdict —
        # the report is already printed by the time this runs, and turning a
        # successful run into a non-zero exit because teardown hiccuped would
        # be its own wrong answer.
        try:
            sandbox.close()
        except Exception:  # noqa: BLE001 — reported, never fatal
            import traceback as _tb2
            print(
                f"warning: sandbox cleanup failed for task {task_id}; a "
                f"container or clone may be left behind at {sandbox.root}",
                file=sys.stderr,
            )
            _tb2.print_exc()
        # Worktree per run: remove the checkout when the run completes, on
        # EVERY exit path (this finally is the same one that releases the
        # sandbox). Uncommitted work is NEVER discarded: remove_run_worktree
        # first commits any dirty state as a WIP commit on the branch the
        # worktree is on (the run's branch; a failed/stopped/timed-out run
        # may not have reached the session's artifact commit) and names the
        # branch here; if it cannot save the work, the checkout is left in
        # place. Never fatal: a cleanup failure must not replace the run's
        # verdict.
        if worktree_per_run:
            from prometheus.coding.worktrees import WorktreeManager
            try:
                mgr = WorktreeManager(args.repo, sandbox_parent)
                removed, wip_branch = mgr.dispose(
                    sandbox.root,
                    disposition="run_end",
                    branch=run_branch,
                )
                if wip_branch:
                    print(
                        f"note: uncommitted work preserved as a WIP commit on "
                        f"branch {wip_branch} in the source repo",
                        file=sys.stderr,
                    )
                if not removed:
                    print(
                        f"warning: run worktree left in place at {sandbox.root} "
                        f"(cleanup refused or work could not be saved)",
                        file=sys.stderr,
                    )
            except Exception:  # noqa: BLE001 — reported, never fatal
                import traceback as _tb3
                print(
                    f"warning: worktree cleanup failed for task {task_id} at {sandbox.root}",
                    file=sys.stderr,
                )
                _tb3.print_exc()


# ---------------------------------------------------------------------------
# One-shot mode
# ---------------------------------------------------------------------------

async def run_once(context: LoopContext, query: str) -> int:
    """Run a single query and print the result.

    Returns ``0`` when the turn completed normally and ``1`` when the loop
    ended abnormally (any non-None ``AssistantTurnComplete.stop_reason`` or
    ``MaxTurnsExhausted``), matching ``oara --worker``'s exit contract.
    """
    from prometheus.engine.agent_loop import MaxTurnsExhausted

    messages = [ConversationMessage.from_user_text(query)]
    response_text = ""
    stop_reason: str | None = None

    try:
        async for event, usage in run_loop(context, messages, surface="cli"):
            if isinstance(event, AssistantTextDelta):
                print(event.text, end="", flush=True)
                response_text += event.text
            elif isinstance(event, ToolExecutionStarted):
                print(f"\n[tool] {event.tool_name}...", end="", flush=True)
            elif isinstance(event, ToolExecutionCompleted):
                status = "error" if event.is_error else "ok"
                print(f" {status}", flush=True)
            elif isinstance(event, AssistantTurnComplete):
                if event.message.text and not response_text:
                    print(event.message.text, end="", flush=True)
                    response_text = event.message.text
                stop = getattr(event, "stop_reason", None)
                if stop:
                    stop_reason = str(stop)
    except MaxTurnsExhausted as cap:
        print()
        print(
            f"[stopped] reached the limit of {cap.max_turns} model rounds "
            "(model.max_turns)",
            file=sys.stderr,
        )
        return 1

    print()
    if stop_reason is not None:
        print(f"[stopped] turn ended abnormally ({stop_reason})", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Data reset helpers
# ---------------------------------------------------------------------------

def _reset_telemetry() -> None:
    """Delete telemetry.db after user confirmation."""
    from prometheus.config.paths import get_config_dir

    db_path = get_config_dir() / "telemetry.db"
    if not db_path.exists():
        print(f"No telemetry database found at {db_path}")
        return
    print(f"Will delete: {db_path}")
    confirm = input("Proceed? [y/N] ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        return
    db_path.unlink()
    for suffix in ("-wal", "-shm"):
        p = db_path.parent / (db_path.name + suffix)
        if p.exists():
            p.unlink()
    print(f"Deleted {db_path}")


def _reset_data() -> None:
    """Delete all user data after confirmation.  Preserves config files."""
    import shutil
    from prometheus.config.paths import (
        get_config_dir,
        get_data_dir,
        get_lcm_db_path,
        get_legacy_lcm_db_path,
    )

    config_dir = get_config_dir()
    data_dir = get_data_dir()

    file_targets = [
        ("telemetry.db", config_dir / "telemetry.db"),
        ("memory.db", config_dir / "memory.db"),
        ("data/lcm.db", get_lcm_db_path()),
        ("data/security/audit.db", data_dir / "security" / "audit.db"),
        # Installs predating the single-resolution-point fix (2026-08-12) grew
        # a second lcm.db in the config root, written by CheckpointStore, whose
        # checkpoints.messages_json holds full conversation messages. It is
        # never written to now, but "delete all user data" has to mean it.
        # Prints "(not found)" on a fresh install, so the listing stays honest.
        ("lcm.db (legacy)", get_legacy_lcm_db_path()),
    ]
    dir_targets = [
        ("eval_results/", config_dir / "eval_results"),
        ("wiki/", get_wiki_root()),
        ("sentinel/", config_dir / "sentinel"),
        ("skills/auto/", config_dir / "skills" / "auto"),
    ]

    print("The following will be deleted:")
    for label, path in file_targets:
        status = "(exists)" if path.exists() else "(not found)"
        print(f"  {label}: {path} {status}")
    for label, path in dir_targets:
        status = "(exists)" if path.exists() else "(not found)"
        print(f"  {label}: {path} {status}")
    # FOUNDATION 3.4: the node keypair is identity, not data — a reset
    # produces a fresh deployment on the SAME machine, and the machine has
    # not changed. Named here (honest-listing convention) rather than
    # silently skipped, so its absence from the delete list reads as a
    # decision instead of an oversight.
    print("  node identity: preserved (~/.prometheus/node — identity, not data)")

    confirm = input("\nDelete all listed data? [y/N] ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        return

    for label, path in file_targets:
        if path.exists():
            path.unlink()
            for suffix in ("-wal", "-shm"):
                p = path.parent / (path.name + suffix)
                if p.exists():
                    p.unlink()
            print(f"  Deleted {label}")

    for label, path in dir_targets:
        if path.exists():
            shutil.rmtree(path)
            print(f"  Deleted {label}")

    print("Done. Config files preserved.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# The command is `oara`; `prometheus` is the alias kept for the deprecation
# window. argparse's prog follows whichever name was invoked, so `--help`
# and usage lines never tell a user to type a name they did not use.
COMMAND_NAME = "oara"
LEGACY_COMMAND_NAME = "prometheus"


def invoked_command_name() -> str:
    """The console-script name this process was started as, else `oara`."""

    base = os.path.basename(sys.argv[0] or "")
    return base if base in (COMMAND_NAME, LEGACY_COMMAND_NAME) else COMMAND_NAME


class _VersionAction(argparse.Action):
    """``--version``: one plain line (banner.version_line), then exit.

    Not argparse's own "version" action, which writes through the help formatter
    and raises on a stdout whose encoding cannot carry the line's ◉.
    """

    def __init__(self, option_strings: Any, dest: str = argparse.SUPPRESS,
                 default: str = argparse.SUPPRESS, help: str | None = None) -> None:
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser: argparse.ArgumentParser, namespace: Any,
                 values: Any, option_string: str | None = None) -> None:
        write_version()
        parser.exit()


def main() -> None:
    """Prometheus CLI entry point (installed as `oara`, alias `prometheus`)."""
    invoked = invoked_command_name()
    parser = argparse.ArgumentParser(
        prog=invoked,
        description="Prometheus — sovereign AI agent harness",
    )
    parser.add_argument(
        "--version", action=_VersionAction,
        help="Print the version and exit",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Do not print the startup banner (also off: OARA_NO_BANNER=1, "
             "and it is never printed when stdout is not a terminal)",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to prometheus.yaml config file",
    )
    parser.add_argument(
        "--once", type=str, default=None, metavar="QUERY",
        help="Run a single query then exit (non-interactive)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Override model name from config",
    )
    parser.add_argument(
        "--provider", type=str, default=None,
        help="Override provider (llama_cpp, ollama, anthropic)",
    )
    parser.add_argument(
        "--worker", action="store_true",
        help="Run as a spawned worker: read the whole brief from stdin to EOF, "
             "run it as ONE turn, print a result line and exit (0 = finished). "
             "How sessions_spawn / task_create local_agent workers run.",
    )
    parser.add_argument(
        "--route", type=str, default=None, metavar="KEY",
        help="Run on one whole route: a picker key from GET /api/models (qwen, "
             "qwen:qwen3.8-flash, 4090, local), resolved against this config. "
             "Refused with the reason when it cannot be served. How a spawned "
             "worker is told which route to run on.",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Show INFO logs on the console in chat/--once mode (they always "
             "land in ~/.prometheus/logs/cli.log; the console default is "
             "WARNING so the reply isn't buried in operator logging)",
    )
    parser.add_argument(
        "--setup", action="store_true",
        help="[alias for `oara setup`] Run first-time setup wizard",
    )
    parser.add_argument(
        "--setup-gateway-only", action="store_true",
        help="[alias for `oara setup --gateway-only`] Add or change gateway only",
    )
    parser.add_argument(
        "--reset-telemetry", action="store_true",
        help="Delete telemetry.db and exit",
    )
    parser.add_argument(
        "--reset-data", action="store_true",
        help="Delete all user data (telemetry, memory, LCM, audit, evals, wiki, sentinel, skills/auto) and exit",
    )
    parser.add_argument(
        "--voice", action="store_true",
        help="Start interactive mode with voice in/out enabled (push-to-talk via Enter).",
    )

    subparsers = parser.add_subparsers(dest="command")

    # Onboarding Phase 0: the canonical setup/diagnostics surface.
    from prometheus.cli.acp import add_acp_subparser
    from prometheus.cli.doctor import add_doctor_subparser
    from prometheus.cli.gepa import add_gepa_subparser
    from prometheus.cli.memory_repair import add_memory_repair_subparser
    from prometheus.cli.pair import add_pair_subparser
    from prometheus.cli.retention import add_retention_subparser
    from prometheus.cli.scrub import add_scrub_subparser
    from prometheus.cli.service import add_install_service_subparser
    from prometheus.cli.setup import add_setup_subparser
    from prometheus.cli.tailscale import add_tailscale_subparser
    from prometheus.cli.token import add_token_subparser
    add_setup_subparser(subparsers)
    add_token_subparser(subparsers)
    add_pair_subparser(subparsers)
    add_acp_subparser(subparsers)
    add_doctor_subparser(subparsers)
    add_retention_subparser(subparsers)
    add_install_service_subparser(subparsers)
    add_gepa_subparser(subparsers)
    add_scrub_subparser(subparsers)
    add_memory_repair_subparser(subparsers)
    add_tailscale_subparser(subparsers)

    daemon_parser = subparsers.add_parser("daemon", help="Start always-on daemon")
    daemon_parser.add_argument(
        "--telegram-only", action="store_true",
        help="Only start Telegram adapter",
    )
    # SUPPRESS: a subparser's own default would overwrite `oara --quiet daemon`.
    daemon_parser.add_argument(
        "-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
        help="Do not print the startup banner",
    )
    daemon_parser.add_argument(
        "--bind", metavar="ADDRESS", default=None,
        help="Address the web API and WebSocket bridge listen on (also in "
             "setup mode): 127.0.0.1 for this machine only, or an IPv4/IPv6 "
             "address, or 0.0.0.0 for every interface (the default). Overrides "
             "PROMETHEUS_WEB_BIND and web.bind in prometheus.yaml. An invalid "
             "value refuses to start.",
    )

    identity_parser = subparsers.add_parser(
        "identity", help="Manage identity files (SOUL.md, AGENTS.md)",
    )
    identity_parser.add_argument(
        "--show", action="store_true", help="Print current SOUL.md",
    )
    identity_parser.add_argument(
        "--regenerate", action="store_true",
        help="Regenerate SOUL.md and AGENTS.md interactively",
    )

    vault_parser = subparsers.add_parser(
        "vault", help="Inspect or adopt the brain vault's format marker",
    )
    vault_parser.add_argument(
        "vault_action", choices=["status", "adopt"],
        help="status: show marker/instance state; adopt: mint the marker "
             "for an existing un-markered vault (explicit, one-time)",
    )
    migrate_parser = subparsers.add_parser(
        "migrate", help="Import data from Hermes Agent or OpenClaw",
    )
    migrate_parser.add_argument(
        "--from", dest="source_type", required=True,
        choices=["hermes", "openclaw"],
        help="Source agent to migrate from",
    )
    migrate_parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview migration without writing files",
    )
    migrate_parser.add_argument(
        "--source", dest="source_path",
        help="Custom source directory path",
    )
    migrate_parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing Prometheus files (archives originals)",
    )
    migrate_parser.add_argument(
        "--preset", choices=["user-data", "full"], default="user-data",
        help="Migration preset (default: user-data, excludes secrets)",
    )
    migrate_parser.add_argument(
        "--skill-conflict", choices=["skip", "overwrite", "rename"],
        default="skip", help="How to handle skill name collisions",
    )
    migrate_parser.add_argument(
        "--yes", "-y", action="store_true",
        help="Skip confirmation prompt",
    )

    # SPRINT-coding-mode v2: sandboxed iterate-to-green coding run.
    code_parser = subparsers.add_parser(
        "code", help="Run a coding task in a sandboxed clone (iterate-to-green)",
    )
    code_parser.add_argument(
        "--repo", required=True,
        help="Path to the target git repository (cloned, never touched)",
    )
    code_parser.add_argument(
        "--task", required=True, dest="task_description",
        help="What to do, in plain language",
    )
    code_parser.add_argument(
        "--acceptance", required=True, dest="acceptance_command",
        help="Command that must exit 0 for the task to count as done",
    )
    code_parser.add_argument(
        "--task-id", default=None,
        help="Task id (default: generated; names the branch coding/<id>)",
    )
    code_parser.add_argument(
        # default=None so the config can supply it; the effective fallback
        # lives at the use site. A literal default here would silently win
        # over coding.max_iterations, which is how that key came to look
        # settable while doing nothing.
        "--max-rounds", type=int, default=None,
        help="Model-round cap across the whole run "
             "(default: coding.max_iterations, else 30)",
    )
    code_parser.add_argument(
        "--max-wall-seconds", type=int, default=None,
        help="Wall-clock cap for the run "
             "(default: coding.max_task_duration_minutes, else 7200)",
    )
    code_parser.add_argument(
        "--sandbox-parent", default=None,
        help="Where the dedicated clone lives (default: ~/.prometheus/coding)",
    )
    code_parser.add_argument(
        "--control-dir", default=None,
        help="Per-run dir for the mid-run control file (pause/inject/resume). Absent → the "
             "control channel is OFF (default, byte-identical un-supervised behavior).",
    )
    code_parser.add_argument(
        "--suppress-thinking", action="store_true",
        help="Run with thinking suppressed (default: coding turns THINK — "
             "the addendum's highest-leverage lever)",
    )

    # Record-a-skill phase 2: video/YouTube -> skill DRAFT (human review).
    ingest_parser = subparsers.add_parser(
        "ingest-video",
        help="Turn a screen recording or YouTube URL into a skill draft "
             "for review in Beacon",
    )
    ingest_parser.add_argument("source", help="Video file path or http(s)/YouTube URL")
    ingest_parser.add_argument("--model", default=None, help="Vision model override")
    ingest_parser.add_argument("--provider", default=None, help="Provider type override")
    ingest_parser.add_argument("--base-url", default=None, help="Vision endpoint override")
    ingest_parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate")
    ingest_parser.add_argument("--no-audio", action="store_true", help="Skip narration transcription")
    ingest_parser.add_argument(
        "--work-dir", default=None,
        help="Session directory (reuse to resume a crashed digest)",
    )
    ingest_parser.add_argument(
        "--force", action="store_true",
        help="Run even if model_registry.yaml says the model lacks vision support",
    )

    # Record-a-skill phase 2: score a candidate VLM against the annotated
    # session corpus before enabling it for video ingestion.
    bakeoff_parser = subparsers.add_parser(
        "bakeoff-vlm",
        help="Score a vision model against the annotated skill corpus "
             "(golden-SKILL.md diff, hallucination-penalized)",
    )
    bakeoff_parser.add_argument(
        "--corpus", required=True,
        help="Corpus root containing videos and a ground_truth/ dir "
             "(e.g. ~/projects/skillforge)",
    )
    bakeoff_parser.add_argument("--model", required=True, help="Vision model name (registry entry)")
    bakeoff_parser.add_argument(
        "--provider", default="llama_cpp",
        help="Provider type for the vision model (default: llama_cpp)",
    )
    bakeoff_parser.add_argument(
        "--base-url", default="http://localhost:8080",
        help="Vision model endpoint (default: http://localhost:8080)",
    )
    bakeoff_parser.add_argument("--limit", type=int, default=0, help="Max videos to score (0 = all)")
    bakeoff_parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate")
    bakeoff_parser.add_argument("--no-audio", action="store_true", help="Skip audio transcription")
    bakeoff_parser.add_argument(
        "--force", action="store_true",
        help="Run even if model_registry.yaml says the model lacks vision support",
    )
    bakeoff_parser.add_argument(
        "--threshold", type=float, default=0.75,
        help="Mean accuracy required for a PASS verdict (default: 0.75)",
    )
    bakeoff_parser.add_argument("--output", default=None, help="Write a JSON report to this path")

    # SUNRISE: export-traces — write golden tool-call traces to JSONL for fine-tuning.
    export_parser = subparsers.add_parser(
        "export-traces", help="Export golden tool-call traces to a JSONL file",
    )
    export_parser.add_argument(
        "--limit", type=int, default=100,
        help="Maximum number of traces to export (default: 100)",
    )
    export_parser.add_argument(
        "--output", default="~/.prometheus/trajectories/",
        help="Output directory (default: ~/.prometheus/trajectories/)",
    )
    export_parser.add_argument(
        "--tool", default=None,
        help="Filter by tool name (default: all tools)",
    )

    # `oara config --show-defaults` — print the SHIPPED TEMPLATE.
    #
    # Three artefacts could have gone here and only one is useful. The
    # EFFECTIVE MERGE is disqualified by its own name: under `--show-defaults`
    # it prints the operator's CHOICES, the opposite of a default, plus every
    # token in their config. A hand-built table of THE CODE'S DEFAULTS would be
    # a 364-entry drift surface whose only job is to agree with code it does
    # not live beside, and it would throw away every comment — the comments
    # being most of the template's value.
    #
    # So: print the template, and make the template TRUE rather than merely
    # printed. tests/test_config_defaults_equality pins each documented value
    # equal to the reader's own fallback, both sides extracted programmatically.
    # Round-tripping is then a CONSEQUENCE — feeding this output back yields
    # the same effective values because every value already equals what the
    # reader would have chosen — not a property this command has to arrange.
    config_parser = subparsers.add_parser(
        "config", help="Inspect Prometheus configuration",
    )
    config_parser.add_argument(
        "--show-defaults", action="store_true",
        help="Print the shipped config template (every documented key, with "
             "comments) to stdout",
    )

    args = parser.parse_args()

    # Deprecation window for the old command name: one line, on the chat
    # surfaces, only when a person is watching (stderr is a TTY). `daemon`
    # (journald) and the machine-readable subcommands never see it.
    if (
        invoked == LEGACY_COMMAND_NAME
        and args.command is None
        and sys.stderr.isatty()
    ):
        print(
            f"note: the command is now `{COMMAND_NAME}`; `{LEGACY_COMMAND_NAME}` "
            "keeps working as an alias for now.",
            file=sys.stderr,
        )

    # Logging — FIRSTLIGHT GAP-3. On the CLI SURFACES (interactive chat and
    # --once; args.command is None on that fallthrough) the console defaults
    # to WARNING so a stranger's first answer isn't buried in httpx/audit/
    # loop INFO lines, while a file handler keeps the full INFO stream in
    # ~/.prometheus/logs/cli.log (before this, the console spam was also the
    # ONLY record of a CLI run). -v/--verbose restores the old console
    # stream verbatim (same format, same stderr); --debug is unchanged.
    # Subcommands — including `oara daemon`, which layers its own
    # file logging on top — keep the exact pre-GAP-3 configuration: root at
    # INFO with a single stderr handler.
    log_level = logging.DEBUG if args.debug else logging.INFO
    cli_surface = args.command is None
    # Machine-readable subcommands: their stdout IS the answer (`token show`
    # prints the token so a script can capture it), and a log line ahead of
    # it — env_override's INFO "Applied env overrides: OPENAI_API_KEY=…" the
    # moment a cloud key is in the env file — makes `oara token show
    # 2>&1 | head -1` read a log line as the token. The FIRSTLIGHT cloud
    # leg failed at S6 on exactly that (2026-09-01). Same quiet console as
    # the chat surfaces: WARNING+ unless -v/--debug. `daemon` and the rest
    # keep INFO on stderr — journald is their reader.
    machine_readable = args.command in _QUIET_CONSOLE_COMMANDS
    console = logging.StreamHandler(sys.stderr)
    if (cli_surface or machine_readable) and not args.verbose and not args.debug:
        console.setLevel(logging.WARNING)
    handlers: list[logging.Handler] = [console]
    if cli_surface:
        try:
            from prometheus.config.paths import get_logs_dir
            # Rotating for the same reason as daemon.log: a log that only
            # ever grows keeps every line forever, including ones that
            # should never have been written.
            cli_log = logging.handlers.RotatingFileHandler(
                get_logs_dir() / "cli.log",
                maxBytes=8 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            handlers.append(cli_log)
        except Exception:
            pass  # an unwritable logs dir must not kill the CLI
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=handlers,
    )
    # `prometheus setup` verifies a Telegram token with a getMe call, and
    # httpx logs that URL — token and all — at INFO. Arm redaction before
    # any subcommand can make an outbound call.
    from prometheus.security import install_log_redaction
    install_log_redaction()

    # `oara setup` — the ONE canonical wizard (Onboarding Phase 0).
    # `--setup` / `--setup-gateway-only` are thin forwarding aliases.
    if args.command == "setup" or args.setup or args.setup_gateway_only:
        from prometheus.cli.setup import run_setup
        if args.command != "setup":
            print("note: `oara --setup` is now `oara setup` — "
                  "forwarding.\n")
            args.gateway_only = args.setup_gateway_only
            args.fast = False
            args.noninteractive = False
        sys.exit(run_setup(args))

    # `oara token show|rotate` — web API token management.
    if args.command == "config":
        if getattr(args, "show_defaults", False):
            from prometheus.config.template import (
                TemplateNotFound, read_template_text)
            try:
                sys.stdout.write(read_template_text())
            except TemplateNotFound as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            return 0
        config_parser.print_help()
        return 0

    if args.command == "token":
        from prometheus.cli.token import run_token_command
        sys.exit(run_token_command(args, load_config(args.config)))

    # `oara pair list|approve|deny` — decide the devices asking to join (the terminal route); `oara pair --owner`
    # prints a one-time code that makes a Beacon on another computer an owner device.
    if args.command == "pair":
        from prometheus.cli.pair import run_pair_command
        sys.exit(run_pair_command(args, load_config(args.config)))

    # `oara tailscale check|setup|off` — HTTPS over Tailscale with tailscale serve (dry run without --apply).
    if args.command == "tailscale":
        from prometheus.cli.tailscale import run_tailscale_command
        sys.exit(run_tailscale_command(args, load_config(args.config)))

    # `oara acp` — the editor shim: relay ACP v2 on stdio to a RUNNING daemon's /acp gateway.
    # Never starts a daemon, never reads the API token; its credential is its own paired device token.
    if args.command == "acp":
        from prometheus.cli.acp import run_acp_command
        sys.exit(run_acp_command(args, load_config(args.config)))

    # `oara doctor` — install diagnostics (exit nonzero on errors).
    if args.command == "doctor":
        from prometheus.cli.doctor import run_doctor_command
        sys.exit(run_doctor_command(args))

    # `oara bakeoff-vlm` — vision-model corpus scoring (record-a-skill).
    if args.command == "bakeoff-vlm":
        from prometheus.cli.bakeoff import run_bakeoff_command
        sys.exit(run_bakeoff_command(args))

    # `oara ingest-video` — video/YouTube -> skill draft (record-a-skill).
    if args.command == "ingest-video":
        from prometheus.cli.ingest_video import run_ingest_video_command
        sys.exit(run_ingest_video_command(args, load_config(args.config)))

    # `oara install-service` — systemd user unit installer.
    if args.command == "install-service":
        from prometheus.cli.service import run_install_service_command
        sys.exit(run_install_service_command(args))

    # Identity subcommand — manage SOUL.md / AGENTS.md
    if args.command == "identity":
        if args.show:
            soul = get_config_dir() / "SOUL.md"
            if soul.exists():
                print(soul.read_text())
            else:
                print("No SOUL.md found. Run: oara setup")
                sys.exit(1)
        elif args.regenerate:
            from prometheus.setup_wizard import SetupWizard
            wizard = SetupWizard()
            wizard._setup_identity()
        else:
            print("Usage: python -m prometheus identity [--show | --regenerate]")
        sys.exit(0)

    # Vault marker subcommand — runs pre-agent, no model needed
    if args.command == "vault":
        from prometheus.config.paths import resolve_vault_root
        from prometheus.config.vault_marker import (
            MARKER_FILENAME,
            VAULT_FORMAT_CURRENT,
            VaultMarkerError,
            create_marker,
            read_marker,
        )
        config = load_config(args.config)
        vault_root = resolve_vault_root(config)
        if args.vault_action == "status":
            print(f"Vault root:    {vault_root}")
            if not vault_root.is_dir():
                print("Vault:         ABSENT (no directory at that path)")
                sys.exit(1)
            try:
                marker = read_marker(vault_root)
            except VaultMarkerError as exc:
                print(f"Marker:        CORRUPT — {exc}")
                sys.exit(1)
            if marker is None:
                print(f"Marker:        absent (no {MARKER_FILENAME})")
                print(f"This build:    vault_format {VAULT_FORMAT_CURRENT}")
                print("Adopt with:    oara vault adopt")
                sys.exit(1)
            verdict = (
                "OK" if marker.vault_format == VAULT_FORMAT_CURRENT
                else f"MISMATCH (this build reads {VAULT_FORMAT_CURRENT})"
            )
            print(f"Marker:        vault_format {marker.vault_format} — {verdict}")
            print(f"Instance:      {marker.instance_id}")
            print(f"Created:       {marker.created} by {marker.created_by}")
            print(f"Enrolled:      {len(marker.enrolled_nodes)} node(s)")
            for node in marker.enrolled_nodes:
                print(f"  - {node.get('label', '?')}  ({node.get('enrolled', '?')})")
            sys.exit(0 if marker.vault_format == VAULT_FORMAT_CURRENT else 1)
        if args.vault_action == "adopt":
            try:
                marker = create_marker(
                    vault_root, created_by=f"prometheus {__version__}"
                )
            except VaultMarkerError as exc:
                print(f"Refused: {exc}")
                sys.exit(1)
            print(f"Adopted vault at {vault_root}")
            print(f"  vault_format {marker.vault_format}")
            print(f"  instance_id  {marker.instance_id}")
            sys.exit(0)

    # `oara gepa` — review GEPA's staged skill proposals; the one place a
    # proposal becomes a live skill (WP-X.33). No model, no daemon needed.
    if args.command == "gepa":
        from prometheus.cli.gepa import run_gepa_command
        sys.exit(run_gepa_command(args))

    # `oara scrub` — redact secrets kept before capture-time redaction existed.
    # Dry run unless --apply. No model, no config; stop the daemon to apply.
    if args.command == "scrub":
        from prometheus.cli.scrub import run_scrub
        sys.exit(run_scrub(args))

    # `oara memory-repair` — one-time archive/recompute/rewind repair for memory.db + wiki.
    # Dry run unless --apply. No model, no config; stop the daemon to apply.
    if args.command == "memory-repair":
        from prometheus.cli.memory_repair import run_memory_repair
        sys.exit(run_memory_repair(args))

    # Migration subcommand — runs pre-agent, no model needed
    if args.command == "retention":
        from prometheus.cli.retention import run_retention
        sys.exit(0 if run_retention(args) else 1)

    if args.command == "migrate":
        from prometheus.cli.migrate import run_migration
        success = run_migration(args)
        sys.exit(0 if success else 1)

    # SPRINT-coding-mode v2: one sandboxed coding run, then exit. The JSON
    # report goes to stdout (a managed task's output file captures it);
    # the exit code is the verdict.
    if args.command == "code":
        sys.exit(run_coding_task(args))

    # SUNRISE: export-traces — manual trigger for golden trace JSONL export.
    if args.command == "export-traces":
        from prometheus.telemetry.tracker import ToolCallTelemetry
        telemetry = ToolCallTelemetry()
        try:
            # Same pairing the daemon does — a trace without the conversation
            # that prompted it is not a training example, so the CLI dump
            # resolves context too rather than emitting context-free rows.
            from prometheus.memory.lcm_conversation_store import (
                LCMConversationStore,
            )
            from prometheus.sentinel.golden_trace_exporter import (
                lcm_context_resolver,
            )
            try:
                _conv_store = LCMConversationStore()
            except Exception:
                _conv_store = None
            output_path = telemetry.export_golden_traces(
                tool_name=args.tool,
                limit=args.limit,
                output_dir=args.output,
                context_resolver=lcm_context_resolver(_conv_store),
            )
            print(f"Exported: {output_path}")
            sys.exit(0)
        except Exception as exc:
            print(f"Export failed: {exc}", file=sys.stderr)
            sys.exit(1)

    # Data reset commands
    if args.reset_telemetry:
        _reset_telemetry()
        sys.exit(0)

    if args.reset_data:
        _reset_data()
        sys.exit(0)

    # Daemon subcommand — delegate to the packaged daemon module so wheel
    # installs work (scripts/ is not part of the wheel).
    if args.command == "daemon":
        from prometheus.daemon import main as daemon_main
        # Re-inject args so daemon sees them
        sys.argv = ["prometheus-daemon"]
        if args.config:
            sys.argv.extend(["--config", args.config])
        if args.telegram_only:
            sys.argv.append("--telegram-only")
        if args.debug:
            sys.argv.append("--debug")
        if args.quiet:
            sys.argv.append("--quiet")
        if args.bind is not None:  # "" is a value (and an invalid one), not absence
            sys.argv.extend(["--bind", args.bind])
        daemon_main()
        return

    # Load the canonical env file (~/.config/prometheus/env) for interactive
    # CLI and --once runs, matching `oara daemon` so keys saved by `oara setup`
    # or Beacon Provider Keys work here too (setdefault — shell env wins).
    # Workers (--worker) receive a curated environment from their parent and
    # must NOT load unrelated keys from the host env file.
    if not args.worker:
        from prometheus.config.env_file import load_env_file
        from prometheus.security.env_scrub import record_launch_env_secrets
        record_launch_env_secrets(os.environ)
        load_env_file()

    # Load config — hint about setup wizard if no config exists
    config = load_config(args.config)
    from prometheus.config.defaults import config_search_paths

    if not config and not any(p.is_file() for p in config_search_paths(args.config)):
        print("No configuration found. Run the setup wizard:\n")
        print("  oara setup\n")
        print("Or create config/prometheus.yaml manually.")
        sys.exit(1)
    model_cfg = config.get("model", {})
    security_cfg = config.get("security", {})

    # A model named on the command line is a CHOICE: it is served, or refused.
    explicit_model: str | None = args.model or None
    # --route pins this process to one route: no router, no provider fallback,
    # so nothing moves it to another model mid-run (tasks/worker_route.py).
    pinned_route = bool(args.route)
    if args.route:
        if args.model or args.provider:
            print("error: --route names a whole route; it cannot be combined with "
                  "--model or --provider", file=sys.stderr)
            sys.exit(2)
        from prometheus.router.model_router import split_model_key
        from prometheus.tasks.worker_route import WorkerRouteRefused, resolve_route

        try:
            model_cfg = resolve_route(args.route, config)
        except WorkerRouteRefused as exc:
            print(f"error: route {args.route!r}: {exc}", file=sys.stderr)
            sys.exit(2)
        # A worker runs on its route or fails, plainly: no provider fallback
        # to another model, the way an operator turns it off.
        model_cfg["fallback"] = {"enabled": False}
        config["model"] = model_cfg
        # `4090:qwen2.5:7b` names its model; `4090` and `local` serve whatever
        # their box serves, which detection reads below.
        explicit_model = split_model_key(args.route)[1]

    # Apply CLI overrides
    if args.model:
        model_cfg["model"] = args.model
    if args.provider and args.provider != model_cfg.get("provider", "llama_cpp"):
        # Another provider is another endpoint and another credential. The
        # config's base_url and key belong to the CONFIGURED provider: kept,
        # they sent `--provider qwen` (and its key) to the local box.
        for k in ("base_url", "base_url_env", "api_key", "api_key_env"):
            model_cfg.pop(k, None)
        model_cfg["provider"] = args.provider

    # Build components
    provider, model_name = create_provider(model_cfg)

    # The model a single-model local server (llama.cpp / TensorFold) serves is the one it
    # was started with — one per process. Read it; a different name asked for explicitly is
    # REFUSED, never run under the asked-for name (it used to be overwritten
    # silently, so `--model qwen3.8-max` ran the local GGUF).
    local_single_provider = model_cfg.get("provider", "llama_cpp")
    if local_single_provider in ("llama_cpp", "tensorfold"):
        served = _detect_served_model(model_cfg)
        if explicit_model and served and served != explicit_model:
            print(
                f"error: model {explicit_model!r} is not what the {local_single_provider} server serves "
                f"({served!r}); {local_single_provider} serves one model per process, so the request "
                f"would run {served!r} under another name. Leave --model off to use the "
                f"served model, or pass --route with a route that serves "
                f"{explicit_model!r} (see GET /api/models).",
                file=sys.stderr,
            )
            sys.exit(2)
        if served:
            model_name = served
        else:
            log.info("Using model name from config: %s", model_name)
        model_cfg["model"] = model_name
    elif (
        local_single_provider in ("vllm", "lm_studio", "openai_compatible")
        and not str(model_cfg.get("model") or "").strip()
    ):
        served = _detect_served_model(model_cfg)
        if served:
            model_name = served
            model_cfg["model"] = served
            if hasattr(provider, "_model") and not getattr(provider, "_model", ""):
                provider._model = served

    security_gate = create_security_gate(security_cfg, getattr(args, "config", None))
    # The background-task manager vets every shell command a task_create call starts, with the same gate the
    # loop uses. Only the daemon used to hand it one, so in this process (a worker, or the CLI) its commands ran
    # unvetted; with no gate it now refuses them (tasks/manager._vet_command).
    from prometheus.tasks.manager import get_task_manager

    get_task_manager().security_gate = security_gate
    registry = create_tool_registry(
        security_cfg, security_gate=security_gate,
        memory_extraction=extraction_enabled(config),
    )
    # The served chat template decides the tier for a model the registry does
    # not list (WP-X.28); read the same way the daemon reads it at boot. A
    # server that can only be asked by trying a call is asked first for a
    # worker, and in the background for a chat (below): a chat never waits.
    adapter = create_adapter(
        model_cfg, config.get("adapter"),
        template=_detect_tool_template_or_none(model_cfg) or (
            _try_tool_call_or_none(provider, model_cfg, config.get("adapter")) if args.worker else None
        ),
    )
    lcm_engine = create_lcm_engine(provider)
    # File memory is re-read every turn (LoopContext.memory_prompt_builder);
    # one read here so the boot section run_loop looks for is the one built in.
    from prometheus.context.prompt_assembler import (
        _load_memory_and_user,
        include_infrastructure_in_hosted_prompt,
        memory_section,
    )
    boot_memory_content = _load_memory_and_user()
    system_prompt = build_system_prompt(config, memory_content=boot_memory_content)

    # Telemetry (optional)
    from prometheus.telemetry.tracker import telemetry_enabled

    telemetry = None
    if telemetry_enabled(config):
        try:
            from prometheus.telemetry.tracker import ToolCallTelemetry
            telemetry = ToolCallTelemetry()
        except Exception:
            pass

    # Context compaction, as the daemon builds it (daemon.py, "Context size
    # detection" and SPRINT-CONTEXT-COMPACTOR): the same `compaction:` switch,
    # and the window MEASURED from the server (llama.cpp's /props n_ctx), never
    # a configured effective_limit that outlived a model swap. Without it a
    # spawned worker — this same CLI — had no tier-2 compaction and no #356
    # pre-flight, and sent a prompt over its 32k window (#704).
    detected_ctx_size: int | None = None
    if hasattr(provider, "detect_context_size"):
        try:
            detected_ctx_size = asyncio.run(provider.detect_context_size())
        except Exception:
            log.warning("could not read the server's context size", exc_info=True)
    compactor = None
    try:
        from prometheus.context.compactor import ContextCompactor

        compactor = ContextCompactor.from_config(
            config, provider=provider, model=model_name, telemetry=telemetry,
            detected_limit=detected_ctx_size,
        )
    except Exception as exc:
        log.warning("Context compactor not available: %s", exc)

    # DynamicToolLoader — deferred loading support
    from prometheus.context.dynamic_tools import DynamicToolLoader
    tool_loader = DynamicToolLoader(registry, config.get("tools", {}).get("deferred_loading"))

    # Sprint 10 / Phase 2: Model Router + Divergence Detector
    # Router now requires primary provider + adapter + model built beforehand.
    model_router = (
        None if pinned_route else create_model_router(config, provider, adapter, model_name)
    )
    # Phase 3: wire router back into adapter.retry so RetryEngine can escalate
    if adapter is not None and hasattr(adapter, "retry"):
        adapter.retry.router = model_router
    divergence_detector = create_divergence_detector(config)

    # Sprint 15 wiring fix: HookExecutor was built (Sprint 2) but never created
    hook_executor = None
    try:
        from prometheus.hooks.executor import HookExecutor, HookExecutionContext
        from prometheus.hooks.loader import load_hook_registry
        # H3: load YAML-defined hooks from the config `hooks:` section. Empty or
        # absent → empty registry (no behavior change).
        hook_registry = load_hook_registry(config.get("hooks", {}) or {})
        hook_executor = HookExecutor(
            registry=hook_registry,
            context=HookExecutionContext(
                cwd=Path.cwd(),
                provider=provider,
                default_model=model_name,
            ),
        )
    except Exception:
        log.warning("HookExecutor init failed — hooks disabled", exc_info=True)

    # Generate session ID (Phase 3.5: threaded into LoopContext below so the
    # router's per-session override lookup has a unique namespace per CLI run).
    import uuid
    session_id = f"cli-{uuid.uuid4().hex[:8]}"

    # PASSIVE RECALL (MEMORY-3 follow-up): the CLI chats against the same
    # ~/.prometheus/memory.db the daemon writes (WAL — cross-process readers
    # are safe), so interactive CLI turns recall stored facts like the
    # gateway surfaces do. Fail-open: no store, no recall, no crash.
    memory_recall = None
    try:
        from prometheus.config.paths import resolve_libraries, set_libraries
        from prometheus.memory.recall import MemoryRecall, RecallConfig, resolve_brain_extension
        from prometheus.memory.store import MemoryStore

        library_errors: list[str] = []
        set_libraries(resolve_libraries(config, errors=library_errors))
        for why in library_errors:
            log.error("Reference library not attached: %s", why)
        recall_cfg = RecallConfig.from_config(config)
        brain_ext = resolve_brain_extension(config, recall_cfg)
        if brain_ext is not None:
            from prometheus.tools.builtin.vault import set_brain_extension
            set_brain_extension(brain_ext)
        if recall_cfg.enabled:
            memory_recall = MemoryRecall(
                store=MemoryStore(),
                config=recall_cfg,
                brain_extension=brain_ext,
            )
    except Exception:
        log.warning("Memory recall unavailable for CLI session", exc_info=True)

    ctx_cfg = config.get("context", {})

    # Agent profile: the CLI has no /profile switching, so the holder stays on
    # profiles.default for the session — but it must still filter, or the CLI
    # advertises a different catalog than the daemon under the same config.
    profile_resolver = None
    try:
        from prometheus.config.profiles import ActiveProfileState, get_profile_store
        profile_resolver = ActiveProfileState(
            get_profile_store(), config.get("profiles", {}).get("default", "full"),
        ).get
    except Exception:
        log.warning("profile store unavailable — advertisement unfiltered", exc_info=True)

    context = LoopContext(
        # None on a pinned route (its model_cfg disables it, above).
        fallback=build_fallback_target(model_cfg, detected_model=model_name),
        provider=provider,
        model=model_name,
        system_prompt=system_prompt,
        max_tokens=4096,
        # Each request asks for its model's output cap; 4096 is the default for a model the caps do not know.
        output_caps=OutputCaps.from_config(config),
        tool_registry=registry,
        permission_checker=security_gate,
        # A worker asks its parent conversation (cli/worker_approval.py);
        # interactive chat on a terminal is given its own prompt below; with
        # nobody to ask, the gate's refusal stands.
        permission_prompt=_worker_permission_prompt(args),
        hook_executor=hook_executor,
        adapter=adapter,
        telemetry=telemetry,
        model_router=model_router,
        divergence_detector=divergence_detector,
        max_tool_iterations=resolve_max_tool_iterations(config.get("model", {})),
        max_tool_iterations_cloud=resolve_max_tool_iterations_cloud(config.get("model", {})),
        # #774: the ROUND cap, separate from the tool-call caps above.
        max_turns=resolve_max_turns(config.get("model", {})),
        tool_result_max=ctx_cfg.get("tool_result_max", 4000),
        tool_results_turn_budget=ctx_cfg.get("tool_results_turn_budget", 8000),
        microcompact_after_turns=ctx_cfg.get("microcompact_after_turns", 3),
        microcompact_on_cloud=ctx_cfg.get("microcompact_on_cloud", False),
        infrastructure_in_hosted_prompt=include_infrastructure_in_hosted_prompt(config),
        microcompact_keep_chars=ctx_cfg.get("microcompact_keep_chars", 200),
        microcompact_keep_chars_no_lcm=ctx_cfg.get("microcompact_keep_chars_no_lcm", 500),
        tool_loader=tool_loader,
        session_id=session_id,
        memory_recall=memory_recall,
        # The engine built above (create_lcm_engine) — the CLI ingests its
        # turns into it, and the microcompactor checks it; None if unavailable.
        lcm_engine=lcm_engine,
        compactor=compactor,
        profile_resolver=profile_resolver,
        boot_memory_prompt=memory_section(boot_memory_content),
        memory_prompt_builder=memory_section,
    )

    if args.worker and args.once:
        print("error: --worker reads its brief from stdin; it cannot be combined "
              "with --once", file=sys.stderr)
        sys.exit(2)

    worker_exit = 0
    once_exit = 0

    async def _async_main() -> None:
        nonlocal worker_exit, once_exit
        # FOUNDATION Part 3: node identity is minted at first run — the CLI
        # is a first run as much as the daemon is. Idempotent afterwards.
        # This runs BEFORE telemetry writes so a first CLI session's traces
        # carry the node they were produced on rather than NULL.
        from prometheus.config.node_identity import ensure_node_identity
        ensure_node_identity()

        # Sprint 12: MCP servers (must live in same async context as agent loop)
        mcp_runtime = None
        if config.get("mcp_servers"):
            mcp_runtime = await create_mcp_runtime(
                config, registry, tool_loader=tool_loader
            )

        # Wire GBNF grammar for llama.cpp constrained decoding
        model_cfg = config.get("model", {})
        if (
            model_cfg.get("grammar_enforcement", True)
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
                log.info("GBNF grammar enforcement enabled for tool calls")

        try:
            if args.worker:
                from prometheus.cli.worker import run_worker

                worker_exit = await run_worker(context, route=args.route)
            elif args.once:
                once_exit = await run_once(context, args.once)
            else:
                # Voice-mode plumbing: pull gateway.voice block from the
                # loaded config so CLI and Telegram share engine/model
                # settings, and respect --voice for sticky-on at start.
                from prometheus.cli.voice import get_voice_config
                voice_cfg = get_voice_config(config)
                if show_banner(
                    model=model_name,
                    backend=model_cfg.get("provider", "llama_cpp"),
                    quiet=args.quiet,
                ):
                    print()
                # Only here: a person at a real terminal counts as the owner
                # being present and is asked y/N. --once and --worker above,
                # and a chat whose input or output is piped, do not.
                from prometheus.cli.terminal_approval import with_owner_at_terminal

                if model_router is not None:
                    _watch_tool_calls_in_a_thread(
                        provider, model_name, model_cfg, config.get("adapter"), model_router)
                await run_interactive(
                    with_owner_at_terminal(context), lcm_engine, session_id,
                    voice_mode=bool(getattr(args, "voice", False)),
                    voice_config=voice_cfg,
                    config=config,
                )
        finally:
            if mcp_runtime:
                await mcp_runtime.close()

    asyncio.run(_async_main())

    # Cleanup
    if lcm_engine:
        lcm_engine.close()
    if args.worker:
        sys.exit(worker_exit)
    if args.once and once_exit:
        sys.exit(once_exit)


if __name__ == "__main__":
    main()
