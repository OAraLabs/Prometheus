# Source: Novel code for Prometheus Sprint 8, inspired by OpenHarness agent_tool.py
# and analysis-2 s04_subagent pattern.

"""SubagentSpawner — spawn isolated AgentLoop instances as subagents."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.coordinator.agent_definitions import get_agent_definition, get_all_agent_definitions
from prometheus.engine.agent_loop import AgentLoop, RunResult
from prometheus.providers.base import ModelProvider
from prometheus.tools.base import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubagentResult:
    """Result returned from a subagent execution."""

    agent_id: str
    agent_type: str
    text: str
    turns: int = 0
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SubagentSpawner:
    """Spawn isolated subagent instances using Prometheus's AgentLoop.

    Each subagent gets:
    - A fresh messages list (isolated context)
    - An optional tool subset (from parent registry)
    - Its own AgentLoop instance
    Results are returned without polluting the parent's conversation.
    """

    def __init__(
        self,
        provider: ModelProvider,
        *,
        parent_tool_registry: ToolRegistry | None = None,
        model: str = "qwen3.5-32b",
        max_tokens: int = 4096,
        cwd: Path | None = None,
        adapter: Any | None = None,
        telemetry: Any | None = None,
        permission_checker: Any | None = None,
        orchestration_pipeline: Any | None = None,
    ) -> None:
        self._provider = provider
        self._parent_registry = parent_tool_registry
        self._model = model
        self._max_tokens = max_tokens
        self._cwd = cwd or Path.cwd()
        self._adapter = adapter
        self._telemetry = telemetry
        # The gate each subagent's loop runs under. None keeps the old behaviour (no gate at all); see
        # attach_subagent_spawner for why the daemon always passes one.
        self._permission_checker = permission_checker
        self._orchestration_pipeline = orchestration_pipeline
        self._active: dict[str, asyncio.Task] = {}

    def _build_tool_registry(self, tool_names: list[str] | None) -> ToolRegistry | None:
        """Build a subset registry from the parent, or return the full parent.

        Cut to the spawning run's profile as well: a subagent's loop resolves no profile of its own, so its
        registry is the only place the parent's limits can hold. Without this a session whose profile left
        out bash and write_file could spawn a ``worker`` and get both.
        """
        from prometheus.config.profiles import current_run_profile, profile_permits

        if self._parent_registry is None:
            return None
        profile = current_run_profile()
        if tool_names is None:
            if profile is None:
                return self._parent_registry
            tool_names = [t.name for t in self._parent_registry.list_tools()]

        subset = ToolRegistry()
        unresolved: list[str] = []
        withheld = [name for name in tool_names if not profile_permits(profile, name)]
        if withheld:
            logger.info(
                "Subagent tools withheld by profile %r: %s",
                profile.name if profile is not None else None, ", ".join(withheld),
            )
            tool_names = [name for name in tool_names if name not in withheld]
        for name in tool_names:
            tool = self._parent_registry.get(name)
            if tool is not None:
                subset.register(tool)
            else:
                unresolved.append(name)
        if unresolved:
            # Lookup is exact (the convention in tests/test_tool_name_convention.py), so a miscased or misspelt
            # name resolves to nothing. Silently dropping it is how every built-in subagent ended up with no
            # tools at all (#790): say so, once per spawn.
            logger.warning(
                "Subagent tool list names tools the parent registry does not have, so they are dropped: %s",
                ", ".join(unresolved),
            )
        return subset

    async def spawn(
        self,
        task: str,
        *,
        agent_type: str = "general-purpose",
        tools_subset: list[str] | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        parent_session_id: str | None = None,
        write_intent: Any = None,
        force_respawn: bool = False,
        resource_locks: tuple[str, ...] = (),
    ) -> SubagentResult:
        """Spawn a subagent, run to completion, return result.

        Args:
            task: The user message / task prompt for the subagent.
            agent_type: Name of a registered AgentDefinition.
            tools_subset: Tool names to make available (None = all parent tools).
            model: Override model for this subagent.
            system_prompt: Override system prompt (otherwise uses agent definition).
            max_turns: Override max turns.
            parent_session_id: The conversation that spawned it, if any. Names
                the telemetry rows only (see below); None when there is none,
                or when that turn is ephemeral.
        """
        agent_id = f"sub_{uuid.uuid4().hex[:8]}"
        # Bot child-run confinement (WP-X.48 / B-2, B-3, B-4): a subagent
        # spawned from a bot run MUST stay that bot's run — carrying
        # ``bot:<id>:sub-<agent_id>`` as its session_id, inheriting the exact
        # BotMemoryScope, per-bot grant identity (RUN_BOT_ID), and additive
        # extra_critical rules. A malformed bot run fails closed.
        from prometheus.engine.tool_context import (
            RUN_EXTRA_CRITICAL,
            active_bot_id,
            active_bot_memory_scope,
            bot_run_context,
            is_bot_run_context,
        )
        from prometheus.memory.session_kind import (
            bot_id_from_session,
            bot_session_id,
            is_bot_session,
        )

        parent_is_bot = is_bot_session(parent_session_id)
        parent_bot_id = bot_id_from_session(parent_session_id)
        in_bot_run = is_bot_run_context() or parent_is_bot
        child_bot_id: str | None = None
        child_bot_session_id: str | None = None
        child_bot_scope = None
        child_bot_extra_critical = None
        if in_bot_run:
            ambient_bot_id = active_bot_id()
            if parent_is_bot and parent_bot_id is None:
                logger.warning("Refusing subagent spawn from malformed parent bot session %r", parent_session_id)
                return SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text="",
                    turns=0,
                    success=False,
                    error="Refused: malformed bot parent_session_id cannot spawn subagents (fail-closed).",
                )
            if ambient_bot_id is not None and parent_bot_id is not None and ambient_bot_id != parent_bot_id:
                logger.warning(
                    "Refusing subagent spawn with mismatched bot identity (ambient=%r, parent=%r)",
                    ambient_bot_id,
                    parent_bot_id,
                )
                return SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text="",
                    turns=0,
                    success=False,
                    error="Refused: mismatched bot identity between run context and parent_session_id (fail-closed).",
                )
            child_bot_id = ambient_bot_id or parent_bot_id
            if child_bot_id is None:
                logger.warning("Refusing subagent spawn from malformed bot run context")
                return SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text="",
                    turns=0,
                    success=False,
                    error="Refused: malformed bot run cannot spawn subagents (fail-closed).",
                )
            child_bot_session_id = bot_session_id(child_bot_id, f"sub-{agent_id}")
            child_bot_scope = active_bot_memory_scope()
            if child_bot_scope is not None and child_bot_scope.safe_workspace_root() is None:
                logger.warning("Refusing subagent spawn for bot %r with unsafe workspace", child_bot_id)
                return SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text="",
                    turns=0,
                    success=False,
                    error="Refused: bot workspace failed safety validation for subagent spawn (fail-closed).",
                )
            child_bot_extra_critical = RUN_EXTRA_CRITICAL.get()

        # The id this subagent's telemetry rows are filed under (WP-X.21 T4):
        # its OWN, derived from the parent's — never the parent's itself, or
        # the golden-trace exporter would pair the subagent's calls with the
        # parent's conversation. RECORD-ONLY for non-bot runs: the loop runs
        # with no session of its own, as before, so its permission origin stays
        # 'system'. Bot subagents carry ``bot:<id>:sub-<agent_id>`` as both
        # session_id and record_session_id (which also resolves to 'system'
        # origin and keeps all bot isolation guards active).
        record_session_id = child_bot_session_id or f"subagent:{parent_session_id or 'none'}:{agent_id}"

        # Optional pre_spawn orchestration middleware (dedup, capability tier gate,
        # shared context manifest, resource leases). Off when pipeline is None/disabled.
        _orch = self._orchestration_pipeline
        _orch_decision = None
        _spawn_parent_key = parent_session_id or "default"
        if _orch is not None and getattr(_orch, "enabled", False):
            from prometheus.orchestration.types import (
                SpawnRequest as _OrchSpawnRequest,
                WriteIntentContract as _OrchWriteIntent,
            )

            _parsed_intent = _OrchWriteIntent.from_raw(write_intent)
            _orch_req = _OrchSpawnRequest(
                parent_session_id=_spawn_parent_key,
                task=task,
                agent_type=agent_type,
                tools_subset=list(tools_subset) if tools_subset is not None else None,
                model=model,
                system_prompt=system_prompt,
                max_turns=max_turns,
                write_intent=_parsed_intent,
                force_respawn=force_respawn,
                target_files=_parsed_intent.target_files if _parsed_intent else (),
                metadata={"resource_locks": resource_locks},
            )
            _orch_decision = _orch.pre_spawn(_orch_req, candidate_task_id=agent_id)
            if _orch_decision.deduplicated:
                cached = _orch_decision.cached_result
                if isinstance(cached, SubagentResult):
                    return SubagentResult(
                        agent_id=cached.agent_id,
                        agent_type=cached.agent_type,
                        text=cached.text,
                        turns=cached.turns,
                        success=cached.success,
                        error=cached.error,
                        metadata={**dict(cached.metadata), "deduplicated": True},
                    )
                return SubagentResult(
                    agent_id=_orch_decision.existing_task_id or agent_id,
                    agent_type=agent_type,
                    text=_orch_decision.reason,
                    turns=0,
                    success=True,
                    metadata={
                        "deduplicated": True,
                        "existing_task_id": _orch_decision.existing_task_id,
                    },
                )
            if not _orch_decision.allowed:
                return SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text="",
                    turns=0,
                    success=False,
                    error=_orch_decision.reason or "Subagent spawn blocked by orchestration middleware.",
                    metadata=dict(_orch_decision.metadata),
                )
            agent_type = _orch_decision.effective_agent_type
            if _orch_decision.effective_tools is not None:
                tools_subset = list(_orch_decision.effective_tools)
            if _orch_decision.effective_model is not None:
                model = _orch_decision.effective_model
            if _orch_decision.effective_max_turns is not None:
                max_turns = _orch_decision.effective_max_turns

        defn = get_agent_definition(agent_type)

        # A subagent only ever gets tools something NAMED. An agent type with no definition and no explicit tool
        # list used to fall through to the parent's WHOLE registry (``tools_subset`` None), and so did a
        # definition that listed no tools (``defn.tools or None``): two silent ways to hand a model every tool
        # the daemon has (#790). The first is refused with the valid types named, so the model can correct
        # itself; the second is now simply no tools.
        if defn is None and tools_subset is None:
            known = ", ".join(sorted(get_all_agent_definitions()))
            logger.warning("Refusing to spawn a subagent of unlisted type %r (known types: %s)", agent_type, known)
            return SubagentResult(
                agent_id=agent_id,
                agent_type=agent_type,
                text="",
                turns=0,
                success=False,
                error=f"unknown agent type {agent_type!r}; known types: {known}",
            )

        effective_prompt = system_prompt
        effective_tools = tools_subset
        effective_max_turns = max_turns or 50

        if defn is not None:
            effective_prompt = effective_prompt or defn.system_prompt
            effective_tools = effective_tools if tools_subset is not None else list(defn.tools)
            effective_max_turns = max_turns or defn.max_turns
        else:
            effective_prompt = effective_prompt or "You are a helpful assistant."

        registry = self._build_tool_registry(effective_tools)
        # A held run (a voice device, a device held to a custom profile), or one whose profile limits its tools,
        # holds its subagents to that profile too. The registry cut above keeps the tools; this keeps the profile
        # itself, which the subagent's loop would otherwise reset to none: the spawn refusal (no worker process for a
        # limited run) and the other held-run checks read the profile, not the tool list.
        from prometheus.config.profiles import current_run_profile, profile_restricts

        parent_profile = current_run_profile()
        held_profile = (parent_profile if getattr(parent_profile, "held", False) or profile_restricts(parent_profile)
                        else None)

        # Delegation chain (blackboard protocol §10, off by default): when the
        # spawning run carries an acting identity, the subagent records itself
        # as acting_agent and the parent as delegated_by; None when off.
        from prometheus.engine.tool_context import RUN_ACTING

        parent_acting = RUN_ACTING.get()
        child_acting = f"subagent:{agent_id}" if parent_acting is not None else None

        child_cwd = (
            child_bot_scope.safe_workspace_root()
            if in_bot_run and child_bot_scope is not None
            else None
        ) or self._cwd

        loop = AgentLoop(
            provider=self._provider,
            model=model or self._model,
            max_tokens=self._max_tokens,
            max_turns=effective_max_turns,
            tool_registry=registry,
            adapter=self._adapter,
            telemetry=self._telemetry,
            cwd=child_cwd,
            permission_checker=self._permission_checker,
            acting_agent=child_acting,
            delegated_by=parent_acting,
            orchestration_pipeline=self._orchestration_pipeline,
        )

        logger.info(
            "Spawning subagent %s (type=%s, tools=%s)",
            agent_id,
            agent_type,
            effective_tools,
        )

        if _orch is not None and getattr(_orch, "enabled", False):
            _orch.task_watchdog.register(
                agent_id,
                parent_session_id=_spawn_parent_key,
                worker_id=agent_id,
            )
            if getattr(_orch, "notification_router", None) is not None:
                _orch.notification_router.register_task(
                    agent_id,
                    parent_session_id=_spawn_parent_key,
                )

        try:
            if in_bot_run and child_bot_id is not None:
                with bot_run_context(
                    child_bot_id,
                    extra_critical=child_bot_extra_critical,
                    memory_scope=child_bot_scope,
                ):
                    result: RunResult = await loop.run_async(
                        system_prompt=effective_prompt,
                        user_message=task,
                        session_id=child_bot_session_id,
                        record_session_id=record_session_id,
                        record_summary={"parent_session": parent_session_id},
                        held_profile=held_profile,
                    )
                sub_res = SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text=result.text,
                    turns=result.turns,
                    success=True,
                    metadata={
                        "bot_id": child_bot_id,
                        "session_id": child_bot_session_id,
                    },
                )
            else:
                result = await loop.run_async(
                    system_prompt=effective_prompt,
                    user_message=task,
                    record_session_id=record_session_id,
                    record_summary={"parent_session": parent_session_id},
                    held_profile=held_profile,
                )
                sub_res = SubagentResult(
                    agent_id=agent_id,
                    agent_type=agent_type,
                    text=result.text,
                    turns=result.turns,
                    success=True,
                )
            if _orch is not None and getattr(_orch, "enabled", False):
                envelope = _orch.post_subagent_complete(
                    parent_session_id=_spawn_parent_key,
                    task_id=agent_id,
                    raw_output=sub_res.text,
                    status="completed",
                    workspace_root=child_cwd,
                )
                extra_meta = {
                    **dict(sub_res.metadata),
                    "handoff_envelope": envelope.to_dict(),
                    "handoff_spilled": envelope.spilled,
                }
                if _orch_decision is not None:
                    extra_meta["tier"] = _orch_decision.tier
                    if _orch_decision.shared_context_manifest is not None:
                        extra_meta["shared_context_manifest"] = _orch_decision.shared_context_manifest
                sub_res = SubagentResult(
                    agent_id=sub_res.agent_id,
                    agent_type=sub_res.agent_type,
                    text=envelope.inline_text,
                    turns=sub_res.turns,
                    success=True,
                    metadata=extra_meta,
                )
                _orch.spawn_deduplicator.record_result(
                    _spawn_parent_key, agent_id, sub_res, success=True
                )
            return sub_res
        except Exception as exc:
            logger.error("Subagent %s failed: %s", agent_id, exc)
            if _orch is not None and getattr(_orch, "enabled", False):
                _orch.post_subagent_complete(
                    parent_session_id=_spawn_parent_key,
                    task_id=agent_id,
                    raw_output=str(exc),
                    status="failed",
                    workspace_root=child_cwd,
                )
            return SubagentResult(
                agent_id=agent_id,
                agent_type=agent_type,
                text="",
                turns=0,
                success=False,
                error=str(exc),
            )

    async def spawn_parallel(
        self,
        tasks: list[dict[str, Any]],
    ) -> list[SubagentResult]:
        """Spawn multiple subagents in parallel.

        Each dict in tasks should have 'task' (str) and optionally
        'agent_type', 'tools_subset', 'model', 'system_prompt', 'max_turns'.
        """
        coros = [self.spawn(**t) for t in tasks]
        return list(await asyncio.gather(*coros))


def attach_subagent_spawner(agent_loop: AgentLoop) -> SubagentSpawner:
    """Give ``agent_loop``'s tools a spawner, so the ``agent`` tool can run (#761).

    ``AgentTool`` reads ``context.metadata["subagent_spawner"]``. The loop builds that metadata for every
    tool call from its ``tool_metadata``, so the spawner is attached there once the loop exists, the way
    ``run_daemon()`` attaches the printing-press registry. Nothing set the key before, so the tool was
    offered to the model and always answered "SubagentSpawner not configured".

    Everything the spawner needs is read from the loop it serves, so a subagent uses the same provider,
    model, tools, adapter and telemetry as the turn that spawned it.

    The spawner is also handed the loop's ``permission_checker``. This is a safety property, not a
    convenience: a loop with no checker skips the permission block altogether, so a subagent built without
    one would run every tool it is given (an unknown ``subagent_type`` gets the parent's whole registry)
    with no gate, no approvals, no denied paths and no audit rows. A subagent's loop has no session of
    its own, so the gate sees it as the stricter ``system`` origin.

    Not covered here: a subagent gets no hooks, and it carries no spawner of its own, so a subagent
    cannot spawn another (``agent`` inside one answers "not configured").
    """
    spawner = SubagentSpawner(
        provider=agent_loop._provider,
        parent_tool_registry=agent_loop._tool_registry,
        model=agent_loop._model,
        max_tokens=agent_loop._max_tokens,
        cwd=agent_loop._cwd,
        adapter=agent_loop._adapter,
        telemetry=agent_loop._telemetry,
        permission_checker=agent_loop._permission_checker,
        orchestration_pipeline=getattr(agent_loop, "_orchestration_pipeline", None),
    )
    if agent_loop._tool_metadata is None:
        agent_loop._tool_metadata = {}
    agent_loop._tool_metadata["subagent_spawner"] = spawner
    return spawner
