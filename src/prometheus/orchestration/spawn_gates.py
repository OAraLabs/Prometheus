"""Pre-spawn middlewares: CapabilityTierGateMiddleware and SpawnDeduplicatorMiddleware.

1. ``CapabilityTierGateMiddleware`` defaults subagent spawns to a fast,
   read-only exploration tier (``read_only_explore`` with ``[read_file, grep, glob]``)
   unless an explicit, valid :class:`WriteIntentContract` is supplied.
2. ``SpawnDeduplicatorMiddleware`` hashes and token-compares spawn requests per
   parent session within a 15-minute TTL (configurable), deduplicating exact
   and near-duplicate spawns unless ``force_respawn=True`` is set.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from prometheus.orchestration.config import (
    CapabilityTierGateConfig,
    SpawnDeduplicatorConfig,
)
from prometheus.orchestration.types import (
    SpawnDecision,
    SpawnRequest,
    WriteIntentContract,
)

_MUTATING_TOOLS = frozenset({
    "edit_file",
    "file_edit",
    "edit",
    "write_file",
    "file_write",
    "write",
    "bash",
    "notebook_edit",
})
_MUTATING_AGENT_TYPES = frozenset({"worker", "general-purpose"})
_TOKEN_RE = re.compile(r"[a-z0-9_./-]+")


def _normalize_brief(text: str) -> str:
    return " ".join((text or "").lower().split())


def _token_set(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class CapabilityTierGateMiddleware:
    """Default subagents to read_only_explore unless WriteIntentContract is provided."""

    def __init__(self, config: CapabilityTierGateConfig | None = None) -> None:
        self._config = config or CapabilityTierGateConfig()

    @property
    def config(self) -> CapabilityTierGateConfig:
        return self._config

    def evaluate(self, request: SpawnRequest, decision: SpawnDecision) -> SpawnDecision:
        """Apply capability tier gating to *decision* based on *request*."""
        if not self._config.enabled:
            decision.effective_agent_type = request.agent_type
            decision.effective_tools = request.tools_subset
            decision.effective_model = request.model
            decision.effective_max_turns = request.max_turns
            return decision

        contract = request.write_intent
        if contract is None and isinstance(request.metadata.get("write_intent"), (dict, WriteIntentContract)):
            contract = WriteIntentContract.from_raw(request.metadata.get("write_intent"))

        wants_mutation = self._requests_mutation(request)

        if contract is not None and contract.is_valid():
            decision.allowed = True
            decision.tier = "mutating_worker"
            decision.fast_tier_eligible = False
            decision.effective_agent_type = request.agent_type
            decision.effective_tools = (
                list(request.tools_subset) if request.tools_subset is not None else None
            )
            decision.effective_model = request.model
            decision.effective_max_turns = request.max_turns
            decision.metadata["write_intent_verified"] = True
            decision.metadata["target_files"] = list(contract.target_files)
            decision.metadata["verification_cmd"] = contract.verification_cmd
            decision.metadata["done_criteria"] = contract.done_criteria
            return decision

        # Missing or invalid contract when requesting mutation.
        if wants_mutation and not self._config.downgrade_on_missing_contract:
            missing = contract.missing_fields() if contract is not None else [
                "target_files",
                "verification_cmd",
                "done_criteria",
            ]
            decision.allowed = False
            decision.tier = "blocked_missing_write_intent"
            decision.fast_tier_eligible = False
            decision.reason = (
                "Mutating subagent spawn requires a valid WriteIntentContract "
                f"(missing: {', '.join(missing)})."
            )
            decision.metadata["missing_contract_fields"] = missing
            return decision

        # Default / downgraded tier: read_only_explore.
        decision.allowed = True
        decision.tier = self._config.default_tier
        decision.fast_tier_eligible = True
        decision.effective_agent_type = (
            request.agent_type
            if request.agent_type in ("explorer", "planner")
            else "explorer"
        )
        decision.effective_tools = list(self._config.read_only_tools)
        decision.effective_max_turns = (
            min(request.max_turns, self._config.read_only_max_turns)
            if request.max_turns is not None
            else self._config.read_only_max_turns
        )
        if request.model is None and self._config.fast_tier_model:
            decision.effective_model = self._config.fast_tier_model
        else:
            decision.effective_model = request.model
        if wants_mutation:
            decision.metadata["downgraded_from"] = request.agent_type
            decision.metadata["downgrade_reason"] = (
                "No valid WriteIntentContract supplied; defaulted to read_only_explore."
            )
        return decision

    @staticmethod
    def _requests_mutation(request: SpawnRequest) -> bool:
        if request.agent_type in _MUTATING_AGENT_TYPES:
            return True
        if request.tools_subset:
            lower = {t.strip().lower() for t in request.tools_subset}
            if lower & _MUTATING_TOOLS:
                return True
        return False


@dataclass
class _SpawnEntry:
    fingerprint: str
    task_id: str
    parent_session_id: str
    agent_type: str
    target_files: tuple[str, ...]
    tokens: frozenset[str]
    created_at: float
    completed: bool = False
    cached_result: Any | None = None


class SpawnDeduplicatorMiddleware:
    """Deduplicate exact and near-duplicate spawns within a per-session TTL."""

    def __init__(
        self,
        config: SpawnDeduplicatorConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or SpawnDeduplicatorConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, list[_SpawnEntry]] = {}

    @property
    def config(self) -> SpawnDeduplicatorConfig:
        return self._config

    @staticmethod
    def compute_fingerprint(request: SpawnRequest) -> str:
        files = sorted(
            set(request.target_files)
            | (set(request.write_intent.target_files) if request.write_intent else set())
        )
        canonical = "|".join([
            request.parent_session_id or "__default__",
            request.agent_type.strip().lower(),
            ",".join(files),
            _normalize_brief(request.task),
        ])
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def evaluate(
        self,
        request: SpawnRequest,
        decision: SpawnDecision,
        *,
        candidate_task_id: str,
    ) -> SpawnDecision:
        """Check for duplicate/near-duplicate spawns and register fresh ones."""
        if not self._config.enabled:
            return decision

        now = self._clock()
        sess = request.parent_session_id or "__default__"
        fp = self.compute_fingerprint(request)
        tokens = _token_set(request.task)
        target_files = tuple(
            sorted(
                set(request.target_files)
                | (set(request.write_intent.target_files) if request.write_intent else set())
            )
        )

        with self._lock:
            self._prune_locked(sess, now)
            entries = self._entries.setdefault(sess, [])

            if not request.force_respawn:
                match = self._find_match_locked(entries, fp, request.agent_type, target_files, tokens)
                if match is not None:
                    decision.deduplicated = True
                    decision.allowed = False
                    decision.existing_task_id = match.task_id
                    decision.cached_result = match.cached_result
                    decision.reason = (
                        f"Deduplicated spawn matching existing task '{match.task_id}' "
                        f"within {int(self._config.ttl_sec)}s TTL "
                        "(pass force_respawn=True to override)."
                    )
                    decision.metadata["dedup_fingerprint"] = match.fingerprint
                    decision.metadata["dedup_completed"] = match.completed
                    return decision

            entries.append(
                _SpawnEntry(
                    fingerprint=fp,
                    task_id=candidate_task_id,
                    parent_session_id=sess,
                    agent_type=request.agent_type.strip().lower(),
                    target_files=target_files,
                    tokens=tokens,
                    created_at=now,
                )
            )
            decision.metadata["spawn_fingerprint"] = fp
        return decision

    def record_result(
        self,
        parent_session_id: str,
        task_id: str,
        result: Any,
        *,
        success: bool = True,
    ) -> None:
        """Store completed result for future dedup hits, or evict failed spawns."""
        sess = parent_session_id or "__default__"
        with self._lock:
            entries = self._entries.get(sess, [])
            for idx, entry in enumerate(entries):
                if entry.task_id == task_id:
                    if success or self._config.cache_failures:
                        entry.completed = True
                        entry.cached_result = result
                    else:
                        entries.pop(idx)
                    return

    def discard(self, parent_session_id: str, task_id: str) -> None:
        """Remove a registered entry that never actually spawned (e.g. blocked downstream)."""
        sess = parent_session_id or "__default__"
        with self._lock:
            entries = self._entries.get(sess)
            if not entries:
                return
            self._entries[sess] = [e for e in entries if e.task_id != task_id]

    def clear_session(self, parent_session_id: str) -> None:
        with self._lock:
            self._entries.pop(parent_session_id or "__default__", None)

    def _prune_locked(self, session_id: str, now: float) -> None:
        entries = self._entries.get(session_id)
        if not entries:
            return
        ttl = self._config.ttl_sec
        self._entries[session_id] = [e for e in entries if (now - e.created_at) < ttl]

    def _find_match_locked(
        self,
        entries: list[_SpawnEntry],
        fingerprint: str,
        agent_type: str,
        target_files: tuple[str, ...],
        tokens: frozenset[str],
    ) -> _SpawnEntry | None:
        norm_type = agent_type.strip().lower()
        for entry in reversed(entries):
            if entry.fingerprint == fingerprint:
                return entry
        threshold = self._config.jaccard_threshold
        for entry in reversed(entries):
            if entry.agent_type != norm_type:
                continue
            if entry.target_files != target_files:
                continue
            if _jaccard(entry.tokens, tokens) >= threshold:
                return entry
        return None
