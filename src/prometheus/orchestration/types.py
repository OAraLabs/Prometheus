"""Shared types and contracts for Prometheus multi-agent orchestration middleware."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class WriteIntentContract:
    """Explicit write-intent contract required to unlock mutating worker capabilities."""

    target_files: tuple[str, ...]
    verification_cmd: str
    done_criteria: str

    def __post_init__(self) -> None:
        cleaned_files = tuple(
            str(p).strip() for p in self.target_files if str(p).strip()
        )
        object.__setattr__(self, "target_files", cleaned_files)
        object.__setattr__(self, "verification_cmd", str(self.verification_cmd).strip())
        object.__setattr__(self, "done_criteria", str(self.done_criteria).strip())

    def is_valid(self) -> bool:
        """Return True iff every contract field is non-empty."""
        return bool(
            self.target_files
            and self.verification_cmd
            and self.done_criteria
        )

    def missing_fields(self) -> list[str]:
        """Return names of any missing/empty contract fields."""
        missing: list[str] = []
        if not self.target_files:
            missing.append("target_files")
        if not self.verification_cmd:
            missing.append("verification_cmd")
        if not self.done_criteria:
            missing.append("done_criteria")
        return missing

    @classmethod
    def from_raw(cls, raw: Any) -> WriteIntentContract | None:
        """Parse a WriteIntentContract from an instance or mapping; None if absent."""
        if raw is None:
            return None
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            return None
        raw_files = raw.get("target_files")
        if isinstance(raw_files, str):
            files: tuple[str, ...] = (raw_files,)
        elif isinstance(raw_files, (list, tuple, set)):
            files = tuple(str(x) for x in raw_files)
        else:
            files = ()
        return cls(
            target_files=files,
            verification_cmd=str(raw.get("verification_cmd") or ""),
            done_criteria=str(raw.get("done_criteria") or ""),
        )


@dataclass
class SpawnRequest:
    """Normalized pre-spawn payload passed through the pre_spawn middleware chain."""

    parent_session_id: str
    task: str
    agent_type: str = "general-purpose"
    tools_subset: list[str] | None = None
    model: str | None = None
    system_prompt: str | None = None
    max_turns: int | None = None
    write_intent: WriteIntentContract | None = None
    force_respawn: bool = False
    target_files: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SpawnDecision:
    """Outcome of running the pre_spawn middleware chain."""

    allowed: bool = True
    deduplicated: bool = False
    existing_task_id: str | None = None
    cached_result: Any | None = None
    tier: str = "read_only_explore"
    fast_tier_eligible: bool = True
    effective_agent_type: str = "explorer"
    effective_tools: list[str] | None = None
    effective_model: str | None = None
    effective_max_turns: int | None = None
    effective_prompt: str | None = None
    reason: str = ""
    shared_context_manifest: dict[str, Any] | None = None
    resource_lease: ResourceLease | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallEvent:
    """Context passed into pre_tool_call middleware checks."""

    session_id: str
    tool_name: str
    tool_input: dict[str, Any]
    cwd: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolGateDecision:
    """Decision returned by pre_tool_call middleware."""

    allowed: bool = True
    reason: str = ""
    hint: str = ""
    code: str = ""
    short_circuit_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolOutcomeEvent:
    """Context passed into post_tool_call middleware."""

    session_id: str
    tool_name: str
    tool_input: dict[str, Any]
    output: str
    is_error: bool
    error_type: str = ""
    cwd: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PostToolAction:
    """Action returned by post_tool_call middleware."""

    halt: bool = False
    status: str = "ok"
    reason: str = ""
    diagnostic: dict[str, Any] = field(default_factory=dict)
    injected_note: str = ""


@dataclass(frozen=True)
class HandoffEnvelope:
    """Bounded structured summary returned to the coordinator after a subagent completes."""

    status: str
    files_changed: tuple[str, ...]
    test_result: str
    key_findings: tuple[str, ...]
    artifact_path: str | None
    inline_text: str
    spilled: bool = False
    raw_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "files_changed": list(self.files_changed),
            "test_result": self.test_result,
            "key_findings": list(self.key_findings),
            "artifact_path": self.artifact_path,
        }


@dataclass
class TaskLease:
    """Lifecycle lease tracked by TaskWatchdogMiddleware."""

    task_id: str
    parent_session_id: str
    pid: int | None = None
    worker_id: str = ""
    idle_timeout_sec: float = 180.0
    hard_timeout_sec: float = 900.0
    is_daemon: bool = False
    started_at: float = 0.0
    last_activity_at: float = 0.0
    stall_warned: bool = False
    status: str = "running"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StallWarning:
    """Structured warning emitted when a background worker exceeds idle timeout."""

    task_id: str
    parent_session_id: str
    worker_id: str
    pid: int | None
    idle_seconds: float
    idle_timeout_sec: float
    code: str = "STALL_WARNING"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "task_id": self.task_id,
            "parent_session_id": self.parent_session_id,
            "worker_id": self.worker_id,
            "pid": self.pid,
            "idle_seconds": round(self.idle_seconds, 2),
            "idle_timeout_sec": self.idle_timeout_sec,
        }


@dataclass(frozen=True)
class TaskReapResult:
    """Result recorded when TaskWatchdogMiddleware auto-reaps a lease."""

    task_id: str
    parent_session_id: str
    worker_id: str
    pid: int | None
    reason: str
    reaped: bool
    detail: str = ""


@dataclass(frozen=True)
class ResourceLease:
    """Isolated ephemeral port range and advisory resource locks owned by a worker."""

    worker_id: str
    parent_session_id: str
    worker_slot: int
    port_base: int
    port_stride: int
    locks: tuple[str, ...] = ()
    worktree_path: str | None = None

    @property
    def port_end(self) -> int:
        return self.port_base + self.port_stride - 1

    @property
    def env(self) -> dict[str, str]:
        return {
            "PROM_PORT_BASE": str(self.port_base),
            "PROM_PORT_END": str(self.port_end),
            "PROM_WORKER_SLOT": str(self.worker_slot),
        }


@dataclass(frozen=True)
class SharedReadSlice:
    """Cached line slice of a file verified by its git blob SHA-1."""

    repo_rel_path: str
    git_blob_sha: str
    start_line: int
    end_line: int
    content: str
    total_lines: int
    symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskCompletionNotification:
    """Single task completion event queued into ReactiveNotificationRouter."""

    task_id: str
    parent_session_id: str
    status: str
    summary: str = ""
    artifact_path: str | None = None
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchCompletionEvent:
    """Coalesced batch of one or more task completion notifications."""

    parent_session_id: str
    events: tuple[TaskCompletionNotification, ...]
    summary_table: str
    window_ms: int
    coalesced: bool


@dataclass(frozen=True)
class ExitGateDecision:
    """Result of checking whether a coordinator session may cleanly exit."""

    allowed: bool
    running_task_ids: tuple[str, ...] = ()
    prompt: str = ""
