"""Owner-controlled handoffs to confined outside coding agents (Track 2).

Security and architectural invariants:
1. **Per-project egress gate (default OFF):** nothing leaves the machine in a
   handoff unless the owner explicitly opted that project in. Projects marked
   restricted (or matching configured restricted project ids/paths) can NEVER
   enable external egress.
2. **Server-side brief compiler & preview-before-send:** briefs are compiled
   strictly from owner-selected structured sources (goal, acceptance criteria,
   optional ``PROMETHEUS.md``, explicit relative files inside ``cwd``, explicit
   wiki excerpts). Never raw chat logs, memory dumps, or secrets. The owner
   sees the compiled brief and confirms its exact ``brief_sha256`` before any
   outside agent is launched.
3. **Confined execution (F1):** outside agents launch ONLY through
   :class:`~prometheus.acp.client.driver.OutsideAgentDriver` (shell floors,
   read floor required, strict env allowlist, isolated process group).
4. **D22 separation:** handoff creation explicitly refuses ``item_id`` so the
   advisory mission dispatch contract stays strictly separate from manual
   owner handoffs.
5. **Pause Everything:** refuses new drafts/sends while paused and cancels
   active outside-agent drivers on Pause.
6. **Zero daemon boot import overhead:** all ``prometheus.acp.*`` imports are
   deferred until a handoff method is actually invoked.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from prometheus.engine import pause
from prometheus.security.log_redaction import AQ_KEY_SHAPE
from prometheus.security.secret_files import (
    SECRET_FILENAMES,
    SECRET_SUFFIXES,
    is_secret_filename,
    partition_secret_files_under_roots,
)

log = logging.getLogger(__name__)

_SECRET_FILENAMES = SECRET_FILENAMES
_SECRET_SUFFIXES = SECRET_SUFFIXES
_SECRET_VALUE_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"AIza[A-Za-z0-9_-]{20,}|" + AQ_KEY_SHAPE + r"|"
    r"PROMETHEUS_API_TOKEN\s*=\s*\S+)"
)
_MAX_BRIEF_FILE_BYTES = 128_000
_MAX_BRIEF_TOTAL_CHARS = 200_000


class HandoffError(RuntimeError):
    """Base error for handoff validation and lifecycle failures."""

    status_code: int = 400


class EgressForbidden(HandoffError):
    """External handoff egress is disabled or permanently forbidden for this project."""

    status_code: int = 403


class HandoffConflict(HandoffError):
    """Invalid handoff state transition (e.g. already sent, cancelled, or paused)."""

    status_code: int = 409


class HandoffNotFound(HandoffError):
    """Unknown handoff id."""

    status_code: int = 404


@dataclass(frozen=True)
class ProjectEgressState:
    project_id: str
    allow_external: bool
    restricted: bool
    folder: str | None = None
    reason: str = ""
    updated_at: float = 0.0


def _validate_handoff_folder(
    raw_folder: str | Path,
    security_cfg: dict[str, Any] | None,
    *,
    label: str = "project folder",
) -> Path:
    """Validate a handoff project/workspace folder via ``validate_workspace_path``
    plus the outside-agent forbidden-root floor (refusing ``/``, ``$HOME``,
    ``~/.prometheus``, ``~/.ssh``, ``~/.gnupg``, config/data dirs, and ``denied_paths``)."""
    from prometheus.config.paths import config_dir_path, data_dir_path
    from prometheus.context.workspace import validate_workspace_path

    raw_str = str(raw_folder) if raw_folder is not None else ""
    if not raw_str.strip() or "\x00" in raw_str:
        raise HandoffError(f"invalid {label}: a valid absolute directory path is required")
    try:
        resolved, why = validate_workspace_path(raw_str, security_cfg)
    except (OSError, ValueError) as exc:
        raise HandoffError(f"invalid {label}: {exc}") from exc
    if resolved is None:
        raise HandoffError(f"invalid {label}: {why}")
    home = Path.home().resolve()
    if resolved == home:
        raise HandoffError(f"invalid {label}: $HOME cannot be a handoff workspace")
    forbidden_roots = (
        (home / ".prometheus").resolve(),
        (home / ".ssh").resolve(),
        (home / ".gnupg").resolve(),
        (home / ".config" / "prometheus").resolve(),
        config_dir_path().expanduser().resolve(),
        data_dir_path().expanduser().resolve(),
    )
    for bad in forbidden_roots:
        if resolved == bad or resolved.is_relative_to(bad) or bad.is_relative_to(resolved):
            raise HandoffError(
                f"invalid {label}: workspace must not overlap sensitive/Prometheus root ({bad})"
            )
    return resolved


class EgressPolicy:
    """Per-project external egress policy (default OFF, folder-bound, restricted permanently blocked)."""

    def __init__(
        self,
        store_path: str | Path,
        *,
        restricted_projects: tuple[str, ...] = (),
        restricted_paths: tuple[str, ...] = (),
        security_config_provider: Callable[[], dict[str, Any] | None] | None = None,
        chat_project_folder_resolver: Callable[[str], str | Path | None] | None = None,
    ) -> None:
        self._path = Path(store_path)
        self._restricted_projects = frozenset(p.strip().lower() for p in restricted_projects if p.strip())
        self._restricted_paths: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in restricted_paths if p and str(p).strip()
        )
        self._security_config_provider = security_config_provider
        self._chat_project_folder_resolver = chat_project_folder_resolver
        self._thread_lock = threading.Lock()

    def _resolve_chat_project_folder(self, project_id: str) -> Path | None:
        if self._chat_project_folder_resolver is None:
            return None
        raw = self._chat_project_folder_resolver(project_id)
        if raw is None or not str(raw).strip():
            return None
        try:
            return Path(raw).expanduser().resolve()
        except OSError as exc:
            raise EgressForbidden(
                f"Chat Project {project_id!r} folder {raw!r} could not be resolved"
            ) from exc

    @property
    def restricted_paths(self) -> tuple[Path, ...]:
        return self._restricted_paths

    @contextmanager
    def _policy_lock(self) -> Iterator[None]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self._path.with_name(f".{self._path.name}.lock")
        with self._thread_lock:
            with lock_path.open("a+b") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _norm_project_id(project_id: str) -> str:
        return (project_id or "").strip().lower()

    def _load(self, *, fail_closed: bool = False) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("egress store root must be a JSON object")
            # Normalize keys case-insensitively and whitespace-insensitively; if
            # legacy case variants exist and ANY is restricted, restricted wins.
            normalized: dict[str, dict[str, Any]] = {}
            for k, v in raw.items():
                if not isinstance(k, str) or not isinstance(v, dict):
                    raise ValueError(f"invalid entry for key {k!r} in egress store")
                nk = self._norm_project_id(k)
                if not nk:
                    continue
                prev = normalized.get(nk)
                if prev is not None and prev.get("restricted") is True:
                    continue
                normalized[nk] = v
            return normalized
        except Exception as exc:
            log.warning("corrupt handoff egress store at %s; blocking external egress", self._path)
            if fail_closed:
                raise EgressForbidden(
                    f"corrupt handoff egress store at {self._path}; refusing to allow or modify egress"
                ) from exc
            return {}

    def _save(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
            except BaseException:
                raise
            os.replace(tmp, self._path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def is_restricted(self, project_id: str, cwd: str | Path | None = None) -> tuple[bool, str]:
        pid = self._norm_project_id(project_id)
        if pid and pid in self._restricted_projects:
            return True, f"project {project_id!r} is restricted and may never leave this machine"
        try:
            data = self._load(fail_closed=True)
        except EgressForbidden as exc:
            return True, str(exc)
        entry = data.get(pid)
        if isinstance(entry, dict) and entry.get("restricted") is True:
            return True, str(entry.get("reason") or f"project {project_id!r} is permanently restricted")
        if cwd is not None and self._restricted_paths:
            try:
                resolved = Path(cwd).expanduser().resolve()
                for root in self._restricted_paths:
                    if resolved == root or root in resolved.parents:
                        return True, f"workspace {resolved} is inside a restricted root and may never leave this machine"
                    if resolved in root.parents:
                        return True, f"workspace {resolved} encompasses a restricted root and may never leave this machine"
            except OSError:
                return True, "workspace path could not be resolved"
        return False, ""

    def get(self, project_id: str, *, cwd: str | Path | None = None) -> ProjectEgressState:
        restricted, reason = self.is_restricted(project_id, cwd)
        if restricted:
            return ProjectEgressState(
                project_id=project_id,
                allow_external=False,
                restricted=True,
                reason=reason,
            )
        pid = self._norm_project_id(project_id)
        try:
            entry = self._load(fail_closed=True).get(pid)
        except EgressForbidden as exc:
            return ProjectEgressState(
                project_id=project_id,
                allow_external=False,
                restricted=True,
                reason=str(exc),
            )
        if not isinstance(entry, dict):
            return ProjectEgressState(
                project_id=project_id,
                allow_external=False,
                restricted=False,
                reason="external handoff egress is off by default",
            )
        stored_folder = (
            str(entry["folder"])
            if isinstance(entry.get("folder"), str) and entry["folder"].strip()
            else None
        )
        return ProjectEgressState(
            project_id=project_id,
            allow_external=entry.get("allow_external") is True,
            restricted=False,
            folder=stored_folder,
            reason=str(entry.get("reason") or ""),
            updated_at=float(entry.get("updated_at") or 0.0),
        )

    def set_policy(
        self,
        project_id: str,
        *,
        allow_external: bool,
        folder: str | Path | None = None,
        restricted: bool = False,
        reason: str = "",
        security_config: dict[str, Any] | None = None,
    ) -> ProjectEgressState:
        pid = self._norm_project_id(project_id)
        if not pid:
            raise HandoffError("project_id is required")
        with self._policy_lock():
            # Fail closed on corrupt store BEFORE checking or writing anything.
            data = self._load(fail_closed=True)
            already_restricted, existing_reason = self.is_restricted(project_id)
            if already_restricted and allow_external:
                raise EgressForbidden(existing_reason)
            if restricted and allow_external:
                raise EgressForbidden("restricted projects may never enable external egress")

            cp_folder = self._resolve_chat_project_folder(project_id)
            resolved_folder: Path | None = None
            has_folder = folder is not None and str(folder).strip() != ""
            if has_folder:
                sec_cfg = (
                    security_config
                    if security_config is not None
                    else (
                        self._security_config_provider()
                        if self._security_config_provider is not None
                        else None
                    )
                )
                resolved_folder = _validate_handoff_folder(
                    folder,  # type: ignore[arg-type]
                    sec_cfg,
                    label="project folder",
                )
                if cp_folder is not None and resolved_folder != cp_folder:
                    raise HandoffError(
                        f"folder {resolved_folder} does not match Chat Project "
                        f"{project_id!r} folder {cp_folder}"
                    )
                if allow_external:
                    for root in self._restricted_paths:
                        if resolved_folder == root or root in resolved_folder.parents:
                            raise EgressForbidden(
                                f"workspace {resolved_folder} is inside a restricted root "
                                "and may never leave this machine"
                            )
            elif allow_external:
                raise HandoffError("folder is required to enable external handoff egress")

            raw_prev = data.get(pid)
            prev_entry: dict[str, Any] = raw_prev if isinstance(raw_prev, dict) else {}
            raw_prev_folder = prev_entry.get("folder")
            prev_folder = (
                str(raw_prev_folder)
                if isinstance(raw_prev_folder, str) and raw_prev_folder.strip()
                else None
            )
            stored_folder = str(resolved_folder) if resolved_folder is not None else prev_folder

            now = time.time()
            effective_restricted = already_restricted or restricted
            data[pid] = {
                "allow_external": False if effective_restricted else bool(allow_external),
                "restricted": effective_restricted,
                "folder": stored_folder,
                "reason": reason or existing_reason,
                "updated_at": now,
            }
            self._save(data)
        return self.get(project_id)

    def check_allowed(self, project_id: str, cwd: str | Path | None = None) -> None:
        state = self.get(project_id, cwd=cwd)
        if state.restricted:
            raise EgressForbidden(state.reason)
        if not state.allow_external:
            raise EgressForbidden(
                f"external handoff egress is OFF for project {project_id!r}; "
                "enable it explicitly on the project before sending to an outside agent"
            )
        if not state.folder:
            raise EgressForbidden(
                f"external handoff egress for project {project_id!r} has no bound folder; "
                "re-enable egress with an explicit folder"
            )
        if cwd is None or not str(cwd).strip() or "\x00" in str(cwd):
            raise EgressForbidden(
                f"handoff cwd is required to verify project {project_id!r} allowed folder {state.folder}"
            )
        raw_stored = Path(state.folder)
        if not raw_stored.is_absolute() or raw_stored.is_symlink():
            raise EgressForbidden(
                f"stored egress folder {state.folder!r} for project {project_id!r} "
                "is not a canonical absolute directory; re-enable egress with a valid folder"
            )
        sec_cfg = (
            self._security_config_provider()
            if self._security_config_provider is not None
            else None
        )
        try:
            allowed_folder = _validate_handoff_folder(
                state.folder,
                sec_cfg if isinstance(sec_cfg, dict) else None,
                label="stored egress folder",
            )
        except HandoffError as exc:
            raise EgressForbidden(str(exc)) from exc
        if str(allowed_folder) != state.folder:
            raise EgressForbidden(
                f"stored egress folder {state.folder!r} resolved to {allowed_folder} "
                f"(possible symlink swap) for project {project_id!r}; re-enable egress with a valid folder"
            )
        try:
            resolved_cwd = Path(cwd).expanduser().resolve()
        except (OSError, ValueError) as exc:
            raise EgressForbidden(f"workspace path could not be resolved: {exc}") from exc

        cp_folder = self._resolve_chat_project_folder(project_id)
        if cp_folder is not None and allowed_folder != cp_folder:
            raise EgressForbidden(
                f"stored egress folder {allowed_folder} does not match Chat Project "
                f"{project_id!r} folder {cp_folder}"
            )
        if resolved_cwd != allowed_folder and allowed_folder not in resolved_cwd.parents:
            raise EgressForbidden(
                f"handoff cwd {resolved_cwd} is outside allowed folder {allowed_folder} "
                f"for project {project_id!r}"
            )


@dataclass(frozen=True)
class CompiledBrief:
    text: str
    sha256: str
    char_count: int
    sources: list[dict[str, Any]]


def _read_bounded_bytes(path: Path, max_bytes: int) -> tuple[bytes, bool]:
    with path.open("rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        return data[:max_bytes], True
    return data, False


def _assert_safe_brief_file(
    cwd: Path,
    rel_path: str,
    *,
    security_config: dict[str, Any] | None = None,
) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        raise HandoffError("file path must be a non-empty relative path without NUL bytes")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise HandoffError(f"brief file path must stay relative inside cwd: {rel_path!r}")
    candidate = cwd / p
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise HandoffError(f"brief file does not exist: {rel_path!r}") from exc
    if resolved != cwd and cwd not in resolved.parents:
        raise HandoffError(f"brief file escapes workspace cwd via symlink: {rel_path!r}")
    if not resolved.is_file():
        raise HandoffError(f"brief path is not a regular file: {rel_path!r}")
    if is_secret_filename(resolved.name):
        raise HandoffError(f"refusing to include sensitive/credential file in handoff brief: {rel_path!r}")
    from prometheus.config.shipped_defaults import resolve_denied_paths
    from prometheus.permissions.checker import own_state_entries
    from prometheus.security.path_guard import denied_entry_matches, denying_entry

    resolved_str = str(resolved)
    raw_entries = resolve_denied_paths(security_config or {})
    for raw_entry in raw_entries:
        if denied_entry_matches(resolved_str, raw_entry):
            raise HandoffError(f"refusing to include protected path in handoff brief: {rel_path!r}")
    expanded_entries = [
        *own_state_entries(),
        str(Path("~/.ssh").expanduser()),
        str(Path("~/.gnupg").expanduser()),
        *(str(Path(raw_entry).expanduser()) for raw_entry in raw_entries),
    ]
    denied = denying_entry(resolved, expanded_entries)
    if denied is not None:
        raise HandoffError(f"refusing to include protected path in handoff brief: {rel_path!r}")
    return resolved


def compile_brief(
    cwd: str | Path,
    *,
    goal: str,
    acceptance_criteria: list[str] | None = None,
    include_prometheus_md: bool = True,
    files: list[str] | None = None,
    wiki_excerpts: list[dict[str, str]] | None = None,
    security_config: dict[str, Any] | None = None,
) -> CompiledBrief:
    """Compile a structured handoff brief server-side from explicit sources only."""
    if not isinstance(goal, str) or not goal.strip():
        raise HandoffError("brief goal is required")
    if _SECRET_VALUE_RE.search(goal):
        raise HandoffError("brief goal appears to contain a secret token; refusing")
    if acceptance_criteria is not None and not isinstance(acceptance_criteria, list):
        raise HandoffError("acceptance_criteria must be a list of strings")
    if files is not None and not isinstance(files, list):
        raise HandoffError("files must be a list of relative file paths")
    if wiki_excerpts is not None and not isinstance(wiki_excerpts, list):
        raise HandoffError("wiki_excerpts must be a list of objects")
    resolved_cwd = Path(cwd).expanduser().resolve()
    if not resolved_cwd.is_dir():
        raise HandoffError(f"handoff cwd does not exist or is not a directory: {cwd!r}")

    sections: list[str] = [f"# Handoff Goal\n\n{goal.strip()}"]
    sources: list[dict[str, Any]] = [{"kind": "goal", "chars": len(goal.strip())}]

    if acceptance_criteria:
        cleaned = [str(c).strip() for c in acceptance_criteria if str(c).strip()]
        for crit in cleaned:
            if _SECRET_VALUE_RE.search(crit):
                raise HandoffError("acceptance criterion appears to contain a secret token; refusing")
        if cleaned:
            bullets = "\n".join(f"- {c}" for c in cleaned)
            sections.append(f"## Acceptance Criteria\n\n{bullets}")
            sources.append({"kind": "acceptance_criteria", "count": len(cleaned)})

    if include_prometheus_md:
        prom_md = resolved_cwd / "PROMETHEUS.md"
        if prom_md.is_file() and not prom_md.is_symlink():
            raw_bytes, _ = _read_bounded_bytes(prom_md, _MAX_BRIEF_FILE_BYTES)
            raw = raw_bytes.decode("utf-8", errors="replace")
            if _SECRET_VALUE_RE.search(raw):
                raise HandoffError("PROMETHEUS.md appears to contain a secret token; refusing to include")
            sections.append(f"## Repository Instructions (PROMETHEUS.md)\n\n{raw.strip()}")
            sources.append({"kind": "prometheus_md", "path": "PROMETHEUS.md", "chars": len(raw)})

    if files:
        file_blocks: list[str] = []
        for rel in files:
            fpath = _assert_safe_brief_file(resolved_cwd, rel, security_config=security_config)
            raw_bytes, truncated = _read_bounded_bytes(fpath, _MAX_BRIEF_FILE_BYTES)
            if b"\x00" in raw_bytes[:8192]:
                raise HandoffError(f"refusing to embed binary file in brief: {rel!r}")
            text = raw_bytes.decode("utf-8", errors="replace")
            if _SECRET_VALUE_RE.search(text):
                raise HandoffError(f"file {rel!r} appears to contain a secret token; refusing to include")
            header = f"### `{rel}`" + (" (truncated)" if truncated else "")
            file_blocks.append(f"{header}\n\n```\n{text}\n```")
            sources.append({"kind": "file", "path": rel, "chars": len(text), "truncated": truncated})
        if file_blocks:
            sections.append("## Selected Files\n\n" + "\n\n".join(file_blocks))

    if wiki_excerpts:
        excerpt_blocks: list[str] = []
        for item in wiki_excerpts:
            if not isinstance(item, dict):
                raise HandoffError("each wiki excerpt must be an object with title and excerpt")
            title = str(item.get("title") or "").strip()
            excerpt = str(item.get("excerpt") or "").strip()
            if not title or not excerpt:
                raise HandoffError("wiki excerpt requires non-empty title and excerpt")
            if _SECRET_VALUE_RE.search(title) or _SECRET_VALUE_RE.search(excerpt):
                raise HandoffError(f"wiki excerpt {title!r} appears to contain a secret token; refusing")
            excerpt_blocks.append(f"### {title}\n\n{excerpt}")
            sources.append({"kind": "wiki_excerpt", "title": title, "chars": len(excerpt)})
        if excerpt_blocks:
            sections.append("## Selected Wiki Excerpts\n\n" + "\n\n".join(excerpt_blocks))

    compiled = "\n\n---\n\n".join(sections) + "\n"
    if len(compiled) > _MAX_BRIEF_TOTAL_CHARS:
        raise HandoffError(
            f"compiled brief exceeds maximum size ({len(compiled)} > {_MAX_BRIEF_TOTAL_CHARS} chars)"
        )
    digest = hashlib.sha256(compiled.encode("utf-8")).hexdigest()
    return CompiledBrief(text=compiled, sha256=digest, char_count=len(compiled), sources=sources)


@dataclass
class HandoffRecord:
    id: str
    agent: str
    project_id: str
    cwd: str
    isolation: str
    status: str  # preview | running | completed | cancelled | failed
    brief_preview: str
    brief_sha256: str
    sources: list[dict[str, Any]]
    delegation_chain: list[str]
    created_at: float
    sent_at: float | None = None
    ended_at: float | None = None
    actor: str = ""
    session_id: str | None = None
    worktree_path: str | None = None
    wip_branch: str | None = None
    worktree_preserved: bool = False
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    hidden_files_count: int = 0
    hidden_files: list[str] = field(default_factory=list)
    hidden_files_truncated: bool = False
    tracked_secret_files_count: int = 0
    tracked_secret_files: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HandoffManager:
    """Manages owner-only handoffs to confined outside ACP agents."""

    def __init__(
        self,
        *,
        config_provider: Callable[[], dict[str, Any]],
        egress_policy: EgressPolicy,
        audit_path: str | Path | None = None,
        driver_factory: Callable[..., Any] | None = None,
        checkpoint_store: Any | None = None,
        gate: Any | None = None,
        approval_queue: Any | None = None,
        worktree_base_dir: str | Path | None = None,
    ) -> None:
        self._config_provider = config_provider
        self._egress = egress_policy
        self._audit_path = Path(audit_path) if audit_path else None
        self._driver_factory = driver_factory
        self._checkpoint_store = checkpoint_store
        self._gate = gate
        self._approval_queue = approval_queue
        self._worktree_base_dir = Path(worktree_base_dir) if worktree_base_dir else None
        self._handoffs: dict[str, HandoffRecord] = {}
        self._drivers: dict[str, Any] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._worktree_disposers: dict[str, Callable[[], Any]] = {}
        self._cancel_audited: set[str] = set()
        self._pause_unsub: Callable[[], None] | None = None

    @property
    def egress_policy(self) -> EgressPolicy:
        return self._egress

    def _sync_pause_hook(self) -> None:
        """Keep a Pause Everything callback registered ONLY while at least one
        handoff driver is live so idle managers never inflate Pause counts."""
        if self._drivers and self._pause_unsub is None:
            if hasattr(pause, "register_on_pause"):
                self._pause_unsub = pause.register_on_pause(self._on_pause)
        elif not self._drivers and self._pause_unsub is not None:
            self._pause_unsub()
            self._pause_unsub = None

    def close(self) -> None:
        if self._pause_unsub is not None:
            self._pause_unsub()
            self._pause_unsub = None

    async def _on_pause(self) -> None:
        for hid in list(self._handoffs):
            rec = self._handoffs.get(hid)
            if rec and rec.status in ("starting", "running"):
                rec.status = "cancelled"
                rec.ended_at = time.time()
                rec.error = "cancelled by Pause Everything"
        tasks = [t for t in list(self._tasks.values()) if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for drv in list(self._drivers.values()):
            close_fn = getattr(drv, "close", None)
            if callable(close_fn):
                try:
                    await close_fn()
                except Exception:
                    log.debug("outside agent driver close failed on pause", exc_info=True)
        for disposer in list(self._worktree_disposers.values()):
            try:
                await disposer()
            except Exception:
                log.debug("handoff worktree disposal failed on pause", exc_info=True)

    def _load_agents(self) -> dict[str, Any]:
        from prometheus.acp.client.registry import registry_from_config

        cfg = self._config_provider() or {}
        return registry_from_config(cfg)

    def list_agents(self) -> list[dict[str, Any]]:
        """List configured ``acp.clients`` entries and binary readiness without launching them."""
        agents = self._load_agents()
        out: list[dict[str, Any]] = []
        for name, spec in sorted(agents.items()):
            cmd0 = spec.command[0] if spec.command else ""
            executable = shutil.which(cmd0) if cmd0 else None
            out.append({
                "name": name,
                "command": list(spec.command),
                "available": executable is not None,
                "executable": executable,
                "env_names": list(getattr(spec, "env", ())),
                "state_dirs": list(getattr(spec, "state_dirs", ())),
            })
        return out

    def list_handoffs(self) -> list[dict[str, Any]]:
        return [
            r.to_dict()
            for r in sorted(self._handoffs.values(), key=lambda x: x.created_at, reverse=True)
        ]

    def get_handoff(self, handoff_id: str) -> HandoffRecord:
        rec = self._handoffs.get(handoff_id)
        if rec is None:
            raise HandoffNotFound(f"unknown handoff: {handoff_id!r}")
        return rec

    def create_draft(self, body: dict[str, Any]) -> HandoffRecord:
        """Validate egress + agent + brief sources and return a preview draft (nothing sent)."""
        if "item_id" in body and body["item_id"] is not None:
            raise HandoffError(
                "item_id is not accepted on /api/handoffs (advisory mission dispatch uses its own route)"
            )
        if pause.current() is not None:
            raise HandoffConflict("daemon is paused; resume before creating a handoff")

        agent_name = str(body.get("agent") or "").strip()
        project_id = str(body.get("project_id") or "").strip()
        cwd = str(body.get("cwd") or "").strip()
        raw_isolation = body.get("isolation")
        if not agent_name:
            raise HandoffError("agent is required")
        if not project_id:
            raise HandoffError("project_id is required")
        if not cwd:
            raise HandoffError("cwd is required")

        # Validate workspace path through the shared workspace boundary validator
        # ("one function, every surface": refuses /, $HOME, ~/.ssh, denied_paths, non-dirs).
        cfg = self._config_provider() or {}
        security_cfg = cfg.get("security")
        resolved_cwd = _validate_handoff_folder(
            cwd,
            security_cfg if isinstance(security_cfg, dict) else None,
            label="handoff cwd",
        )

        has_git = (resolved_cwd / ".git").exists() or (resolved_cwd / ".git").is_symlink()
        if raw_isolation is None or str(raw_isolation).strip() == "":
            isolation = "worktree" if has_git else "workspace"
        else:
            isolation = str(raw_isolation).strip()
        if isolation not in ("worktree", "workspace"):
            raise HandoffError("isolation must be 'worktree' or 'workspace'")
        if isolation == "worktree":
            if not has_git:
                raise HandoffError("isolation='worktree' requires a git repository")
            from prometheus.security.git_hardened import (
                HardenedGitError,
                validate_confined_git_repo,
            )

            try:
                validate_confined_git_repo(resolved_cwd)
            except HardenedGitError as exc:
                raise HandoffError(f"invalid git repository for worktree handoff: {exc}") from exc

        # Check egress policy BEFORE compiling or preparing anything.
        self._egress.check_allowed(project_id, cwd=resolved_cwd)

        agents = self._load_agents()
        if agent_name not in agents:
            raise HandoffError(f"unknown outside agent {agent_name!r} (not in acp.clients)")

        brief_spec = body.get("brief")
        if not isinstance(brief_spec, dict):
            raise HandoffError("brief object is required")
        compiled = compile_brief(
            resolved_cwd,
            goal=str(brief_spec.get("goal") or ""),
            acceptance_criteria=brief_spec.get("acceptance_criteria"),
            include_prometheus_md=bool(brief_spec.get("include_prometheus_md", True)),
            files=brief_spec.get("files"),
            wiki_excerpts=brief_spec.get("wiki_excerpts"),
            security_config=security_cfg if isinstance(security_cfg, dict) else None,
        )

        hidden_files: list[str] = []
        tracked_secret_files: list[dict[str, str]] = []
        hidden_files_truncated = False
        if isolation == "workspace":
            part = partition_secret_files_under_roots((resolved_cwd,))
            hidden_files = sorted(
                p.relative_to(resolved_cwd).as_posix() for p in part.hidden_files
            )
            tracked_secret_files = [
                {
                    "path": rel,
                    "note": "already in git history, visible to the agent",
                }
                for rel in sorted(
                    p.relative_to(resolved_cwd).as_posix()
                    for p in part.tracked_secret_files
                )
            ]
            hidden_files_truncated = part.truncated

        hid = f"ho-{uuid.uuid4().hex[:10]}"
        rec = HandoffRecord(
            id=hid,
            agent=agent_name,
            project_id=project_id,
            cwd=str(resolved_cwd),
            isolation=isolation,
            status="preview",
            brief_preview=compiled.text,
            brief_sha256=compiled.sha256,
            sources=compiled.sources,
            delegation_chain=["owner", "prometheus", f"acp:{agent_name}"],
            created_at=time.time(),
            hidden_files_count=len(hidden_files),
            hidden_files=hidden_files,
            hidden_files_truncated=hidden_files_truncated,
            tracked_secret_files_count=len(tracked_secret_files),
            tracked_secret_files=tracked_secret_files,
        )
        self._handoffs[hid] = rec
        return rec

    def _record_audit(self, rec: HandoffRecord, event: str) -> None:
        if self._audit_path is None:
            return
        try:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "timestamp": time.time(),
                "event": event,
                "handoff_id": rec.id,
                "agent": rec.agent,
                "project_id": rec.project_id,
                "cwd": rec.cwd,
                "brief_sha256": rec.brief_sha256,
                "sources": rec.sources,
                "delegation_chain": rec.delegation_chain,
                "actor": rec.actor,
            }
            with self._audit_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except Exception:
            log.warning("failed to write handoff audit row for %s", rec.id, exc_info=True)

    async def confirm_and_send(
        self,
        handoff_id: str,
        *,
        brief_sha256: str,
        actor: str = "owner",
    ) -> HandoffRecord:
        """Confirm the owner-seen brief digest and launch the confined outside agent."""
        rec = self.get_handoff(handoff_id)
        if rec.status != "preview":
            raise HandoffConflict(f"handoff {handoff_id!r} is in state {rec.status!r}, not 'preview'")
        if not brief_sha256 or brief_sha256 != rec.brief_sha256:
            raise HandoffError(
                "brief_sha256 confirmation does not match the previewed brief; "
                "review the preview and pass its exact brief_sha256"
            )
        if pause.current() is not None:
            raise HandoffConflict("daemon is paused; resume before sending a handoff")

        # Re-verify workspace boundary and egress at send time (owner may have
        # revoked egress, changed security.denied_paths, or a path may have been swapped).
        cfg = self._config_provider() or {}
        sec_cfg = cfg.get("security")
        raw_rec_cwd = Path(rec.cwd)
        if raw_rec_cwd.is_symlink():
            raise HandoffError(f"handoff cwd {rec.cwd!r} became a symlink before send")
        re_resolved_cwd = _validate_handoff_folder(
            rec.cwd,
            sec_cfg if isinstance(sec_cfg, dict) else None,
            label="handoff cwd",
        )
        if str(re_resolved_cwd) != rec.cwd:
            raise HandoffError(
                f"handoff cwd {rec.cwd!r} resolved to {re_resolved_cwd} before send"
            )
        self._egress.check_allowed(rec.project_id, cwd=re_resolved_cwd)

        agents = self._load_agents()
        spec = agents.get(rec.agent)
        if spec is None:
            raise HandoffError(f"outside agent {rec.agent!r} is no longer configured")

        # Claim transition synchronously BEFORE the first await so concurrent /send
        # calls cannot race past the 'preview' check and launch duplicate drivers.
        rec.status = "starting"

        effective_cwd = rec.cwd
        wt_mgr: Any | None = None
        if rec.isolation == "worktree":
            from prometheus.coding.worktrees import WorktreeCapExceeded, WorktreeManager
            from prometheus.security.git_hardened import (
                HardenedGitError,
                validate_confined_git_repo,
            )

            try:
                source_repo = validate_confined_git_repo(rec.cwd)
            except HardenedGitError as exc:
                if rec.status == "starting":
                    rec.status = "preview"
                raise HandoffError(f"invalid git repository for worktree handoff: {exc}") from exc
            wt_base = (
                self._worktree_base_dir
                if self._worktree_base_dir is not None
                else source_repo.parent / ".prometheus-handoff-worktrees"
            )
            wt_mgr = WorktreeManager(source_repo, wt_base)
            try:
                wt_rec = await asyncio.to_thread(
                    wt_mgr.create,
                    kind="run",
                    owner_id=rec.id,
                    name=rec.id,
                    branch=f"handoff/{rec.id}",
                )
            except WorktreeCapExceeded as exc:
                if rec.status == "starting":
                    rec.status = "preview"
                raise HandoffConflict(str(exc)) from exc
            except Exception as exc:
                if rec.status == "starting":
                    rec.status = "preview"
                raise HandoffError(f"failed to create handoff worktree: {exc}") from exc
            effective_cwd = wt_rec.path
            rec.worktree_path = effective_cwd

        # Re-check cancellation and Pause Everything after worktree creation.
        if rec.status != "starting" or pause.current() is not None:
            if wt_mgr is not None:
                try:
                    await asyncio.to_thread(wt_mgr.dispose, rec.id, disposition="run_end")
                except Exception:
                    log.debug("failed to clean up worktree after cancel/pause during start", exc_info=True)
            if rec.status == "starting":
                rec.status = "preview"
            raise HandoffConflict("handoff was cancelled or daemon was paused before launch")

        try:
            if self._driver_factory is not None:
                import inspect

                params = inspect.signature(self._driver_factory).parameters
                if "cwd" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    driver = self._driver_factory(spec, cwd=effective_cwd)
                else:
                    driver = self._driver_factory(spec)
            else:
                from prometheus.acp.client.driver import OutsideAgentDriver
                from prometheus.acp.client.registry import current_acp_private_paths

                merged_private_paths: tuple[str, ...] | None = None
                if self._egress.restricted_paths:
                    try:
                        base_private = current_acp_private_paths()
                    except ValueError as exc:
                        raise HandoffError(f"invalid acp.private_paths in config: {exc}") from exc
                    merged_private_paths = (
                        *base_private,
                        *(str(p) for p in self._egress.restricted_paths),
                    )
                driver = OutsideAgentDriver(
                    spec,
                    gate=self._gate,
                    approval_queue=self._approval_queue,
                    cwd=effective_cwd,
                    private_paths=merged_private_paths,
                )
        except Exception:
            if wt_mgr is not None:
                try:
                    await asyncio.to_thread(wt_mgr.dispose, rec.id, disposition="run_end")
                except Exception:
                    log.debug("failed to clean up worktree after driver init error", exc_info=True)
            if rec.status == "starting":
                rec.status = "preview"
            raise

        # Checkpoint before outside agent edits if CheckpointStore is wired.
        if self._checkpoint_store is not None:
            try:
                await asyncio.to_thread(
                    self._checkpoint_store.create,
                    f"handoff:{rec.id}",
                    effective_cwd,
                    label="handoff-start",
                )
            except Exception:
                log.debug("handoff start checkpoint skipped for %s", rec.id, exc_info=True)

        if rec.status != "starting" or pause.current() is not None:
            if wt_mgr is not None:
                try:
                    await asyncio.to_thread(wt_mgr.dispose, rec.id, disposition="run_end")
                except Exception:
                    log.debug("failed to clean up worktree after cancel/pause before launch", exc_info=True)
            if rec.status == "starting":
                rec.status = "preview"
            raise HandoffConflict("handoff was cancelled or daemon was paused before launch")

        rec.status = "running"
        rec.sent_at = time.time()
        rec.actor = actor
        self._drivers[rec.id] = driver
        self._sync_pause_hook()
        self._record_audit(rec, "handoff_sent")

        close_task: asyncio.Task[Any] | None = None
        worktree_disposed = False

        async def _close_driver(*, propagate_cancel: bool = False) -> None:
            nonlocal close_task
            if close_task is None:
                close_fn = getattr(driver, "close", None)
                if not callable(close_fn):
                    return
                close_task = asyncio.create_task(close_fn(), name=f"handoff-close-{rec.id}")
            # Never abandon driver.close() on cancellation: wait until the outside
            # agent's process group is completely stopped before any daemon-side git runs.
            was_cancelled = False
            while not close_task.done():
                try:
                    await asyncio.shield(close_task)
                except asyncio.CancelledError:
                    was_cancelled = True
                    continue
            try:
                close_task.result()
            except Exception:
                log.debug("outside agent driver close failed for %s", rec.id, exc_info=True)
            if was_cancelled and propagate_cancel:
                raise asyncio.CancelledError

        async def _dispose_worktree() -> None:
            nonlocal worktree_disposed
            if wt_mgr is None or worktree_disposed:
                return
            worktree_disposed = True
            # Always stop the outside agent's process group BEFORE any daemon-side
            # git operation runs inside its worktree.
            await _close_driver()
            try:
                removed, wip_branch = await asyncio.to_thread(
                    wt_mgr.dispose,
                    rec.id,
                    disposition="run_end",
                )
                rec.wip_branch = wip_branch
                rec.worktree_preserved = not removed
            except Exception:
                log.warning("handoff worktree disposal failed for %s", rec.id, exc_info=True)
                rec.worktree_preserved = True

        async def _run() -> None:
            try:
                sid = await driver.start(session_id=f"handoff:{rec.id}")
                rec.session_id = str(sid) if sid is not None else None
                if hasattr(driver, "prompt") and rec.session_id:
                    await driver.prompt(rec.brief_preview)
                # Stop the outside agent's process group BEFORE any post-run
                # checkpointing or daemon-side git inspection in its worktree.
                await _close_driver(propagate_cancel=True)
                if self._checkpoint_store is not None:
                    try:
                        await asyncio.to_thread(
                            self._checkpoint_store.create,
                            f"handoff:{rec.id}",
                            effective_cwd,
                            label="handoff-complete",
                        )
                    except Exception:
                        log.debug("handoff completion checkpoint skipped for %s", rec.id, exc_info=True)
                await _dispose_worktree()
                if rec.status == "running":
                    rec.status = "completed"
                    rec.ended_at = time.time()
                    self._record_audit(rec, "handoff_completed")
            except asyncio.CancelledError:
                await _close_driver()
                await _dispose_worktree()
                rec.status = "cancelled"
                rec.ended_at = time.time()
                if rec.id not in self._cancel_audited:
                    self._cancel_audited.add(rec.id)
                    self._record_audit(rec, "handoff_cancelled")
                raise
            except Exception as exc:
                await _close_driver()
                await _dispose_worktree()
                rec.status = "failed"
                rec.error = str(exc)
                rec.ended_at = time.time()
                self._record_audit(rec, "handoff_failed")
            finally:
                await _close_driver()
                await _dispose_worktree()
                self._drivers.pop(rec.id, None)
                self._tasks.pop(rec.id, None)
                self._worktree_disposers.pop(rec.id, None)
                self._sync_pause_hook()

        if wt_mgr is not None:
            self._worktree_disposers[rec.id] = _dispose_worktree
        self._tasks[rec.id] = asyncio.create_task(_run(), name=f"handoff-{rec.id}")
        return rec

    async def cancel(self, handoff_id: str) -> HandoffRecord:
        """Cancel a preview or running handoff and stop the outside agent's process group."""
        rec = self.get_handoff(handoff_id)
        if rec.status in ("completed", "cancelled", "failed"):
            return rec
        rec.status = "cancelled"
        rec.ended_at = time.time()
        task = self._tasks.pop(handoff_id, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        driver = self._drivers.pop(handoff_id, None)
        self._sync_pause_hook()
        if driver is not None:
            try:
                await driver.close()
            except Exception:
                log.debug("driver close failed during cancel for %s", handoff_id, exc_info=True)
        disposer = self._worktree_disposers.pop(handoff_id, None)
        if disposer is not None:
            try:
                await disposer()
            except Exception:
                log.debug("worktree disposal failed during cancel for %s", handoff_id, exc_info=True)
        if handoff_id not in self._cancel_audited:
            self._cancel_audited.add(handoff_id)
            self._record_audit(rec, "handoff_cancelled")
        return rec
