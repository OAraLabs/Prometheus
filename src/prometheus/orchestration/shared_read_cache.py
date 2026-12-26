"""SharedReadCacheMiddleware — per-session git-blob-SHA read cache & spawn manifest.

Eliminates redundant file re-reads across coordinator -> subagent and parallel
sibling workers:
- Keyed by ``(repo_rel_path, git_blob_sha)`` where ``git_blob_sha`` is the real
  Git blob SHA-1 (``sha1(b"blob <len>\\0<bytes>")``) computed in-process without
  spawning a subprocess.
- Builds a compact ``shared_context_manifest`` at ``pre_spawn`` listing already
  read files, blob SHAs, line counts, and extracted symbol outlines (plus
  bounded excerpts for files explicitly named in the spawn brief).
- Serves cached line slices on ``pre_tool_call`` for read tools after verifying
  the on-disk ``git_blob_sha`` still matches; automatically invalidates stale
  entries when a file changes on disk or is mutated.
- Exposes :meth:`export_cartridge_manifest` to compose cleanly with KV
  Cartridges in future sprints.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus.orchestration.config import SharedReadCacheConfig
from prometheus.orchestration.types import (
    SharedReadSlice,
    ToolCallEvent,
    ToolGateDecision,
    ToolOutcomeEvent,
)

READ_TOOLS = frozenset({"read_file", "file_read", "read", "view_file"})
MUTATING_TOOLS = frozenset({"edit_file", "file_edit", "edit", "write_file", "file_write", "write"})

_SYMBOL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("),
    re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"),
    re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"),
    re.compile(r"^(#{1,3}\s+.{1,80})$"),
)


def compute_git_blob_sha(data: bytes) -> str:
    """Compute the standard Git blob SHA-1 for *data* in pure Python."""
    header = f"blob {len(data)}\0".encode("ascii")
    h = hashlib.sha1()
    h.update(header)
    h.update(data)
    return h.hexdigest()


def extract_symbol_outline(text: str, *, max_symbols: int = 30) -> tuple[str, ...]:
    """Extract a compact list of top-level symbol/heading names with line numbers."""
    symbols: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for pat in _SYMBOL_PATTERNS:
            m = pat.match(line)
            if m:
                label = m.group(1).strip()
                symbols.append(f"L{lineno}:{label}")
                break
        if len(symbols) >= max_symbols:
            break
    return tuple(symbols)


def _extract_path(tool_input: dict[str, Any]) -> str | None:
    for key in ("path", "file_path", "filepath", "target_path", "filename"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_line_range(tool_input: dict[str, Any]) -> tuple[int | None, int | None]:
    start = tool_input.get("start_line") or tool_input.get("offset")
    end = tool_input.get("end_line")
    limit = tool_input.get("limit")
    s_int = int(start) if isinstance(start, int) and not isinstance(start, bool) and start >= 1 else None
    e_int = int(end) if isinstance(end, int) and not isinstance(end, bool) and end >= 1 else None
    if s_int is not None and e_int is None and isinstance(limit, int) and limit > 0:
        e_int = s_int + limit - 1
    return s_int, e_int


@dataclass
class _CachedFile:
    repo_rel_path: str
    abs_path: str
    git_blob_sha: str
    text: str
    lines: tuple[str, ...]
    byte_len: int
    symbols: tuple[str, ...]


class SharedReadCacheMiddleware:
    """Per-session git-blob-SHA read cache and spawn context manifest builder."""

    def __init__(
        self,
        config: SharedReadCacheConfig | None = None,
        *,
        workspace_root: Path | None = None,
    ) -> None:
        self._config = config or SharedReadCacheConfig()
        self._workspace_root = workspace_root
        self._lock = threading.Lock()
        # session_id -> OrderedDict[(repo_rel_path, git_blob_sha), _CachedFile]
        self._cache: dict[str, OrderedDict[tuple[str, str], _CachedFile]] = {}
        # session_id -> dict[repo_rel_path, latest_blob_sha]
        self._latest_sha: dict[str, dict[str, str]] = {}
        # counters for observability & testing
        self._hits: dict[str, int] = {}
        self._misses: dict[str, int] = {}

    @property
    def config(self) -> SharedReadCacheConfig:
        return self._config

    def stats(self, session_id: str) -> dict[str, int]:
        key = session_id or "__default__"
        with self._lock:
            return {
                "hits": self._hits.get(key, 0),
                "misses": self._misses.get(key, 0),
                "entries": len(self._cache.get(key, ())),
            }

    def clear_session(self, session_id: str) -> None:
        key = session_id or "__default__"
        with self._lock:
            self._cache.pop(key, None)
            self._latest_sha.pop(key, None)
            self._hits.pop(key, None)
            self._misses.pop(key, None)

    def _resolve_paths(self, raw_path: str, cwd: str = "") -> tuple[Path, str]:
        p = Path(raw_path).expanduser()
        base = Path(cwd) if cwd else (self._workspace_root or Path.cwd())
        if not p.is_absolute():
            p = base / p
        abs_p = Path(os.path.normpath(str(p)))
        root = self._workspace_root or base
        try:
            rel = str(abs_p.resolve().relative_to(root.resolve()))
        except (ValueError, OSError):
            rel = str(abs_p)
        return abs_p, rel.replace("\\", "/")

    def put_file(
        self,
        session_id: str,
        raw_path: str,
        *,
        cwd: str = "",
        content: str | None = None,
    ) -> SharedReadSlice | None:
        """Index a file snapshot in *session_id*'s cache using its real git blob SHA."""
        if not self._config.enabled:
            return None
        abs_p, rel = self._resolve_paths(raw_path, cwd)
        if content is None:
            if not abs_p.is_file():
                return None
            raw_bytes = abs_p.read_bytes()
            text = raw_bytes.decode("utf-8", errors="replace")
        else:
            raw_bytes = content.encode("utf-8")
            text = content

        blob_sha = compute_git_blob_sha(raw_bytes)
        lines = tuple(text.splitlines())
        symbols = extract_symbol_outline(text)
        entry = _CachedFile(
            repo_rel_path=rel,
            abs_path=str(abs_p),
            git_blob_sha=blob_sha,
            text=text,
            lines=lines,
            byte_len=len(raw_bytes),
            symbols=symbols,
        )
        sess = session_id or "__default__"
        with self._lock:
            bucket = self._cache.setdefault(sess, OrderedDict())
            cache_key = (rel, blob_sha)
            bucket[cache_key] = entry
            bucket.move_to_end(cache_key)
            while len(bucket) > self._config.max_entries_per_session:
                bucket.popitem(last=False)
            self._latest_sha.setdefault(sess, {})[rel] = blob_sha

        return SharedReadSlice(
            repo_rel_path=rel,
            git_blob_sha=blob_sha,
            start_line=1,
            end_line=len(lines),
            content=text[: self._config.max_slice_chars],
            total_lines=len(lines),
            symbols=symbols,
        )

    def get_slice(
        self,
        session_id: str,
        raw_path: str,
        *,
        cwd: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> SharedReadSlice | None:
        """Return a fresh cached slice iff the on-disk git_blob_sha still matches."""
        if not self._config.enabled:
            return None
        abs_p, rel = self._resolve_paths(raw_path, cwd)
        if not abs_p.is_file():
            return None
        current_sha = compute_git_blob_sha(abs_p.read_bytes())
        sess = session_id or "__default__"
        with self._lock:
            bucket = self._cache.get(sess)
            entry = bucket.get((rel, current_sha)) if bucket is not None else None
            if bucket is None or entry is None:
                self._misses[sess] = self._misses.get(sess, 0) + 1
                return None
            bucket.move_to_end((rel, current_sha))
            self._hits[sess] = self._hits.get(sess, 0) + 1

        total = len(entry.lines)
        s = max(1, start_line or 1)
        e = min(total, end_line or total)
        sliced_lines = entry.lines[s - 1 : e] if total > 0 else ()
        content = "\n".join(sliced_lines)[: self._config.max_slice_chars]
        return SharedReadSlice(
            repo_rel_path=rel,
            git_blob_sha=current_sha,
            start_line=s,
            end_line=e,
            content=content,
            total_lines=total,
            symbols=entry.symbols,
        )

    def invalidate_path(self, session_id: str, raw_path: str, *, cwd: str = "") -> None:
        """Invalidate cached entries for *raw_path* in *session_id*."""
        _, rel = self._resolve_paths(raw_path, cwd)
        sess = session_id or "__default__"
        with self._lock:
            bucket = self._cache.get(sess)
            if bucket:
                for key in [k for k in bucket if k[0] == rel]:
                    bucket.pop(key, None)
            latest = self._latest_sha.get(sess)
            if latest:
                latest.pop(rel, None)

    def pre_tool_call(self, event: ToolCallEvent) -> ToolGateDecision:
        """Serve cached read slices on read_file when blob SHA is fresh."""
        if not self._config.enabled:
            return ToolGateDecision(allowed=True)
        if event.tool_name.strip().lower() not in READ_TOOLS:
            return ToolGateDecision(allowed=True)
        raw_path = _extract_path(event.tool_input)
        if not raw_path:
            return ToolGateDecision(allowed=True)
        start_line, end_line = _extract_line_range(event.tool_input)
        cached = self.get_slice(
            event.session_id,
            raw_path,
            cwd=event.cwd,
            start_line=start_line,
            end_line=end_line,
        )
        if cached is None:
            return ToolGateDecision(allowed=True)
        header = (
            f"[shared-read-cache hit path={cached.repo_rel_path} "
            f"blob={cached.git_blob_sha[:12]} lines={cached.start_line}-{cached.end_line}/{cached.total_lines}]"
        )
        return ToolGateDecision(
            allowed=True,
            code="SHARED_READ_CACHE_HIT",
            short_circuit_output=f"{header}\n{cached.content}",
            metadata={
                "cache_hit": True,
                "repo_rel_path": cached.repo_rel_path,
                "git_blob_sha": cached.git_blob_sha,
            },
        )

    def post_tool_call(self, event: ToolOutcomeEvent) -> None:
        """Populate cache after successful reads and invalidate on mutations."""
        if not self._config.enabled or event.is_error:
            return
        tool_lower = event.tool_name.strip().lower()
        raw_path = _extract_path(event.tool_input)
        if not raw_path:
            return
        if tool_lower in READ_TOOLS:
            self.put_file(event.session_id, raw_path, cwd=event.cwd)
        elif tool_lower in MUTATING_TOOLS:
            self.invalidate_path(event.session_id, raw_path, cwd=event.cwd)

    def build_spawn_manifest(
        self,
        session_id: str,
        *,
        named_files: tuple[str, ...] = (),
        excerpt_chars: int = 1200,
    ) -> dict[str, Any] | None:
        """Build a compact shared_context_manifest to attach to subagent spawns."""
        if not self._config.enabled:
            return None
        sess = session_id or "__default__"
        with self._lock:
            bucket = self._cache.get(sess)
            if not bucket:
                return None
            latest = self._latest_sha.get(sess, {})
            files: list[dict[str, Any]] = []
            named_norm = {f.strip().replace("\\", "/") for f in named_files if f.strip()}
            for rel, sha in list(latest.items())[: self._config.max_manifest_files]:
                entry = bucket.get((rel, sha))
                if entry is None:
                    continue
                item: dict[str, Any] = {
                    "path": entry.repo_rel_path,
                    "git_blob_sha": entry.git_blob_sha,
                    "lines": len(entry.lines),
                    "symbols": list(entry.symbols[:15]),
                }
                if entry.repo_rel_path in named_norm or any(
                    entry.repo_rel_path.endswith(n) for n in named_norm
                ):
                    item["excerpt"] = entry.text[:excerpt_chars]
                files.append(item)
        if not files:
            return None
        return {
            "session_id": sess,
            "files": files,
            "file_count": len(files),
        }

    def export_cartridge_manifest(self, session_id: str) -> dict[str, Any]:
        """Export an ordered KV-Cartridge-ready manifest keyed by (repo_rel_path, git_blob_sha)."""
        sess = session_id or "__default__"
        with self._lock:
            bucket = self._cache.get(sess)
            latest = self._latest_sha.get(sess)
            entries: list[dict[str, Any]] = []
            if bucket is not None and latest is not None:
                for rel in sorted(latest):
                    sha = latest[rel]
                    entry = bucket.get((rel, sha))
                    if entry is None:
                        continue
                    entries.append(
                        {
                            "repo_rel_path": entry.repo_rel_path,
                            "git_blob_sha": entry.git_blob_sha,
                            "byte_len": entry.byte_len,
                            "line_count": len(entry.lines),
                            "symbols": list(entry.symbols),
                        }
                    )
        return {
            "schema_version": 1,
            "session_id": sess,
            "entries": entries,
        }
