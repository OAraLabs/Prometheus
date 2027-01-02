"""HandoffEnvelopeCompactor — fail-open spill for subagent reports over tool_result_max.

Design rules:
- Acts ONLY when ``estimate_tokens(raw_output) > max_inline_tokens`` (default
  4,000 tokens, matching ``context.tool_result_max``). Shorter reports pass
  through completely unchanged.
- Plain verbatim head + tail excerpt followed by the saved file's absolute path
  (no JSON wrapper, no regex extraction).
- Writes to a private temp directory outside the user's git working tree
  (``<tmp>/prometheus-handoffs-<uid>/``, mode ``0o700``, owner-checked,
  no symlinks), so ``git status`` stays clean and the parent can open the
  absolute path from any folder via ``read_file``.
- Fail-open: any ``OSError`` (full disk, permissions) or refused path (symlink,
  ownership mismatch) logs a warning and returns the normal report untouched.
- Cleans up old ``.md`` handoff files automatically by age and retained count.
"""

from __future__ import annotations

import logging
import os
import re
import stat
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from prometheus.context.token_estimation import estimate_tokens
from prometheus.orchestration.config import DEFAULT_MAX_INLINE_TOKENS, HandoffCompactorConfig
from prometheus.orchestration.types import HandoffEnvelope

log = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _sanitize_task_id(task_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", (task_id or "task").strip()).strip("._")
    return cleaned[:96] or "task"


def _default_spill_dir() -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"prometheus-handoffs-{uid}"


def _prepare_spill_dir(target: Path) -> Path:
    """Create or verify *target* is a real directory owned by the current user (0o700, no symlink)."""
    if target.is_symlink():
        raise ValueError(f"refusing symlink at handoff spill dir: {target}")
    if not target.exists():
        target.mkdir(parents=True, mode=0o700, exist_ok=True)
    st = os.lstat(target)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"handoff spill path is not a real directory: {target}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ValueError(f"handoff spill dir owned by another user: {target}")
    if hasattr(os, "chmod") and (stat.S_IMODE(st.st_mode) & 0o077) != 0:
        os.chmod(target, 0o700)
        st = os.lstat(target)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"handoff spill path changed during chmod: {target}")
        if (stat.S_IMODE(st.st_mode) & 0o077) != 0:
            raise ValueError(f"handoff spill dir retains permissive mode: {target}")
    return target.resolve()


def _atomic_write_text(dest: Path, content: str) -> None:
    if dest.is_symlink():
        raise ValueError(f"refusing symlink at handoff target: {dest}")
    fd, tmp_name = tempfile.mkstemp(prefix=".handoff-", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            if hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), 0o600)
            fh.write(content)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class HandoffEnvelopeCompactor:
    """Spill oversized subagent reports (> tool_result_max) with fail-open semantics."""

    def __init__(
        self,
        config: HandoffCompactorConfig | None = None,
        *,
        spill_dir: Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config or HandoffCompactorConfig()
        self._spill_dir_override = spill_dir
        self._clock = clock

    @property
    def config(self) -> HandoffCompactorConfig:
        return self._config

    def resolve_spill_dir(self) -> Path:
        if self._spill_dir_override is not None:
            return self._spill_dir_override
        if self._config.spill_dir:
            return Path(self._config.spill_dir).expanduser()
        return _default_spill_dir()

    def cleanup_old_files(self, *, keep: Path | None = None) -> int:
        """Delete expired or excess ``.md`` files in the handoff spill directory."""
        try:
            spill_dir = _prepare_spill_dir(self.resolve_spill_dir())
        except (OSError, ValueError, RuntimeError):
            return 0
        return self._cleanup_dir(spill_dir, keep=keep)

    def _cleanup_dir(self, spill_dir: Path, *, keep: Path | None = None) -> int:
        now = self._clock()
        max_age = self._config.max_file_age_sec
        max_keep = self._config.max_retained_files
        keep_name = keep.name if keep is not None and keep.parent == spill_dir else None

        entries: list[tuple[bool, float, Path]] = []
        removed = 0
        try:
            children = list(spill_dir.iterdir())
        except OSError:
            return 0

        for p in children:
            if p.suffix != ".md":
                continue
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            is_kept = keep_name is not None and p.name == keep_name
            mtime = st.st_mtime
            if not is_kept and (now - mtime) > max_age:
                try:
                    p.unlink()
                    removed += 1
                except OSError:
                    pass
            else:
                entries.append((is_kept, mtime, p))

        if len(entries) > max_keep:
            entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, old_path in entries[max_keep:]:
                try:
                    old_path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def compact(
        self,
        *,
        task_id: str,
        raw_output: str,
        max_inline_tokens: int | None = None,
    ) -> HandoffEnvelope:
        """Spill *raw_output* only when it exceeds the token threshold; fail open on any error."""
        raw_text = raw_output or ""
        raw_chars = len(raw_text)
        raw_tokens = estimate_tokens(raw_text)
        if self._config.max_inline_tokens is not None:
            token_limit = self._config.max_inline_tokens
        elif isinstance(max_inline_tokens, int) and max_inline_tokens > 0:
            token_limit = max_inline_tokens
        else:
            token_limit = DEFAULT_MAX_INLINE_TOKENS

        if not self._config.enabled or raw_tokens <= token_limit:
            return HandoffEnvelope(
                inline_text=raw_text,
                artifact_path=None,
                spilled=False,
                raw_chars=raw_chars,
                raw_tokens=raw_tokens,
            )

        try:
            spill_dir = _prepare_spill_dir(self.resolve_spill_dir())
            safe_id = _sanitize_task_id(task_id)
            spill_file = spill_dir / f"{safe_id}.md"
            _atomic_write_text(spill_file, raw_text)
            self._cleanup_dir(spill_dir, keep=spill_file)
            abs_path = str(spill_file.resolve())
        except (OSError, ValueError, RuntimeError) as exc:
            # Fail open: return the normal report untouched rather than failing the subagent.
            log.warning("HandoffEnvelopeCompactor spill failed (failing open): %s", exc)
            return HandoffEnvelope(
                inline_text=raw_text,
                artifact_path=None,
                spilled=False,
                raw_chars=raw_chars,
                raw_tokens=raw_tokens,
            )

        head_n = self._config.head_chars
        tail_n = self._config.tail_chars
        if head_n + tail_n >= raw_chars:
            inline = f"{raw_text}\n\nFull report: {abs_path}"
        else:
            omitted = raw_chars - head_n - tail_n
            head = raw_text[:head_n]
            tail = raw_text[-tail_n:]
            inline = (
                f"{head}\n\n"
                f"[... {omitted} chars omitted — full report saved to {abs_path} ...]\n\n"
                f"{tail}\n\n"
                f"Full report: {abs_path} (use read_file with offset/limit on this path for omitted sections)."
            )

        return HandoffEnvelope(
            inline_text=inline,
            artifact_path=abs_path,
            spilled=True,
            raw_chars=raw_chars,
            raw_tokens=raw_tokens,
        )
