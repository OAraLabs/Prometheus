"""Owner-only declarative Bot CRUD with strict folder confinement and atomic 0600 writes.

Every write passes through the exact same :func:`parse_bot_manifest` validation as load:
- ``internet-facing`` bots cannot use ``memory: read_main``.
- ``extra_critical`` is additive-only (never relaxes critical rules).
- Interactive-only model plans are refused (B-5).
- ``workspace`` must resolve strictly inside ``<bots_dir>/<id>/`` as a subdirectory
  (never ``<bots_dir>/<id>`` itself — so a bot can never edit its own ``bot.yaml`` or ``SOUL.md``).
- ``soul`` paths must resolve strictly inside ``<bots_dir>/<id>/`` and outside ``workspace``
  (no ``..`` traversal, no symlinks out).
- Power-widening edits require explicit ``confirm=True``.
- ``delete_bot`` revokes strictly that bot's grants and preserves its data folder unless
  ``purge=True`` with ``confirm=True``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from prometheus.bots.manifest import (
    KNOWN_MANIFEST_KEYS,
    BotManifest,
    BotManifestError,
    load_bot_manifest,
    looks_like_soul_path,
    parse_bot_manifest,
    resolve_bot_soul,
    serialize_manifest_yaml,
)
from prometheus.memory.session_kind import BOT_ID_PATTERN

_ALLOWED_CRUD_EXTRA_KEYS: frozenset[str] = frozenset({"confirm", "confirm_token", "soul_text"})
_DEFAULT_CONFIRM_TTL_SECONDS: float = 300.0


_CRUD_LOCKS_GUARD = threading.Lock()
_CRUD_LOCKS: dict[tuple[str, str], threading.RLock] = {}


def _bot_lock(bots_root: Path, bot_id: str) -> threading.RLock:
    key = (str(bots_root), bot_id)
    with _CRUD_LOCKS_GUARD:
        lock = _CRUD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _CRUD_LOCKS[key] = lock
        return lock


class BotNotFoundError(LookupError):
    """Raised when a target bot does not exist."""


class BotAlreadyExistsError(FileExistsError):
    """Raised when creating a bot whose id already exists."""


class BotConfirmationRequiredError(PermissionError):
    """Raised when a power-widening edit, bot enable, or data purge lacks a valid confirmation."""

    def __init__(
        self,
        code: str,
        reasons: list[str],
        *,
        confirm_token: str | None = None,
        expires_in_seconds: int = int(_DEFAULT_CONFIRM_TTL_SECONDS),
    ) -> None:
        self.code = code
        self.reasons = tuple(reasons)
        self.confirm_token = confirm_token
        self.expires_in_seconds = expires_in_seconds
        super().__init__(f"{code}: {'; '.join(reasons)}")


def canonical_payload_digest(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest over canonical JSON of *payload*."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class BotConfirmTokenStore:
    """Short-lived, single-use HMAC confirmation tokens bound to ``(action, bot_id, reasons, payload_digest)``.

    Binding the canonical payload digest ensures a confirmation token issued for one proposed
    change (including manifest fields and soul text) cannot confirm a different payload.
    """

    def __init__(self, *, ttl_seconds: float = _DEFAULT_CONFIRM_TTL_SECONDS) -> None:
        self._ttl = max(1.0, float(ttl_seconds))
        self._secret = secrets.token_bytes(32)
        self._lock = threading.Lock()
        # token -> (expires_at, expected_digest)
        self._tokens: dict[str, tuple[float, str]] = {}

    def _digest(
        self,
        action: str,
        bot_id: str,
        reasons: list[str] | tuple[str, ...],
        *,
        payload_digest: str = "",
    ) -> str:
        canonical = json.dumps(
            {
                "action": action,
                "bot_id": bot_id,
                "reasons": sorted(str(r) for r in reasons),
                "payload_digest": str(payload_digest),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, (exp, _d) in self._tokens.items() if exp <= now]
        for tok in expired:
            self._tokens.pop(tok, None)

    def issue(
        self,
        action: str,
        bot_id: str,
        reasons: list[str] | tuple[str, ...],
        *,
        payload_digest: str = "",
        now: float | None = None,
    ) -> str:
        ts = time.monotonic() if now is None else float(now)
        digest = self._digest(action, bot_id, reasons, payload_digest=payload_digest)
        nonce = secrets.token_hex(16)
        token = f"{nonce}.{digest[:24]}"
        with self._lock:
            self._prune_locked(ts)
            if len(self._tokens) >= 1024:
                # Drop oldest entry to cap memory.
                oldest = next(iter(self._tokens))
                self._tokens.pop(oldest, None)
            self._tokens[token] = (ts + self._ttl, digest)
        return token

    def verify_and_consume(
        self,
        token: str | None,
        *,
        action: str,
        bot_id: str,
        reasons: list[str] | tuple[str, ...],
        payload_digest: str = "",
        now: float | None = None,
    ) -> bool:
        if not isinstance(token, str) or not token.strip():
            return False
        ts = time.monotonic() if now is None else float(now)
        expected = self._digest(action, bot_id, reasons, payload_digest=payload_digest)
        with self._lock:
            self._prune_locked(ts)
            rec = self._tokens.get(token.strip())
            if rec is None:
                return False
            exp, stored_digest = rec
            if exp <= ts:
                self._tokens.pop(token.strip(), None)
                return False
            if not hmac.compare_digest(stored_digest, expected):
                return False
            self._tokens.pop(token.strip(), None)
            return True


def _assert_no_symlink_components(path: Path, stop_at: Path) -> None:
    """Reject any symlink component along *path* down to *stop_at*."""
    stop = stop_at.resolve()
    cur = path
    while True:
        if cur.is_symlink():
            raise BotManifestError(f"symlink component refused in bot path: {cur}")
        if cur == stop or cur == cur.parent:
            break
        try:
            if cur.resolve() == stop:
                break
        except OSError:
            pass
        cur = cur.parent


def _resolve_strictly_inside(
    target: Path,
    root: Path,
    label: str,
    *,
    allow_equal: bool = False,
) -> Path:
    """Resolve *target* and assert it stays strictly inside *root* with no traversal/symlinks."""
    if "\x00" in str(target):
        raise BotManifestError(f"{label} may not contain NUL bytes")
    if ".." in target.parts:
        raise BotManifestError(f"{label} may not contain path traversal ('..')")
    root_resolved = root.resolve()
    _assert_no_symlink_components(target, root_resolved)
    try:
        resolved = target.resolve()
    except (OSError, RuntimeError) as exc:
        raise BotManifestError(f"{label} could not be resolved: {exc}") from exc
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise BotManifestError(
            f"{label} must resolve inside the bot's own folder ({root_resolved})"
        ) from exc
    if not allow_equal and resolved == root_resolved:
        raise BotManifestError(
            f"{label} must be inside the bot's own folder, not the bot root itself"
        )
    return resolved


def _bot_folder(bots_dir: Path, bot_id: str) -> tuple[Path, Path]:
    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
        raise BotManifestError(
            "id must be a lowercase slug of letters, digits, hyphens, or underscores"
        )
    bots_root = bots_dir.expanduser().resolve()
    if bots_dir.is_symlink():
        raise BotManifestError("bots_dir may not be a symlink")
    bot_dir = bots_root / bot_id
    if bot_dir.is_symlink():
        raise BotManifestError(f"bot folder {bot_dir} may not be a symlink")
    try:
        bot_dir.resolve().relative_to(bots_root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise BotManifestError(f"bot folder resolves outside bots_dir: {bot_id!r}") from exc
    return bots_root, bot_dir


def atomic_write_0600(path: Path, text: str) -> None:
    """Atomically write UTF-8 *text* to *path* with mode ``0600``, refusing symlinks."""
    if path.is_symlink():
        raise BotManifestError(f"refusing to write symlink target: {path}")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        data = text.encode("utf-8")
        view = memoryview(data)
        written = 0
        while written < len(data):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.close(fd)
    if path.is_symlink():
        tmp.unlink(missing_ok=True)
        raise BotManifestError(f"refusing to replace symlink target: {path}")
    os.replace(str(tmp), str(path))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def detect_power_widening(
    old: BotManifest,
    new: BotManifest,
    *,
    old_soul_text: str | None = None,
    new_soul_text: str | None = None,
) -> list[str]:
    """Return human-readable reasons if *new* widens *old*'s security posture, capabilities, or caps.

    Organization-only and tightening edits (``name``, ``group``, ``tags``, ``notify``, disabling the bot
    or a routine, removing a routine, lowering spend/turn caps, narrowing ``allowed_tools``,
    or adding ``extra_critical`` entries) return ``[]``.
    """
    reasons: list[str] = []

    if not old.enabled and new.enabled:
        reasons.append("bot enabled (activates unattended runs and scheduled routines)")

    if old.exposure == "internal" and new.exposure == "internet-facing":
        reasons.append("exposure widened from internal to internet-facing")

    if old.memory == "isolated" and new.memory == "read_main":
        reasons.append("memory widened from isolated to read_main (grants read-only main memory access)")

    if old.approval_mode != "ask" and new.approval_mode == "ask":
        reasons.append("approval_mode widened from fail to ask (unattended runs will pause and push approval prompts)")

    old_tools = set(old.allowed_tools)
    new_tools = set(new.allowed_tools)
    if old_tools and not new_tools:
        reasons.append("allowed_tools widened from explicit allowlist to unrestricted")
    elif old_tools and (new_tools - old_tools):
        added = ", ".join(sorted(new_tools - old_tools))
        reasons.append(f"allowed_tools widened with: {added}")

    old_mcp = set(old.mcp_tools)
    new_mcp = set(new.mcp_tools)
    if old_mcp and not new_mcp:
        from prometheus.config.profiles import _BUILTINS, ProfileStore

        try:
            resolved_prof = ProfileStore().get(new.profile)
        except Exception:  # noqa: BLE001
            resolved_prof = _BUILTINS.get(new.profile)
        if resolved_prof is None or resolved_prof.tools is None:
            reasons.append("mcp_tools widened from explicit allowlist to unrestricted")
    elif new_mcp - old_mcp:
        added_mcp = ", ".join(sorted(new_mcp - old_mcp))
        reasons.append(f"mcp_tools widened with: {added_mcp}")

    old_skills = {s.lower() for s in old.skills}
    added_skills = sorted(s for s in new.skills if s.lower() not in old_skills)
    if added_skills:
        reasons.append(f"skills added: {', '.join(added_skills)}")

    if not old.browser.enabled and new.browser.enabled:
        reasons.append("browser automation enabled for this bot")
    if not old.browser.persistent and new.browser.persistent:
        reasons.append("persistent browser profile enabled for this bot")
    added_domains = sorted(set(new.browser.allowed_domains) - set(old.browser.allowed_domains))
    if added_domains:
        reasons.append(f"browser allowed_domains widened with: {', '.join(added_domains)}")

    removed_ec_tools = set(old.extra_critical.tools) - set(new.extra_critical.tools)
    if removed_ec_tools:
        reasons.append(f"extra_critical.tools removed: {', '.join(sorted(removed_ec_tools))}")
    removed_ec_cmds = set(old.extra_critical.commands) - set(new.extra_critical.commands)
    if removed_ec_cmds:
        reasons.append(f"extra_critical.commands removed: {', '.join(sorted(removed_ec_cmds))}")
    removed_ec_paths = set(old.extra_critical.paths) - set(new.extra_critical.paths)
    if removed_ec_paths:
        reasons.append(f"extra_critical.paths removed: {', '.join(sorted(removed_ec_paths))}")

    if new.limits.spend_daily_usd > old.limits.spend_daily_usd:
        reasons.append(
            f"limits.spend_daily_usd raised from ${old.limits.spend_daily_usd:.2f} "
            f"to ${new.limits.spend_daily_usd:.2f}"
        )
    if new.limits.max_turns_per_run > old.limits.max_turns_per_run:
        reasons.append(
            f"limits.max_turns_per_run raised from {old.limits.max_turns_per_run} "
            f"to {new.limits.max_turns_per_run}"
        )

    if new.profile != old.profile:
        reasons.append(f"profile changed from {old.profile!r} to {new.profile!r}")

    if new.workspace.resolve() != old.workspace.resolve():
        reasons.append("workspace path changed")

    if new.deployment != old.deployment:
        reasons.append(f"deployment changed from {old.deployment!r} to {new.deployment!r}")

    if new.model != old.model:
        reasons.append(
            f"model configuration changed ({old.model.backend}/{old.model.plan or 'default'}/"
            f"{old.model.model or 'default'} -> {new.model.backend}/{new.model.plan or 'default'}/"
            f"{new.model.model or 'default'})"
        )

    if new.soul != old.soul or (
        new_soul_text is not None
        and (old_soul_text is None or old_soul_text.strip() != new_soul_text.strip())
    ):
        reasons.append("soul persona/instructions modified")

    old_routines = {r.id: r for r in old.routines}
    for r in new.routines:
        prev = old_routines.get(r.id)
        if prev is None:
            if r.enabled:
                reasons.append(f"enabled routine added: {r.id!r}")
        else:
            if not prev.enabled and r.enabled:
                reasons.append(f"routine enabled: {r.id!r}")
            elif r.enabled and (
                r.schedule != prev.schedule
                or r.prompt != prev.prompt
                or (prev.missed_policy != "run_once" and r.missed_policy == "run_once")
                or (r.missed_policy == "run_once" and r.missed_window_hours > prev.missed_window_hours)
            ):
                reasons.append(f"enabled routine modified: {r.id!r}")

    old_watches = {w.id: w for w in old.watch_folders}
    for w in new.watch_folders:
        prev_w = old_watches.get(w.id)
        if prev_w is None:
            if w.enabled:
                reasons.append(f"enabled watch_folder added: {w.id!r}")
        else:
            if not prev_w.enabled and w.enabled:
                reasons.append(f"watch_folder enabled: {w.id!r}")
            elif w.enabled and (
                w.path != prev_w.path
                or w.glob != prev_w.glob
                or w.prompt != prev_w.prompt
                or w.cooldown_seconds < prev_w.cooldown_seconds
            ):
                reasons.append(f"enabled watch_folder modified: {w.id!r}")

    added_delegates = set(new.delegates_to) - set(old.delegates_to)
    if added_delegates:
        reasons.append(f"delegates_to widened with: {', '.join(sorted(added_delegates))}")

    old_triggers = {t.id: t for t in old.triggers}
    for t in new.triggers:
        prev_t = old_triggers.get(t.id)
        if prev_t is None:
            if t.enabled:
                reasons.append(f"enabled {t.kind} trigger added: {t.id!r}")
        else:
            if not prev_t.enabled and t.enabled:
                reasons.append(f"{t.kind} trigger enabled: {t.id!r}")
            elif t.enabled:
                widened_fields: list[str] = []
                if t.kind != prev_t.kind:
                    widened_fields.append("kind")
                if t.prompt_template != prev_t.prompt_template:
                    widened_fields.append("prompt_template")
                if t.rate_limit_per_minute > prev_t.rate_limit_per_minute:
                    widened_fields.append("rate_limit_per_minute")
                if t.kind == "webhook":
                    if t.secret_env != prev_t.secret_env:
                        widened_fields.append("secret_env")
                    if t.signature_header != prev_t.signature_header:
                        widened_fields.append("signature_header")
                    if t.replay_window_seconds != prev_t.replay_window_seconds:
                        widened_fields.append("replay_window_seconds")
                    if prev_t.require_timestamp and not t.require_timestamp:
                        widened_fields.append("require_timestamp")
                    old_ev = set(prev_t.allowed_events)
                    new_ev = set(t.allowed_events)
                    if (old_ev and not new_ev) or (old_ev and (new_ev - old_ev)):
                        widened_fields.append("allowed_events")
                else:
                    if t.platform != prev_t.platform:
                        widened_fields.append("platform")
                    if t.channel_id != prev_t.channel_id:
                        widened_fields.append("channel_id")
                    if prev_t.mention_only and not t.mention_only:
                        widened_fields.append("mention_only")
                    if t.prefix != prev_t.prefix:
                        widened_fields.append("prefix")
                    old_senders = set(prev_t.sender_allowlist)
                    new_senders = set(t.sender_allowlist)
                    if (old_senders and not new_senders) or (old_senders and (new_senders - old_senders)):
                        widened_fields.append("sender_allowlist")
                if widened_fields:
                    reasons.append(
                        f"enabled {t.kind} trigger widened ({', '.join(widened_fields)}): {t.id!r}"
                    )

    return reasons


def _find_all_existing_manifest_paths(bots_dir: Path, bot_id: str) -> list[Path]:
    """Locate ALL existing manifest files for *bot_id* inside *bots_dir*."""
    bots_root = bots_dir.expanduser().resolve()
    candidates = (
        bots_root / bot_id / "bot.yaml",
        bots_root / bot_id / "bot.yml",
        bots_root / f"{bot_id}.yaml",
        bots_root / f"{bot_id}.yml",
    )
    found: list[Path] = []
    for cand in candidates:
        if cand.is_symlink():
            raise BotManifestError(f"refusing symlink manifest path: {cand}")
        if cand.is_file():
            try:
                cand.resolve().relative_to(bots_root)
            except (OSError, ValueError, RuntimeError) as exc:
                raise BotManifestError(f"manifest resolves outside bots_dir: {cand}") from exc
            found.append(cand)
    return found


def _find_existing_manifest_path(bots_dir: Path, bot_id: str) -> Path | None:
    found = _find_all_existing_manifest_paths(bots_dir, bot_id)
    return found[0] if found else None


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def _prepare_bot_paths_and_soul(
    bot_dir: Path,
    payload: Mapping[str, Any],
    *,
    existing: BotManifest | None = None,
) -> tuple[Path, str, str | None]:
    """Validate and resolve workspace + soul strictly inside *bot_dir* WITHOUT touching disk.

    Enforces B-1:
    - ``workspace`` must be a strict subdirectory of ``bot_dir`` (never ``bot_dir`` itself).
    - ``soul`` path must be inside ``bot_dir`` and strictly OUTSIDE ``workspace``.

    Returns ``(workspace_path, manifest_soul_value, soul_file_text_to_write)``.
    """
    raw_ws = payload.get("workspace")
    if raw_ws is None or (isinstance(raw_ws, str) and not raw_ws.strip()):
        ws_target = existing.workspace if existing is not None else (bot_dir / "workspace")
    elif isinstance(raw_ws, str):
        cand = Path(raw_ws.strip()).expanduser()
        ws_target = cand if cand.is_absolute() else (bot_dir / cand)
    else:
        raise BotManifestError("workspace must be a path string")

    resolved_ws = _resolve_strictly_inside(ws_target, bot_dir, "workspace", allow_equal=False)

    raw_soul_text = payload.get("soul_text")
    raw_soul = payload.get("soul")

    if raw_soul_text is not None:
        if not isinstance(raw_soul_text, str) or not raw_soul_text.strip():
            raise BotManifestError("soul_text must be a non-empty string")
        soul_path = _resolve_strictly_inside(bot_dir / "SOUL.md", bot_dir, "soul", allow_equal=False)
        if _is_within(soul_path, resolved_ws):
            raise BotManifestError("soul file may not reside inside the bot's writable workspace")
        return resolved_ws, "SOUL.md", raw_soul_text.strip() + "\n"

    if raw_soul is None:
        if existing is not None:
            raw_soul = existing.soul
        else:
            raise BotManifestError("soul (or soul_text) is required")

    if not isinstance(raw_soul, str) or not raw_soul.strip():
        raise BotManifestError("soul must be a non-empty path or persona prompt")

    soul_clean = raw_soul.strip()
    if looks_like_soul_path(soul_clean):
        cand = Path(soul_clean).expanduser()
        soul_target = cand if cand.is_absolute() else (bot_dir / cand)
        resolved_soul = _resolve_strictly_inside(soul_target, bot_dir, "soul", allow_equal=False)
        if _is_within(resolved_soul, resolved_ws):
            raise BotManifestError("soul file may not reside inside the bot's writable workspace")
        if resolved_soul.name in ("bot.yaml", "bot.yml"):
            raise BotManifestError("soul may not point at the bot manifest file")
        rel = str(resolved_soul.relative_to(bot_dir.resolve()))
        return resolved_ws, rel, None

    # Inline persona text: write atomically into <bot_dir>/SOUL.md (outside workspace/).
    soul_path = _resolve_strictly_inside(bot_dir / "SOUL.md", bot_dir, "soul", allow_equal=False)
    if _is_within(soul_path, resolved_ws):
        raise BotManifestError("soul file may not reside inside the bot's writable workspace")
    return resolved_ws, "SOUL.md", soul_clean + "\n"


_ROUTINE_MISSED_KEYS: tuple[str, ...] = ("missed_policy", "missed_window_hours")


def _keep_routine_missed_settings(existing: BotManifest, routines: list[Any]) -> list[Any]:
    """A routine edit that leaves out ``missed_policy`` / ``missed_window_hours`` (absent or null) keeps
    that routine's current values instead of silently resetting them to the defaults."""
    current = {r.id: r for r in existing.routines}
    out: list[Any] = []
    for item in routines:
        if isinstance(item, Mapping):
            rid = item.get("id")
            prev = current.get(rid.strip()) if isinstance(rid, str) else None
            if prev is not None and any(item.get(k) is None for k in _ROUTINE_MISSED_KEYS):
                merged = dict(item)
                for k in _ROUTINE_MISSED_KEYS:
                    if merged.get(k) is None:
                        merged[k] = getattr(prev, k)
                item = merged
        out.append(item)
    return out


def _merge_update_payload(existing: BotManifest, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build a complete manifest mapping from *existing* overlaid with *payload*."""
    base: dict[str, Any] = {
        "id": existing.id,
        "name": existing.name,
        "soul": existing.soul,
        "profile": existing.profile,
        "workspace": str(existing.workspace),
        "deployment": existing.deployment,
        "exposure": existing.exposure,
        "memory": existing.memory,
        "approval_mode": existing.approval_mode,
        "notify": existing.notify,
        "enabled": existing.enabled,
        "group": existing.group,
        "tags": list(existing.tags),
        "allowed_tools": list(existing.allowed_tools),
        "mcp_tools": list(existing.mcp_tools),
        "skills": list(existing.skills),
        "browser": {
            "enabled": existing.browser.enabled,
            "persistent": existing.browser.persistent,
            "allowed_domains": list(existing.browser.allowed_domains),
        },
        "model": {
            "backend": existing.model.backend,
            "plan": existing.model.plan,
            "model": existing.model.model,
            **({"base_url": existing.model.base_url} if existing.model.base_url else {}),
        },
        "limits": {
            "spend_daily_usd": existing.limits.spend_daily_usd,
            "max_turns_per_run": existing.limits.max_turns_per_run,
        },
        "extra_critical": {
            "tools": list(existing.extra_critical.tools),
            "commands": list(existing.extra_critical.commands),
            "paths": list(existing.extra_critical.paths),
        },
        "routines": [
            {
                "id": r.id,
                "schedule": r.schedule,
                "prompt": r.prompt,
                "enabled": r.enabled,
                "missed_policy": r.missed_policy,
                "missed_window_hours": r.missed_window_hours,
            }
            for r in existing.routines
        ],
        "watch_folders": [
            {
                "id": w.id,
                "path": w.path,
                "glob": w.glob,
                "prompt": w.prompt,
                "enabled": w.enabled,
                "cooldown_seconds": w.cooldown_seconds,
            }
            for w in existing.watch_folders
        ],
        "triggers": [t.to_dict() for t in existing.triggers],
        "delegates_to": list(existing.delegates_to),
    }
    for key, value in payload.items():
        if key in _ALLOWED_CRUD_EXTRA_KEYS:
            continue
        if key not in KNOWN_MANIFEST_KEYS:
            raise BotManifestError(f"unknown key in bot update payload: {key!r}")
        if key == "id" and value != existing.id:
            raise BotManifestError("bot id cannot be changed on update")
        if key == "routines" and isinstance(value, list):
            value = _keep_routine_missed_settings(existing, value)
        base[key] = value
    return base


def _validate_delegation_targets_internal(
    bots_dir: Path,
    bots_root: Path,
    delegates_to: tuple[str, ...],
    *,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Refuse saving a bot whose ``delegates_to`` targets an existing non-internal bot."""
    for target_id in delegates_to:
        target_path = _find_existing_manifest_path(bots_dir, target_id)
        if target_path is None:
            continue
        try:
            target_manifest = load_bot_manifest(
                target_path,
                bots_dir=bots_root,
                config=config,
                env=env,
                enforce_unattended_plan=False,
            )
        except Exception:  # noqa: BLE001
            continue
        if target_manifest.exposure != "internal":
            raise BotManifestError(
                f"delegates_to target {target_id!r} has exposure {target_manifest.exposure!r}; "
                "only 'internal' bots may be delegation targets"
            )


def create_bot(
    bots_dir: Path,
    payload: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> BotManifest:
    """Validate and atomically create ``<bots_dir>/<id>/bot.yaml`` (mode ``0600``)."""
    if not isinstance(payload, Mapping):
        raise BotManifestError("request body must be a JSON object")
    raw_id = payload.get("id")
    if not isinstance(raw_id, str) or not BOT_ID_PATTERN.fullmatch(raw_id):
        raise BotManifestError(
            "id must be a lowercase slug of letters, digits, hyphens, or underscores"
        )
    bots_root, bot_dir = _bot_folder(bots_dir, raw_id)
    with _bot_lock(bots_root, raw_id):
        if _find_existing_manifest_path(bots_dir, raw_id) is not None:
            raise BotAlreadyExistsError(f"bot {raw_id!r} already exists")

        # Reject unknown keys explicitly before path/manifest validation.
        unknown_create = set(payload.keys()) - (KNOWN_MANIFEST_KEYS | _ALLOWED_CRUD_EXTRA_KEYS)
        if unknown_create:
            raise BotManifestError(
                f"unknown key(s) in bot create payload: {', '.join(sorted(str(k) for k in unknown_create))}"
            )
        # Validate paths, soul, and full manifest BEFORE creating any directories on disk.
        ws_path, soul_value, soul_file_text = _prepare_bot_paths_and_soul(bot_dir, payload)
        doc: dict[str, Any] = {
            k: v for k, v in payload.items() if k not in _ALLOWED_CRUD_EXTRA_KEYS
        }
        doc["id"] = raw_id
        doc["workspace"] = str(ws_path)
        doc["soul"] = soul_value

        manifest_path = bot_dir / "bot.yaml"
        manifest = parse_bot_manifest(
            doc,
            source_path=manifest_path,
            bots_dir=bots_root,
            config=config,
            env=env,
            enforce_unattended_plan=True,
        )
        _validate_delegation_targets_internal(
            bots_dir, bots_root, manifest.delegates_to, config=config, env=env
        )

        if soul_file_text is None:
            soul_target = (bot_dir / manifest.soul).resolve()
            if not soul_target.is_file():
                raise BotManifestError(f"soul file does not exist inside bot folder: {manifest.soul!r}")

        bot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ws_path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if soul_file_text is not None:
            atomic_write_0600(bot_dir / "SOUL.md", soul_file_text)
        atomic_write_0600(manifest_path, serialize_manifest_yaml(manifest))
        return manifest


def update_bot(
    bots_dir: Path,
    bot_id: str,
    payload: Mapping[str, Any],
    *,
    confirm: bool = False,
    confirm_token: str | None = None,
    confirm_store: BotConfirmTokenStore | None = None,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[BotManifest, list[str]]:
    """Validate and atomically update an existing bot manifest (requiring confirm on widening).

    When *confirm_store* is supplied (all REST routes), widening edits require BOTH
    ``confirm=True`` AND a valid single-use ``confirm_token`` issued over the exact reason list.
    Returns ``(updated_manifest, widening_reasons)``.
    """
    if not isinstance(payload, Mapping):
        raise BotManifestError("request body must be a JSON object")
    bots_root, bot_dir = _bot_folder(bots_dir, bot_id)
    with _bot_lock(bots_root, bot_id):
        existing_path = _find_existing_manifest_path(bots_dir, bot_id)
        if existing_path is None:
            raise BotNotFoundError(f"unknown bot: {bot_id!r}")

        existing = load_bot_manifest(
            existing_path,
            bots_dir=bots_root,
            config=config,
            env=env,
            enforce_unattended_plan=False,
            # A watch folder that became invalid after it was saved must not lock the owner out of
            # fixing or removing it. The save below is strict, so it is never written back as valid.
            lenient_watch_paths=True,
        )
        try:
            old_soul_text: str | None = resolve_bot_soul(
                existing,
                bot_root=bot_dir if bot_dir.is_dir() else None,
            )
        except Exception:  # noqa: BLE001
            old_soul_text = None

        merged = _merge_update_payload(existing, payload)
        ws_path, soul_value, soul_file_text = _prepare_bot_paths_and_soul(
            bot_dir, payload, existing=existing
        )
        merged["workspace"] = str(ws_path)
        merged["soul"] = soul_value

        target_manifest_path = (
            existing_path
            if existing_path.parent.resolve() == bot_dir.resolve()
            else (bot_dir / "bot.yaml")
        )
        updated = parse_bot_manifest(
            merged,
            source_path=target_manifest_path,
            bots_dir=bots_root,
            config=config,
            env=env,
            enforce_unattended_plan=True,
        )
        _validate_delegation_targets_internal(
            bots_dir, bots_root, updated.delegates_to, config=config, env=env
        )

        new_soul_text: str | None
        if soul_file_text is not None:
            new_soul_text = soul_file_text
        else:
            soul_target = (bot_dir / updated.soul).resolve()
            if not soul_target.is_file():
                raise BotManifestError(f"soul file does not exist inside bot folder: {updated.soul!r}")
            new_soul_text = soul_target.read_text(encoding="utf-8")

        reasons = detect_power_widening(
            existing,
            updated,
            old_soul_text=old_soul_text,
            new_soul_text=new_soul_text,
        )
        if reasons:
            if confirm_store is not None:
                update_digest = canonical_payload_digest(
                    {
                        "manifest_yaml": serialize_manifest_yaml(updated),
                        "soul_text": new_soul_text,
                    }
                )
                if not (
                    confirm is True
                    and confirm_store.verify_and_consume(
                        confirm_token,
                        action="update",
                        bot_id=bot_id,
                        reasons=reasons,
                        payload_digest=update_digest,
                    )
                ):
                    tok = confirm_store.issue(
                        "update",
                        bot_id,
                        reasons,
                        payload_digest=update_digest,
                    )
                    raise BotConfirmationRequiredError(
                        "power_widening_requires_confirm",
                        reasons,
                        confirm_token=tok,
                        expires_in_seconds=int(confirm_store._ttl),
                    )
            elif confirm is not True:
                raise BotConfirmationRequiredError("power_widening_requires_confirm", reasons)

        bot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ws_path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if soul_file_text is not None:
            atomic_write_0600(bot_dir / "SOUL.md", soul_file_text)
        atomic_write_0600(target_manifest_path, serialize_manifest_yaml(updated))
        if target_manifest_path.resolve() != existing_path.resolve():
            existing_path.unlink(missing_ok=True)
        return updated, reasons


def set_bot_enabled(
    bots_dir: Path,
    bot_id: str,
    *,
    enabled: bool,
    confirm: bool = False,
    confirm_token: str | None = None,
    confirm_store: BotConfirmTokenStore | None = None,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> BotManifest:
    """Toggle a bot's ``enabled`` flag atomically (mode ``0600``).

    Enabling a disabled bot activates unattended runs and scheduled routines and therefore
    requires explicit confirmation (and a valid ``confirm_token`` when *confirm_store* is given).
    """
    bots_root, _bot_dir = _bot_folder(bots_dir, bot_id)
    with _bot_lock(bots_root, bot_id):
        existing_path = _find_existing_manifest_path(bots_dir, bot_id)
        if existing_path is None:
            raise BotNotFoundError(f"unknown bot: {bot_id!r}")
        existing = load_bot_manifest(
            existing_path,
            bots_dir=bots_root,
            config=config,
            env=env,
            enforce_unattended_plan=enabled,
            lenient_watch_paths=True,
        )
        # Validate first, so a bot that cannot be enabled never uses up the owner's confirmation.
        merged = _merge_update_payload(existing, {"enabled": bool(enabled)})
        updated = parse_bot_manifest(
            merged,
            source_path=existing_path,
            bots_dir=bots_root,
            config=config,
            env=env,
            enforce_unattended_plan=enabled,
            # Disabling must always work, even with a watch folder that became invalid since it was
            # saved (it is written back unchanged). Enabling stays strict.
            lenient_watch_paths=not enabled,
        )
        if enabled and not existing.enabled:
            reasons = [
                f"enabling bot {bot_id!r} activates unattended runs, "
                f"{sum(1 for r in existing.routines if r.enabled)} enabled routine(s), "
                f"and {sum(1 for w in existing.watch_folders if w.enabled)} enabled watch folder(s)"
            ]
            if confirm_store is not None:
                try:
                    existing_soul = resolve_bot_soul(
                        existing,
                        bot_root=_bot_dir if _bot_dir.is_dir() else None,
                    )
                except Exception:  # noqa: BLE001
                    existing_soul = ""
                enable_digest = canonical_payload_digest(
                    {
                        "manifest_yaml": serialize_manifest_yaml(existing),
                        "soul_text": existing_soul,
                        "enabled": True,
                    }
                )
                if not (
                    confirm is True
                    and confirm_store.verify_and_consume(
                        confirm_token,
                        action="enable",
                        bot_id=bot_id,
                        reasons=reasons,
                        payload_digest=enable_digest,
                    )
                ):
                    tok = confirm_store.issue(
                        "enable",
                        bot_id,
                        reasons,
                        payload_digest=enable_digest,
                    )
                    raise BotConfirmationRequiredError(
                        "enable_requires_confirm",
                        reasons,
                        confirm_token=tok,
                        expires_in_seconds=int(confirm_store._ttl),
                    )
            elif confirm is not True:
                raise BotConfirmationRequiredError("enable_requires_confirm", reasons)

        atomic_write_0600(existing_path, serialize_manifest_yaml(updated))
        return updated


def delete_bot(
    bots_dir: Path,
    bot_id: str,
    *,
    purge: bool = False,
    confirm: bool = False,
    confirm_token: str | None = None,
    confirm_store: BotConfirmTokenStore | None = None,
    gate: Any | None = None,
) -> dict[str, Any]:
    """Delete a bot manifest, revoke strictly its grants, and keep data unless ``purge=True`` + confirmed."""
    bots_root, bot_dir = _bot_folder(bots_dir, bot_id)
    with _bot_lock(bots_root, bot_id):
        existing_paths = _find_all_existing_manifest_paths(bots_dir, bot_id)
        if not existing_paths and not bot_dir.exists():
            raise BotNotFoundError(f"unknown bot: {bot_id!r}")

        if purge:
            reasons = [f"purge permanently deletes bot {bot_id!r}'s workspace and memory folder"]
            if confirm_store is not None:
                purge_digest = canonical_payload_digest(
                    {
                        "bot_id": bot_id,
                        "purge": True,
                        "manifest_paths": sorted(str(p) for p in existing_paths),
                    }
                )
                if not (
                    confirm is True
                    and confirm_store.verify_and_consume(
                        confirm_token,
                        action="purge",
                        bot_id=bot_id,
                        reasons=reasons,
                        payload_digest=purge_digest,
                    )
                ):
                    tok = confirm_store.issue(
                        "purge",
                        bot_id,
                        reasons,
                        payload_digest=purge_digest,
                    )
                    raise BotConfirmationRequiredError(
                        "purge_requires_confirm",
                        reasons,
                        confirm_token=tok,
                        expires_in_seconds=int(confirm_store._ttl),
                    )
            elif confirm is not True:
                raise BotConfirmationRequiredError("purge_requires_confirm", reasons)

        # Always revoke strictly this bot's remembered grants (never owner or other bots' grants).
        revoked_ids: list[str] = []
        if gate is not None and hasattr(gate, "list_grants"):
            matching = [g for g in gate.list_grants() if getattr(g, "bot_id", None) == bot_id]
            for g in matching:
                if gate.remove_grant(g.grant_id):
                    revoked_ids.append(g.grant_id)

        for existing_path in existing_paths:
            if existing_path.is_symlink():
                raise BotManifestError(f"refusing to delete symlink manifest: {existing_path}")
            existing_path.unlink(missing_ok=True)

        purged = False
        if purge and bot_dir.exists():
            if bot_dir.is_symlink():
                raise BotManifestError(f"refusing to purge symlink bot folder: {bot_dir}")
            resolved_dir = bot_dir.resolve()
            try:
                resolved_dir.relative_to(bots_root)
            except ValueError as exc:
                raise BotManifestError(f"bot folder resolves outside bots_dir: {bot_dir}") from exc
            if resolved_dir == bots_root:
                raise BotManifestError("refusing to purge bots_dir root")
            shutil.rmtree(resolved_dir)
            purged = True

        return {
            "ok": True,
            "bot_id": bot_id,
            "revoked_count": len(revoked_ids),
            "revoked_ids": revoked_ids,
            "purged": purged,
            "data_preserved": (not purged) and bot_dir.exists(),
        }
