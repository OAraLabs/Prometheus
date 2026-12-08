"""Validated owner-only CRUD and power-widening guards for declarative Bots (WP-X.48).

Every create/update/enable/disable write:
1. Validates the full manifest through :func:`prometheus.bots.manifest.parse_bot_manifest`
   (B-3 exposure/memory isolation, B-4 additive-only ``extra_critical``, B-5 unattended
   plan eligibility, valid 5-field cron schedules for routines).
2. Enforces strict per-bot folder containment: the manifest, soul file, and workspace
   MUST resolve inside ``<bots_dir>/<bot_id>/`` with no traversal and no symlinks out.
3. Writes files atomically with ``0600`` permissions (refusing symlink targets).
4. Refuses power-widening edits (and ``DELETE`` with ``purge: true``) unless the caller
   supplies explicit ``confirm: true``.
"""

from __future__ import annotations

import os
import secrets
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from prometheus.bots.manifest import (
    BotManifest,
    BotManifestError,
    load_bot_manifest,
    looks_like_soul_path,
    parse_bot_manifest,
    serialize_manifest_yaml,
)
from prometheus.memory.session_kind import BOT_ID_PATTERN


class BotNotFoundError(LookupError):
    """Raised when a requested bot manifest does not exist."""


class BotAlreadyExistsError(FileExistsError):
    """Raised when attempting to create a bot whose id already exists."""


class BotConfirmationRequiredError(ValueError):
    """Raised when a power-widening edit or purge requires explicit ``confirm: true``."""

    def __init__(self, code: str, reasons: list[str]) -> None:
        self.code = code
        self.reasons = list(reasons)
        super().__init__(f"{code}: {'; '.join(reasons)}")


def _assert_no_symlink_components(path: Path, stop_at: Path) -> None:
    """Refuse any symlink component from *path* up to (not including) *stop_at*."""
    stop_resolved = stop_at.resolve()
    cur = path
    while True:
        if cur.is_symlink():
            raise BotManifestError(f"path {path} traverses symlink {cur}")
        try:
            if cur.resolve() == stop_resolved:
                break
        except OSError:
            pass
        if cur.parent == cur:
            break
        cur = cur.parent


def _resolve_strictly_inside(target: Path, root: Path, label: str) -> Path:
    """Resolve *target* and require it lies strictly inside *root* with no symlink escape."""
    root_resolved = root.resolve()
    if target.is_symlink():
        raise BotManifestError(f"{label} must not be a symlink: {target}")
    try:
        resolved = target.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError, RuntimeError) as exc:
        raise BotManifestError(
            f"{label} ({target}) must resolve inside the bot's own folder ({root_resolved})"
        ) from exc
    _assert_no_symlink_components(target, root_resolved)
    return resolved


def _bot_folder(bots_dir: Path, bot_id: str) -> tuple[Path, Path]:
    """Return ``(bots_root_resolved, bot_dir)`` after validating *bot_id* and containment."""
    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
        raise BotManifestError(f"invalid bot_id: {bot_id!r}")
    bots_dir_path = Path(bots_dir).expanduser()
    if bots_dir_path.is_symlink():
        raise BotManifestError(f"bots_dir must not be a symlink: {bots_dir_path}")
    bots_dir_path.mkdir(parents=True, exist_ok=True)
    bots_root = bots_dir_path.resolve()
    bot_dir = bots_root / bot_id
    if bot_dir.is_symlink():
        raise BotManifestError(f"bot folder must not be a symlink: {bot_dir}")
    try:
        bot_dir.resolve().relative_to(bots_root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise BotManifestError(f"bot folder resolves outside bots_dir: {bot_dir}") from exc
    return bots_root, bot_dir


def atomic_write_0600(path: Path, text: str) -> None:
    """Atomically write UTF-8 *text* to *path* with mode ``0600``, refusing symlinks."""
    if path.is_symlink():
        raise BotManifestError(f"refusing to write symlink target: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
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


def detect_power_widening(old: BotManifest, new: BotManifest) -> list[str]:
    """Return human-readable reasons if *new* widens *old*'s security posture or caps.

    Organization-only edits (``name``, ``group``, ``tags``, ``enabled``, routine
    edits that do not widen model/caps, or tightening limits/rules) return ``[]``.
    """
    reasons: list[str] = []

    if old.exposure == "internal" and new.exposure == "internet-facing":
        reasons.append("exposure widened from internal to internet-facing")

    if old.memory == "isolated" and new.memory == "read_main":
        reasons.append("memory widened from isolated to read_main (grants read-only main memory access)")

    old_tools = set(old.allowed_tools)
    new_tools = set(new.allowed_tools)
    if old_tools and not new_tools:
        reasons.append("allowed_tools widened from explicit allowlist to unrestricted")
    elif old_tools and (new_tools - old_tools):
        added = ", ".join(sorted(new_tools - old_tools))
        reasons.append(f"allowed_tools widened with: {added}")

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

    return reasons


def _find_existing_manifest_path(bots_dir: Path, bot_id: str) -> Path | None:
    """Locate an existing manifest file for *bot_id* inside *bots_dir* (folder or flat YAML)."""
    bots_root = bots_dir.expanduser().resolve()
    candidates = (
        bots_root / bot_id / "bot.yaml",
        bots_root / bot_id / "bot.yml",
        bots_root / f"{bot_id}.yaml",
        bots_root / f"{bot_id}.yml",
    )
    for cand in candidates:
        if cand.is_symlink():
            raise BotManifestError(f"refusing symlink manifest path: {cand}")
        if cand.is_file():
            try:
                cand.resolve().relative_to(bots_root)
            except (OSError, ValueError, RuntimeError) as exc:
                raise BotManifestError(f"manifest resolves outside bots_dir: {cand}") from exc
            return cand
    return None


def _prepare_bot_paths_and_soul(
    bot_dir: Path,
    payload: Mapping[str, Any],
    *,
    existing: BotManifest | None = None,
) -> tuple[Path, str, str | None]:
    """Validate and resolve workspace + soul strictly inside *bot_dir*.

    Returns ``(workspace_path, manifest_soul_value, soul_file_text_to_write)``.
    """
    raw_ws = payload.get("workspace")
    if raw_ws is None or (isinstance(raw_ws, str) and not raw_ws.strip()):
        ws_target = (existing.workspace if existing is not None else (bot_dir / "workspace"))
    elif isinstance(raw_ws, str):
        cand = Path(raw_ws.strip()).expanduser()
        ws_target = cand if cand.is_absolute() else (bot_dir / cand)
    else:
        raise BotManifestError("workspace must be a path string")

    resolved_ws = _resolve_strictly_inside(ws_target, bot_dir, "workspace")

    raw_soul_text = payload.get("soul_text")
    raw_soul = payload.get("soul")

    if raw_soul_text is not None:
        if not isinstance(raw_soul_text, str) or not raw_soul_text.strip():
            raise BotManifestError("soul_text must be a non-empty string")
        soul_path = _resolve_strictly_inside(bot_dir / "SOUL.md", bot_dir, "soul")
        _ = soul_path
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
        resolved_soul = _resolve_strictly_inside(soul_target, bot_dir, "soul")
        # Store clean relative path inside bot_dir when possible.
        rel = str(resolved_soul.relative_to(bot_dir.resolve()))
        return resolved_ws, rel, None

    # Inline persona text: write atomically into <bot_dir>/SOUL.md so the bot
    # folder is self-contained and clean to edit.
    _resolve_strictly_inside(bot_dir / "SOUL.md", bot_dir, "soul")
    return resolved_ws, "SOUL.md", soul_clean + "\n"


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
        "enabled": existing.enabled,
        "group": existing.group,
        "tags": list(existing.tags),
        "allowed_tools": list(existing.allowed_tools),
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
            }
            for r in existing.routines
        ],
    }
    for key, value in payload.items():
        if key in ("confirm", "soul_text"):
            continue
        if key == "id" and value != existing.id:
            raise BotManifestError("bot id cannot be changed on update")
        base[key] = value
    return base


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
    _bots_root, bot_dir = _bot_folder(bots_dir, raw_id)
    if _find_existing_manifest_path(bots_dir, raw_id) is not None:
        raise BotAlreadyExistsError(f"bot {raw_id!r} already exists")

    bot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ws_path, soul_value, soul_file_text = _prepare_bot_paths_and_soul(bot_dir, payload)

    doc: dict[str, Any] = {
        k: v for k, v in payload.items() if k not in ("confirm", "soul_text")
    }
    doc["id"] = raw_id
    doc["workspace"] = str(ws_path)
    doc["soul"] = soul_value

    # Full manifest validation BEFORE touching disk.
    manifest_path = bot_dir / "bot.yaml"
    manifest = parse_bot_manifest(
        doc,
        source_path=manifest_path,
        config=config,
        env=env,
        enforce_unattended_plan=True,
    )

    ws_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if soul_file_text is not None:
        atomic_write_0600(bot_dir / "SOUL.md", soul_file_text)
    else:
        # Verify referenced soul file exists strictly inside bot_dir.
        soul_target = (bot_dir / manifest.soul).resolve()
        if not soul_target.is_file():
            raise BotManifestError(f"soul file does not exist inside bot folder: {manifest.soul!r}")
    atomic_write_0600(manifest_path, serialize_manifest_yaml(manifest))
    return manifest


def update_bot(
    bots_dir: Path,
    bot_id: str,
    payload: Mapping[str, Any],
    *,
    confirm: bool = False,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> BotManifest:
    """Validate and atomically update an existing bot manifest (requiring confirm on widening)."""
    if not isinstance(payload, Mapping):
        raise BotManifestError("request body must be a JSON object")
    _bots_root, bot_dir = _bot_folder(bots_dir, bot_id)
    existing_path = _find_existing_manifest_path(bots_dir, bot_id)
    if existing_path is None:
        raise BotNotFoundError(f"unknown bot: {bot_id!r}")

    existing = load_bot_manifest(
        existing_path,
        config=config,
        env=env,
        enforce_unattended_plan=False,
    )
    merged = _merge_update_payload(existing, payload)
    bot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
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
        config=config,
        env=env,
        enforce_unattended_plan=True,
    )

    reasons = detect_power_widening(existing, updated)
    if reasons and confirm is not True:
        raise BotConfirmationRequiredError("power_widening_requires_confirm", reasons)

    ws_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if soul_file_text is not None:
        atomic_write_0600(bot_dir / "SOUL.md", soul_file_text)
    elif looks_like_soul_path(updated.soul):
        soul_target = (bot_dir / updated.soul).resolve()
        if not soul_target.is_file():
            raise BotManifestError(f"soul file does not exist inside bot folder: {updated.soul!r}")
    atomic_write_0600(target_manifest_path, serialize_manifest_yaml(updated))
    if target_manifest_path.resolve() != existing_path.resolve():
        existing_path.unlink(missing_ok=True)
    return updated


def set_bot_enabled(
    bots_dir: Path,
    bot_id: str,
    *,
    enabled: bool,
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> BotManifest:
    """Toggle a bot's ``enabled`` flag atomically (mode ``0600``)."""
    _bots_root, _bot_dir = _bot_folder(bots_dir, bot_id)
    existing_path = _find_existing_manifest_path(bots_dir, bot_id)
    if existing_path is None:
        raise BotNotFoundError(f"unknown bot: {bot_id!r}")
    existing = load_bot_manifest(
        existing_path,
        config=config,
        env=env,
        enforce_unattended_plan=enabled,
    )
    merged = _merge_update_payload(existing, {"enabled": bool(enabled)})
    updated = parse_bot_manifest(
        merged,
        source_path=existing_path,
        config=config,
        env=env,
        enforce_unattended_plan=enabled,
    )
    atomic_write_0600(existing_path, serialize_manifest_yaml(updated))
    return updated


def delete_bot(
    bots_dir: Path,
    bot_id: str,
    *,
    purge: bool = False,
    confirm: bool = False,
    gate: Any | None = None,
) -> dict[str, Any]:
    """Delete a bot manifest, revoke strictly its grants, and keep data unless ``purge=True`` + ``confirm=True``."""
    bots_root, bot_dir = _bot_folder(bots_dir, bot_id)
    existing_path = _find_existing_manifest_path(bots_dir, bot_id)
    if existing_path is None and not bot_dir.exists():
        raise BotNotFoundError(f"unknown bot: {bot_id!r}")

    if purge and confirm is not True:
        raise BotConfirmationRequiredError(
            "purge_requires_confirm",
            [f"purge permanently deletes bot {bot_id!r}'s workspace and memory folder"],
        )

    # Always revoke strictly this bot's remembered grants (never owner or other bots' grants).
    revoked_ids: list[str] = []
    if gate is not None and hasattr(gate, "list_grants"):
        matching = [g for g in gate.list_grants() if getattr(g, "bot_id", None) == bot_id]
        for g in matching:
            if gate.remove_grant(g.grant_id):
                revoked_ids.append(g.grant_id)

    if existing_path is not None and existing_path.exists():
        if existing_path.is_symlink():
            raise BotManifestError(f"refusing to delete symlink manifest: {existing_path}")
        existing_path.unlink()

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
