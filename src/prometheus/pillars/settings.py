"""The Pillars settings page's model: what ``GET /api/pillars`` reports and what ``PUT /api/pillars/{id}`` may change.

The contract is Beacon's and Prometheus's together (Pillars settings contract v1, 2026-12-23). The HTTP side
(``web/pillars_routes.py``) reads and saves; this module decides.

* **One pillar today:** the one ``pillars.shadow`` configures. It is listed even when no program is configured
  (``state: not_set_up``), so a client can say how to set it up.
* **What the owner can change:** ``mode`` (``off`` | ``watch`` | ``help``) and ``reads_messages``. They map to
  three keys, ``pillars.shadow.enabled``, ``pillars.shadow.apply`` (``help`` writes :data:`HELP_APPLY`; ``watch``
  writes ``[]`` when leaving help) and ``pillars.shadow.content``, and nothing else is ever written. Help shows
  suggestions only from picks made with the message, so it does nothing while ``reads_messages`` is off.
* **What is never returned or accepted:** the program's command line (``pillars.shadow.command``). It is set in
  the config file only; a body naming it, or any field but the two above, is a 400.
* **Nothing can be turned on before a program is configured** (``409 not_set_up``). Turning things off always works.

Source: novel code for Prometheus, 2026-12-23.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from prometheus.pillars import shadow

#: Pillar ids are path segments in PUT /api/pillars/{id}; the same shape Beacon validates before building one.
PILLAR_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")
#: Every mode the contract names, and the ones this daemon offers.
MODES: tuple[str, ...] = ("off", "watch", "help")
MODES_AVAILABLE: tuple[str, ...] = ("off", "watch", "help")
#: What ``mode: help`` writes to ``pillars.shadow.apply``: skills only (tools and the guard stay record-only).
HELP_APPLY: tuple[str, ...] = (shadow.POINT_SKILL_SURFACE,)
#: When a change takes effect: the next turn leases the new seam (pillars/live.py).
APPLIES = "next message"
#: The only fields a PUT body may carry.
BODY_FIELDS = frozenset({"mode", "reads_messages"})
#: The largest PUT body read (the real one is under 50 bytes).
BODY_CAP = 1024
_NAMES = {"instinct": "Instinct"}

STOPPED_AFTER_ERRORS = (
    "It failed several times in a row, so Prometheus stopped it. Turn it off and on again to retry."
)
COULD_NOT_START = "It could not be started. The Prometheus log says why."


class Refused(Exception):
    """A change the API answers with an error status. Nothing was written or switched."""

    def __init__(self, status: int, code: str, detail: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.detail = detail

    def body(self) -> dict[str, str]:
        return {"error": self.code, "detail": self.detail}


def shadow_block(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """``config["pillars"]["shadow"]`` as a mapping, or an empty one."""
    if not isinstance(config, Mapping):
        return {}
    pillars = config.get("pillars")
    block = pillars.get("shadow") if isinstance(pillars, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def pillar_id(block: Mapping[str, Any]) -> str:
    """The pillar's id for the API: its configured name, lower-cased and reduced to a safe path segment."""
    raw = str(block.get("pillar", "instinct") or "instinct").strip().lower()
    if PILLAR_ID_RE.fullmatch(raw):
        return raw
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-_")[:64].strip("-_")
    return cleaned if PILLAR_ID_RE.fullmatch(cleaned) else "pillar"


def _display_name(pid: str) -> str:
    return _NAMES.get(pid) or pid.replace("-", " ").replace("_", " ").capitalize()


def is_set_up(block: Mapping[str, Any]) -> bool:
    """True when ``pillars.shadow.command`` is a valid argv. The command itself never leaves this check."""
    return bool(shadow._validate_command(block.get("command", [])))


def applied_points(block: Mapping[str, Any]) -> tuple[str, ...]:
    """``pillars.shadow.apply`` as the seam reads it (``shadow._validate_apply``), without its warnings."""
    raw = block.get("apply", [])
    if isinstance(raw, str):
        raw = [p.strip() for p in raw.split(",")]
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(p for p in raw if p in shadow.APPLICABLE_POINTS))


def mode_of(block: Mapping[str, Any]) -> str:
    if block.get("enabled", False) is not True:
        return "off"
    return "help" if applied_points(block) else "watch"


def reads_messages(block: Mapping[str, Any]) -> bool:
    return block.get("content", False) is True


def stats_paths(config: Mapping[str, Any]) -> tuple[Path | None, Path | None]:
    """(where ``hook_calls`` is, where the tracker's ``tool_calls`` is). Resolved the way the seam and the tracker
    resolve them; never created."""
    from prometheus.config.paths import get_config_dir

    tracker = get_config_dir() / "telemetry.db"
    raw = shadow_block(config).get("db_path")
    hook = Path(raw).expanduser() if isinstance(raw, str) and raw.strip() else tracker
    return hook, tracker


def view(config: Mapping[str, Any], slot: Any, *, with_stats: bool = True) -> dict[str, Any]:
    """The one pillar object GET lists and PUT returns. BLOCKING when *with_stats* (SQLite): call it in a thread."""
    block = shadow_block(config)
    pid = pillar_id(block)
    set_up = is_set_up(block)
    enabled = block.get("enabled", False) is True
    seam = getattr(slot, "seam", None) if slot is not None else None
    status = seam.status() if seam is not None and callable(getattr(seam, "status", None)) else None
    facts: dict[str, str | None] = getattr(slot, "last_facts", None) or {}
    if status is not None and slot is not None:
        for key in ("version", "model", "network"):
            value = getattr(status, key)
            if value:
                facts[key] = value

    detail: str | None = None
    if not set_up:
        state = "not_set_up"
    elif not enabled:
        state = "off"
    elif status is None:
        problem = getattr(slot, "build_problem", None) if slot is not None else None
        state, detail = ("stopped_after_errors", problem) if problem else ("idle", None)
    elif status.stopped_after_errors:
        state, detail = "stopped_after_errors", STOPPED_AFTER_ERRORS
    else:
        state = status.phase if status.phase in ("idle", "starting", "running") else "idle"

    stats = None
    if with_stats:
        from prometheus.pillars.stats import read_stats

        hook_db, tracker_db = stats_paths(config)
        stats = read_stats(hook_db, shadow.load_shadow_config(config).pillar[:256], tracker_db=tracker_db)

    return {
        "id": pid,
        "name": _display_name(pid),
        "mode": mode_of(block),
        "modes_available": list(MODES_AVAILABLE),
        "state": state,
        "state_detail": detail,
        "version": facts.get("version"),
        "model": facts.get("model"),
        "local_only": facts.get("network") == shadow.REQUIRED_CONTENT_NETWORK,
        "reads_messages": reads_messages(block),
        "applies": APPLIES,
        "stats": stats,
    }


@dataclass(frozen=True)
class Change:
    """What one PUT asks for, checked. ``file_values`` holds only the keys the body asks to set; ``apply`` is
    None when the change leaves ``pillars.shadow.apply`` as it is."""

    enabled: bool
    content: bool
    file_values: dict[tuple[str, ...], Any] = field(default_factory=dict)
    apply: tuple[str, ...] | None = None


_ENABLED_KEY = ("pillars", "shadow", "enabled")
_CONTENT_KEY = ("pillars", "shadow", "content")
_APPLY_KEY = ("pillars", "shadow", "apply")


def plan_change(config: Mapping[str, Any], target_id: str, body: Any) -> Change:
    """Check a PUT body against the config. Raises :class:`Refused`; writes and switches nothing."""
    block = shadow_block(config)
    if target_id != pillar_id(block):
        raise Refused(404, "not_found", "No pillar has that id. GET /api/pillars lists them.")
    if not isinstance(body, dict) or not body:
        raise Refused(400, "invalid_body", 'Send a JSON object with "mode" and/or "reads_messages".')
    unknown = sorted(str(k) for k in body if k not in BODY_FIELDS)
    if unknown:
        # The command line is set in the config file only: naming it here is refused like any unknown field.
        raise Refused(400, "unknown_field", 'Only "mode" and "reads_messages" can be changed here.')
    enabled = block.get("enabled", False) is True
    content = reads_messages(block)
    current_apply = applied_points(block)
    apply: tuple[str, ...] | None = None
    if "mode" in body:
        mode = body["mode"]
        if not isinstance(mode, str) or mode not in MODES:
            raise Refused(400, "invalid_mode", 'mode must be "off", "watch" or "help".')
        if mode not in MODES_AVAILABLE:
            raise Refused(409, "mode_unavailable", f'This Prometheus does not offer "{mode}" yet.')
        enabled = mode != "off"
        if mode == "help":
            apply = HELP_APPLY
        elif mode == "watch" and current_apply:
            apply = ()
    if "reads_messages" in body:
        value = body["reads_messages"]
        if not isinstance(value, bool):
            raise Refused(400, "invalid_reads_messages", "reads_messages must be true or false.")
        content = value
    was_on = block.get("enabled", False) is True
    turns_on = (
        (enabled and not was_on)
        or (content and not reads_messages(block))
        or bool(apply and not current_apply)
    )
    if turns_on and not is_set_up(block):
        raise Refused(409, "not_set_up", "No program is configured for this pillar. Set pillars.shadow.command "
                                         "in the config file first.")
    # Only the keys the body names. The saver writes nothing when the file already says the value.
    values: dict[tuple[str, ...], Any] = {}
    if "mode" in body:
        values[_ENABLED_KEY] = enabled
    if apply is not None:
        values[_APPLY_KEY] = list(apply)
    if "reads_messages" in body:
        values[_CONTENT_KEY] = content
    return Change(enabled=enabled, content=content, file_values=values, apply=apply)


def apply_in_memory(config: dict[str, Any], change: Change) -> bool:
    """Set the keys in the daemon's runtime config dict (never written to disk). True when any changed."""
    pillars = config.get("pillars")
    if not isinstance(pillars, dict):
        pillars = {}
        config["pillars"] = pillars
    block = pillars.get("shadow")
    if not isinstance(block, dict):
        block = {}
        pillars["shadow"] = block
    before = (block.get("enabled", False) is True, block.get("content", False) is True, applied_points(block))
    block["enabled"] = change.enabled
    block["content"] = change.content
    if change.apply is not None:
        block["apply"] = list(change.apply)
    return before != (change.enabled, change.content, applied_points(block))


def needs_rebuild(slot: Any, change: Change, changed: bool) -> bool:
    """Whether the seam must be rebuilt: the settings changed, or it is on but has no working seam (a retry)."""
    if slot is None:
        return False
    if changed:
        return True
    if not change.enabled:
        return False
    seam = slot.seam
    if seam is None:
        return True
    status = seam.status() if callable(getattr(seam, "status", None)) else None
    return bool(status is not None and status.stopped_after_errors)


def rebuild(config: Mapping[str, Any], slot: Any) -> None:
    """Build the seam the config now asks for (or none) and swap it in. BLOCKING: call it in a thread.

    A turn already running keeps the seam it leased; the old seam closes when the last such turn ends.
    """
    new_seam = None
    problem: str | None = None
    block = shadow_block(config)
    if block.get("enabled", False) is True and is_set_up(block):
        try:
            new_seam = shadow.build_shadow_seam(config)
        except Exception:  # noqa: BLE001 - a broken pillar must not break the settings route
            shadow.log.warning("pillars.shadow: could not build the seam", exc_info=True)
            new_seam = None
        if new_seam is None:
            problem = COULD_NOT_START
    slot.build_problem = problem
    slot.swap(new_seam)
