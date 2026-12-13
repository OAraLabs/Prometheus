"""``POST``/``DELETE /api/models/{preset}/choices``: the owner adds a model name to a cloud preset's picker list.

WHY THIS EXISTS
---------------
``POST /api/sessions/{id}/model`` takes only a name on the preset's vetted list (``resolve_model_choices``), so a
client can never send an arbitrary model, let alone a provider. Providers ship models faster than Prometheus ships
releases, and the list was meant to grow through ``slash_commands.<preset>.models`` in prometheus.yaml, which meant
a hand edit. These two routes are that edit, done by the daemon for the OWNER (the master token or an owner device;
a scoped device is a 403 ``operator_only``). The boundary does not move: a session still picks only from the list,
and only the owner can lengthen it.

WHAT IS WRITTEN
---------------
A user ``models`` list REPLACES the built-in one (``PRESET_MODEL_CHOICES``, or a plan's own models) outright. So the
first name added seeds the list from what the picker offers now, minus the preset's default (which is always offered
first anyway), and appends the new name: writing only the new name would take every built-in out of the picker. The
config file is edited as text, comments kept, verified before it is replaced (``web/network.py``), and the running
config is updated in place, so the next ``POST /api/sessions/{id}/model`` takes the name with no restart. A restart
reads it back from the file.

``DELETE`` takes out a name the owner added. It does not take out a built-in (``not_listed``: those are the vetted
list, and editing the file is still the way to drop one) or the preset's default (``is_default``).

A local backend's list is the box's own models, so neither route touches one (``backend_preset``).

Refusals are ``{"error": <stable code>, "message": <English>}`` and write nothing.

Source: novel code for Prometheus, 2026-12-02.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import Mapping
from typing import Any

from prometheus.web import model_settings as ms
from prometheus.web.network import (
    NoConfigFile,
    PersistError,
    _edit_text,
    _set_nested,
    read_config_text,
    replace_config,
    verify_edit,
)

logger = logging.getLogger("prometheus.model")

#: Stable codes. ``bad_model``, ``no_config_file`` and ``persist_failed`` are ``PUT /api/model``'s own.
UNKNOWN_PRESET = "unknown_preset"
BACKEND_PRESET = "backend_preset"
IS_DEFAULT = "is_default"
NOT_LISTED = "not_listed"
BAD_MODEL = ms.BAD_MODEL
INVALID_REQUEST = ms.INVALID_REQUEST
NO_CONFIG_FILE = ms.NO_CONFIG_FILE
PERSIST_FAILED = ms.PERSIST_FAILED


class ChoiceRefusal(Exception):
    """A request these routes will not act on. Nothing was written."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message

    def as_json(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


def clean_model(value: Any) -> str:
    """A model name by ``PUT /api/model``'s rule: letters, digits and ``. _ : / @ + -``, no spaces, 200 at most."""
    if not isinstance(value, str):
        raise ChoiceRefusal(400, BAD_MODEL, "model must be a string")
    model = value.strip()
    if not ms._MODEL_ID.fullmatch(model):
        raise ChoiceRefusal(400, BAD_MODEL, "a model id has letters, digits and . _ : / @ + - only, and no spaces")
    return model


def model_from_body(body: Any) -> str:
    """``{"model": "<name>"}`` and nothing else."""
    if not isinstance(body, dict):
        raise ChoiceRefusal(400, INVALID_REQUEST, 'expected a JSON object: {"model": "<name>"}')
    unknown = sorted(set(body) - {"model"})
    if unknown:
        raise ChoiceRefusal(400, INVALID_REQUEST, f"unknown field(s) {', '.join(unknown)}; send model")
    if "model" not in body:
        raise ChoiceRefusal(400, BAD_MODEL, "model is required")
    return clean_model(body["model"])


# ── the lists ────────────────────────────────────────────────────────────────

def _check_preset(preset: str, config: dict[str, Any]) -> str:
    """The preset's default model. Refuses a name that is no preset, and a local backend."""
    from prometheus.router.model_router import _backend_spec, resolve_slash_command_target

    target = resolve_slash_command_target(preset, config)
    if target is None:
        raise ChoiceRefusal(404, UNKNOWN_PRESET, f"no model preset is called {preset!r}; see GET /api/models")
    if _backend_spec(preset, config) is not None:
        raise ChoiceRefusal(409, BACKEND_PRESET,
                            f"{preset!r} is a local backend: its list is the models that box serves, set in its "
                            "backends entry, not here")
    return str(target.get("model") or "")


def _user_list(preset: str, config: Mapping[str, Any]) -> list[str] | None:
    """``slash_commands.<preset>.models`` as the resolver reads it, or ``None`` when there is none (the built-ins
    apply)."""
    entry = (config.get("slash_commands") or {}).get(preset) or {}
    raw = entry.get("models") if isinstance(entry, Mapping) else None
    if isinstance(raw, (list, tuple)) and raw:
        return [str(m).strip() for m in raw if str(m).strip()]
    return None


def built_in(preset: str, config: dict[str, Any]) -> tuple[str, ...]:
    """What the preset offers with no user list: a plan's own models, else :data:`PRESET_MODEL_CHOICES`."""
    from prometheus.providers.plans import active_plan_models
    from prometheus.router.model_router import PRESET_MODEL_CHOICES

    return tuple(active_plan_models(preset, config) or PRESET_MODEL_CHOICES.get(preset, ()))


def list_with(preset: str, model: str, config: dict[str, Any]) -> list[str] | None:
    """The user list once *model* is added, or ``None`` when the picker already offers it (nothing to write)."""
    from prometheus.router.model_router import resolve_model_choices

    default = _check_preset(preset, config)
    offered = resolve_model_choices(preset, config)
    if model in offered:
        return None
    # Seeded from what the picker offers NOW, so the built-ins stay on it; the default is offered first regardless.
    return [m for m in offered if m != default] + [model]


def is_removable(preset: str, model: str, config: dict[str, Any]) -> bool:
    """True iff ``DELETE /api/models/{preset}/choices/{model}`` would accept *model*.

    Single source of truth shared between ``GET /api/models`` (the ``removable`` flag on cloud rows) and
    :func:`list_without`, so a client never offers a remove button the daemon would refuse.
    """
    from prometheus.router.model_router import _backend_spec, resolve_slash_command_target

    if not model:
        return False
    target = resolve_slash_command_target(preset, config)
    if target is None or _backend_spec(preset, config) is not None:
        return False
    default = str(target.get("model") or "")
    if model == default:
        return False
    listed = _user_list(preset, config) or []
    return model in listed and model not in built_in(preset, config)


def list_without(preset: str, model: str, config: dict[str, Any]) -> list[str]:
    """The user list once *model* is taken out. Only a name the owner added can be."""
    default = _check_preset(preset, config)
    if model == default:
        raise ChoiceRefusal(409, IS_DEFAULT,
                            f"{model!r} is {preset!r}'s default model; change slash_commands.{preset}.model to "
                            "move the default first")
    if not is_removable(preset, model, config):
        raise ChoiceRefusal(404, NOT_LISTED, f"{model!r} is not a model added to {preset!r}'s list")
    listed = _user_list(preset, config) or []
    return [m for m in listed if m != model]


# ── the file ─────────────────────────────────────────────────────────────────

def _drop_sequence_lines(text: str, keys: list[str]) -> str:
    """*text* with the value lines of a block value at *keys* (``models:`` then ``- a`` lines) taken out, so the key
    can be set to a one-line flow list. Comment and blank lines stay where they are (the edit must keep every
    comment); a key that is missing, or already has its value on its own line, is left as it is."""
    from prometheus.web.server import _yaml_block

    lines = text.splitlines(keepends=True)
    lo, hi = 0, len(lines)
    for depth, key in enumerate(keys):
        found = _yaml_block(lines, lo, hi, key)
        if found is None:
            return text
        i, end, level = found
        if depth < len(keys) - 1:
            lo, hi = i + 1, end
            continue
        value = lines[i].split(":", 1)[1].strip() if ":" in lines[i] else ""
        if value and not value.startswith("#"):
            return text                                   # `models: [a, b]`: a scalar edit replaces it
        drop: set[int] = set()
        for j in range(i + 1, hi):
            stripped = lines[j].lstrip()
            if not stripped.strip() or stripped.startswith("#"):
                continue
            indent = len(lines[j]) - len(stripped)
            # A block sequence may sit at the key's own indent (`models:` / `- a`); anything else at or above it
            # is the next key.
            if indent > level or (indent == level and (stripped.startswith("- ") or stripped.strip() == "-")):
                drop.add(j)
                continue
            break
        return "".join(line for n, line in enumerate(lines) if n not in drop)
    return text


def save_list(path: str | os.PathLike[str] | None, preset: str, models: list[str]) -> None:
    """Set ``slash_commands.<preset>.models`` in the config file to *models*: every other byte kept, the edit
    verified, the file replaced atomically. Raises :class:`ChoiceRefusal` and leaves the file as it was."""
    if path is None:
        raise ChoiceRefusal(409, NO_CONFIG_FILE, "the daemon was not started from a config file, so there is "
                                                 "nowhere to save this. Nothing was written")
    keys = ["slash_commands", preset, "models"]
    try:
        target, original, document = read_config_text(path)
        section = document.get("slash_commands")
        if section is not None and not isinstance(section, dict):
            raise PersistError(f"{target} has a slash_commands section that is not a mapping; not touching it")
        entry = (section or {}).get(preset)
        if entry is not None and not isinstance(entry, dict):
            raise PersistError(f"{target} has a slash_commands.{preset} entry that is not a mapping; not touching it")
        expected = copy.deepcopy(document)
        _set_nested(expected, keys, list(models))
        if expected == document:
            return
        updated = _edit_text(_drop_sequence_lines(original, keys), [(keys, json.dumps(list(models)))])
        verify_edit(original, updated, expected, target, f"slash_commands.{preset}.models")
        replace_config(target, updated)
    except NoConfigFile:
        raise ChoiceRefusal(409, NO_CONFIG_FILE, "the config file the daemon started from is gone, so there is "
                                                 "nowhere to save this. Nothing was written") from None
    except PersistError as exc:
        logger.warning("model choices: could not save slash_commands.%s.models: %s", preset, exc)
        raise ChoiceRefusal(500, PERSIST_FAILED, "could not save the list; nothing was written") from exc


def apply_running(config: dict[str, Any], preset: str, models: list[str]) -> None:
    """Put *models* in the running config, in place, so every reader of it (the picker, ``/qwen <model>``) sees the
    list now and not only after a restart."""
    section = config.get("slash_commands")
    if not isinstance(section, dict):
        section = config["slash_commands"] = {}
    entry = section.get(preset)
    if not isinstance(entry, dict):
        entry = section[preset] = {}
    entry["models"] = list(models)
