"""The outside-agent registry — a named, allowlisted command per agent.

Nothing outside the registry runs: the driver launches ONLY a command an
operator named in ``acp.clients`` (prometheus.yaml), never a string from a
model, a transcript or a request body. The registry ships EMPTY; each
outside agent is an explicit operator grant, like a paired device.

Each entry may also declare:

* ``env`` — NAMES of environment variables copied from the daemon's
  environment into the confined agent process (e.g.
  ``CLAUDE_CODE_OAUTH_TOKEN``). Never values in config; ``PROMETHEUS_*``
  names are refused at load time so daemon tokens and internals can never
  be forwarded to an outside agent.
* ``state_dirs`` — the agent's own writable config/state directories added to
  the write floor alongside the worktree. Prefer a dedicated per-agent config
  home (for example ``~/.prometheus-agents/claude-code`` pointed to via
  ``CLAUDE_CONFIG_DIR``) rather than the owner's personal ``~/.claude``; see
  ``docs/design/acp-client.md``. Dangerous roots (``/``, ``$HOME``,
  ``~/.prometheus``, ``~/.ssh``, ``~/.gnupg``, ``~/.config/prometheus``, or
  the daemon config/data/node dirs) are refused at load time.

Claude Code is the first intended entry (``claude-code-acp`` or the
vendor's ACP adapter); the registry does not hardcode it — the operator
names the command, and the entry says what the agent IS.

Source: novel code for Prometheus, 2026-11-25.
"""

from __future__ import annotations

import logging
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from prometheus.config.paths import config_dir_path, data_dir_path, node_dir_path

log = logging.getLogger(__name__)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class UnknownAgent(Exception):
    """The name is not in the registry. Nothing launches."""

    def __init__(self, name: str) -> None:
        super().__init__(f"no outside agent named {name!r} is registered")
        self.name = name


@dataclass(frozen=True)
class OutsideAgent:
    """One allowlisted outside agent.

    ``command`` is the argv the driver launches (a list, never a shell
    string). ``env`` names additional environment variables copied from the
    daemon's environment (never values, never ``PROMETHEUS_*``).
    ``state_dirs`` names the agent's own writable state directories added to
    the write floor alongside the worktree.

    The driver evaluates every ask through the SAME gate as Prometheus's own
    tool calls (D13): a gate ALLOW is answered directly (audited, naming the
    agent); a gate APPROVE goes to the owner's queue, approve-once.
    Registering an agent here is the operator's grant to LAUNCH it — never a
    grant to skip the gate or escape the confinement floors.
    """

    name: str
    command: tuple[str, ...]
    description: str = ""
    env: tuple[str, ...] = ()
    state_dirs: tuple[str, ...] = ()


def _forbidden_state_roots() -> tuple[Path, ...]:
    """Directories an outside agent must NEVER be granted write (or read) access to."""
    from prometheus.config.local_pairing import pairing_dir

    home = Path.home().resolve()
    roots = [
        home / ".prometheus",
        home / ".ssh",
        home / ".gnupg",
        home / ".config" / "prometheus",
        home / "Library" / "Application Support" / "Prometheus" / "pairing",
        home / ".local" / "share" / "prometheus" / "pairing",
        pairing_dir().expanduser().resolve(),
        config_dir_path().expanduser().resolve(),
        data_dir_path().expanduser().resolve(),
        node_dir_path().expanduser().resolve(),
    ]
    dedup: list[Path] = []
    for root in roots:
        if root not in dedup:
            dedup.append(root)
    return tuple(dedup)


def validate_env_names(raw: Any) -> tuple[tuple[str, ...] | None, str | None]:
    """Validate an ``env`` sequence of variable NAMES.

    Returns ``(tuple_of_names, None)`` on success or ``(None, reason)`` on
    refusal. Never includes variable values in any error string.
    """
    if raw is None:
        return (), None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None, "env must be a list of environment variable names"
    seen: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item:
            return None, "env entries must be non-empty strings"
        if not _ENV_NAME_RE.fullmatch(item):
            return None, f"invalid env variable name {item!r}"
        if item.upper().startswith("PROMETHEUS_"):
            return None, f"env variable {item!r} is forbidden (PROMETHEUS_* cannot be forwarded)"
        if item not in seen:
            seen.append(item)
    return tuple(seen), None


def validate_state_dirs(raw: Any) -> tuple[tuple[str, ...] | None, str | None]:
    """Validate a ``state_dirs`` sequence of writable agent state directories.

    Refuses ``/``, ``$HOME``, anything resolving into ``~/.prometheus``,
    ``~/.ssh``, ``~/.gnupg``, ``~/.config/prometheus``, or the daemon
    config/data directories, and any ancestor that encompasses those
    directories. Returns ``(resolved_paths, None)`` or ``(None, reason)``.
    """
    if raw is None:
        return (), None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None, "state_dirs must be a list of directory paths"
    from prometheus.permissions.confinement import _path_is_relative_to, _paths_equal

    home = Path.home().resolve()
    fs_root = Path("/")
    forbidden = _forbidden_state_roots()
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            return None, "state_dirs entries must be non-empty path strings"
        expanded = Path(item).expanduser()
        if not expanded.is_absolute():
            return None, f"state_dir {item!r} must be an absolute or ~-prefixed path"
        resolved = expanded.resolve(strict=False)
        if _paths_equal(resolved, fs_root):
            return None, f"state_dir {item!r} resolves to filesystem root '/'"
        if _paths_equal(resolved, home):
            return None, f"state_dir {item!r} resolves to $HOME"
        for bad in forbidden:
            if _paths_equal(resolved, bad) or _path_is_relative_to(resolved, bad):
                return None, f"state_dir {item!r} resolves into forbidden directory {bad}"
            if _path_is_relative_to(bad, resolved):
                return None, f"state_dir {item!r} encompasses forbidden directory {bad}"
        resolved_str = str(resolved)
        if resolved_str not in out:
            out.append(resolved_str)
    return tuple(out), None


def registry_from_config(config: Mapping[str, Any] | None) -> dict[str, OutsideAgent]:
    """Read ``acp.clients`` — a mapping of
    ``name -> {command, description?, env?, state_dirs?}``.

    ``command`` may be a list (preferred) or a string (shlex-split, never
    shell-executed). A malformed entry — including any forbidden ``env`` name
    or forbidden ``state_dirs`` path — is skipped with nothing registered
    under its name: fail closed, an operator typo must not half-register.
    """
    section = (config or {}).get("acp")
    if not isinstance(section, Mapping):
        return {}
    clients = section.get("clients")
    if not isinstance(clients, Mapping):
        return {}
    out: dict[str, OutsideAgent] = {}
    for name, entry in clients.items():
        if not isinstance(name, str) or not name or not isinstance(entry, Mapping):
            continue
        command = entry.get("command")
        if isinstance(command, str):
            try:
                command = shlex.split(command)
            except ValueError:
                continue
        if not isinstance(command, (list, tuple)) or not command:
            continue
        if not all(isinstance(c, str) and c for c in command):
            continue
        if command[0].startswith("-"):
            log.warning("acp.clients.%s skipped: command[0] must not start with '-'", name)
            continue
        env_names, env_err = validate_env_names(entry.get("env"))
        if env_err is not None or env_names is None:
            log.warning("acp.clients.%s skipped: %s", name, env_err)
            continue
        state_dirs, state_err = validate_state_dirs(entry.get("state_dirs"))
        if state_err is not None or state_dirs is None:
            log.warning("acp.clients.%s skipped: %s", name, state_err)
            continue
        out[name] = OutsideAgent(
            name=name,
            command=tuple(command),
            description=str(entry.get("description", "") or ""),
            env=env_names,
            state_dirs=state_dirs,
        )
    return out


def resolve(registry: Mapping[str, OutsideAgent], name: str) -> OutsideAgent:
    agent = registry.get(name)
    if agent is None:
        raise UnknownAgent(name)
    return agent


def validate_private_paths(raw: Any) -> tuple[tuple[str, ...] | None, str | None]:
    """Validate ``acp.private_paths`` — operator-declared paths hidden from outside agents.

    Each entry must be an explicit absolute or ``~``-prefixed path (never ``/``
    or ``$HOME`` itself). Returns ``(resolved_paths, None)`` or ``(None, reason)``.
    """
    if raw is None:
        return (), None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return None, "acp.private_paths must be a list of paths"
    home = Path.home().resolve()
    fs_root = Path("/")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            return None, "acp.private_paths entries must be non-empty path strings"
        expanded = Path(item).expanduser()
        if not expanded.is_absolute():
            return None, f"private_path {item!r} must be an absolute or ~-prefixed path"
        resolved = expanded.resolve(strict=False)
        if resolved == fs_root:
            return None, f"private_path {item!r} resolves to filesystem root '/'"
        if resolved == home:
            return None, f"private_path {item!r} resolves to $HOME"
        resolved_str = str(resolved)
        if resolved_str not in out:
            out.append(resolved_str)
    return tuple(out), None


def private_paths_from_config(config: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Read and validate ``acp.private_paths`` (default ``[]``).

    Raises :class:`ValueError` on malformed config (fail closed so a typo
    never silently drops the operator's hidden paths).
    """
    section = (config or {}).get("acp")
    if section is None:
        return ()
    if not isinstance(section, Mapping):
        raise ValueError(f"acp section must be a mapping, got {type(section).__name__}")
    raw = section.get("private_paths", [])
    paths, err = validate_private_paths(raw)
    if err is not None or paths is None:
        raise ValueError(err or "invalid acp.private_paths")
    return paths


_configured_private_paths: tuple[str, ...] | None = None


def set_acp_private_paths(paths: Sequence[str | Path] | None) -> None:
    """Install the daemon's ``acp.private_paths`` (or ``None`` to fall back to config)."""
    global _configured_private_paths
    if paths is None:
        _configured_private_paths = None
        return
    validated, err = validate_private_paths([str(p) for p in paths])
    if err is not None or validated is None:
        raise ValueError(err or "invalid acp.private_paths")
    _configured_private_paths = validated


def current_acp_private_paths() -> tuple[str, ...]:
    """Return the active ``acp.private_paths`` from daemon state or loaded config.

    Raises :class:`ValueError` if the config file is unreadable/malformed or if
    ``acp.private_paths`` in config is invalid so callers fail closed instead of
    launching with the default empty list.
    """
    if _configured_private_paths is not None:
        return _configured_private_paths
    from prometheus.config.defaults import resolve_config_path
    from prometheus.config.load import ERROR_STATES, load_config_file

    loaded = load_config_file(
        resolve_config_path(),
        subsystem="acp_private_paths",
        substituting="refusing outside-agent launch (config unreadable or malformed)",
        explicit=False,
    )
    if loaded.state in ERROR_STATES:
        raise ValueError(
            f"config file {loaded.path} is {loaded.state} "
            f"({loaded.detail or 'cannot verify acp.private_paths'})"
        )
    if loaded.ok:
        raw_acp = loaded.data.get("acp")
        if raw_acp is not None and not isinstance(raw_acp, Mapping):
            raise ValueError(
                f"acp section in {loaded.path} must be a mapping, got {type(raw_acp).__name__}"
            )
    return private_paths_from_config({"acp": loaded.section("acp")})
