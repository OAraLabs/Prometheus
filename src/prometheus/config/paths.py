# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/config/paths.py
# License: MIT
# Modified: renamed .openharness → .prometheus, OPENHARNESS_* env vars → PROMETHEUS_*,
#           get_project_config_dir returns .prometheus/, added get_workspace_dir()

"""Path resolution for Prometheus configuration and data directories.

Follows XDG-like conventions with ~/.prometheus/ as the default base directory.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_BASE_DIR = ".prometheus"
_CONFIG_FILE_NAME = "settings.json"


def config_dir_path() -> Path:
    """Where the configuration directory IS. Creates nothing.

    Resolution order:
    1. PROMETHEUS_CONFIG_DIR environment variable
    2. ~/.prometheus/

    ⚠ Use this for QUESTIONS — "where would the config be?", "is there one?".
    Use :func:`get_config_dir` only when about to WRITE. Asking where a file
    lives is not a reason to create its directory, and one caller genuinely
    cannot afford it: ``web.setup_server.find_config_file`` runs BEFORE the
    daemon decides whether to enter setup mode, and setup mode must not create
    ``~/.prometheus`` state. That constraint used to be met by hand-rolling
    the resolution rather than calling the helper — which is how it became a
    fifth, separately-drifting copy of the config search order.
    """
    env_dir = os.environ.get("PROMETHEUS_CONFIG_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / _DEFAULT_BASE_DIR


def get_config_dir() -> Path:
    """Return the configuration directory, creating it if needed.

    Resolution order:
    1. PROMETHEUS_CONFIG_DIR environment variable
    2. ~/.prometheus/

    The location itself comes from :func:`config_dir_path`; this adds the
    ``mkdir``. Callers that only want the location should use that instead.
    """
    config_dir = config_dir_path()
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir


def get_config_file_path() -> Path:
    """Return the path to the main settings file (~/.prometheus/settings.json)."""
    return get_config_dir() / _CONFIG_FILE_NAME


def data_dir_path() -> Path:
    """Where the data directory IS. Creates nothing — see :func:`config_dir_path`.

    Resolution order:
    1. PROMETHEUS_DATA_DIR environment variable
    2. ~/.prometheus/data/
    """
    env_dir = os.environ.get("PROMETHEUS_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return config_dir_path() / "data"


def get_data_dir() -> Path:
    """Return the data directory for caches, history, etc., creating it if needed.

    The location comes from :func:`data_dir_path`; this adds the ``mkdir``.
    """
    data_dir = data_dir_path()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_devices_db_path() -> Path:
    """Enrolled API devices (GRAFT-MOBILE-BRIDGE 1). Its own small file, NOT
    lcm.db — auth material and conversation memory have different lifecycles
    and different backup/wipe expectations."""
    return get_data_dir() / "devices.db"


def get_logs_dir() -> Path:
    """Return the logs directory.

    Resolution order:
    1. PROMETHEUS_LOGS_DIR environment variable
    2. ~/.prometheus/logs/
    """
    env_dir = os.environ.get("PROMETHEUS_LOGS_DIR")
    if env_dir:
        logs_dir = Path(env_dir)
    else:
        logs_dir = get_config_dir() / "logs"

    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def get_sessions_dir() -> Path:
    """Return the session storage directory."""
    sessions_dir = get_data_dir() / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    return sessions_dir


def get_tasks_dir() -> Path:
    """Return the background task output directory."""
    tasks_dir = get_data_dir() / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    return tasks_dir


def get_feedback_dir() -> Path:
    """Return the feedback storage directory."""
    feedback_dir = get_data_dir() / "feedback"
    feedback_dir.mkdir(parents=True, exist_ok=True)
    return feedback_dir


def get_feedback_log_path() -> Path:
    """Return the feedback log file path."""
    return get_feedback_dir() / "feedback.log"


def get_cron_registry_path() -> Path:
    """Return the cron registry file path."""
    return get_data_dir() / "cron_jobs.json"


def get_kanban_db_path() -> Path:
    """Return the Kanban (projects/stories board) SQLite database path."""
    return get_data_dir() / "kanban.db"


def get_tasks_db_path() -> Path:
    """Return the managed-task durable store SQLite database path.

    Separate from :func:`get_tasks_dir` (which holds per-task ``.log`` output
    files): this DB persists ``TaskRecord`` rows so the supervisor can resume
    or reap ``running`` tasks across a daemon restart.
    """
    return get_data_dir() / "tasks.db"


# ---------------------------------------------------------------------------
# LCM DATABASE — THE single resolution point.
#
# Before 2026-08-12 four sites named this file and they did not agree. Three
# private ``_default_db_path()`` copies (``memory/lcm_conversation_store.py``,
# ``memory/lcm_summary_store.py``, ``coordinator/divergence.py``) returned
# ``get_config_dir() / "lcm.db"``, while ``LCMEngine`` passed
# ``get_data_dir() / "lcm.db"`` explicitly to the two stores it builds.
#
# So "the shared lcm.db" — a phrase in all three class docstrings — was TWO
# files: conversations and summaries in ``data/``, checkpoints in the config
# root. ``CheckpointStore()`` is bare-constructed at daemon start regardless of
# ``divergence.enabled``, so every install grows the config-root file whether or
# not the feature is on.
#
# Which location is correct was never ambiguous: LCMConversationStore's own
# schema creates the ``checkpoints`` table (lcm_conversation_store.py, "Checkpoint
# table for divergence detection"), in the data-dir file, and CheckpointStore's
# docstring says it "uses the same database as LCMConversationStore and
# LCMSummaryStore to keep all conversation state in one place." The intent was
# always one file in ``data/``; only the checkpoint writer's default disagreed.
#
# Everything now reads through here. No consumer keeps a fallback, and
# ``tests/test_lcm_db_path_resolution.py`` fails the build on a re-derived path.
# ---------------------------------------------------------------------------

_LCM_DB_NAME = "lcm.db"


def get_lcm_db_path() -> Path:
    """Return the LCM database path (``<data dir>/lcm.db``).

    One file, three table families: conversation messages
    (:class:`~prometheus.memory.lcm_conversation_store.LCMConversationStore`),
    the summary DAG (:class:`~prometheus.memory.lcm_summary_store.LCMSummaryStore`)
    and divergence checkpoints
    (:class:`~prometheus.coordinator.divergence.CheckpointStore`).

    Callers that need a different file — tests, the gym, per-run sandboxes —
    pass ``db_path`` explicitly. This is only the default.
    """
    return get_data_dir() / _LCM_DB_NAME


def lcm_db_path() -> Path:
    """Where :func:`get_lcm_db_path` resolves, creating nothing.

    For readers that must leave no directory behind when there is no store
    yet — ``oara gepa dry-run`` reports on a box without creating state on it.
    """
    return data_dir_path() / _LCM_DB_NAME


def lcm_db_path_in(directory: Path) -> Path:
    """Return the LCM database path inside an isolated *directory* (e.g. a bot memory dir)."""
    return Path(directory) / _LCM_DB_NAME


def get_legacy_lcm_db_path() -> Path:
    """Return the pre-2026-08-12 config-root ``lcm.db``.

    NOT a location anything writes to any more. It exists so the one reader
    that must still know about it — ``prometheus reset-data``, which promises
    to delete all user data — can clean up a file left behind on installs that
    predate the single-resolution-point fix. ``checkpoints.messages_json``
    holds full conversation messages, so a forgotten file here is a privacy
    miss, not just clutter.

    Deliberately NOT migrated into :func:`get_lcm_db_path`'s file: see the
    FL-3 PR body for the trade, and ``tests/test_lcm_db_path_resolution.py``
    for the test that pins the decision as deliberate.
    """
    return get_config_dir() / _LCM_DB_NAME


def legacy_lcm_db_path() -> Path:
    """Where :func:`get_legacy_lcm_db_path` resolves, creating nothing.

    ``oara scrub`` reads the legacy file too (its ``checkpoints`` table can hold
    conversation messages), and its dry run must leave no directory behind.
    """
    return config_dir_path() / _LCM_DB_NAME


def get_project_config_dir(cwd: str | Path) -> Path:
    """Return the per-project .prometheus directory."""
    project_dir = Path(cwd).resolve() / ".prometheus"
    project_dir.mkdir(parents=True, exist_ok=True)
    return project_dir


def get_project_issue_file(cwd: str | Path) -> Path:
    """Return the per-project issue context file."""
    return get_project_config_dir(cwd) / "issue.md"


def get_project_pr_comments_file(cwd: str | Path) -> Path:
    """Return the per-project PR comments context file."""
    return get_project_config_dir(cwd) / "pr_comments.md"


def get_workspace_dir() -> Path:
    """Return the agent workspace directory (~/.prometheus/workspace)."""
    env_dir = os.environ.get("PROMETHEUS_WORKSPACE_DIR")
    if env_dir:
        workspace_dir = Path(env_dir)
    else:
        workspace_dir = get_config_dir() / "workspace"

    workspace_dir.mkdir(parents=True, exist_ok=True)
    return workspace_dir


def node_dir_path() -> Path:
    """Where the node-identity directory IS. Creates nothing.

    ``PROMETHEUS_NODE_DIR``, else ``<config dir>/node``. Use this for QUESTIONS ("is there a key
    yet?"), and :func:`get_node_dir` only when about to write: an unauthenticated request that asks
    where a key lives must not create the directory it lives in.
    """
    env_dir = os.environ.get("PROMETHEUS_NODE_DIR")
    return Path(env_dir) if env_dir else config_dir_path() / "node"


def get_node_dir() -> Path:
    """Return the node-identity directory (~/.prometheus/node), mode 0700.

    NODE-owned state (FOUNDATION Part 3.4): the Ed25519 keypair that names
    this machine. Never copied to another machine — that is the entire
    reason it has its own directory instead of sitting beside the
    instance-owned files. ``prometheus reset-data`` deliberately does not
    touch it: it is identity, not data.

    0700 because it holds private-key material; the mode is enforced only
    at creation (a deliberate later chmod by the operator is theirs to own).
    """
    node_dir = node_dir_path()

    if not node_dir.exists():
        node_dir.mkdir(parents=True)
        node_dir.chmod(0o700)
    return node_dir


def get_documents_dir() -> Path:
    """Return the confined documents-editor root (~/.prometheus/documents).

    The Documents Editor (daemon docs service + Beacon panel) may only read,
    save, and edit files resolving UNDER this root. It is a sibling of the
    coding-mode jail (~/.prometheus/coding) — a dedicated, confined tree, NOT
    the user's real ~/Documents (a v1 safety decision: a surprise-free root
    inside the daemon's own data area). Repointable via PROMETHEUS_DOCUMENTS_DIR
    or the config ``documents.root`` key.

    Resolution order:
    1. PROMETHEUS_DOCUMENTS_DIR environment variable
    2. ~/.prometheus/documents/
    """
    env_dir = os.environ.get("PROMETHEUS_DOCUMENTS_DIR")
    if env_dir:
        documents_dir = Path(env_dir)
    else:
        documents_dir = get_config_dir() / "documents"

    documents_dir.mkdir(parents=True, exist_ok=True)
    return documents_dir


# ---------------------------------------------------------------------------
# Wiki root — THE single resolution point.
#
# Before 2026-08-02 nine call sites derived this path independently, in three
# different ways: six as ``get_config_dir() / "wiki"``, three as
# ``Path.home() / ".prometheus" / "wiki"`` (which ignores PROMETHEUS_CONFIG_DIR
# entirely, so a non-default config dir split the wiki in two — the compiler
# wrote one tree while Beacon's /api/wiki and both Telegram surfaces read
# another), and one shell script as ``${PROMETHEUS_WIKI:-$HOME/.prometheus/wiki}``.
#
# Everything now reads through here. No consumer keeps a fallback.
# ---------------------------------------------------------------------------

_wiki_root_override: Path | None = None


def set_wiki_root(root: str | Path | None) -> None:
    """Pin the wiki root for this process (called once at daemon start).

    Exists because :class:`~prometheus.tools.builtin.wiki_query.WikiQueryTool`
    resolves the root inside ``execute()`` rather than ``__init__`` — it is
    registered with no arguments, so it cannot be handed the root at
    construction the way the other three consumers are. Mirrors the existing
    ``set_wiki_compiler`` / ``set_wiki_linter`` idiom in ``daemon.py``.

    Passing ``None`` clears the override (used by tests).
    """
    global _wiki_root_override
    _wiki_root_override = Path(root).expanduser() if root is not None else None


def resolve_wiki_root(config: dict | None = None) -> Path:
    """Resolve the wiki root from config, env, then the default.

    Resolution order:
    1. ``wiki.root`` in the supplied config mapping
    2. ``PROMETHEUS_WIKI`` environment variable
    3. ``get_config_dir() / "wiki"``

    Pure: does not read or mutate the process-wide override, and — unlike the
    other directory helpers here — **does not create the directory**. Several
    consumers branch on ``wiki_root.exists()`` to detect "no wiki compiled
    yet"; creating it would silently change that behaviour.
    """
    if config:
        configured = (config.get("wiki") or {}).get("root")
        if configured:
            return Path(str(configured)).expanduser()
    env_dir = os.environ.get("PROMETHEUS_WIKI")
    if env_dir:
        return Path(env_dir).expanduser()
    return get_config_dir() / "wiki"


def get_wiki_root() -> Path:
    """Return the wiki root: the pinned override, else env, else the default.

    This is the function every consumer calls. Out of the box — no override
    pinned, no ``PROMETHEUS_WIKI`` set, no ``wiki.root`` key — it returns
    ``get_config_dir() / "wiki"``, exactly what the nine sites it replaced
    resolved to.
    """
    if _wiki_root_override is not None:
        return _wiki_root_override
    return resolve_wiki_root()


# ---------------------------------------------------------------------------
# BRAIN VAULT root — the second brain (~/brain-vault)
#
# A SECOND, SEPARATE root. It is NOT the Prometheus wiki: that one lives under
# ``get_wiki_root()`` (default ``~/.prometheus/wiki``) and is a machine-owned
# projection of ``memory.db``. The brain vault is a git repo of hand- and
# ingest-compiled knowledge with its own zone rules (its BRAIN.md §1), and
# conflating the two would let a writer aimed at one land in the other.
# Whether the Prometheus wiki eventually becomes a zone inside the vault is
# explicitly DEFERRED — until then they are two roots and two idioms.
#
# NAMING: everything user-facing says "brain vault", never bare "vault".
# ``symbiote.backup.vault_root`` already exists and means something entirely
# different (snapshot storage), and one word meaning two things in one config
# file is the collision class that has already cost a session.
# ---------------------------------------------------------------------------

_vault_root_override: Path | None = None

_DEFAULT_VAULT_DIR = "brain-vault"


def set_vault_root(root: str | Path | None) -> None:
    """Pin the brain-vault root for this process (called once at daemon start).

    Same reason as :func:`set_wiki_root`: the vault tools are registered with
    no arguments and resolve the root inside ``execute()``, so they cannot be
    handed it at construction.

    Passing ``None`` clears the override (used by tests).
    """
    global _vault_root_override
    _vault_root_override = Path(root).expanduser() if root is not None else None


def resolve_vault_root(config: dict | None = None) -> Path:
    """Resolve the brain-vault root from config, env, then the default.

    Resolution order:
    1. ``vault.root`` in the supplied config mapping
    2. ``PROMETHEUS_VAULT`` environment variable
    3. ``Path.home() / "brain-vault"``

    Pure: does not read or mutate the process-wide override, and — like
    :func:`resolve_wiki_root` and unlike the other helpers here — **does not
    create the directory**. An absent vault is a real, reportable state
    ("the brain vault is not present at X"), and creating an empty one would
    convert that loud failure into a silent no-results.
    """
    if config:
        configured = (config.get("vault") or {}).get("root")
        if configured:
            return Path(str(configured)).expanduser()
    env_dir = os.environ.get("PROMETHEUS_VAULT")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / _DEFAULT_VAULT_DIR


def get_vault_root() -> Path:
    """Return the brain-vault root: pinned override, else env, else default.

    This is the function every consumer calls. There is exactly one other way
    to name this location and it is a bug — see
    ``tests/test_vault_root_resolution.py``, which fails the build on a
    re-derived root.
    """
    if _vault_root_override is not None:
        return _vault_root_override
    return resolve_vault_root()


# ---------------------------------------------------------------------------
# REFERENCE LIBRARIES — multi-root read-only attachment (libraries: list)
#
# Allows a Prometheus instance to mount 0, 1, or N named read-only Reference
# Libraries (Obsidian vaults, curated doc trees, playbooks) without conflating
# them with Prometheus's own writable Memory (memory.db / wiki_root).
# Backwards-compatible: when `libraries:` is not configured, falls back to the
# single `vault.root` / PROMETHEUS_VAULT / ~/brain-vault root as "default".
# ---------------------------------------------------------------------------

_LIBRARY_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")

# Names a library may not take: ``memory`` is how recall and brain search tag Prometheus's own memory, and
# ``default`` is the implicit single vault.
_RESERVED_LIBRARY_NAMES = frozenset({"memory", "default"})

# Trees under the home folder that a library may not be, sit inside, or contain: credentials, keys, tokens,
# browser and mail data, and Prometheus's own state. Compared without case (a case-insensitive disk reads
# ``~/.SSH`` as ``~/.ssh``). The read floor (``safe_fs.read_floor_entries``) is checked as well, at
# configuration and again on every read.
_FORBIDDEN_HOME_TREES: tuple[str, ...] = (
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".oara", ".secrets", ".password-store",
    ".netrc", ".config", ".prometheus", ".local/share/prometheus", ".local/share/keyrings", ".mozilla",
    ".thunderbird", ".claude", ".cloudflared", "snap",
    "Library/Keychains", "Library/Cookies", "Library/Mail", "Library/Messages", "Library/Safari",
    "Library/LaunchAgents", "Library/Group Containers", "Library/Application Support/Prometheus",
    "Library/Application Support/Google", "Library/Application Support/Firefox",
    "Library/Application Support/BraveSoftware", "Library/Application Support/Microsoft Edge",
)

# System trees a library may not be, sit inside, or contain.
_FORBIDDEN_SYSTEM_TREES: tuple[str, ...] = (
    "/etc", "/private/etc", "/root", "/var/root", "/private/var/root", "/var/db", "/private/var/db",
    "/proc", "/sys", "/dev", "/boot", "/System", "/Library/Keychains", "/usr", "/bin", "/sbin",
)


def _folded(path: Path) -> Path:
    return Path(str(path).casefold())


@dataclass(frozen=True)
class ReferenceLibrary:
    """One named read-only Reference Library attached to this Prometheus instance.

    ``sensitive`` defaults to ``True`` (fail-closed): held origins such as
    ``voice_box``, ``*_ptt``, and ``glasses`` may only search or read libraries
    explicitly marked ``sensitive: false``.
    """

    name: str
    path: Path
    description: str = ""
    sensitive: bool = True


_libraries_override: tuple[ReferenceLibrary, ...] | None = None


def set_libraries(libraries: list[ReferenceLibrary] | tuple[ReferenceLibrary, ...] | None) -> None:
    """Pin the process-wide list of read-only Reference Libraries at daemon start.

    Passing ``None`` clears the override (used by tests).
    """
    global _libraries_override
    _libraries_override = tuple(libraries) if libraries is not None else None


def library_path_problem(
    path: str | Path,
    *,
    home: Path | None = None,
    prometheus_dir: Path | None = None,
    floor_entries: Iterable[str] | None = None,
) -> str | None:
    """Why *path* (resolved, links followed) may not be a reference library, or None.

    *floor_entries* is the read floor to check against (default: ``safe_fs.read_floor_entries()`` as it is now).
    A caller on a hot path passes the list it already holds, so the compiled deny plan is reused.

    Refused: the filesystem root, the home folder and anything above it; a credentials, key, browser or
    Prometheus-state tree (``_FORBIDDEN_HOME_TREES``, ``_FORBIDDEN_SYSTEM_TREES``, the Prometheus config
    and data folders); anything inside one of those or containing one; anything the read floor refuses.
    """
    resolved = Path(path).expanduser().resolve()
    home_dir = (home or Path.home()).expanduser().resolve()
    folded = _folded(resolved)
    if folded == _folded(Path(resolved.anchor or "/")):
        return "the filesystem root is forbidden"
    if _folded(home_dir).is_relative_to(folded):
        return "the home folder, or a folder above it, is forbidden"

    forbidden: list[tuple[str, Path]] = [(f"~/{rel}", home_dir / rel) for rel in _FORBIDDEN_HOME_TREES]
    forbidden += [(tree, Path(tree)) for tree in _FORBIDDEN_SYSTEM_TREES]
    forbidden.append(("the Prometheus config dir", prometheus_dir or config_dir_path()))
    if prometheus_dir is None:
        forbidden.append(("the Prometheus data dir", data_dir_path()))
    for label, target in forbidden:
        for spelling in {target.expanduser(), target.expanduser().resolve()}:
            t = _folded(spelling)
            if folded == t or folded.is_relative_to(t):
                return f"inside forbidden {label} ({spelling})"
            if t.is_relative_to(folded):
                return f"contains forbidden {label} ({spelling})"

    from prometheus.security import safe_fs
    from prometheus.security.path_guard import denying_entry

    entry = denying_entry(resolved, safe_fs.read_floor_entries() if floor_entries is None else floor_entries)
    if entry is not None:
        return f"Prometheus never reads it for a tool ({entry})"
    return None


def validate_library_path(
    path: str | Path,
    *,
    home: Path | None = None,
    prometheus_dir: Path | None = None,
) -> Path:
    """Resolve *path* (following links) and raise ``ValueError`` when :func:`library_path_problem` refuses it."""
    resolved = Path(path).expanduser().resolve()
    why = library_path_problem(resolved, home=home, prometheus_dir=prometheus_dir)
    if why is not None:
        raise ValueError(f"Refused library path {resolved}: {why}")
    return resolved


def resolve_libraries(config: dict | None = None, *, errors: list[str] | None = None) -> list[ReferenceLibrary]:
    """Resolve read-only Reference Libraries from ``libraries:`` or ``vault.root``.

    Pure: does not mutate process globals and never creates directories. A bad entry raises ``ValueError``;
    with *errors*, it is left out and its reason appended instead, so the daemon and the CLI both start with
    the libraries that are fine and say which were not attached.
    """
    raw_libs = (config or {}).get("libraries")
    out: list[ReferenceLibrary] = []
    seen: set[str] = set()

    if isinstance(raw_libs, list) and raw_libs:
        for entry in raw_libs:
            try:
                lib = _library_entry(entry, seen)
            except ValueError as exc:
                if errors is None:
                    raise
                errors.append(str(exc))
                continue
            if lib is not None:
                out.append(lib)
                seen.add(lib.name)

    if out or (isinstance(raw_libs, list) and raw_libs):
        # Libraries were configured: what is valid of them, and never the default vault in their place.
        return out

    # Backwards-compatible single-vault fallback (sensitive by default unless explicitly false)
    vault_sensitive = ((config or {}).get("vault") or {}).get("sensitive", True) is not False
    return [ReferenceLibrary(name="default", path=resolve_vault_root(config), sensitive=vault_sensitive)]


def _library_entry(entry: object, seen: set[str]) -> ReferenceLibrary | None:
    """One ``libraries:`` entry, validated; None for a disabled or non-mapping entry."""
    if not isinstance(entry, dict) or entry.get("enabled", True) is False:
        return None
    name = str(entry.get("name") or "").strip().lower()
    if not _LIBRARY_NAME_RE.match(name):
        raise ValueError(f"Invalid reference library name {name!r}: must match {_LIBRARY_NAME_RE.pattern}")
    if name in _RESERVED_LIBRARY_NAMES:
        raise ValueError(f"Reference library name {name!r} is reserved")
    if name in seen:
        raise ValueError(f"Duplicate reference library name: {name!r}")
    raw_path = entry.get("path")
    if not raw_path:
        raise ValueError(f"Reference library {name!r} is missing required 'path'")
    try:
        path = validate_library_path(str(raw_path))
    except (RuntimeError, OSError) as exc:   # `~nosuchuser/...`, a loop of links: a bad entry, like the rest
        raise ValueError(f"Reference library {name!r}: path {raw_path!r} could not be resolved ({exc})") from exc
    return ReferenceLibrary(
        name=name,
        path=path,
        description=str(entry.get("description") or "").strip(),
        sensitive=entry.get("sensitive", True) is not False,
    )


def held_run_sensitive_roots() -> tuple[Path, ...]:
    """The folders of sensitive libraries when this run is HELD (a voice box, push-to-talk device, glasses, or
    any device the owner holds to a profile), else ``()``.

    The gate and the grep/glob prune refuse these for a held run, so a voice device cannot read a sensitive
    library with ``read_file``, ``grep`` or ``glob`` when ``vault_read`` refuses it.
    """
    if not run_is_held():
        return ()
    return tuple(lib.path for lib in get_libraries() if lib.sensitive)


def run_is_held() -> bool:
    """Whether this run is HELD: the owner holds its device to a profile, or it comes from a voice box,
    push-to-talk device or glasses (an ``origin:`` profile). Read from ``RUN_PROFILE``, which the loop sets from
    the device's credential, never from anything the model or the prompt says."""
    from prometheus.config.profiles import RUN_PROFILE

    prof = RUN_PROFILE.get()
    if prof is None:
        return False
    return bool(getattr(prof, "held", False) or str(getattr(prof, "name", "") or "").startswith("origin:"))


# The words a held run sees when it may not start a shell, a worker or a scheduled job. They name no library: a held
# run must not learn that a sensitive one is attached (the vault and file tools hold to the same rule).
HELD_RUN_START_REFUSED = "Shell commands, workers and scheduled jobs are not available from this device."


def held_run_start_refusal() -> str | None:
    """Why this run may not start a shell, a worker process or a scheduled job, or None.

    Each of those runs outside the hold: a shell reads files past the gate's path checks (``cat``, a script), a
    worker is a separate process with every tool, and a scheduled job runs later with no hold at all. So on a held
    run any of them could read a sensitive library that ``read_file``, ``grep``, ``glob`` and ``vault_read``
    refuse. While any sensitive library is attached, a held run starts none of them: the bash tool, the task
    manager's model-written shell commands, ``spawn_refusal`` (``task_create``, ``sessions_spawn``) and
    ``cron_create`` all refuse with these words.
    """
    return HELD_RUN_START_REFUSED if held_run_sensitive_roots() else None


def held_sensitive_entry(path: str | Path) -> Path | None:
    """The sensitive library folder that holds *path* (resolved) on a held run, or None."""
    roots = held_run_sensitive_roots()
    if not roots:
        return None
    from prometheus.security.path_guard import denying_entry

    hit = denying_entry(str(path), [str(r) for r in roots])
    return Path(hit) if hit is not None else None


def get_libraries() -> list[ReferenceLibrary]:
    """Return attached Reference Libraries: pinned override, else single vault root."""
    if _libraries_override is not None:
        return list(_libraries_override)
    return [ReferenceLibrary(name="default", path=get_vault_root())]


def get_artifacts_dir() -> Path:
    """Return the agent's artifact OUTBOX (~/.prometheus/files).

    The delivery boundary for files the agent produces FOR the human: anything
    saved here is published — indexed by /api/artifacts and downloadable by
    remote clients (Beacon's chat download chips). Nothing outside it is ever
    served, so the agent controls exactly what crosses the wire by choosing
    where it writes. Sibling of the workspace (agent working files) and the
    documents root (editor surface); ~/.prometheus/files is where the agent
    already saves deliverables by convention.

    Resolution order:
    1. PROMETHEUS_ARTIFACTS_DIR environment variable
    2. ~/.prometheus/files/
    """
    env_dir = os.environ.get("PROMETHEUS_ARTIFACTS_DIR")
    if env_dir:
        artifacts_dir = Path(env_dir)
    else:
        artifacts_dir = get_config_dir() / "files"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir
