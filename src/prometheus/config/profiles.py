"""Agent profiles — configurable presets that control which bootstrap files,
tools, and subsystems load for a given session.

Builtin profiles are hardcoded. Custom profiles are loaded from YAML files
in ``~/.prometheus/profiles/``. Custom profiles with the same name as a
builtin override it.
"""

from __future__ import annotations

from collections.abc import Callable

import contextvars
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from prometheus.config.paths import get_config_dir

log = logging.getLogger(__name__)

_PROFILES_DIR = "profiles"


@dataclass
class AgentProfile:
    """A named configuration preset controlling context loading."""

    name: str
    description: str = ""
    bootstrap_files: list[str] = field(default_factory=lambda: ["SOUL.md", "AGENTS.md", "ANATOMY.md"])
    tools: list[str] | None = None          # None = all tools
    exclude_tools: list[str] = field(default_factory=list)
    subsystems: dict[str, bool] = field(default_factory=dict)
    max_tool_schemas: int | None = None
    # Set on the copy ActiveProfileState.get returns for a run the operator HOLDS to this profile (a held
    # device's session). A hold has no fallback that widens it: the loop's "matches no tool, so ignore it"
    # rule, meant for a mistyped profile, does not apply, and a run that cannot resolve its hold gets none.
    held: bool = False
    # True only for a CUSTOM profile whose YAML has the ``bootstrap_files`` key. A run the operator HOLDS to a profile
    # loads only files its profile named: the default list above is the OWNER's three files, and the builtins
    # list the owner's persona and instructions (``assistant`` its AGENTS.md); a profile that merely did not say,
    # or a builtin, must not hand them to a restricted caller.
    bootstrap_declared: bool = False
    # True ONLY on an in-memory profile constructed by ``build_bot_loop_context`` to hold a bot to
    # ``manifest.profile ∩ manifest.allowed_tools`` (never parsed from YAML). Keeps fail-closed tool
    # holding while still allowing the bot to read its own isolated memory namespace.
    bot_owned: bool = False
    # Optional fail-closed allowlist for MCP tools (``mcp__*``). None = no extra MCP restriction
    # beyond ``tools`` / ``exclude_tools``; a list (including ``[]``) permits ONLY listed ``mcp__*``
    # names even when ``tools`` is None (e.g. ``profile: full``) or a connector registers new tools
    # mid-turn. Never parsed from YAML — populated only by ``_build_bot_profile``.
    allowed_mcp_tools: list[str] | None = None


# ------------------------------------------------------------------
# Builtin profiles
# ------------------------------------------------------------------
#
# Every name in a ``tools`` list must be a REGISTERED tool name —
# tests/test_profile_wiring.py pins each one to the registry the daemon
# actually builds (with a documented carve-out for conditionally-registered
# tools like "lsp", which run_daemon registers only when lsp.enabled). The
# original lists said file_read/file_write/file_edit for tools registered
# as read_file/write_file/edit_file, and nothing could catch it: the filter
# these lists feed had no caller, so there was no far side for a test to
# stand on. Wrong from birth, discovered the day the selector was wired
# (survey, 2026-08-11). A name that is REGISTERED-but-absent simply drops
# out of the intersection at advertisement time — conditional tools in a
# profile are harmless when their condition is off.

_BUILTINS: dict[str, AgentProfile] = {
    "full": AgentProfile(
        name="full",
        description="All capabilities enabled. Default for Telegram assistant mode.",
        bootstrap_files=["SOUL.md", "AGENTS.md", "ANATOMY.md"],
        tools=None,
        exclude_tools=[],
        subsystems={"sentinel": True, "wiki": True, "cron": True, "learning": True},
    ),
    "coder": AgentProfile(
        name="coder",
        description="Focused coding. Lean context, fast tool calls.",
        bootstrap_files=["SOUL.md"],
        tools=[
            "bash", "read_file", "write_file", "edit_file", "grep", "glob",
            "todo_write", "task_create", "agent", "lsp",
        ],
        exclude_tools=[],
        subsystems={"sentinel": False, "wiki": False, "cron": False, "learning": False},
    ),
    "research": AgentProfile(
        name="research",
        description="Knowledge retrieval and synthesis. No file mutations.",
        bootstrap_files=["SOUL.md"],
        tools=[
            "wiki_query", "wiki_compile", "lcm_grep", "lcm_expand",
            "lcm_describe", "lcm_expand_query", "read_file", "grep", "glob",
        ],
        exclude_tools=[],
        subsystems={"sentinel": False, "wiki": True, "cron": False, "learning": False},
    ),
    "assistant": AgentProfile(
        name="assistant",
        description="Conversational assistant. Memory-rich, tool-light.",
        bootstrap_files=["SOUL.md", "AGENTS.md"],
        tools=[
            "wiki_query", "lcm_grep", "read_file", "bash", "cron_list",
            "sentinel_status", "todo_write",
        ],
        exclude_tools=[],
        subsystems={"sentinel": True, "wiki": True, "cron": True, "learning": True},
    ),
    "minimal": AgentProfile(
        name="minimal",
        description="Maximum context for conversation. Almost no tool overhead.",
        bootstrap_files=["SOUL.md"],
        tools=["bash", "read_file"],
        exclude_tools=[],
        subsystems={"sentinel": False, "wiki": False, "cron": False, "learning": False},
    ),
    "symbiote": AgentProfile(
        name="symbiote",
        description="GitHub research and code assimilation. Scout, harvest, graft.",
        bootstrap_files=["SOUL.md"],
        tools=[
            "github_search",
            "symbiote_scout", "symbiote_harvest", "symbiote_graft",
            "symbiote_status",
            "bash", "read_file", "write_file", "edit_file", "grep", "glob",
        ],
        exclude_tools=[],
        subsystems={"sentinel": False, "wiki": False, "cron": False, "learning": False},
    ),
}


# ------------------------------------------------------------------
# ProfileStore
# ------------------------------------------------------------------


def profiles_dir() -> Path:
    """Where custom profiles live: ``~/.prometheus/profiles/``. Creates nothing.

    A profile's YAML and the bootstrap files a run HELD to it reads are both here, one folder that every write
    floor (Seatbelt, AppArmor, the gate) already keeps a model-written shell out of.
    """
    from prometheus.config.paths import config_dir_path

    return config_dir_path() / _PROFILES_DIR


class ProfileStore:
    """Load builtin and custom profiles."""

    def __init__(self, custom_dir: Path | None = None) -> None:
        self._profiles: dict[str, AgentProfile] = dict(_BUILTINS)
        self._custom_dir = custom_dir or (get_config_dir() / _PROFILES_DIR)
        self._custom_dir.mkdir(parents=True, exist_ok=True)
        self._load_custom_profiles()

    def get(self, name: str) -> AgentProfile | None:
        return self._profiles.get(name)

    def list_profiles(self) -> list[AgentProfile]:
        return sorted(self._profiles.values(), key=lambda p: p.name)

    def names(self) -> list[str]:
        return sorted(self._profiles.keys())

    def _load_custom_profiles(self) -> None:
        for path in self._custom_dir.glob("*.yaml"):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or "name" not in data:
                    continue
                profile = AgentProfile(
                    name=data["name"],
                    description=data.get("description", ""),
                    bootstrap_files=data.get("bootstrap_files", ["SOUL.md", "AGENTS.md", "ANATOMY.md"]),
                    tools=data.get("tools"),
                    exclude_tools=data.get("exclude_tools", []),
                    subsystems=data.get("subsystems", {}),
                    max_tool_schemas=data.get("max_tool_schemas"),
                    bootstrap_declared="bootstrap_files" in data,
                )
                self._profiles[profile.name] = profile
            except Exception:
                log.warning("Failed to load custom profile: %s", path)


def get_profile_store() -> ProfileStore:
    """Return a ProfileStore using the default config directory."""
    return ProfileStore()


class ActiveProfileState:
    """The ONE holder for which profile is currently active.

    Every surface converges here: ``profiles.default`` seeds it at daemon
    start, ``/profile <name>`` (telegram/slack/discord) and Beacon's
    ``PUT /api/profiles/active`` mutate it, and both loop constructions
    resolve through :meth:`get` PER RUN — so a switch affects the very next
    turn with no restart and no reconstruction. Before this existed, each
    gateway stored the switched name on itself and nothing ever read it
    back; the selector survey (2026-08-11) found the whole profile
    mechanism was a label.

    State is a single profile-name string (attribute reads/writes are
    atomic), so concurrent turns need no lock; a mid-switch run resolves
    whichever name was current when its advertisement froze.
    """

    def __init__(
        self,
        store: ProfileStore,
        default_name: str = "full",
        session_lookup: "Callable[[str], str | None] | None" = None,
    ) -> None:
        self._store = store
        # Optional per-session binding, injected rather than imported: this module is
        # config and must not reach into memory/. PUBLIC and settable because the daemon
        # constructs this state hundreds of lines before the LCM store exists, so the
        # lookup is attached late — the same shape as session_manager.lcm_engine.
        # Without it every session follows the global name: exactly the old behaviour.
        self.session_lookup = session_lookup
        # The profile a session's runs are HELD to (its owner device's hold, web/launcher.py wires
        # DeviceStore.session_hold), or None. Attached late for the same reason as session_lookup.
        self.session_hold: Callable[[str], str | None] | None = None
        self._name = default_name if store.get(default_name) else "full"
        # Names already warned about, so a bound-but-deleted profile logs once, not per turn.
        self._warned_missing: set[str] = set()
        if self._name != default_name:
            log.warning(
                "profiles.default names unknown profile %r — using 'full'",
                default_name,
            )

    @property
    def name(self) -> str:
        return self._name

    def set(self, name: str) -> AgentProfile | None:
        """Switch to *name* if it exists; returns the profile, or None
        (state unchanged) for an unknown name."""
        profile = self._store.get((name or "").strip())
        if profile is not None:
            self._name = profile.name
        return profile

    def get(self, session_id: str | None = None) -> AgentProfile | None:
        """The profile for this run, resolved fresh so custom-profile edits and
        store reloads are honored.

        A session's OWN binding wins over the daemon-wide name. The argument is
        optional so every existing caller — three gateways and both loop
        constructions — keeps working unchanged and simply gets the global answer.

        An unknown bound name falls back to the global profile and says so once:
        a profile can be deleted or renamed after a session was bound to it, and
        the alternatives are both worse than falling back. Advertising NO tools
        would break the session silently; trusting the dangling name would filter
        the catalog against a profile that no longer exists.
        """
        held = self.held(session_id)
        if held is not None:
            return held
        if session_id and self.session_lookup is not None:
            try:
                bound = self.session_lookup(session_id)
            except Exception:
                log.warning("session profile lookup failed for %s", session_id, exc_info=True)
                bound = None
            if bound:
                profile = self._store.get(bound)
                if profile is not None:
                    return profile
                if bound not in self._warned_missing:
                    self._warned_missing.add(bound)
                    log.warning(
                        "session %s is bound to unknown profile %r — falling back to %r",
                        session_id, bound, self._name,
                    )
        return self._store.get(self._name)

    def held(self, session_id: str | None) -> AgentProfile | None:
        """The profile a run under *session_id* is held to, marked ``held``; None when it is not held.

        A hold wins over the session's own binding and the daemon-wide name, and it never falls back to
        either: a held profile that no longer exists, or a hold that cannot be read, gives the run NO tools.
        Falling back would hand a device that must stay read-only the instance's full profile.
        """
        if not session_id or self.session_hold is None:
            return None
        try:
            name = self.session_hold(session_id)
        except Exception:
            log.error("could not read whether session %s is held to a profile — no tools for this run",
                      session_id, exc_info=True)
            return AgentProfile(name="(unreadable hold)", tools=[], held=True)
        if not name:
            return None
        profile = self._store.get(name)
        if profile is None:
            if name not in self._warned_missing:
                self._warned_missing.add(name)
                log.error("session %s is held to unknown profile %r — no tools until it exists", session_id, name)
            return AgentProfile(name=name, tools=[], held=True)
        return replace(profile, held=True)


# The profile THIS run is held to, or None for no limit. A profile used to filter only what a run
# advertised: the call path looked tools up in the full registry, so a model that named a tool the profile
# left out ran it. The loop sets this once it has resolved the run's profile (agent_loop.run_loop), and
# everything that runs or hands out tools during the run reads it: the call path, the subagent spawner, and
# the tools that start shells or worker processes. It lives here, not in the loop, so those readers do not
# import the engine.
RUN_PROFILE: contextvars.ContextVar["AgentProfile | None"] = contextvars.ContextVar(
    "prometheus_run_profile", default=None,
)


def current_run_profile() -> AgentProfile | None:
    """The profile the current run is held to, or None (no run, or a run with no limit)."""
    return RUN_PROFILE.get()


def profile_permits(profile: AgentProfile | None, tool_name: str) -> bool:
    """Whether *profile* lets a run call *tool_name*.

    ``tools`` and ``exclude_tools`` are permissions. ``max_tool_schemas`` is not: it caps how many schemas
    a run is SENT (a context budget, like deferral), so a tool it cut off is still callable.
    """
    if profile is None:
        return True
    if profile.tools is not None and tool_name not in profile.tools:
        return False
    if profile.allowed_mcp_tools is not None and tool_name.startswith("mcp__"):
        if tool_name not in profile.allowed_mcp_tools:
            return False
    return tool_name not in (profile.exclude_tools or [])


def profile_restricts(profile: AgentProfile | None) -> bool:
    """Whether *profile* leaves any tool out. A worker process cannot be held to a profile (it builds its
    own registry), so a run whose profile restricts tools does not start one."""
    return profile is not None and (
        profile.tools is not None
        or bool(profile.exclude_tools)
        or profile.allowed_mcp_tools is not None
    )


def spawn_refusal(tool_name: str, *, starts: str) -> str | None:
    """Why the current run's profile stops *tool_name* starting a shell or a worker process, or None.

    *starts* is ``"shell"`` (a shell command: task_create's local_bash and poll), which needs the profile to
    allow ``bash``, or ``"worker"`` (a separate Prometheus process with a registry of its own: task_create's
    local_agent, sessions_spawn), which no restricting profile can follow, so only an unrestricted run starts
    one. Either way the tool is only a second door to what the profile left out.
    """
    profile = current_run_profile()
    if profile is None:
        return None
    from prometheus.config.paths import held_run_start_refusal

    held = held_run_start_refusal()     # a held run with a sensitive library attached: none of either kind
    if held is not None:
        return f"{tool_name} refused: {held}"
    if starts == "shell" and not profile_permits(profile, "bash"):
        return (f"{tool_name} refused: this conversation's profile {profile.name!r} does not include bash, "
                f"so it cannot run a shell command this way either.")
    if starts == "worker" and profile_restricts(profile):
        return (f"{tool_name} refused: this conversation's profile {profile.name!r} limits its tools, and a "
                f"worker process would have all of them. Use the agent tool instead: its subagent keeps the "
                f"profile's limits.")
    return None


def filter_tools_by_profile(
    all_schemas: list[dict],
    profile: AgentProfile,
) -> list[dict]:
    """Filter a list of tool schemas according to *profile*.

    If ``profile.tools`` is None, all schemas are included (minus excludes).
    Otherwise only tools named in ``profile.tools`` are kept, then excludes
    are applied.
    """
    if profile.tools is not None:
        allowed = set(profile.tools)
        schemas = [s for s in all_schemas if s.get("name") in allowed]
    else:
        schemas = list(all_schemas)

    if profile.allowed_mcp_tools is not None:
        allowed_mcp = set(profile.allowed_mcp_tools)
        schemas = [
            s
            for s in schemas
            if not str(s.get("name", "")).startswith("mcp__") or s.get("name") in allowed_mcp
        ]

    if profile.exclude_tools:
        excluded = set(profile.exclude_tools)
        schemas = [s for s in schemas if s.get("name") not in excluded]

    if profile.max_tool_schemas is not None:
        schemas = schemas[: profile.max_tool_schemas]

    return schemas
