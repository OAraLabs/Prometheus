# Source: OpenHarness (HKUDS/OpenHarness)
# Original: src/openharness/prompts/context.py
# License: MIT
# Modified: renamed imports to prometheus.*; restructured as a standalone
#           build_runtime_system_prompt() function with static/dynamic boundary;
#           added Layer 1 bootstrap loading (SOUL.md, AGENTS.md, MEMORY.md, USER.md)

"""Runtime prompt assembler for Prometheus.

Combines the static system prompt (identity + environment + tool schemas) with
dynamic per-turn content (PROMETHEUS.md, memory pointers, user model, task
state, loaded skills) separated by the ``SYSTEM_PROMPT_DYNAMIC_BOUNDARY``
marker.

Layer 1 bootstrap files (loaded from ``~/.prometheus/``):
  - **SOUL.md** — identity, personality, behavioral rules (static, every prompt)
  - **AGENTS.md** — agent registry, capabilities, spawn rules (static, every prompt)
  - **MEMORY.md** — persistent facts (dynamic, updated by agent)
  - **USER.md** — user model (dynamic, updated by agent)
"""

from __future__ import annotations

import logging
from pathlib import Path

from prometheus.config.paths import get_config_dir
from prometheus.context.environment import get_environment_info
from prometheus.context.prometheusmd import load_project_files_prompt
from prometheus.context.system_prompt import (
    SYSTEM_PROMPT_DYNAMIC_BOUNDARY,
    build_system_prompt,
)

log = logging.getLogger(__name__)


# Etiquette prepended to the injected memory section. Memory is background
# knowledge, not a data source to cite — the model should apply it naturally
# without narrating retrieval (modeled on the consumer prompt's memory rules).
_MEMORY_ETIQUETTE = (
    "Treat the facts below as things you already know about the user and the "
    "work — apply them naturally when relevant. Do not narrate retrieval or "
    'point at this section: avoid "based on my memory", "I can see", "your '
    'profile/data", and similar. If a fact is relevant, just use it; if it is '
    "not, ignore it."
)


def _load_bootstrap_file(filename: str) -> str | None:
    """Load a bootstrap file from ``~/.prometheus/``.

    Returns the file content stripped of leading/trailing whitespace,
    or ``None`` if the file does not exist or is empty.
    """
    path = get_config_dir() / filename
    if not path.exists():
        return None
    try:
        content = path.read_text(encoding="utf-8").strip()
        return content or None
    except OSError:
        log.warning("Failed to read bootstrap file: %s", path)
        return None


#: What a held run is told when its profile names no bootstrap file that exists. Neutral on purpose: it names no
#: machine, owner, path or fact, and the run's tools are the profile's alone.
HELD_DEFAULT_INSTRUCTIONS = (
    "You are an assistant working under a restricted profile. Use only the tools you are given; a tool you "
    "were not given is not available to you. You have no knowledge of the machine you run on, its owner or "
    "its files beyond what a tool you were given returns."
)


_HELD_FILE_WARNED: set[tuple[str, str, str]] = set()


def _warn_once(profile_name: str, filename: object, folder: Path, why: str, hint: str = "") -> None:
    key = (profile_name, str(filename), str(folder))
    if key in _HELD_FILE_WARNED:
        return
    _HELD_FILE_WARNED.add(key)
    log.warning(
        "held profile %r names bootstrap file %r, which is not used: %s. A run held to a profile reads its "
        "bootstrap files only from %s.%s",
        profile_name, filename, why, folder, hint,
    )


def held_system_prompt(profile: object, client_instructions: str = "") -> str:
    """The system prompt of a run the operator HOLDS to *profile*.

    The files the profile itself names in ``bootstrap_files``, read ONLY from the profiles folder
    (``~/.prometheus/profiles/``, the folder its YAML lives in and every write floor already covers, so a
    model-written shell cannot rewrite what a restricted caller is told); a name is a plain ``.md`` file name,
    never a path. Anything else a profile names is refused with a logged message that says where the file goes. Then
    what the connecting client sent as instructions on the OpenAI-compatible route, and a neutral line when the
    profile names no file that exists. NOTHING of the owner's prompt: the daemon's one boot-time prompt carries the
    owner's persona and instructions, the machine and network summary, the "# Memory" section and the workspace's
    project files, and a restricted caller is not the owner. A profile that did not name its bootstrap files
    (``bootstrap_declared`` false) names none.
    """
    from prometheus.config.profiles import profiles_dir
    from prometheus.config.paths import config_dir_path

    sections: list[str] = []
    name = str(getattr(profile, "name", "?"))
    if getattr(profile, "bootstrap_declared", False):
        folder = profiles_dir()
        if folder.is_symlink():
            _warn_once(name, "(the folder)", folder,
                       "the profiles folder is a symbolic link, and the write floors cover the folder it points at "
                       "only if that is also under the config folder")
        files = getattr(profile, "bootstrap_files", None) or []
        if isinstance(files, str):          # `bootstrap_files: SOUL.md` is one file, not its letters
            files = [files]
        for filename in files:
            if (not isinstance(filename, str) or not filename.endswith(".md") or filename.startswith(".")
                    or Path(filename).name != filename):
                _warn_once(name, filename, folder, "it is not a plain .md file name (no path, no leading dot)")
                continue
            try:
                real_folder = folder.resolve()
                path = real_folder / filename
                real = path.resolve()
                if real.parent != real_folder:
                    _warn_once(name, filename, folder, "it is a link that leaves that folder")
                    continue
                if not real.is_file():
                    kept = config_dir_path() / filename
                    hint = (f" A file of that name is in the config folder ({kept.parent}); copy it into {folder}."
                            if kept.is_file() else f" Put the file in {folder}.")
                    _warn_once(name, filename, folder, "there is no such file there", hint)
                    continue
                content = real.read_text(encoding="utf-8").strip()
            except Exception:
                log.warning("held profile %r: bootstrap file %r could not be read; skipped", name, filename,
                            exc_info=True)
                continue
            if not content:
                continue
            if filename == "ANATOMY.md":
                sections.append(_infrastructure_block(content, None))
            else:
                sections.append(f"<!-- Bootstrap: profiles/{filename} -->\n{content}")
    if not sections:
        sections.append(HELD_DEFAULT_INSTRUCTIONS)
    # The origin's output framing (permissions/origins.py): a WORDING rule for the surface the answer
    # lands on, in the system layer — never a prefix on the person's message, never a capability.
    framing = str(getattr(profile, "output_framing", "") or "").strip()
    if framing:
        sections.append(framing)
    if client_instructions.strip():
        sections.append(client_instructions.strip())
    return "\n\n".join(sections)


def _load_memory_and_user() -> str:
    """Load MEMORY.md + USER.md content formatted for the system prompt.

    Uses :func:`prometheus.memory.hermes_memory_tool.format_memory_for_prompt`
    which reads both files, formats them as markdown sections, and applies
    security scanning.
    """
    try:
        from prometheus.memory.hermes_memory_tool import format_memory_for_prompt
        return format_memory_for_prompt()
    except Exception:
        log.debug("Could not load memory/user files for prompt", exc_info=True)
        return ""


def memory_section(memory_content: str | None = None) -> str | None:
    """The "# Memory" section (MEMORY.md + USER.md), or None when there is none.

    One function, two callers, like :func:`project_files_section`:
    ``build_runtime_system_prompt`` at boot, and ``run_loop`` once per run
    (``LoopContext.memory_prompt_builder``), which re-reads the files and
    replaces the boot section by exact substring. The memory tool and
    ``PUT /api/memory/current`` write the files at once; without the per-run
    read the model saw the boot copy until the daemon restarted.

    *memory_content* None reads the files now; a string (even "") is used as
    given, so a caller can build the prompt and remember its section from ONE
    read.
    """
    if memory_content is None:
        memory_content = _load_memory_and_user()
    if not memory_content:
        return None
    return f"# Memory\n\n{_MEMORY_ETIQUETTE}\n\n{memory_content}"


#: The machine-and-network section is fenced, so a request to a hosted model
#: can drop it exactly (``infrastructure_for_route``). It names this machine's
#: hardware, services, network and tailnet peers: fine for a model on the
#: owner's own hardware, not something to send to a hosted provider on every
#: turn. A hosted model gets it on demand from the ``anatomy`` tool instead.
INFRASTRUCTURE_START = "<!-- Bootstrap: ~/.prometheus/ANATOMY.md -->"
INFRASTRUCTURE_END = "<!-- /Bootstrap: ANATOMY.md -->"
INFRASTRUCTURE_ON_DEMAND = (
    "## Infrastructure\n"
    "_This machine's hardware, services and network are not in this prompt. "
    "Call the `anatomy` tool when a task needs them._"
)


def _infrastructure_block(body: str, config: dict | None) -> str:
    """The fenced Infrastructure section, as the model may see it.

    Hosts, addresses, URLs and the tailnet peer list are taken out unless
    ``anatomy.include_addresses`` is a literal true (``infra/model_view.py``):
    the model needs what the machines can do, not where they are.
    """
    from prometheus.infra.model_view import for_model

    return f"{INFRASTRUCTURE_START}\n{for_model(body, config)}\n{INFRASTRUCTURE_END}"


def is_hosted_provider(provider_name: str | None) -> bool:
    """Does a request to this provider leave the owner's hardware?

    Local means one of the providers that serve from a machine the owner runs
    (llama.cpp, Ollama, LM Studio, vLLM). Anything else, an unknown or missing
    name included, is hosted: the safe answer when the machine's layout is at
    stake.
    """
    from prometheus.providers.registry import _LOCAL_PROVIDERS

    return str(provider_name or "").strip().lower() not in _LOCAL_PROVIDERS


def include_infrastructure_in_hosted_prompt(config: dict | None) -> bool:
    """``anatomy.include_in_hosted_prompt``: only a literal ``true`` turns it
    on, so a typo or a quoted value keeps the layout off hosted prompts."""
    anatomy = (config or {}).get("anatomy") or {}
    return isinstance(anatomy, dict) and anatomy.get("include_in_hosted_prompt", False) is True


def infrastructure_for_route(
    prompt: str, *, hosted: bool, include_on_hosted: bool = False,
) -> str:
    """*prompt* as a request to this route may carry it.

    A local route, or a hosted one with ``anatomy.include_in_hosted_prompt``
    on, gets the prompt unchanged. A hosted route gets every fenced
    infrastructure section replaced by a one-line pointer to the ``anatomy``
    tool. A start marker with no end is left alone: it is not a section this
    module wrote, and cutting to the end would drop the rest of the prompt.
    """
    if not hosted or include_on_hosted:
        return prompt
    while True:
        start = prompt.find(INFRASTRUCTURE_START)
        if start < 0:
            return prompt
        end = prompt.find(INFRASTRUCTURE_END, start)
        if end < 0:
            return prompt
        prompt = (prompt[:start] + INFRASTRUCTURE_ON_DEMAND
                  + prompt[end + len(INFRASTRUCTURE_END):])


def home_relative(prompt: str, home: str | Path | None = None) -> str:
    """*prompt* with the home directory written as ``~``.

    The working directory, the documents root, a session workspace and its
    project files are absolute paths, and an absolute path under the home
    directory carries the account's username (``/home/<user>/…``,
    ``/Users/<user>/…``). ``~`` names the same place to every tool here: the
    file tools and the gate expand it. Only a whole path segment is replaced,
    so ``/home/alex`` never matches ``/home/alexandra``.
    """
    import re

    root = str(Path(home) if home is not None else Path.home()).rstrip("/")
    if not root or root == "/" or root == "~":
        return prompt
    return re.sub(re.escape(root) + r"(?=/|[\s`'\")\],;:]|$)", "~", prompt)


def prompt_for_route(
    prompt: str, *, hosted: bool, include_infrastructure: bool = False,
    home: str | Path | None = None,
) -> str:
    """The system prompt as a request to this route may carry it.

    Local: unchanged. Hosted: the machine-and-network section becomes a
    pointer to the anatomy tool (unless ``include_infrastructure``), and paths
    under the home directory are written ``~/…``.
    """
    if not hosted:
        return prompt
    out = infrastructure_for_route(prompt, hosted=True,
                                   include_on_hosted=include_infrastructure)
    return home_relative(out, home)


def _load_anatomy_summary() -> str | None:
    """Load compact infrastructure summary from ANATOMY.md for the system prompt.

    Extracts only the Active Configuration section (~200-300 tokens),
    skipping project configs, history, and full Mermaid diagrams.
    The agent can use the anatomy tool for full details on demand.
    """
    import re

    path = get_config_dir() / "ANATOMY.md"
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None

    # Extract just the Active Configuration section
    match = re.search(
        r"## Active Configuration\n(.*?)(?=\n## |\Z)",
        text,
        re.DOTALL,
    )
    if not match:
        return None

    active = match.group(1).strip()
    if not active:
        return None

    # The clarifier is injected HERE (not only baked by anatomy_writer) so it
    # also covers ANATOMY.md files on disk written by older scanners: any
    # "Model/Loaded" entries below describe the LOCAL GPU node, and a cloud
    # model serving an overridden session must not adopt them as its identity.
    return (
        "## Infrastructure\n"
        "_Auto-detected local hardware/software inventory. Any model named "
        "below is the LOCAL backend, not necessarily the model serving this "
        "conversation — your identity is the Environment section's "
        "`- Model:` line._\n"
        f"{active}"
    )


def project_files_section(config: dict, cwd: str | Path) -> str | None:
    """The "# Project Instructions" section for *cwd*, or None.

    One function, two callers: ``build_runtime_system_prompt`` at boot (the
    daemon's own cwd) and the per-session workspace path (item W), which
    computes it for the session's cwd and replaces the boot section by exact
    substring. Same config keys, same loader, same text — that equality is
    what makes the swap safe.
    """
    context_cfg = (config or {}).get("context", {}) or {}
    bootstrap_cfg = (config or {}).get("bootstrap", {}) or {}
    stack_project_files = context_cfg.get("stack_project_files", True)
    max_chars = context_cfg.get("project_file_max_chars", 12000)
    max_total_chars = context_cfg.get("project_files_max_total_chars", 48000)
    # Two documents share the name AGENTS.md: the subagent REGISTRY at
    # ~/.prometheus/AGENTS.md (loaded above, gated by bootstrap.load_agents)
    # and a repo's own AGENTS.md (a project convention file, like CLAUDE.md).
    # Discovery excludes the registry FILE — by path, always — so it is never
    # loaded twice when cwd sits under the config dir, and so turning the
    # registry off never makes it reappear here. It does NOT exclude the
    # name: before this, `load_agents: false` also silently dropped every
    # repo's AGENTS.md, which conflated the two documents.
    del bootstrap_cfg  # the registry gate lives in build_runtime_system_prompt
    registry_file = Path(get_config_dir()) / "AGENTS.md"
    section = load_project_files_prompt(
        str(cwd),
        max_chars_per_file=max_chars,
        max_total_chars=max_total_chars,
        stack=stack_project_files,
        exclude_paths=(registry_file,),
    )
    # A chat project's folder (docs/design/chat-projects.md 7): the names of its reference files, as data.
    reference = _chat_project_reference(cwd)
    if reference:
        section = f"{section}\n\n{reference}" if section else reference
    return section


def _chat_project_reference(cwd: str | Path) -> str:
    """The reference-file note when *cwd* is a chat project's folder, else ``""``. A read-only look-up; any failure is
    ``""`` (a prompt is never refused for want of it)."""
    import sqlite3

    from prometheus.config import paths

    try:
        db = paths.get_lcm_db_path()
        if not Path(db).exists():
            return ""
        folder = str(Path(cwd).resolve())
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT 1 FROM chat_projects WHERE folder = ?", (folder,)).fetchone()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - no store, no table, a locked file: no note
        return ""
    if row is None:
        return ""
    from prometheus.projects.content import reference_section

    return reference_section(folder)


def build_runtime_system_prompt(
    *,
    cwd: str,
    config: dict | None = None,
    memory_content: str | None = None,
    skills: list | None = None,
    task_state: str = "",
    profile: object | None = None,
    project_files: bool = True,
) -> str:
    """Assemble the full runtime system prompt.

    The result is structured as::

        STATIC (cached / stable in KV cache):
        ├── 1. Bootstrap files (controlled by profile or config)
        ├── 2. Base system prompt (tool usage, coding rules, environment)
        ├── 3. Environment info (OS, shell, git, model)
        └── ─── SYSTEM_PROMPT_DYNAMIC_BOUNDARY ───
        DYNAMIC (changes per turn):
        ├── 4. Reasoning settings / session mode
        ├── 5. Available skills
        ├── 6. PROMETHEUS.md project instructions
        ├── 7. MEMORY.md + USER.md content
        ├── 8. Current task / plan state
        └── 9. Loaded skill content

    Parameters
    ----------
    cwd:
        Current working directory — used for environment detection and
        PROMETHEUS.md discovery.
    project_files:
        False leaves out *cwd*'s project instruction files (the daemon: its
        cwd is its deploy checkout, and a session's workspace brings its own).
    config:
        Optional configuration dict.  Recognised keys:

        - ``"system_prompt"`` — custom base prompt (replaces default identity).
        - ``"fast_mode"``     — if truthy, adds a fast-mode hint.
        - ``"effort"``        — reasoning effort level label.
        - ``"passes"``        — reasoning pass count label.
        - ``"bootstrap"``     — bootstrap config (load_soul, load_agents).
    memory_content:
        Pre-formatted memory content to inject (e.g. from MemoryPointer).
        If None, MEMORY.md + USER.md are loaded automatically; "" means no
        memory section. The daemon passes what it read so the boot section it
        remembers for the per-run swap is the one in this prompt.
    skills:
        List of skill dicts with ``"name"`` and ``"description"`` keys.
    task_state:
        Serialised task-tracking state (e.g. todo list) to inject.

        ⚠ There is deliberately no ``loaded_skill_content``. It existed from
        the initial commit, rendered a ``# Loaded Skill`` section, and **no
        caller ever passed it** — so that section had never appeared in the
        product. A skill's body reaches the model as a TOOL RESULT instead
        (``tools/builtin/skill.py`` returns ``ToolResult(output=skill.content)``),
        which is the wired path. Keeping the parameter advertised a
        capability the assembler did not have. If prompt-RESIDENT skill
        loading is wanted — it is a real difference, a tool result can be
        compacted away while a prompt section persists — it should arrive
        with a caller and a test rather than sit here as an unwired hook.
    profile:
        An :class:`~prometheus.config.profiles.AgentProfile` controlling which
        bootstrap files to load.  If ``None``, falls back to config toggles.
    """
    if skills is None:
        skills = []
    if config is None:
        config = {}

    bootstrap_cfg = config.get("bootstrap", {})

    # Resolve which bootstrap files to load
    profile_bootstrap: list[str] | None = None
    if profile is not None:
        from prometheus.config.profiles import AgentProfile
        if isinstance(profile, AgentProfile):
            profile_bootstrap = profile.bootstrap_files

    # ------------------------------------------------------------------
    # Static section
    # ------------------------------------------------------------------
    static_sections: list[str] = []

    if profile_bootstrap is not None:
        # Profile controls which bootstrap files load
        for filename in profile_bootstrap:
            content = _load_bootstrap_file(filename)
            if content and filename == "ANATOMY.md":
                static_sections.append(_infrastructure_block(content, config))
            elif content:
                static_sections.append(
                    f"<!-- Bootstrap: ~/.prometheus/{filename} -->\n{content}"
                )
    else:
        # Legacy path: individual config toggles
        if bootstrap_cfg.get("load_soul", True):
            soul = _load_bootstrap_file("SOUL.md")
            if soul:
                static_sections.append(
                    f"<!-- Bootstrap: ~/.prometheus/SOUL.md -->\n{soul}"
                )

        if bootstrap_cfg.get("load_agents", True):
            agents = _load_bootstrap_file("AGENTS.md")
            if agents:
                static_sections.append(
                    f"<!-- Bootstrap: ~/.prometheus/AGENTS.md -->\n{agents}"
                )

        # ANATOMY.md — compact infrastructure summary (Layer 1.5)
        anatomy_cfg = config.get("anatomy", {})
        if anatomy_cfg.get("include_in_system_prompt", True):
            anatomy_summary = _load_anatomy_summary()
            if anatomy_summary:
                static_sections.append(_infrastructure_block(anatomy_summary, config))

    # 3-4. Base system prompt + environment info
    custom_prompt = config.get("system_prompt")
    env = get_environment_info(cwd=cwd)
    model_cfg = config.get("model", {})
    env.model_name = model_cfg.get("model", "")
    env.model_provider = model_cfg.get("provider", "")
    # Resolve the documents root the SAME way /api/documents does (config key first),
    # so the path the model is told to write to is the path the Board actually serves.
    _docs_root = (config.get("documents", {}) or {}).get("root")
    static_prompt = build_system_prompt(
        custom_prompt=custom_prompt,
        env=env,
        documents_root=Path(_docs_root).expanduser() if _docs_root else None,
    )
    static_sections.append(static_prompt)

    # ------------------------------------------------------------------
    # Dynamic section
    # ------------------------------------------------------------------
    dynamic_sections: list[str] = []

    # Session mode hints
    if config.get("fast_mode"):
        dynamic_sections.append(
            "# Session Mode\n"
            "Fast mode is enabled. Prefer concise replies, minimal tool use, "
            "and quicker progress over exhaustive exploration."
        )

    effort = config.get("effort", "standard")
    passes = config.get("passes", 1)
    dynamic_sections.append(
        "# Reasoning Settings\n"
        f"- Effort: {effort}\n"
        f"- Passes: {passes}\n"
        "Adjust depth and iteration count to match these settings while "
        "still completing the task."
    )

    # Skills — two tiers. Core skills (frontmatter `tier: core` /
    # `autoload: true`) get name+description rendered inline so the model
    # reaches for them reflexively; the rest stay tool_search-only, keeping
    # the standing prompt cost at ~core-count entries instead of the full
    # catalog (~8.5k tokens at 146 skills). Everything remains loadable via
    # the skill tool; nothing is lost by being un-rendered.
    #
    # The instruction leads the section so it holds whatever is listed: it used
    # to ride only the tail line, as "use tool_search to find skills for any
    # task you're unsure how to approach" — a trigger a capable model rarely
    # meets — so a prompt listing just the core skills said nothing about
    # loading one (docs/audits/SKILL-USAGE.md: 0 loads on 151 runs that had the
    # skill tool).
    if skills:
        core = [s for s in skills if isinstance(s, dict) and s.get("core")]
        tail_count = len(skills) - len(core)
        lines = [
            "A skill is saved step-by-step instructions for one kind of task. When "
            "one fits the task in front of you, load it with the skill tool before "
            "you start, and follow it."
        ]
        if core:
            lines.append("## Core skills")
            for s in core:
                name = str(s.get("name", ""))
                desc = str(s.get("description", ""))
                lines.append(f"- **{name}**: {desc}" if desc else f"- **{name}**")
        if tail_count > 0:
            lines.append(
                f"## {tail_count} additional skill{'s' if tail_count != 1 else ''} "
                "available on demand. "
                "Find one that fits with tool_search, then load it with the skill tool."
            )
        elif not core:
            # skills list present but empty-ish / no dicts
            lines.append(
                "More skills are available than are listed here. "
                "Find one that fits with tool_search, then load it with the skill tool."
            )
        dynamic_sections.append("# Available Skills\n\n" + "\n".join(lines))

    # Project instruction files (PROMETHEUS.md, HERMES.md, CLAUDE.md, etc.)
    # Stacked loading: collects files from all directory levels walking upward.
    # Factored into project_files_section so a session with a workspace of
    # its own (item W) can have the SAME text computed for its cwd and
    # swapped in per run — exact-substring replacement, no prompt parsing.
    # project_files=False: the daemon, whose cwd is its deploy checkout; a
    # session's workspace brings its own (agent_loop's item W swap).
    project_prompt = project_files_section(config, cwd) if project_files else None
    if project_prompt:
        dynamic_sections.append(project_prompt)

    # MEMORY.md + USER.md — read now unless the caller passed memory_content
    memory_prompt = memory_section(memory_content)
    if memory_prompt:
        dynamic_sections.append(memory_prompt)

    # User's saved files — so the agent knows what files exist without searching
    try:
        from prometheus.utils.user_files import files_context_block
        files_block = files_context_block()
        if files_block:
            dynamic_sections.append(f"# Saved Files\n\n{files_block}")
    except Exception:
        pass  # Non-critical — skip if module not available

    # Task state
    if task_state:
        dynamic_sections.append(f"# Current Task State\n\n{task_state}")

    # ------------------------------------------------------------------
    # Assemble
    # ------------------------------------------------------------------
    static_part = "\n\n".join(s for s in static_sections if s.strip())
    dynamic_part = "\n\n".join(s for s in dynamic_sections if s.strip())

    return f"{static_part}\n\n{SYSTEM_PROMPT_DYNAMIC_BOUNDARY}\n\n{dynamic_part}"
