"""Per-session workspace — validation shared by every surface that can set one.

Item W (2026-09-01). A conversation can be pointed at a directory; from the
next turn that directory is where relative paths resolve, where project
instruction files are discovered, and — the gate follows the session — the
conversation's write boundary for `write_file`/`edit_file`, bash's lock and
the bash write floor. Setting it is therefore a security-relevant write, and
the rules below apply identically over REST, Telegram, Slack, Discord and
the web chat: one function, every surface.
"""

from __future__ import annotations

from pathlib import Path


def validate_workspace_path(raw: str, security_cfg: dict | None) -> tuple[Path | None, str | None]:
    """Resolve *raw* to a workspace directory, or explain why it is refused.

    Refused: a relative path (a chat surface has no cwd to resolve it
    against, so the answer would depend on which surface asked), a path that
    is not an existing directory, the filesystem root, and anything under
    ``security.denied_paths``. Returns ``(resolved, None)`` or ``(None, why)``.
    """
    from prometheus.config.shipped_defaults import resolve_denied_paths
    # The SAME decision the gate and the grep/glob prune layer use — see the
    # comment at the loop below.
    from prometheus.security.path_guard import denied_entry_matches, denying_entry

    text = (raw or "").strip()
    if not text:
        return None, "a path is required"
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        return None, "workspace must be an absolute path (or start with ~)"
    resolved = candidate.resolve()
    if not resolved.is_dir():
        return None, f"{resolved} is not an existing directory"
    if resolved == Path(resolved.anchor):
        return None, "the filesystem root cannot be a workspace"
    # The SAME matcher the gate and the grep/glob prune layer use. This was the
    # third reader of one deny list with its own idea of what matches: it resolved
    # each entry to a literal path, so a glob entry like ``/*/.ssh`` became a
    # directory literally named ``*`` that nothing can be under — and
    # ``/workspace ~/.ssh`` was accepted, handing a session its write boundary
    # inside a credential directory. Resolving a PATTERN is the defect; matching
    # against it is the fix.
    #
    # And compare like with like (WP-X.27). ``resolved`` is resolved; the entries
    # came straight from the config, not even ``~``-expanded, so a ``~/...``
    # entry never matched, and on macOS neither did ``/etc`` (resolved,
    # ``/private/etc``). ``denying_entry`` expands nothing, so expand ``~``
    # here, as the gate does; it compares every spelling and, failing that,
    # file identity.
    raw_entries = resolve_denied_paths(security_cfg or {})
    resolved_str = str(resolved)
    for raw in raw_entries:  # the comparison as before first: a refusal names the same entry
        if denied_entry_matches(resolved_str, raw):
            return None, f"{resolved} is under denied path {raw}"
    entries: dict[str, str] = {}
    for raw in raw_entries:
        entries.setdefault(str(Path(raw).expanduser()), raw)  # the first spelling wins
    hit = denying_entry(resolved, entries)
    if hit is not None:
        return None, f"{resolved} is under denied path {entries[hit]}"
    return resolved, None


def describe_workspace(session_id: str, bound: str | None, daemon_cwd: str, roots: list[str]) -> str:
    """One-paragraph, surface-neutral description for /workspace with no args."""
    if bound:
        return (
            f"Workspace for this conversation: {bound}\n"
            "Relative paths resolve there, its instruction files (PROMETHEUS.md, "
            "CLAUDE.md, AGENTS.md, …) are loaded, and it is this conversation's "
            "write boundary.\n"
            "Change: /workspace <absolute path>   Clear: /workspace clear"
        )
    return (
        "No workspace bound to this conversation — it follows the daemon: "
        f"working folder {daemon_cwd}, write boundary {', '.join(roots) or '(none)'}.\n"
        "Set one: /workspace <absolute path>"
    )


def default_work_folder(security_cfg: dict | None, daemon_cwd: Path | None = None) -> Path | None:
    """The folder a conversation with no workspace of its own works in, when the daemon's own folder will not do.

    The daemon's working folder is where IT runs (a deploy clone, or "/" under launchd), and it stays
    there: hooks, stdio MCP servers and scheduled jobs without a folder start in it, so it is kept out
    of the agent's writable set on purpose. When that folder lies outside every configured workspace
    root, the agent's turns use the FIRST root instead: the folder named as the working directory in
    the system prompt and the base for file tools' relative paths, the same fallback the bash tool
    already makes for a command that names no folder.

    Returns None when the daemon's folder is inside a root (it is then the agent's folder too, as
    before) or when no root exists on disk. Only the turns' folder moves; nothing else does.
    """
    from prometheus.config.shipped_defaults import resolve_workspace_root

    cwd = (daemon_cwd or Path.cwd()).resolve()
    raw = resolve_workspace_root(security_cfg or {})
    roots = [Path(r).expanduser().resolve() for r in ([raw] if isinstance(raw, str) else raw)]
    if any(cwd == r or r in cwd.parents for r in roots):
        return None
    for root in roots:
        if root.is_dir():
            return root
    return None
