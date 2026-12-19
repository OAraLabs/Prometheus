"""Which parameter of each tool carries the filesystem path the gate must see.

THE DEFECT THIS EXISTS TO CLOSE
--------------------------------
``agent_loop`` used to build the gate's subject as::

    _file_path = str(tool_input.get("file_path", "")) or None

**Not one of the 51 registered tools declares a parameter called
``file_path``.** ``write_file``, ``edit_file``, ``read_file``,
``notebook_edit``, ``todo_write`` and ``vault_read`` declared ``path``
(``todo_write`` has since lost it: it writes one fixed file per conversation);
``image_generate`` and ``tts`` declare ``output_path``; ``video_generate``
declares ``image_path``; ``download_file`` declares ``destination``; and
``youtube_transcript`` declares ``save_to``.

So the gate got ``None`` on every call, and both ``_check_denied_path`` and
``_within_workspace`` — each guarded by ``if file_path`` — were skipped.
``denied_paths`` and ``workspace_root`` were inert for every file tool from
the initial commit (2026-04-20) until 2026-08-13. Four months, live, on a box
reachable from Telegram. A write to ``~/.gnupg/test`` succeeded through the
real dispatch path with no prompt.

It survived because every test of the control called
``gate.evaluate(..., file_path=p)`` **by hand** — supplying the argument the
caller never supplied. A 7-of-7 verification passed against it an hour before
it was found: true about the gate's logic, and about a world where the caller
passes the path. See ``tests/test_gate_sees_the_path.py``, which reaches the
gate only through ``_execute_tool_call``.

⚠ TWO LESSONS THAT SHAPE THIS FILE

1. **Enumerate from the schema, never from a name pattern.** Grepping tool
   parameters for ``*path*`` finds nine tools and MISSES
   ``download_file.destination`` and ``youtube_transcript.save_to``, both of
   which write to arbitrary local paths. Matching a name instead of reading
   the schema is the original defect one level up.
2. **An unmapped file tool must be LOUD, not exempt.** Silence is what made
   this cost four months. A tool with a path-shaped argument that nobody
   mapped resolves to UNKNOWN, which prompts — see :func:`gate_path_for`.
   ``tests/test_gate_sees_the_path.py`` also fails the build for any
   registered tool whose schema advertises a path this file does not account
   for, so the runtime fallback should never be the thing that catches it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from prometheus.permissions.path_schema import (
    PATH_ACCESS_WRITE,
    PATH_KIND_DIR,
    declared_path_access,
    declared_path_params,
)

log = logging.getLogger(__name__)

#: tool name -> the parameter carrying a real filesystem path.
#: Derived by reading every registered tool's schema, not by name matching.
# FILE params on READ-ONLY tools whose relative paths resolve against the
# tool's own base, exactly as directory roots already do.
#
# WHY THIS IS SAFE HERE AND NOT FOR WRITES. The relative→UNKNOWN rule exists so
# that "where the process happens to be running" cannot decide whether a WRITE
# is allowed. A read decides no such thing: the tool resolves the same relative
# path against the same cwd whatever the gate says, so declining to resolve
# makes the gate rule on a DIFFERENT path than the one that will be read —
# the identical unsoundness already rejected for grep/glob roots.
#
# WHAT IT DOES NOT WEAKEN. The resolved path still passes through
# denied_paths and the _ALWAYS_DENIED floor, so a relative path that lands in
# ~/.ssh is denied on the resolved target rather than merely prompted about.
#
# WHY IT MATTERS. An unknown target can describe no extent, so
# prospective_extents returns {} and the approval card offers NO remembered
# grant — the operator is asked about every relative read forever, with no
# answer that stops it (measured on a live daemon, 2026-08-30: two pending
# read_file approvals, both with zero extents, on every surface at once).
READ_ONLY_FILE_TARGETS: frozenset[str] = frozenset({"read_file", "lsp"})

# WRITE tools whose relative path resolves against the tool context's cwd —
# and so, in a workspace session, against the session's workspace.
#
# WHY A WORKSPACE BASE IS NOT THE PROCESS'S CWD. The relative→UNKNOWN rule for
# writes keeps "where the daemon process happens to be running" from deciding
# whether a write is allowed. A session workspace is not that: the operator
# chose it, the system prompt names it to the model as the conversation's
# working directory, the tool resolves the relative path against it whatever
# the gate says, and it IS the write boundary the gate enforces. Declining to
# resolve there made the gate ask about a path it could rule on exactly, and an
# unattended run (the parity re-record of 2026-10-13) answered "Permission
# denied for write_file" to a write inside its own workspace — the model then
# did the same write through bash, where nothing asked.
#
# WHAT STILL HOLDS. The resolved path goes through the always-denied floor,
# denied_paths and the workspace boundary, so `../escape.txt` is a write
# OUTSIDE the workspace and asks on that ground. With no session workspace the
# base is the daemon's cwd, no write_base is passed, and #345's rule applies.
#
# MEMBERSHIP IS CHECKED, NOT CLAIMED. A tool belongs here only if it resolves
# `<context.cwd>/<relative>`; tests/test_relative_write_in_workspace.py runs
# each member, compares the path it wrote with the one the gate ruled on, and
# fails if a member is added without being run. download_file, tts and
# image_generate joined once #771 made them resolve against context.cwd
# (download_file used Path.cwd(), the process; tts handed the string to its
# engine subprocess; image_generate's guard resolved it against the process).
# image_generate stays tighter than the gate: its own allow-list admits only
# images/ folders (now including the session workspace's), so a relative path
# the gate allows elsewhere in the workspace is still refused by the tool.
# Resolving against context.cwd is necessary, not sufficient: youtube_transcript
# does too, and stays UNKNOWN until it is decided.
WORKSPACE_RELATIVE_WRITE_TARGETS: frozenset[str] = frozenset({
    "write_file", "edit_file", "notebook_edit", "download_file", "tts",
    "image_generate",
})

TOOL_PATH_PARAM: dict[str, str] = {
    "write_file": "path",
    "edit_file": "path",
    "read_file": "path",
    "notebook_edit": "path",
    "image_generate": "output_path",
    "tts": "output_path",
    "video_generate": "image_path",
    "download_file": "destination",
    "youtube_transcript": "save_to",
    # Registered only when lsp.enabled. It reads the file and hands its text to the language server.
    "lsp": "file",
    # Directory roots. Read-only tools, so they never reach the
    # workspace prompt (_APPROVE_TOOLS is write_file/edit_file only)
    # — mapping them buys denied_paths enforcement and nothing else,
    # which is exactly the intent: grep must not be stricter than
    # read_file, only as strict.
    "grep": "root",
    "glob": "root",
    # A file_watch task WATCHES this directory, and the task is persisted
    # and resumed across restarts. Read-only like grep/glob (it reports a
    # matched filename, never file contents), so mapping it buys
    # denied_paths and no workspace prompt — task_create is not in
    # _APPROVE_TOOLS.
    "task_create": "watch_dir",
    # bb_merge (registered only when blackboard.merge_tool.enabled): the
    # repo is a WRITTEN directory — the merge commit and the board ref
    # live in its object store. DIR_FIELD_WRITE on the schema makes the
    # workspace boundary and denied_paths apply; an unmapped repo fell
    # through to ALLOW anywhere on disk (review #2 on #966).
    "bb_merge": "repo",
}

#: Tools with a path-SHAPED parameter that is not a filesystem path, each with
#: the confinement that stands in the gate's place. An exemption without its
#: own guard is a hole, so every entry here is pinned by a test asserting that
#: confinement still holds — the same bargain the Documents gate won on.
PATH_PARAM_EXEMPT: dict[str, str] = {
    "vault_read":
        "`path` is a namespaced identifier relative to the brain-vault root, "
        "not a filesystem path — resolving it would produce a verdict about a "
        "path that does not exist. The tool confines itself: it resolves "
        "under the vault root and refuses to escape it, and it cannot write "
        "at all. Pinned by test_vault_read_confines_itself.",
}
# todo_write was exempt here with "`path` is relative to a runtime scratchpad the tool owns". The scratchpad
# was the daemon's working directory ("/" under launchd), so the exemption let any turn append lines to a
# shell rc file with no prompt. The tool now takes no path (one fixed file per conversation under the config
# folder), so there is nothing to exempt. tests/test_todo_write_fixed_file.py pins both halves.

# _PATH_SHAPED (a substring tuple over parameter NAMES) lived here and was
# the THIRD name-pattern enumeration to get this wrong: it had no "root",
# so grep.root/glob.root resolved to "this tool targets no path" and the
# gate never ruled on them. Replaced by permissions/path_schema.py — the
# tool's own schema declares which params are paths, so the question is
# answered rather than guessed.


#: Words every relative-path reason carries, and no other reason does: the loop recognises the reason by them.
RELATIVE_PATH_MARK = "is a relative path; the gate resolves no path against the working directory"
#: Told to the model ONLY when nobody can approve at all (the CLI, ``--once``). Never after the owner said no or an
#: approval timed out (in the default mode an absolute path inside the workspace goes through without asking, so the
#: hint would invite the very write the owner refused), and never on an approval card.
RELATIVE_PATH_RETRY_HINT = "retry with an absolute path inside the workspace"


def is_relative_path_reason(reason: str | None) -> bool:
    """True when ``reason`` is :func:`gate_path_for`'s relative-path reason."""
    return reason is not None and RELATIVE_PATH_MARK in reason


def gate_path_for(
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    base: Path | str | None = None,
    write_base: Path | str | None = None,
) -> tuple[str | None, str | None]:
    """The absolute path this call targets, for the SecurityGate.

    Returns ``(path, unknown_reason)``:

    * ``(abs_path, None)`` — a real target the gate can rule on.
    * ``(None, None)``     — this tool targets no path (the common case).
    * ``(None, reason)``   — a path exists but cannot be resolved to an
      absolute one. The caller MUST treat this as requiring approval; it must
      never fall through to "allowed".

    A relative FILE path on a WRITE tool is UNKNOWN, DELIBERATELY — not
    resolved against the process's working directory. That is the same defect
    fixed in ``denied_paths`` on 2026-08-13 — a control whose target is chosen
    by where the process happens to be running — and reinstating it on the
    input side would be worse, because there it decides whether a write is
    allowed rather than merely which file is protected. A relative write path
    therefore prompts — UNLESS the caller passes *write_base*, the session
    workspace, and the tool is in ``WORKSPACE_RELATIVE_WRITE_TARGETS``: then
    the path resolves against the workspace and the boundary rules on it.

    A relative FILE path on a READ-ONLY tool (``READ_ONLY_FILE_TARGETS``)
    resolves against *base*, like a directory root and for the same reason:
    the tool will read that resolved path regardless, so refusing to resolve
    rules on a path nobody touches. The floor still applies to the result.

    A relative DIRECTORY path resolves against *base* instead. See the
    asymmetry note at the resolution site: for a read-root, declining to
    resolve makes the gate rule on a different path than the tool will read,
    and would prompt on ~81% of real ``grep``/``glob`` calls.

    Args:
        schema: the tool's advertised JSON schema. Supplies which params the
            tool DECLARES to be paths (see ``permissions.path_schema``); the
            loud fallback for unmapped tools reads this rather than guessing
            from parameter names.
        base: the directory a relative DIRECTORY param resolves against —
            the same ``context.cwd`` the tool itself resolves against. Omit
            it and directory params fall back to UNKNOWN.
        write_base: the SESSION WORKSPACE, when the run has one — never the
            daemon's cwd. A relative FILE path on a
            ``WORKSPACE_RELATIVE_WRITE_TARGETS`` tool resolves against it.
            Omit it (no workspace) and relative writes stay UNKNOWN.
    """
    if tool_name in PATH_PARAM_EXEMPT:
        return None, None

    declared = declared_path_params(schema)

    param = TOOL_PATH_PARAM.get(tool_name)
    if param is None:
        # Loud fallback: a tool nobody mapped, carrying a param its own
        # SCHEMA declares to be a path. Silence here is exactly what cost
        # four months — and guessing from the NAME is what let grep.root
        # through, so the question is now answered by the tool.
        stray = [k for k in declared
                 if isinstance((tool_input or {}).get(k), str)
                 and (tool_input or {}).get(k)]
        if stray:
            log.warning(
                "SecurityGate: tool %r has unmapped path-shaped argument(s) %s "
                "— treating as UNKNOWN (requires approval). Add it to "
                "TOOL_PATH_PARAM or PATH_PARAM_EXEMPT in "
                "prometheus/permissions/tool_paths.py.",
                tool_name, stray,
            )
            return None, (
                f"{tool_name} carries an unrecognised path argument "
                f"({', '.join(stray)}) — the security gate cannot rule on it"
            )
        return None, None

    raw = (tool_input or {}).get(param)
    if not isinstance(raw, str) or not raw.strip():
        # The parameter is optional and unset (tts with no output_path writes
        # a temp file). Nothing to rule on.
        return None, None

    raw = raw.strip()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        # DIRECTORY params resolve against the tool's base; FILE params do
        # not. This asymmetry is deliberate and load-bearing in both
        # directions:
        #
        # * For a FILE target the rule stays "relative → UNKNOWN". Resolving
        #   against the working directory would let where the process happens
        #   to be running decide whether a WRITE is allowed — the defect fixed
        #   in denied_paths on 2026-08-13, and worse on the input side.
        # * For a DIRECTORY root, refusing to resolve is the unsound option.
        #   The tool itself computes `_resolve_path(context.cwd, root)`, so a
        #   gate that declines to resolve rules on a different path than the
        #   one the tool will actually read. And it is not theoretical: 100 of
        #   124 real grep/glob roots in telemetry are relative, so UNKNOWN
        #   here would prompt on ~81% of rooted calls and train the model to
        #   route around the tool.
        #
        # * A FILE target on a workspace-relative write tool resolves against
        #   the session workspace when there is one (write_base) — see
        #   WORKSPACE_RELATIVE_WRITE_TARGETS for why that base is not the
        #   process's cwd. Never against `base` alone: without a workspace,
        #   `base` is the daemon's cwd.
        # Only READ-ONLY directory roots auto-resolve against `base`; a
        # written directory param (DIR_FIELD_WRITE, e.g. bb_merge.repo)
        # follows the same rule as a written file so a relative path never
        # resolves against the daemon's cwd or diverges from the tool.
        is_read_dir = (
            declared.get(param) == PATH_KIND_DIR
            and not gate_path_is_write(tool_name, schema=schema)
        )
        resolvable = is_read_dir or tool_name in READ_ONLY_FILE_TARGETS
        if resolvable and base is not None:
            candidate = (Path(base).expanduser() / candidate)
        elif tool_name in WORKSPACE_RELATIVE_WRITE_TARGETS and write_base is not None:
            candidate = (Path(write_base).expanduser() / candidate)
        else:
            return None, f"{tool_name} target {raw!r} {RELATIVE_PATH_MARK}, so the target is unknown"
    return str(candidate.resolve()), None


def gate_path_is_write(
    tool_name: str,
    *,
    schema: dict[str, Any] | None = None,
) -> bool:
    """Does the path :func:`gate_path_for` returned get WRITTEN to?

    The workspace boundary is a property of the WRITE. It used to be
    ``tool_name in {"write_file", "edit_file"}`` — a list of names — and
    ``notebook_edit``, ``download_file``, ``tts`` and ``youtube_transcript``
    all write to arbitrary paths without being on it. A list of names is
    exactly how four tools got past a gate whose docstring promised that
    writes outside the workspace prompt.

    The answer comes from the parameter's own declaration
    (``permissions.path_schema``), because neither the tool NOR the call is a
    fine enough unit:

      * ``video_generate`` is not read-only, but its mapped ``image_path`` is
        the SOURCE image it reads.
      * ``task_create`` is not read-only, but its mapped ``watch_dir`` is a
        directory a file_watch task watches and never writes to.

    Keying on the tool prompts for both — over-refusal, in a control whose
    credibility depends on not crying wolf. Keying on the parameter does not.

    An UNDECLARED access resolves to write, so a new path param nobody
    classified prompts instead of passing silently.
    """
    if tool_name in PATH_PARAM_EXEMPT:
        return False
    param = TOOL_PATH_PARAM.get(tool_name)
    if param is None:
        # Unmapped. gate_path_for already returns UNKNOWN for these, which
        # prompts on its own; saying "write" here keeps the two consistent.
        return True
    return declared_path_access(schema).get(param, PATH_ACCESS_WRITE) == PATH_ACCESS_WRITE
