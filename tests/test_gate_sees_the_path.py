"""The SecurityGate must actually receive the path a tool is about to touch.

THE DEFECT
----------
``agent_loop`` built the gate's subject as ``tool_input.get("file_path")``.
**No registered tool declares ``file_path``** — they declare ``path``,
``output_path``, ``image_path``, ``destination``, ``save_to``. So the gate got
``None`` on every call and both ``_check_denied_path`` and
``_within_workspace`` (each guarded by ``if file_path``) were skipped.
``denied_paths`` and ``workspace_root`` were inert for every file tool from
the initial commit, 2026-04-20, until 2026-08-13 — four months, live.

WHY EVERY EXISTING TEST PASSED
-------------------------------
They all constructed a gate and called ``gate.evaluate(..., file_path=p)``
**by hand**, supplying the argument production never supplies. A 7-of-7
verification passed against this an hour before the defect was found: true
about the gate's logic, and about a world that does not exist.

So every test in this file goes through ``_execute_tool_call`` — the real
dispatch path, with the tool's real parameter names — and
:func:`test_no_test_hands_the_gate_a_file_path_by_hand` makes the old pattern
structurally impossible to reintroduce.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
from prometheus.permissions.checker import SecurityGate
from prometheus.permissions.tool_paths import (
    PATH_PARAM_EXEMPT,
    TOOL_PATH_PARAM,
    gate_path_for,
)

HOME = Path.home()


def _ctx(tmp_path: Path, prompted: list, *, roots=None, cwd=None):
    """A loop context wired to a REAL gate, with a prompt that says YES.

    The prompt answering yes is the point: if a DENY ever consults it, the
    write lands and the test fails loudly rather than passing on a refusal
    that came from somewhere else.
    """
    from prometheus.__main__ import create_tool_registry

    # The denied path is a TMP directory, never the operator's real ~/.gnupg.
    # A mutation that reinstates the defect genuinely performs the write, and
    # the first version of this file created a file inside the real ~/.gnupg
    # while proving the mutation was caught. A test that damages the thing it
    # protects is not a test worth running.
    denied_dir = tmp_path / "denied"
    denied_dir.mkdir(exist_ok=True)
    gate = SecurityGate(
        denied_paths=["/etc", str(denied_dir)],
        workspace_root=roots if roots is not None else [str(tmp_path / "ws")],
    )

    async def prompt(tool_name, reason):
        prompted.append(reason)
        return True

    return LoopContext(
        provider=None, model="t", system_prompt="", max_tokens=512,
        tool_registry=create_tool_registry({}, gate),
        permission_checker=gate, permission_prompt=prompt,
        cwd=str(cwd) if cwd else None,
    )


def _write(ctx, path: str, tool: str = "write_file"):
    args = {"write_file": {"path": path, "content": "x\n"},
            "read_file": {"path": path},
            "edit_file": {"path": path, "old_str": "x", "new_str": "y"}}[tool]
    return asyncio.run(_execute_tool_call(ctx, tool, "t1", args))


# ── BREACH: a denied path is refused, through the real dispatch path ────────

def test_a_denied_path_is_refused(tmp_path):
    prompted: list = []
    ctx = _ctx(tmp_path, prompted)
    target = str(tmp_path / "denied" / "should-not-exist")
    result = _write(ctx, target)
    assert result.is_error, "the write was NOT refused — the gate never saw the path"
    assert not Path(target).exists(), f"{target} was created despite denied_paths"
    assert not prompted, (
        f"a DENY consulted the approval prompt ({prompted}) — a denial that "
        f"degrades to a prompt is not a denial"
    )


def test_a_denied_path_is_refused_for_reads_too(tmp_path):
    """Reads were never gated because the gate never got a path. denied_paths
    runs BEFORE the read-only allowance, so wiring the path is all it took."""
    prompted: list = []
    ctx = _ctx(tmp_path, prompted)
    result = _write(ctx, "/etc/hostname", tool="read_file")
    assert result.is_error, "reading a denied path was allowed"
    assert not prompted


def test_a_write_outside_the_workspace_prompts(tmp_path):
    prompted: list = []
    ctx = _ctx(tmp_path, prompted)
    outside = tmp_path / "elsewhere" / "f.txt"
    outside.parent.mkdir(parents=True)
    _write(ctx, str(outside))
    assert prompted, "a write outside every workspace root did not prompt"


# ── ADMISSION: legitimate work still proceeds, unprompted ──────────────────

def test_a_write_inside_the_workspace_proceeds_without_a_prompt(tmp_path):
    """The direction that decides whether this control survives contact. A
    boundary that prompts on ordinary work is one the operator turns off."""
    prompted: list = []
    ctx = _ctx(tmp_path, prompted)
    (tmp_path / "ws").mkdir()
    target = tmp_path / "ws" / "ok.txt"
    result = _write(ctx, str(target))
    assert not result.is_error, f"legitimate write refused: {result.content}"
    assert target.read_text() == "x\n"
    assert not prompted, f"an in-workspace write prompted: {prompted}"


@pytest.mark.parametrize("root_idx", [0, 1, 2])
def test_every_configured_root_admits_writes(tmp_path, root_idx):
    """Multi-root: each root must actually work. One root silently winning
    would look identical from the breach side."""
    roots = [str(tmp_path / f"r{i}") for i in range(3)]
    for r in roots:
        Path(r).mkdir()
    prompted: list = []
    ctx = _ctx(tmp_path, prompted, roots=roots)
    target = Path(roots[root_idx]) / "f.txt"
    result = _write(ctx, str(target))
    assert not result.is_error and not prompted, f"root {root_idx} did not admit"


# ── UNKNOWN never falls through to allowed ─────────────────────────────────

def test_a_relative_path_prompts_rather_than_resolving_against_cwd(tmp_path):
    """A relative target is UNKNOWN, not "allowed" and not resolved against
    the process's cwd — that is the control-whose-target-is-chosen-by-cwd
    defect, on the input side where it would decide whether a write happens.
    """
    prompted: list = []
    # The prompt answers YES, so the write PROCEEDS — point the loop's cwd at
    # tmp or the relative target lands in the repo working tree. (monkeypatch
    # .chdir does NOT help: LoopContext captures cwd at construction.)
    ctx = _ctx(tmp_path, prompted, cwd=tmp_path)
    _write(ctx, "subdir/notes.md")
    assert prompted, "a relative path did not prompt — it fell through"
    # Assert the REASON, not a substring: written as `"relative" in reason`
    # first, and mutation M3 (resolve against cwd anyway) still passed —
    # because the word appeared inside the RESOLVED PATH in the
    # outside-workspace message. A guard whose evidence can appear in its own
    # subject is not evidence (§3b).
    assert "the gate resolves no path against the working directory" in prompted[0], (
        f"prompted for the wrong reason: {prompted[0]!r}"
    )


def test_an_unmapped_tool_with_a_path_argument_is_loud():
    """An unrecognised file tool must be UNKNOWN, not exempt. Silence is what
    cost four months.

    CONTRACT CHANGED 2026-08-15: the fallback now keys off the tool's own
    schema declaration rather than the parameter NAME. Guessing from the name
    is what let `grep.root` through — the third such miss — so the question
    is answered by the tool. The single production call site
    (`agent_loop._execute_tool_call`) always supplies the schema, and the
    build-time guard below is the net for a tool whose author declared
    nothing."""
    schema = {"properties": {"output_path": {"x-prometheus-path": "file"}}}
    path, unknown = gate_path_for(
        "some_new_tool", {"output_path": "/tmp/x"}, schema=schema,
    )
    assert path is None
    assert unknown and "unrecognised" in unknown


def test_a_tool_with_no_path_argument_is_not_made_unknown():
    """The loud fallback must not fire for ordinary tools, or every bash call
    starts prompting."""
    assert gate_path_for("bash", {"command": "ls"}) == (None, None)
    assert gate_path_for("web_search", {"query": "x"}) == (None, None)


# ── The mapping matches the REGISTRY, not a name pattern ───────────────────

def test_every_registered_tool_with_a_path_is_mapped_or_exempt():
    """Build-time guard. Grepping parameter NAMES for '*path*' finds nine
    tools and misses download_file.destination and youtube_transcript.save_to
    — matching a name instead of reading the schema is the original defect one
    level up. This reads the schema."""
    from prometheus.__main__ import create_tool_registry

    signal = re.compile(
        r"\b(path|file|directory|dir|save|destination|written to|write to)\b",
        re.I)
    unaccounted = []
    for schema in create_tool_registry({}, None).list_schemas():
        name = schema["name"]
        if name in PATH_PARAM_EXEMPT:
            continue
        props = (schema.get("input_schema") or schema.get("parameters") or {}
                 ).get("properties", {})
        for pname, pspec in props.items():
            if pname in ("cwd", "watch_dir"):
                # STILL out of scope, and now the ONLY things that are.
                # `root` came into scope 2026-08-15: a read through a denied
                # root is the same read, and grep prints matching lines.
                #
                # cwd/watch_dir are a DIFFERENT class and are surveyed
                # separately — they are deferred-EXECUTION locations, not
                # read roots. bash.cwd already has its own workspace lock;
                # cron_create.cwd and task_create.watch_dir have none at all.
                continue
            blob = f"{pname} {pspec.get('description', '')}"
            if signal.search(blob) and TOOL_PATH_PARAM.get(name) != pname:
                if "path" in pname.lower() or "destination" in pname.lower() \
                        or "save" in pname.lower():
                    unaccounted.append(f"{name}.{pname}")
    assert not unaccounted, (
        "these tool parameters look like filesystem paths and are neither "
        "mapped in TOOL_PATH_PARAM nor exempt in PATH_PARAM_EXEMPT — the gate "
        f"would not see them:\n  " + "\n  ".join(sorted(set(unaccounted)))
    )


def test_no_mapped_parameter_is_missing_from_its_tool():
    """The mirror direction: a mapping naming a parameter the tool does not
    declare is exactly the original bug, and would read as configured."""
    from prometheus.__main__ import create_tool_registry

    by_name = {s["name"]: s for s in create_tool_registry({}, None).list_schemas()}
    # Tools registered only when their subsystem is on: checked against their own input model.
    from prometheus.tools.builtin.bb_merge import BbMergeTool
    from prometheus.tools.builtin.lsp import LSPTool
    for conditional in (LSPTool(), BbMergeTool()):
        by_name.setdefault(conditional.name, {"input_schema": conditional.input_model.model_json_schema()})
    for tool, param in TOOL_PATH_PARAM.items():
        schema = by_name.get(tool)
        assert schema, f"TOOL_PATH_PARAM names {tool!r}, which is not registered"
        props = (schema.get("input_schema") or schema.get("parameters") or {}
                 ).get("properties", {})
        assert param in props, (
            f"TOOL_PATH_PARAM says {tool}.{param}, but the tool declares "
            f"{sorted(props)} — this is the original defect verbatim"
        )


# ── The exemptions carry their own guards ──────────────────────────────────

def test_vault_read_confines_itself(tmp_path):
    """An exemption without its own guard is a hole. vault_read is exempt
    because its `path` is vault-relative; it must still refuse to escape."""
    from prometheus.__main__ import create_tool_registry
    from prometheus.tools.base import ToolExecutionContext

    tool = create_tool_registry({}, None).get("vault_read")
    result = asyncio.run(tool.execute(
        tool.input_model(path="../../../../etc/passwd"),
        ToolExecutionContext(cwd=str(tmp_path)),
    ))
    assert result.is_error, "vault_read escaped its root via ../"


def test_todo_write_takes_no_path(tmp_path):
    """todo_write used to be EXEMPT here with a `path` "relative to a scratchpad" that was really the daemon's
    working directory. It now takes no path: a call naming one is refused, and nothing is written there.
    The rest is pinned in tests/test_todo_write_fixed_file.py."""
    from pydantic import ValidationError

    from prometheus.__main__ import create_tool_registry

    tool = create_tool_registry({}, None).get("todo_write")
    assert "todo_write" not in PATH_PARAM_EXEMPT
    assert "path" not in tool.input_model.model_json_schema().get("properties", {})
    escape = tmp_path / "escaped-todo.md"
    with pytest.raises(ValidationError):
        tool.input_model.model_validate({"item": "x", "path": str(escape)})
    assert not escape.exists()


# ── The pattern that hid this must be structurally impossible ──────────────

#: Tests allowed to call ``gate.evaluate(file_path=...)`` directly, with the
#: reason. A shrinking debt list, enforced in BOTH directions like
#: KNOWN_UNREAD: an unlisted offender fails (new drift), and a listed file
#: that no longer does it fails too (stale entry).
#:
#: These were never wrong to EXIST — unit-testing the gate's logic is fine.
#: What was wrong is that they were the ONLY coverage, so the gate's logic was
#: proven while the caller that feeds it was not. This file is the other half.
_DIRECT_EVALUATE_TESTS: dict[str, str] = {
    "test_write_boundary_is_a_property.py":
        "its BOUNDARY tests go through _execute_tool_call, as this file "
        "requires — the one direct call is the OVER-REFUSAL probe, which "
        "reproduces call shapes the agent loop cannot produce: a bash call "
        "carrying cron's working directory, and a read whose caller omits "
        "is_read_only. Those two are what made the naive 'carries a path and "
        "is not read-only' predicate over-fire on 23 tests, so the probe has "
        "to construct them directly; no tool dispatch produces them. "
        "Registered rather than exempted: if that file stops calling evaluate "
        "directly, this entry fails as a stale registration.",
    "test_permissions.py":
        "unit tests of the gate's decision table; the wiring they assume is "
        "now covered here through _execute_tool_call",
    "test_approval_queue.py":
        "asserts the queue's handling of an APPROVE decision, not the path "
        "extraction that produces one",
    "test_gate_toggle.py":
        "unit tests of the runtime mode toggle's effect on the decision "
        "table (APPROVE in default -> ALLOW in autonomous); the path-"
        "extraction wiring is covered here through _execute_tool_call",
    "test_grant_floor_invariant.py":
        "SPRINT-CONSENT: pins the ORDERING INSIDE evaluate() — the floor "
        "check must precede the grant check, so a grant can never resurrect "
        "a blocked path. That is a property of evaluate() itself, not of the "
        "caller that feeds it, and the delivery half is already covered here "
        "through _execute_tool_call. Driving a 32-cell grant-kind x "
        "floor-target matrix through the tool layer would multiply the cost "
        "without testing anything the matrix is for. Registered rather than "
        "exempted: if that file ever stops calling evaluate directly, this "
        "entry fails as a stale registration.",
    "test_config_fallback_callers.py":
        "asserts WHICH CONFIG the gate was built from, not whether a caller "
        "reaches it with a path. SecurityGate.from_config()'s fallback named a "
        "file one directory above the repo root, so denied_commands, "
        "workspace_root, allowed_commands, permission_mode and grants were all "
        "read as absent; those tests pin each one to a decision now that the "
        "file loads. The decision table is the SUBJECT there — evaluate() is "
        "how you read a policy back out — and the delivery half is covered "
        "here through _execute_tool_call, unchanged by that fix.",
    "test_session_workspace.py": (
        "Item W: two direct evaluate(file_path=…, workspace_roots=…) calls show "
        "the boundary INVERTING when the session's roots are supplied — the same "
        "test then drives the real path (run_loop → _execute_tool_call) and "
        "asserts the tool executed, so the direct calls are the demonstration, "
        "not the proof."
    ),
    "test_cautious_permission_mode.py": (
        "the new `cautious` mode's decision table (every model-run bash and every file write asks, in both "
        "origins; reads do not), read straight out of evaluate(). The same file then drives a write and a "
        "shell command through _execute_tool_call with a prompt that answers no, and asserts nothing landed, so "
        "the direct calls are the table and the dispatch tests are the proof. Registered, not exempted: if that "
        "file stops calling evaluate directly this entry fails as stale."
    ),
    "test_cautious_asks_in_every_turn.py": (
        "cautious's shell rule in the OWNER's turns (user origin), read straight out of evaluate(), with a trusted "
        "command and a read as controls. The same file drives a held write_file and then the same write through "
        "bash in a user-origin session through _execute_tool_call with a prompt that answers no, and asserts the "
        "file is not there, so the direct calls are the table and the dispatch test is the proof."
    ),
    "test_devices_db_floor.py": (
        "the device registry joins the always-denied floor: direct evaluate(file_path=…) calls read the gate's "
        "decision for each spelling of the registry (default home, -wal, a Linux home, a moved data directory, a "
        "workspace covering it), so the floor table is the subject. The same file drives write_file through "
        "run_loop → _execute_tool_call against a real registry and asserts nothing landed (and that an ordinary "
        "write beside it did), so the direct calls are the table and the loop test is the proof. Registered, not "
        "exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_trusted_state_floor.py": (
        "trusted state (the config, identity files, memory, skills): direct evaluate(file_path=…) calls read the "
        "gate's decision under each config shape (default, gate off, a workspace covering it, a remembered grant), "
        "so the ask-table is the subject. The same file drives write_file through run_loop → _execute_tool_call "
        "against a scratch config directory with the owner's answer as the prompt, and asserts a refused write "
        "landed nothing and an approved one landed. Registered, not exempted: if that file stops calling evaluate "
        "directly this entry fails as stale."
    ),
    "test_cron_floor.py": (
        "the scheduled-jobs files join the always-denied floor: direct evaluate(file_path=...) calls read the "
        "gate's decision for each cron file under each config shape (default, gate off, a workspace covering it), "
        "so the floor table is the subject. The real shell refusal is proven on macOS in the same file. "
        "Registered, not exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_pause_floor.py": (
        "the pause-everything state joins the always-denied floor: direct evaluate(file_path=...) calls read the "
        "gate's decision for pause.json and its temp file under each config shape (default, gate off, a workspace "
        "covering it), so the floor table is the subject. The real shell refusal is proven on macOS in the same "
        "file. Registered, not exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_startup_floor.py": (
        "what starts Prometheus joins the write floor: direct evaluate(file_path=...) calls read the gate's decision "
        "for each service file and install folder under each config shape (default, autonomous, a workspace covering "
        "it, this process's own install), so the floor table is the subject. The same file drives write_file "
        "through run_loop → _execute_tool_call against scratch unit, LaunchAgents and venv folders and asserts "
        "nothing landed (and that an ordinary write beside them did), and proves the shell refusal on macOS. "
        "Registered, not exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_state_floor_keys_launch.py": (
        "the node keys, the MCP store and launch configuration join the floor: direct evaluate(file_path=...) calls "
        "read the gate's decision for each file under each config shape (default, gate off, a workspace covering "
        "it, any home, a moved config or node directory), so the floor table is the subject. The same file drives "
        "write_file through run_loop → _execute_tool_call against a scratch config directory and asserts nothing "
        "landed (and that an ordinary write beside it did), and proves the shell refusal on macOS. Registered, not "
        "exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_instruction_file_writes.py": (
        "project instruction files (the assembler's CONVENTION_FILES and .prometheus/rules/*.md): direct "
        "evaluate(file_path=…) calls read the gate's decision for each name, nesting, case and config shape, so "
        "the ask-table is the subject. The same file drives write_file through run_loop → _execute_tool_call with "
        "the owner's answer as the prompt, and asserts a refused write landed nothing and an approved one landed. "
        "Registered, not exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_configured_grants_survive_a_restart.py": (
        "A remembered approval or a hand-written security.grants row must be in force after the daemon restarts "
        "(the daemon's factory never passed grants=). Direct evaluate(file_path=…) calls read the gate's DECISION "
        "for one target before and after a restart, with the workspace roots the agent loop supplies, so the "
        "subject is what the rebuilt gate remembers, not whether a caller delivers a path. The delivery half is "
        "covered in the same file through _execute_tool_call: a write into a granted folder asks before the grant "
        "is loaded and does not after. Registered, not exempted: if that file stops calling evaluate directly "
        "this entry fails as stale."
    ),
    "test_bridge_reads_only_its_own_attachments.py": (
        "GHSA-v65x: a message's text never becomes a file read. One CONTROL calls evaluate(file_path=…) directly to "
        "read the gate's DECISION for a picture under ~/.ssh, so the test can show the gate denies it before it shows "
        "that the old \"[Image: /path]\" marker no longer reaches it; the subject is that nothing opens the path, "
        "not whether a caller delivers one. The delivery half is the same file driving the bridge's own send and "
        "upload paths. Registered, not exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_credentials_folder_floor.py": (
        "the credentials folder (~/.config/prometheus) is denied whole: direct evaluate(file_path=…) calls read the "
        "gate's DECISION for each file in it (the env file's backup, the APNs signing key, a token file) for a read "
        "and a write, with and without a configured denied_paths list, so the floor table is the subject, not "
        "whether a caller delivers a path. The delivery half is covered by the tests of the file tools that "
        "pass file_path to the gate, and the shell's half by the profile tests beside it. Registered, not exempted: "
        "if that file stops calling evaluate directly this entry fails as stale."
    ),
    "test_denied_prune.py": (
        "P4.1 matcher-drift fix: THREE readers share one deny list — the gate, "
        "the grep/glob prune layer, and the /workspace validator — and they used "
        "to match it three different ways (fnmatch vs Path.glob vs "
        "Path.resolve), so the shipped credential floor held at the gate and was "
        "inert in the other two. test_the_gate_and_the_prune_layer_agree calls "
        "evaluate(file_path=…) to read the gate's DECISION so it can be compared "
        "cell-for-cell against the other two readers; the subject is that the "
        "three answers are identical, not whether a caller delivers a path. The "
        "delivery half is covered here through _execute_tool_call, and the "
        "prune/validator halves are driven through the real GrepTool/GlobTool "
        "and validate_workspace_path. Registered, not exempted: if that file "
        "stops calling evaluate directly this entry fails as stale."
    ),
    "test_bots_package_and_isolation.py": (
        "WP-X.48 / B-1 per-bot Grant scoping: direct evaluate(file_path=…) calls unit-test "
        "SecurityGate's bot_id grant matching across owner, bot-a, bot-b, and malformed bot: "
        "contexts; the subject is Grant.bot_id isolation inside SecurityGate.evaluate itself, "
        "not whether a caller delivers a path (covered here through _execute_tool_call). "
        "Registered, not exempted: if that file stops calling evaluate directly this entry fails as stale."
    ),
}


def test_direct_gate_evaluate_calls_are_registered():
    """THE guard. Every test of this control used to call
    ``gate.evaluate(..., file_path=p)`` directly — supplying the argument the
    caller never supplied. That is why four months of green meant nothing.

    ``file_path=None`` is not the pattern (it asserts the absence of a path,
    which is honest), so only a real value counts.
    """
    tests_dir = Path(__file__).resolve().parent
    pattern = re.compile(r"\.evaluate\s*\([^)]*\bfile_path\s*=\s*(?!None)", re.S)
    found = set()
    for py in tests_dir.rglob("test_*.py"):
        if py.resolve() == Path(__file__).resolve():
            continue
        if pattern.search(py.read_text(encoding="utf-8", errors="replace")):
            found.add(py.name)
    new = sorted(found - set(_DIRECT_EVALUATE_TESTS))
    assert not new, (
        "these tests call gate.evaluate(file_path=<value>) by hand — the exact "
        "pattern that hid a four-month-live hole, because it simulates a "
        "caller that did not exist. Drive the gate through _execute_tool_call, "
        "or register the file with a reason:\n  " + "\n  ".join(new)
    )
    stale = sorted(set(_DIRECT_EVALUATE_TESTS) - found)
    assert not stale, (
        "registered file no longer calls evaluate(file_path=...) — remove it "
        "from _DIRECT_EVALUATE_TESTS:\n  " + "\n  ".join(stale)
    )


def test_this_file_reaches_the_gate_through_the_real_dispatch_path():
    """The registry above is only safe because this file exists. If these
    tests ever stop driving _execute_tool_call, the debt list becomes an
    allowlist over nothing."""
    text = Path(__file__).read_text(encoding="utf-8")
    assert "_execute_tool_call(" in text
    assert text.count("_execute_tool_call(") >= 2


# ── Directory roots: the gate must see them (2026-08-15) ───────────────────
#
# `grep --root ~/.ssh` was silently exempt while `read_file ~/.ssh/id_rsa`
# was refused — and grep prints matching LINES, so it was a content read
# around denied_paths. The cause was a NAME-pattern enumeration
# (`_PATH_SHAPED`) with no "root" in it, the third such miss; classification
# now comes from the tool's own schema.

class TestDirectoryRootsAreInScope:

    def _schema(self, tool_name):
        from prometheus.__main__ import create_tool_registry
        for s in create_tool_registry({}, None).list_schemas():
            if s["name"] == tool_name:
                return s
        raise AssertionError(f"{tool_name} not registered")

    @pytest.mark.parametrize("tool", ["grep", "glob"])
    def test_absolute_root_is_ruled_on(self, tool):
        path, unknown = gate_path_for(
            tool, {"root": "/home/will/.ssh"}, schema=self._schema(tool),
        )
        assert unknown is None
        # The gate rules on the resolved path, as the relative-root test below
        # asserts too. On Linux that is the same string; on macOS /home is a
        # symlink to /System/Volumes/Data/home.
        assert path == str(Path("/home/will/.ssh").resolve()), (
            "the gate cannot rule on what it cannot see")

    @pytest.mark.parametrize("tool", ["grep", "glob"])
    def test_relative_root_resolves_against_base_not_unknown(self, tool, tmp_path):
        """100 of 124 real roots are relative. UNKNOWN here would prompt on
        ~81% of rooted calls — and the tool itself resolves against cwd, so
        refusing to resolve would rule on a different path than it reads."""
        path, unknown = gate_path_for(
            tool, {"root": "src/prometheus"},
            schema=self._schema(tool), base=tmp_path,
        )
        assert unknown is None, "a relative directory root must not prompt"
        assert path == str((tmp_path / "src/prometheus").resolve())

    def test_relative_FILE_target_is_still_unknown(self, tmp_path):
        """The write-side rule is untouched: resolving a relative WRITE
        target against the process cwd would let the working directory decide
        whether a write is allowed."""
        path, unknown = gate_path_for(
            "write_file", {"path": "notes.md"},
            schema=self._schema("write_file"), base=tmp_path,
        )
        assert path is None
        assert unknown and "relative" in unknown

    def test_no_base_falls_back_to_unknown_not_silence(self):
        """Without a base a relative root cannot be resolved — it must prompt,
        never resolve to 'this tool targets no path'."""
        path, unknown = gate_path_for(
            "grep", {"root": "src"}, schema=self._schema("grep"), base=None,
        )
        assert path is None
        assert unknown


class TestPathClassificationComesFromTheSchema:
    """The third name-pattern enumeration is retired."""

    def test_substring_tuple_is_gone(self):
        import prometheus.permissions.tool_paths as tp

        assert not hasattr(tp, "_PATH_SHAPED")
        assert not hasattr(tp, "_looks_path_shaped")

    def test_every_mapped_param_is_declared_in_its_schema(self):
        """The mapping and the schema must agree — a mapping the schema does
        not back is the original defect, and a declaration nothing maps is
        the grep.root hole."""
        from prometheus.__main__ import create_tool_registry
        from prometheus.permissions.path_schema import declared_path_params

        for s in create_tool_registry({}, None).list_schemas():
            name = s["name"]
            declared = declared_path_params(s)
            mapped = TOOL_PATH_PARAM.get(name)
            if mapped:
                assert mapped in declared, (
                    f"{name}.{mapped} is mapped but its schema does not "
                    f"declare it a path (declares: {sorted(declared)})"
                )
            for param in declared:
                assert mapped == param or name in PATH_PARAM_EXEMPT, (
                    f"{name}.{param} declares itself a path but is neither "
                    f"mapped nor exempt — this is grep.root verbatim"
                )

    def test_unmapped_tool_is_loud_only_when_its_schema_says_path(self):
        """No schema declaration → no guess. The old code guessed from the
        NAME and got it wrong three times."""
        assert gate_path_for("some_new_tool", {"output_path": "/tmp/x"}) == (None, None)
        path, unknown = gate_path_for(
            "some_new_tool", {"output_path": "/tmp/x"},
            schema={"properties": {"output_path": {"x-prometheus-path": "file"}}},
        )
        assert path is None and unknown and "unrecognised" in unknown
