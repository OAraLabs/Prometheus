"""Post-merge acceptance check (blackboard protocol §7, experimental).

The authoritative "is this item done" gate: re-run the item's acceptance
command on the INTEGRATED tree (the integration branch's tip after the
merge), and store the result SEPARATELY from the branch-local one. Green
plus green does not equal green — they are different trees, different
runs, different files.

This module is the check itself, callable by the merge flow (PR #966's
tool wires it accept-before-advance) and by tests. It is off by default
in the sense that nothing calls it until the blackboard pieces are
enabled; the function itself never touches the network or the model.

The command is read VERBATIM from the roadmap on the board, by item id
(review #2: nothing but the human-owned roadmap decides what runs) — a
caller cannot supply one. It runs through the SAME coding sandbox a
coding run's acceptance uses (ProcessSandbox: floored_argv read/write
floors with the temp checkout as the only workspace, and the sandbox's
env allowlist — never the daemon's environment with its API keys).

The result record is the protocol's (§7): kind=merged, the tree it ran
on, expected_exit_code, exit_code, daemon-computed passed, output
reference, timestamps. It is written to the board's orphan ref under
results/merged/<item-id>/<merge-id>.json with git plumbing (hash-object,
mktree, commit-tree, update-ref) — never a checkout, never a working-tree
write, so coordination writes stay off CI. The output is stored IN the
board tree next to the record (a referenced blob — a dangling
hash-object blob would be pruned by git gc). Every board write is a
compare-and-swap (update-ref <ref> <new> <old>, retry on mismatch): the
run harness and the merge flow are both writers.

A mission id is REQUIRED: the bare ref refs/blackboard would block every
refs/blackboard/<mission> ref (git cannot hold both).

Source: novel code for Prometheus, 2026-11-26.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_GIT_TIMEOUT = 120
#: Acceptance commands get the same wall budget a coding run's acceptance
#: gets by default (coding/session.py acceptance_timeout_seconds).
_ACCEPT_TIMEOUT = 240.0
#: How much of the command's output the record's output file keeps.
_OUTPUT_CAP = 64_000
#: CAS retries when a concurrent writer moved the board ref between our
#: read and our update-ref.
_CAS_RETRIES = 5

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_BAD_REF_CHARS = frozenset("~^:?*[\\ \t\r\n\x00\x7f")
_DYNAMIC_DANGEROUS_CONFIG_RE = (
    r"^(filter\.|merge\..+\.driver|diff\..+\.(textconv|command|external)"
    r"|gpg\..+\.program|credential(\..+)?\.helper)"
)
_GIT_DIR_WALK_LIMIT = 50_000
_HARDENED_GIT_SWITCHES: tuple[str, ...] = (
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    "-c", "commit.gpgsign=false",
    "-c", "tag.gpgsign=false",
    "-c", "gpg.program=/usr/bin/false",
    "-c", "core.sshCommand=/usr/bin/false",
    "-c", "core.editor=/usr/bin/false",
    "-c", "core.pager=cat",
    "-c", "core.askPass=/usr/bin/false",
    "-c", "diff.external=",
    "-c", "core.attributesFile=/dev/null",
    "-c", "gc.auto=0",
    "-c", "maintenance.auto=false",
    "-c", "safe.bareRepository=explicit",
    "-c", "protocol.file.allow=never",
    "-c", "submodule.recurse=false",
    "--no-optional-locks",
    "--no-pager",
)
_cached_git_bin: str | None = None


class AcceptanceError(Exception):
    """The check could not run (not a repo, unknown ref, board write failed)."""


def _hardened_git_bin() -> str:
    """Resolve git by absolute path in fixed system folders (never ambient daemon PATH)."""
    global _cached_git_bin
    if _cached_git_bin and os.path.isfile(_cached_git_bin) and os.access(_cached_git_bin, os.X_OK):
        return _cached_git_bin
    from prometheus.security.git_read import _find_git

    found = _find_git()
    if not found:
        raise AcceptanceError("git executable not found in standard system directories")
    _cached_git_bin = found
    return found


def _hardened_git_env() -> dict[str, str]:
    """Minimal scrubbed git environment — no daemon secrets, tokens, or ambient GIT_* overrides."""
    from prometheus.security.git_read import GIT_PATH

    return {
        "PATH": GIT_PATH,
        "LANG": "C",
        "LC_ALL": "C",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_PAGER": "cat",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Prometheus Blackboard",
        "GIT_AUTHOR_EMAIL": "blackboard@local",
        "GIT_COMMITTER_NAME": "Prometheus Blackboard",
        "GIT_COMMITTER_EMAIL": "blackboard@local",
    }


def _repo_config_neutralize_env(repo: Path) -> dict[str, str]:
    """Inspect repo/worktree git config (pure config parse) and build ``GIT_CONFIG_*``
    env overrides neutralizing every custom filter, merge driver, diff helper, gpg
    program, or credential helper — including dotted and ``=`` subsection names.

    Fails closed (:class:`AcceptanceError`) if config inspection errors instead of
    running git unneutralized.
    """
    git_bin = _hardened_git_bin()
    env = _hardened_git_env()
    try:
        proc = subprocess.run(
            [
                git_bin,
                "-C",
                str(repo),
                "--no-optional-locks",
                "config",
                "-z",
                "--name-only",
                "--get-regexp",
                _DYNAMIC_DANGEROUS_CONFIG_RE,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcceptanceError(f"cannot inspect git config for {repo}: {exc}") from exc
    if proc.returncode == 1:
        return {}
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise AcceptanceError(f"git config inspection failed for {repo}: {detail}")
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    filter_prefixes: set[str] = set()
    for raw_key in proc.stdout.split("\0"):
        key = raw_key.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        if key.startswith("filter.") and key.endswith(".required"):
            pairs.append((key, "false"))
        else:
            pairs.append((key, ""))
        if key.startswith("filter.") and key.count(".") >= 2:
            filter_prefixes.add(key.rsplit(".", 1)[0])
    for prefix in sorted(filter_prefixes):
        req_key = f"{prefix}.required"
        if req_key not in seen:
            seen.add(req_key)
            pairs.append((req_key, "false"))
    if not pairs:
        return {}
    overrides: dict[str, str] = {"GIT_CONFIG_COUNT": str(len(pairs))}
    for idx, (k, v) in enumerate(pairs):
        overrides[f"GIT_CONFIG_KEY_{idx}"] = k
        overrides[f"GIT_CONFIG_VALUE_{idx}"] = v
    return overrides


def run_hardened_git(
    cwd: Path,
    *args: str,
    input_text: str | None = None,
    timeout: float = _GIT_TIMEOUT,
    neutralize_repo: Path | None = None,
) -> subprocess.CompletedProcess:
    """Execute git with absolute binary path, scrubbed env, and neutralized hooks/fsmonitor/filters."""
    git_bin = _hardened_git_bin()
    env = _hardened_git_env()
    env.update(_repo_config_neutralize_env(neutralize_repo or cwd))
    return subprocess.run(
        [git_bin, "-C", str(cwd), *_HARDENED_GIT_SWITCHES, *args],
        input=input_text,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _git(
    repo: Path,
    *args: str,
    timeout: float = _GIT_TIMEOUT,
    neutralize_repo: Path | None = None,
) -> subprocess.CompletedProcess:
    return run_hardened_git(repo, *args, timeout=timeout, neutralize_repo=neutralize_repo)


def validate_mission_id(mission: str) -> str:
    """Validate a single-segment mission identifier (safe in git refs and board paths)."""
    m = (mission or "").strip()
    if not m or not _SAFE_ID_RE.fullmatch(m) or ".." in m or m.endswith((".lock", ".")):
        raise AcceptanceError(f"mission id required (got {mission!r})")
    return m


def validate_item_id(item_id: str) -> str:
    """Validate a single-segment roadmap item identifier."""
    item = (item_id or "").strip()
    if not item or not _SAFE_ID_RE.fullmatch(item) or ".." in item or item.endswith("."):
        raise AcceptanceError(f"invalid item_id (got {item_id!r})")
    return item


def validate_confined_git_repo(repo_input: str | Path) -> Path:
    """Verify *repo_input* is a self-contained local git repository directory.

    Rejects symlinked repo roots, ``.git`` gitfiles (``gitdir: /outside/...``),
    symlinked ``.git`` / ``refs`` / ``objects`` / ``config`` / ``HEAD`` / ``worktrees``,
    ``commondir`` / ``alternates`` pointers, and any ``rev-parse`` mismatch where
    ``git-dir`` or ``git-common-dir`` escapes ``repo/.git``.
    """
    raw = Path(repo_input).expanduser()
    if raw.is_symlink():
        raise AcceptanceError(f"not a git repository (symlink refused): {raw}")
    repo = raw.resolve()
    if not repo.is_dir():
        raise AcceptanceError(f"not a git repository: {repo}")
    dot_git = repo / ".git"
    if dot_git.is_symlink() or not dot_git.is_dir():
        raise AcceptanceError(f"not a git repository (self-contained .git directory required): {repo}")
    if (dot_git / "commondir").exists() or (dot_git / "commondir").is_symlink():
        raise AcceptanceError(f"not a git repository (commondir refused): {repo}")
    alternates = dot_git / "objects" / "info" / "alternates"
    if alternates.exists() or alternates.is_symlink():
        raise AcceptanceError(f"not a git repository (alternates refused): {repo}")
    # Recursively reject any symlink anywhere inside .git (packed-refs, refs/*,
    # objects/info/*, worktrees/*, info/*, HEAD, config, index, etc.), bounded so
    # an adversarial huge tree fails closed rather than hanging.
    visited = 0
    for root, dirs, files in os.walk(dot_git, followlinks=False):
        root_path = Path(root)
        for name in (*dirs, *files):
            visited += 1
            if visited > _GIT_DIR_WALK_LIMIT:
                raise AcceptanceError(
                    f"not a git repository (.git entry count exceeds {_GIT_DIR_WALK_LIMIT}): {repo}"
                )
            entry = root_path / name
            if entry.is_symlink():
                raise AcceptanceError(f"not a git repository (symlink inside .git refused): {entry}")
    try:
        probe = run_hardened_git(
            repo,
            "rev-parse",
            "--path-format=absolute",
            "--show-toplevel",
            "--git-dir",
            "--git-common-dir",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcceptanceError(f"cannot inspect git repository {repo}: {exc}") from exc
    if probe.returncode != 0:
        raise AcceptanceError(f"not a git repository: {repo}")
    lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    if len(lines) != 3:
        raise AcceptanceError(f"not a git repository: {repo}")
    toplevel, git_dir, common_dir = (Path(ln).resolve() for ln in lines)
    if toplevel != repo or git_dir != dot_git or common_dir != dot_git:
        raise AcceptanceError(
            f"not a git repository (git metadata must reside strictly inside {dot_git}): {repo}"
        )
    return repo


def board_ref_for(board_ref: str, mission: str) -> str:
    """The full board ref. A mission id is REQUIRED — the bare
    ``refs/blackboard`` would block every ``refs/blackboard/<mission>``
    ref (git cannot hold both a ref and a directory of the same name).
    ``board_ref`` must stay under ``refs/blackboard`` so no caller can
    redirect roadmap reads or board writes onto branch/tag namespaces."""
    prefix = (board_ref or "").strip().rstrip("/")
    if prefix != "refs/blackboard" and not prefix.startswith("refs/blackboard/"):
        raise AcceptanceError(f"board_ref must be under refs/blackboard (got {board_ref!r})")
    if (
        ".." in prefix
        or "@{" in prefix
        or any(ch in _BAD_REF_CHARS or ord(ch) < 32 for ch in prefix)
        or any(
            not part or part.startswith(".") or part.endswith((".lock", "."))
            for part in prefix.split("/")
        )
    ):
        raise AcceptanceError(f"invalid board_ref (got {board_ref!r})")
    clean_mission = validate_mission_id(mission)
    return f"{prefix}/{clean_mission}"


def read_roadmap_item(repo: Path, *, mission: str, item_id: str,
                      board_ref: str = "refs/blackboard") -> dict[str, Any]:
    """One item from roadmap.json on the board — never a checkout.

    The roadmap generator (§3, its own PR) emits either a top-level list
    of items or {"items": [...]}; both are read here. A malformed roadmap
    or a missing item is a named error, never a partial parse.
    """
    ref = board_ref_for(board_ref, mission)
    show = _git(repo, "show", f"{ref}:roadmap.json")
    if show.returncode != 0:
        raise AcceptanceError(f"no roadmap.json on {ref}")
    try:
        doc = json.loads(show.stdout)
    except json.JSONDecodeError as exc:
        raise AcceptanceError(f"roadmap.json on {ref} is not valid JSON: {exc}") from exc
    items = doc.get("items") if isinstance(doc, dict) else doc
    if not isinstance(items, list):
        raise AcceptanceError(f"roadmap.json on {ref}: expected a list of items")
    for item in items:
        if isinstance(item, dict) and item.get("id") == item_id:
            return item
    raise AcceptanceError(f"item {item_id!r} not on the roadmap ({ref})")


def run_post_merge_acceptance(
    repo: str | Path,
    *,
    item_id: str,
    integration_ref: str,
    mission: str,
    merge_id: str | None = None,
    board_ref: str = "refs/blackboard",
    timeout_seconds: float = _ACCEPT_TIMEOUT,
    sandbox_backend: str | None = None,
    intent: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the item's acceptance command on the integration ref's tip; record it.

    The command and expected_exit_code come from the roadmap on the board
    (``roadmap.json``, by item id) — the caller supplies neither. The
    command runs in a TEMPORARY detached checkout of ``integration_ref``
    (``git worktree add --detach`` into a sibling temp dir, removed after),
    through the coding sandbox (floors + env allowlist) with that checkout
    as its only workspace, so the operator's working tree is never touched
    and the tree the command sees is exactly the merge result. The record
    is written to the board ref (compare-and-swap) and returned. Raises
    AcceptanceError when the check cannot run (including a refused shell
    floor — nothing runs unfloored); a non-zero exit is a RESULT
    (passed=False), never an exception.
    """
    repo = validate_confined_git_repo(repo)
    clean_mission = validate_mission_id(mission)
    clean_item_id = validate_item_id(item_id)
    board_ref_for(board_ref, clean_mission)  # mission id required, before anything runs
    clean_int_ref = (integration_ref or "").strip()
    if (
        not clean_int_ref
        or clean_int_ref.startswith("-")
        or any(ch in _BAD_REF_CHARS or ord(ch) < 32 for ch in clean_int_ref)
    ):
        raise AcceptanceError(f"invalid integration ref: {integration_ref!r}")
    item = read_roadmap_item(repo, mission=clean_mission, item_id=clean_item_id, board_ref=board_ref)
    acceptance = item.get("acceptance")
    if isinstance(acceptance, dict):
        command = acceptance.get("command")
        expected_exit_code = int(acceptance.get("expected_exit_code", 0))
    elif isinstance(acceptance, str):
        command = acceptance
        expected_exit_code = int(item.get("expected_exit_code", 0))
    else:
        command = None
        expected_exit_code = 0
    if not isinstance(command, str) or not command.strip():
        raise AcceptanceError(f"item {clean_item_id!r} has no acceptance command on the roadmap")

    tip = _git(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", clean_int_ref + "^{commit}")
    if tip.returncode != 0:
        raise AcceptanceError(f"unknown integration ref: {integration_ref}")
    tree_sha = tip.stdout.strip()
    if not _HEX40_RE.fullmatch(tree_sha):
        raise AcceptanceError(f"unknown integration ref: {integration_ref}")
    merge_id = validate_item_id(merge_id) if merge_id is not None else uuid.uuid4().hex[:10]

    import tempfile

    from prometheus.coding.sandbox import create_sandbox
    from prometheus.security.shell_floor import ShellFloorRefused

    if sandbox_backend is None:
        # The CONFIGURED backend — the same one Loop Manager's acceptance
        # uses (coding.sandbox_type, read at the run's sandbox construction)
        # — so a host with bwrap/docker gets the stronger containment here
        # too (review #2 nit). "process" only when nothing is configured.
        from prometheus.config.defaults import resolve_config_path
        from prometheus.config.load import load_config_file

        load = load_config_file(
            resolve_config_path(), subsystem="bb_acceptance",
            substituting="the process sandbox backend", explicit=False,
        )
        coding_cfg = load.section("coding") or {}
        sandbox_backend = str(coding_cfg.get("sandbox_type", "process"))

    started = time.time()
    with tempfile.TemporaryDirectory(prefix="bb-accept-") as tmp:
        checkout = Path(tmp) / "tree"
        add = _git(repo, "worktree", "add", "--detach", str(checkout), tree_sha)
        if add.returncode != 0:
            try:
                _git(repo, "worktree", "prune", timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
            raise AcceptanceError(f"cannot check out {integration_ref}: {add.stderr.strip()}")
        try:
            box = create_sandbox(checkout, task_id=f"bb-accept-{merge_id}",
                                 backend=sandbox_backend)
            try:
                # This function is sync (scripts, tests, the merge tool's
                # worker thread). asyncio.run refuses a running loop, so if a
                # caller invokes us directly from async code we fail loudly
                # rather than deadlock or nest loops.
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    result = asyncio.run(box.run(command, timeout_seconds=timeout_seconds))
                else:
                    # A caller inside a running loop (the merge tool's async
                    # execute) must not block it: the tool offloads this
                    # whole sync function with asyncio.to_thread. Reaching
                    # this branch means a caller did not — refuse loudly
                    # rather than deadlock the loop.
                    raise AcceptanceError(
                        "run_post_merge_acceptance is sync; call it via "
                        "asyncio.to_thread from async code"
                    )
            except ShellFloorRefused as exc:
                # Fail closed: a required floor this host cannot provide
                # means nothing ran — never fall back to an unfloored shell.
                raise AcceptanceError(f"shell floor refused, nothing ran: {exc}") from exc
            finally:
                box.close()
            exit_code = None if result.timed_out else result.exit_code
            output = result.output or ""
            if result.timed_out:
                output = f"acceptance timed out after {timeout_seconds}s\n" + output
        finally:
            try:
                _git(repo, "worktree", "remove", "--force", str(checkout), timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                try:
                    _git(repo, "worktree", "prune", timeout=30)
                except (OSError, subprocess.SubprocessError):
                    pass
    ended = time.time()

    passed = exit_code is not None and exit_code == expected_exit_code
    record_path = f"results/merged/{clean_item_id}/{merge_id}.json"
    # The output lives IN the board tree next to the record — a referenced
    # blob. A bare hash-object blob nothing references is pruned by git gc.
    output_path = f"results/merged/{clean_item_id}/{merge_id}.output.txt"

    record: dict[str, Any] = {
        "item_id": clean_item_id,
        "kind": "merged",
        "merge_id": merge_id,
        "tree": tree_sha,
        "command": command,
        "expected_exit_code": expected_exit_code,
        "exit_code": exit_code,
        "passed": passed,
        "source": "daemon-run",
        "output_ref": output_path,
        "started_at": started,
        "ended_at": ended,
    }
    if intent is not None:
        record["intent"] = intent
    _write_board_files(repo, board_ref=board_ref, mission=clean_mission,
                       files={record_path: json.dumps(record, indent=2),
                              output_path: output[-_OUTPUT_CAP:]})
    return record


def _git_plumbing(repo: Path, *args: str, input_text: str | None = None) -> str:
    """Run one hardened git plumbing command, raising AcceptanceError on any failure/timeout."""
    try:
        proc = run_hardened_git(repo, *args, input_text=input_text, timeout=_GIT_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AcceptanceError(f"git {' '.join(args[:2])} failed: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise AcceptanceError(f"git {' '.join(args[:2])} failed: {detail}")
    return proc.stdout


def _write_board_files(repo: Path, *, board_ref: str, mission: str,
                       files: dict[str, str]) -> None:
    """Add files to the board's orphan ref with git plumbing + CAS.

    Reads the ref's current tree (or starts empty), adds the entries,
    builds nested trees bottom-up, commit-tree with the old tip as parent,
    then ``update-ref <ref> <new> <old>`` — compare-and-swap. On a
    mismatch (a concurrent writer moved the ref: the run harness writes
    branch results while the merge flow writes merged results) the tree
    is re-read and the write retried. Never checks out, never touches the
    working tree. ``ls-tree -r -z`` so quoted/awkward paths round-trip.
    """
    ref = board_ref_for(board_ref, mission)
    blobs: dict[str, str] = {}
    for path, content in files.items():
        blobs[path] = _git_plumbing(
            repo, "hash-object", "-w", "--stdin", input_text=content
        ).strip()

    def mktree(entries: dict[str, str]) -> str:
        dirs: dict[str, dict] = {}
        plain: dict[str, str] = {}
        for p, sha in entries.items():
            if "/" in p:
                head, rest = p.split("/", 1)
                dirs.setdefault(head, {})[rest] = sha
            else:
                plain[p] = sha
        lines = [f"100644 blob {sha}\t{p}\n" for p, sha in sorted(plain.items())]
        for d, sub in sorted(dirs.items()):
            lines.append(f"040000 tree {mktree(sub)}\t{d}\n")
        return _git_plumbing(
            repo, "mktree", "-z", input_text="".join(line[:-1] + "\0" for line in lines)
        ).strip()

    for attempt in range(_CAS_RETRIES):
        parent = _git(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref)
        old = parent.stdout.strip() if parent.returncode == 0 else ""
        entries: dict[str, str] = {}
        if old:
            listing = _git_plumbing(repo, "ls-tree", "-r", "-z", old)
            for entry in listing.split("\0"):
                if not entry:
                    continue
                meta, p = entry.split("\t", 1)
                entries[p] = meta.split()[2]
        entries.update(blobs)
        tree = mktree(entries)
        args = ["commit-tree", tree, "-m", f"board: {', '.join(sorted(files))}"]
        if old:
            args += ["-p", old]
        commit = _git_plumbing(repo, *args).strip()
        # compare-and-swap: the ref must still be where we read it
        upd = _git(repo, "update-ref", ref, commit, old or "0" * 40)
        if upd.returncode == 0:
            return
        log.info("board CAS mismatch on %s (attempt %d) — re-reading", ref, attempt + 1)
    raise AcceptanceError(f"board ref update failed after {_CAS_RETRIES} CAS attempts: {ref}")


def _write_board_record(repo: Path, *, board_ref: str, mission: str,
                        path: str, content: str) -> None:
    """One-file convenience over :func:`_write_board_files` (the run
    harness's branch-local records use the same CAS plumbing)."""
    _write_board_files(repo, board_ref=board_ref, mission=mission,
                       files={path: content})