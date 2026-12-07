"""Orphan-branch board plumbing, interpretations log, amendments, and computed overlay.

Implements ``docs/contracts/blackboard.md`` §2, §3, §4, §7:
- All board state lives on ``refs/blackboard/<mission-id>`` — never on ``main``,
  never checked out into the operator's working tree.
- Every board write uses hardened git plumbing + compare-and-swap (``update-ref``).
- ``mission.md`` is immutable after ``init_mission()``.
- ``interpretations.md`` is strictly append-only (verified both on write and across git history).
- ``status`` is computed in open code from board results + ``git merge-base --is-ancestor``
  (green AND landed), with stale-evidence detection when later commits on
  ``bb/<mission>/integrate`` touch files verified by an earlier merged item.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus.blackboard.roadmap import (
    RoadmapError,
    parse_roadmap_md,
    render_roadmap_json,
)
from prometheus.coding.acceptance import (
    _BAD_REF_CHARS,
    _CAS_RETRIES,
    _HEX40_RE,
    _OUTPUT_CAP,
    AcceptanceError,
    _git_plumbing,
    _write_board_files,
    board_ref_for,
    read_roadmap_item,
    run_hardened_git,
    validate_confined_git_repo,
    validate_item_id,
    validate_mission_id,
)

log = logging.getLogger(__name__)

_DEFAULT_BOARD_REF = "refs/blackboard"
_VALID_BRANCH_SOURCES = frozenset({"daemon-run", "agent-report"})
_INTERPRETATION_FORBIDDEN_LINE_PREFIXES = (
    "##",
    "question:",
    "resolution:",
    "rationale:",
    "decided-by:",
    "supersedes:",
)
_INTERPRETATIONS_HEADER = (
    "# Interpretations Log\n\n"
    "Append-only case law for resolved underspecifications (`blackboard/0` §4).\n"
)


class BlackboardError(Exception):
    """Named error raised by open Blackboard board operations."""


def _validate_interpretation_body(label: str, value: str, *, max_len: int = 4000) -> str:
    """Validate multiline interpretation text and refuse Markdown/header injection (B4)."""
    text = _validate_multiline(label, value, max_len=max_len)
    for line in text.splitlines():
        stripped_lower = line.lstrip().lower()
        if any(stripped_lower.startswith(pref) for pref in _INTERPRETATION_FORBIDDEN_LINE_PREFIXES):
            raise BlackboardError(
                f"{label} contains forbidden interpretation header prefix on line: {line[:60]!r}"
            )
    return text


def _git(repo: Path, *args: str, input_text: str | None = None):
    try:
        return run_hardened_git(repo, *args, input_text=input_text)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc


def _validate_base_ref(base_ref: str) -> str:
    clean = (base_ref or "").strip()
    if (
        not clean
        or clean.startswith("-")
        or any(ch in _BAD_REF_CHARS or ord(ch) < 32 for ch in clean)
    ):
        raise BlackboardError(f"invalid base_ref: {base_ref!r}")
    return clean


def _validate_single_line(label: str, value: str, *, max_len: int = 400) -> str:
    text = (value or "").strip()
    if not text or "\n" in text or "\r" in text or "\x00" in text:
        raise BlackboardError(f"{label} must be a non-empty single line")
    if len(text) > max_len:
        raise BlackboardError(f"{label} exceeds max length ({max_len})")
    return text


def _validate_multiline(label: str, value: str, *, max_len: int = 8000) -> str:
    text = (value or "").strip()
    if not text or "\x00" in text:
        raise BlackboardError(f"{label} must be non-empty")
    if len(text) > max_len:
        raise BlackboardError(f"{label} exceeds max length ({max_len})")
    return text


def _integration_branch_name(mission_id: str) -> str:
    return f"bb/{mission_id}/integrate"


def read_board_file(
    repo: str | Path,
    *,
    mission_id: str,
    rel_path: str,
    board_ref: str = _DEFAULT_BOARD_REF,
) -> str | None:
    """Read one file from ``refs/blackboard/<mission_id>`` without checking out."""
    try:
        clean_repo = validate_confined_git_repo(repo)
        ref = board_ref_for(board_ref, mission_id)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc
    clean_rel = (rel_path or "").strip().lstrip("/")
    if (
        not clean_rel
        or ".." in clean_rel.split("/")
        or any(ord(ch) < 32 for ch in clean_rel)
    ):
        raise BlackboardError(f"invalid board path: {rel_path!r}")
    show = _git(clean_repo, "show", "--end-of-options", f"{ref}:{clean_rel}")
    if show.returncode != 0:
        return None
    return show.stdout


def init_mission(
    repo: str | Path,
    *,
    mission_id: str,
    mission_md: str,
    roadmap_md: str,
    base_ref: str = "HEAD",
    board_ref: str = _DEFAULT_BOARD_REF,
) -> dict[str, Any]:
    """Initialize a Blackboard mission: orphan board ref + ``bb/<mission>/integrate`` (§2, §3, §7).

    Refuses to overwrite an existing board ref or integration branch.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        clean_mission = validate_mission_id(mission_id)
        ref = board_ref_for(board_ref, clean_mission)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    clean_mission_md = _validate_multiline("mission_md", mission_md, max_len=64_000)
    clean_base = _validate_base_ref(base_ref)
    try:
        items = parse_roadmap_md(roadmap_md, mission_id=clean_mission)
        roadmap_json = render_roadmap_json(items, mission_id=clean_mission)
    except RoadmapError as exc:
        raise BlackboardError(str(exc)) from exc

    # Refuse if board ref or integration branch already exists.
    existing_board = _git(clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref)
    if existing_board.returncode == 0:
        raise BlackboardError(f"mission board already exists: {ref}")

    integrate_branch = _integration_branch_name(clean_mission)
    integrate_ref = f"refs/heads/{integrate_branch}"
    existing_int = _git(
        clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", integrate_ref
    )
    if existing_int.returncode == 0:
        raise BlackboardError(f"integration branch already exists: {integrate_branch}")

    base_proc = _git(
        clean_repo,
        "rev-parse",
        "--verify",
        "--quiet",
        "--end-of-options",
        f"{clean_base}^{{commit}}",
    )
    if base_proc.returncode != 0 or not _HEX40_RE.fullmatch(base_proc.stdout.strip()):
        raise BlackboardError(f"unknown base_ref commit: {base_ref!r}")
    base_sha = base_proc.stdout.strip()

    # Create-only CAS commit on the orphan board ref (prevents concurrent init_mission
    # from overwriting an already-created mission.md).
    init_files = {
        "mission.md": clean_mission_md.rstrip() + "\n",
        "roadmap.md": roadmap_md.rstrip() + "\n",
        "roadmap.json": roadmap_json,
        "interpretations.md": _INTERPRETATIONS_HEADER,
    }
    try:
        entries = {
            path: _git_plumbing(clean_repo, "hash-object", "-w", "--stdin", input_text=content).strip()
            for path, content in init_files.items()
        }
        tree = _build_tree(clean_repo, entries)
        commit = _git_plumbing(
            clean_repo,
            "commit-tree",
            tree,
            "-m",
            f"mission({clean_mission}): init board",
        ).strip()
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    board_upd = _git(clean_repo, "update-ref", ref, commit, "0" * 40)
    if board_upd.returncode != 0:
        raise BlackboardError(
            f"mission board already exists or create-only CAS failed for {ref}: {board_upd.stderr.strip()}"
        )

    # Create integration branch by CAS (must not already exist).
    upd = _git(clean_repo, "update-ref", integrate_ref, base_sha, "0" * 40)
    if upd.returncode != 0:
        raise BlackboardError(
            f"failed to create integration branch {integrate_branch}: {upd.stderr.strip()}"
        )

    import hashlib
    canonical_roadmap = json.dumps(
        json.loads(roadmap_json), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    roadmap_sha256 = hashlib.sha256(canonical_roadmap).hexdigest()
    mission_md_sha256 = hashlib.sha256(init_files["mission.md"].encode("utf-8")).hexdigest()

    return {
        "mission_id": clean_mission,
        "board_ref": ref,
        "board_commit": commit,
        "integration_branch": integrate_branch,
        "base_sha": base_sha,
        "items_count": len(items),
        "roadmap_sha256": roadmap_sha256,
        "mission_md_sha256": mission_md_sha256,
    }


def append_interpretation(
    repo: str | Path,
    *,
    mission_id: str,
    item_id: str,
    title: str,
    question: str,
    resolution: str,
    rationale: str,
    decided_by: str,
    supersedes: str = "none",
    board_ref: str = _DEFAULT_BOARD_REF,
) -> dict[str, Any]:
    """Append one resolved underspecification to ``interpretations.md`` via CAS (§4).

    Strictly append-only: existing bytes are preserved verbatim and retried on CAS mismatch.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        clean_mission = validate_mission_id(mission_id)
        clean_item = validate_item_id(item_id)
        ref = board_ref_for(board_ref, clean_mission)
        # Item must exist on the roadmap.
        read_roadmap_item(clean_repo, mission=clean_mission, item_id=clean_item, board_ref=board_ref)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    clean_title = _validate_single_line("title", title, max_len=200)
    clean_question = _validate_interpretation_body("question", question, max_len=4000)
    clean_resolution = _validate_interpretation_body("resolution", resolution, max_len=4000)
    clean_rationale = _validate_interpretation_body("rationale", rationale, max_len=4000)
    clean_decided_by = _validate_single_line("decided_by", decided_by, max_len=200)
    clean_supersedes = _validate_single_line("supersedes", supersedes or "none", max_len=200)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry_block = (
        f"\n## {ts} — item {clean_item} — {clean_title}\n"
        f"Question: {clean_question}\n"
        f"Resolution: {clean_resolution}\n"
        f"Rationale: {clean_rationale}\n"
        f"Decided-by: {clean_decided_by}\n"
        f"Supersedes: {clean_supersedes}\n"
    )

    for attempt in range(_CAS_RETRIES):
        parent = _git(clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref)
        if parent.returncode != 0 or not _HEX40_RE.fullmatch(parent.stdout.strip()):
            raise BlackboardError(f"mission board not found: {ref}")
        old = parent.stdout.strip()

        try:
            listing = _git_plumbing(clean_repo, "ls-tree", "-r", "-z", old)
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

        entries: dict[str, str] = {}
        for entry in listing.split("\0"):
            if not entry:
                continue
            meta, path = entry.split("\t", 1)
            entries[path] = meta.split()[2]

        if "interpretations.md" in entries:
            show = _git(clean_repo, "show", "--end-of-options", f"{old}:interpretations.md")
            if show.returncode != 0:
                raise BlackboardError(
                    f"failed to read existing interpretations.md on {old[:10]}: {show.stderr.strip()}"
                )
            existing = show.stdout
        else:
            existing = _INTERPRETATIONS_HEADER
        if not existing.endswith("\n"):
            existing += "\n"
        new_text = existing + entry_block
        if not new_text.startswith(existing):
            raise BlackboardError("interpretations append-only invariant violated")

        try:
            blob_sha = _git_plumbing(
                clean_repo, "hash-object", "-w", "--stdin", input_text=new_text
            ).strip()
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

        entries["interpretations.md"] = blob_sha

        try:
            tree = _build_tree(clean_repo, entries)
            commit = _git_plumbing(
                clean_repo,
                "commit-tree",
                tree,
                "-p",
                old,
                "-m",
                f"interpretation({clean_item}): {clean_title} [by {clean_decided_by}]",
            ).strip()
        except AcceptanceError as exc:
            raise BlackboardError(str(exc)) from exc

        upd = _git(clean_repo, "update-ref", ref, commit, old)
        if upd.returncode == 0:
            return {
                "mission_id": clean_mission,
                "item_id": clean_item,
                "timestamp": ts,
                "title": clean_title,
                "decided_by": clean_decided_by,
                "supersedes": clean_supersedes,
                "board_commit": commit,
            }
        log.info("interpretation CAS retry %d on %s", attempt + 1, ref)

    raise BlackboardError(f"failed to append interpretation after {_CAS_RETRIES} CAS attempts")


def _build_tree(repo: Path, entries: dict[str, str]) -> str:
    dirs: dict[str, dict[str, str]] = {}
    plain: dict[str, str] = {}
    for p, sha in entries.items():
        if "/" in p:
            head, rest = p.split("/", 1)
            dirs.setdefault(head, {})[rest] = sha
        else:
            plain[p] = sha
    lines = [f"100644 blob {sha}\t{p}\n" for p, sha in sorted(plain.items())]
    for d, sub in sorted(dirs.items()):
        lines.append(f"040000 tree {_build_tree(repo, sub)}\t{d}\n")
    return _git_plumbing(
        repo, "mktree", "-z", input_text="".join(line[:-1] + "\0" for line in lines)
    ).strip()


def verify_interpretations_append_only(
    repo: str | Path,
    *,
    mission_id: str,
    board_ref: str = _DEFAULT_BOARD_REF,
) -> tuple[bool, list[str]]:
    """Audit ``interpretations.md`` across the entire board ref history.

    Returns ``(ok, violations)`` — catches any non-append rewrite or deletion of a
    prior interpretation entry.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        ref = board_ref_for(board_ref, mission_id)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    rev_list = _git(clean_repo, "rev-list", "--reverse", "--end-of-options", ref, "--", "interpretations.md")
    if rev_list.returncode != 0:
        return False, [f"mission board not found: {ref}"]
    commits = [c.strip() for c in rev_list.stdout.splitlines() if c.strip()]
    prev_text: str | None = None
    violations: list[str] = []
    for sha in commits:
        show = _git(clean_repo, "show", "--end-of-options", f"{sha}:interpretations.md")
        cur_text = show.stdout if show.returncode == 0 else None
        if prev_text is not None:
            if cur_text is None:
                violations.append(f"commit {sha[:10]} deleted interpretations.md")
            elif not cur_text.startswith(prev_text):
                violations.append(f"commit {sha[:10]} mutated prior interpretations.md content")
        if cur_text is not None:
            prev_text = cur_text
    return (len(violations) == 0), violations


def amend_roadmap(
    repo: str | Path,
    *,
    mission_id: str,
    new_roadmap_md: str,
    amended_by: str,
    board_ref: str = _DEFAULT_BOARD_REF,
) -> dict[str, Any]:
    """Owner-only roadmap amendment (§4).

    Validates ``new_roadmap_md``, regenerates ``roadmap.json``, commits via CAS,
    and NEVER modifies ``mission.md``.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        clean_mission = validate_mission_id(mission_id)
        ref = board_ref_for(board_ref, clean_mission)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    clean_actor = _validate_single_line("amended_by", amended_by, max_len=200)
    try:
        new_items = parse_roadmap_md(new_roadmap_md, mission_id=clean_mission)
        new_json = render_roadmap_json(new_items, mission_id=clean_mission)
    except RoadmapError as exc:
        raise BlackboardError(str(exc)) from exc

    old_tip_proc = _git(clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref)
    if old_tip_proc.returncode != 0 or not _HEX40_RE.fullmatch(old_tip_proc.stdout.strip()):
        raise BlackboardError(f"mission board not found: {ref}")
    old_tip = old_tip_proc.stdout.strip()

    old_items_by_id: dict[str, dict[str, Any]] = {}
    old_json_raw = read_board_file(
        clean_repo, mission_id=clean_mission, rel_path="roadmap.json", board_ref=board_ref
    )
    if old_json_raw:
        try:
            doc = json.loads(old_json_raw)
            raw_list = doc.get("items") if isinstance(doc, dict) else doc
            if isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                        old_items_by_id[entry["id"]] = entry
        except json.JSONDecodeError:
            pass

    try:
        _write_board_files(
            clean_repo,
            board_ref=board_ref,
            mission=clean_mission,
            files={
                "roadmap.md": new_roadmap_md.rstrip() + "\n",
                "roadmap.json": new_json,
            },
        )
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    new_tip_proc = _git(clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref)
    new_tip = new_tip_proc.stdout.strip()

    new_items_by_id = {it.id: it.to_dict() for it in new_items}
    added = sorted(set(new_items_by_id) - set(old_items_by_id))
    removed = sorted(set(old_items_by_id) - set(new_items_by_id))
    changed = sorted(
        iid
        for iid in set(new_items_by_id) & set(old_items_by_id)
        if new_items_by_id[iid] != old_items_by_id[iid]
    )

    import hashlib

    canonical_new_roadmap = json.dumps(
        json.loads(new_json), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    new_roadmap_sha256 = hashlib.sha256(canonical_new_roadmap).hexdigest()

    return {
        "mission_id": clean_mission,
        "amended_by": clean_actor,
        "old_commit": old_tip,
        "new_commit": new_tip,
        "diff_ref": f"{old_tip}..{new_tip}",
        "added_items": added,
        "changed_items": changed,
        "removed_items": removed,
        "roadmap_sha256": new_roadmap_sha256,
    }


def record_branch_acceptance(
    repo: str | Path,
    *,
    mission_id: str,
    item_id: str,
    run_id: str,
    tree_sha: str,
    exit_code: int | None,
    output: str,
    source: str = "daemon-run",
    started_at: float | None = None,
    ended_at: float | None = None,
    board_ref: str = _DEFAULT_BOARD_REF,
) -> dict[str, Any]:
    """Write a branch-local acceptance record to ``results/branch/<item>/<run>.json`` (§7).

    Command and ``expected_exit_code`` are read verbatim from ``roadmap.json`` on the board,
    and ``passed`` is computed by open code.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        clean_mission = validate_mission_id(mission_id)
        clean_item = validate_item_id(item_id)
        clean_run = validate_item_id(run_id)
        item = read_roadmap_item(
            clean_repo, mission=clean_mission, item_id=clean_item, board_ref=board_ref
        )
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    if source not in _VALID_BRANCH_SOURCES:
        raise BlackboardError(
            f"invalid branch acceptance source {source!r} (expected one of {sorted(_VALID_BRANCH_SOURCES)})"
        )
    clean_tree = (tree_sha or "").strip()
    if not _HEX40_RE.fullmatch(clean_tree):
        raise BlackboardError(f"tree_sha must be a 40-hex commit sha (got {tree_sha!r})")
    if exit_code is not None and (type(exit_code) is not int):
        raise BlackboardError(f"exit_code must be int or None (got {type(exit_code).__name__})")

    acceptance = item.get("acceptance")
    if isinstance(acceptance, dict):
        command = acceptance.get("command")
        expected_exit = int(acceptance.get("expected_exit_code", 0))
    elif isinstance(acceptance, str):
        command = acceptance
        expected_exit = int(item.get("expected_exit_code", 0))
    else:
        command = None
        expected_exit = 0
    if not isinstance(command, str) or not command.strip():
        raise BlackboardError(f"item {clean_item!r} has no acceptance command on the roadmap")

    now = time.time()
    passed = exit_code is not None and exit_code == expected_exit
    record_path = f"results/branch/{clean_item}/{clean_run}.json"
    output_path = f"results/branch/{clean_item}/{clean_run}.output.txt"
    record: dict[str, Any] = {
        "item_id": clean_item,
        "kind": "branch",
        "run_id": clean_run,
        "tree": clean_tree,
        "command": command,
        "expected_exit_code": expected_exit,
        "exit_code": exit_code,
        "passed": passed,
        "source": source,
        "output_ref": output_path,
        "started_at": float(started_at if started_at is not None else now),
        "ended_at": float(ended_at if ended_at is not None else now),
    }

    try:
        _write_board_files(
            clean_repo,
            board_ref=board_ref,
            mission=clean_mission,
            files={
                record_path: json.dumps(record, indent=2) + "\n",
                output_path: (output or "")[-_OUTPUT_CAP:],
            },
        )
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc
    return record


def _list_board_results(
    repo: Path,
    ref: str,
    *,
    kind: str,
    item_id: str,
) -> list[dict[str, Any]]:
    dir_prefix = f"results/{kind}/{item_id}/"
    listing = _git(repo, "ls-tree", "-r", "-z", "--name-only", ref, "--", dir_prefix)
    if listing.returncode != 0:
        return []
    records: list[dict[str, Any]] = []
    for name in listing.stdout.split("\0"):
        if not name.startswith(dir_prefix):
            continue
        rel = name[len(dir_prefix):]
        if "/" in rel or not rel.endswith(".json"):
            continue
        show = _git(repo, "show", f"{ref}:{name}")
        if show.returncode != 0:
            continue
        try:
            rec = json.loads(show.stdout)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("kind") == kind and rec.get("item_id") == item_id:
            records.append(rec)
    records.sort(key=lambda r: float(r.get("ended_at") or r.get("started_at") or 0.0))
    return records


def _record_is_green(rec: Mapping[str, Any]) -> bool:
    raw_exit = rec.get("exit_code")
    raw_expected = rec.get("expected_exit_code", 0)
    return rec.get("passed") is True or (
        "passed" not in rec
        and type(raw_exit) is int
        and type(raw_expected) is int
        and raw_exit == raw_expected
    )


def _is_ancestor(repo: Path, commit_sha: str, target_ref: str) -> bool:
    if not _HEX40_RE.fullmatch(commit_sha):
        return False
    proc = _git(repo, "merge-base", "--is-ancestor", "--", commit_sha, target_ref)
    return proc.returncode == 0


def _stale_files_since_merge(
    repo: Path,
    *,
    merged_tree: str,
    integration_tip: str,
) -> list[str]:
    """Detect whether later commits on ``integration_tip`` modified files verified at ``merged_tree``."""
    if (
        not _HEX40_RE.fullmatch(merged_tree)
        or not _HEX40_RE.fullmatch(integration_tip)
        or merged_tree == integration_tip
    ):
        return []
    # Files introduced/touched by the merged commit relative to its first parent (including root commits).
    touched_proc = _git(
        repo,
        "diff-tree",
        "--root",
        "--no-commit-id",
        "--name-only",
        "-r",
        "-m",
        "--first-parent",
        "-z",
        "--end-of-options",
        merged_tree,
        "--",
    )
    if touched_proc.returncode != 0:
        return []
    touched = {p for p in touched_proc.stdout.split("\0") if p}
    if not touched:
        return []
    later_proc = _git(
        repo,
        "diff",
        "--name-only",
        "-z",
        "--end-of-options",
        merged_tree,
        integration_tip,
        "--",
    )
    if later_proc.returncode != 0:
        return []
    later = {p for p in later_proc.stdout.split("\0") if p}
    return sorted(touched & later)


def _mission_live_worktrees(repo: Path, mission_id: str) -> list[dict[str, str]]:
    """Read-only list of live git worktrees checked out on ``bb/<mission>/...`` branches (§5)."""
    proc = _git(repo, "worktree", "list", "--porcelain")
    if proc.returncode != 0:
        return []
    prefix = f"refs/heads/bb/{mission_id}/"
    integrate = f"refs/heads/bb/{mission_id}/integrate"
    worktrees: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            branch = cur.get("branch", "")
            if branch.startswith(prefix) and branch != integrate:
                worktrees.append(
                    {
                        "path": cur.get("worktree", ""),
                        "head": cur.get("HEAD", ""),
                        "branch": branch[len("refs/heads/"):],
                    }
                )
            cur = {}
            continue
        if " " in line:
            key, val = line.split(" ", 1)
            cur[key] = val.strip()
    branch = cur.get("branch", "")
    if branch.startswith(prefix) and branch != integrate:
        worktrees.append(
            {
                "path": cur.get("worktree", ""),
                "head": cur.get("HEAD", ""),
                "branch": branch[len("refs/heads/"):],
            }
        )
    return worktrees


def compute_overlay(
    repo: str | Path,
    *,
    mission_id: str,
    live_runs: Iterable[Mapping[str, Any]] = (),
    amended_items: Iterable[str] = (),
    escalated_items: Iterable[str] = (),
    board_ref: str = _DEFAULT_BOARD_REF,
    expected_roadmap_sha256: str | None = None,
    expected_mission_md_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute the authoritative open Blackboard status overlay (§3, §7, D4).

    Never trusts a stored status column; derives every item's status from:
    - ``roadmap.json`` on ``refs/blackboard/<mission>``;
    - ``results/merged/<item>/*.json`` + ``git merge-base --is-ancestor`` against
      ``refs/heads/bb/<mission>/integrate`` (green AND landed);
    - ``results/branch/<item>/*.json``;
    - active ``live_runs`` and owner ``amended_items`` / ``escalated_items``.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        clean_mission = validate_mission_id(mission_id)
        ref = board_ref_for(board_ref, clean_mission)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    tip_proc = _git(clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref)
    if tip_proc.returncode != 0:
        raise BlackboardError(f"mission board not found: {ref}")
    board_commit = tip_proc.stdout.strip()
    if not _HEX40_RE.fullmatch(board_commit):
        raise BlackboardError(f"invalid board commit for {ref}: {board_commit!r}")

    def _show_at_commit(rel_path: str) -> str | None:
        p = _git(clean_repo, "show", f"{board_commit}:{rel_path}")
        return p.stdout if p.returncode == 0 else None

    raw_roadmap_json = _show_at_commit("roadmap.json")
    if raw_roadmap_json is None:
        if expected_roadmap_sha256 is not None:
            from prometheus.blackboard.pins import RoadmapPinError

            raise RoadmapPinError(f"no roadmap.json on {ref}")
        raise BlackboardError(f"no roadmap.json on {ref}")
    try:
        doc = json.loads(raw_roadmap_json)
    except json.JSONDecodeError as exc:
        if expected_roadmap_sha256 is not None:
            from prometheus.blackboard.pins import RoadmapPinError

            raise RoadmapPinError(f"roadmap.json on {ref} is invalid JSON: {exc}") from exc
        raise BlackboardError(f"roadmap.json on {ref} is invalid JSON: {exc}") from exc

    if expected_roadmap_sha256 is not None:
        import hashlib
        import hmac

        from prometheus.blackboard.pins import RoadmapPinError

        if not isinstance(doc, (dict, list)):
            raise RoadmapPinError(f"roadmap.json on {ref}: expected JSON object or list")
        actual_r = hashlib.sha256(
            json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if not hmac.compare_digest(actual_r, expected_roadmap_sha256.strip().lower()):
            raise RoadmapPinError(
                f"roadmap.json digest mismatch on {ref} "
                f"(expected {expected_roadmap_sha256[:12]}..., actual {actual_r[:12]}...)"
            )

    raw_items = doc.get("items") if isinstance(doc, dict) else doc
    if not isinstance(raw_items, list):
        raise BlackboardError(f"roadmap.json on {ref}: expected list of items")

    raw_mission_md = _show_at_commit("mission.md")
    if expected_mission_md_sha256 is not None:
        import hashlib
        import hmac

        from prometheus.blackboard.pins import RoadmapPinError

        if raw_mission_md is None or not raw_mission_md.strip():
            raise RoadmapPinError(f"mission.md missing on {ref}")
        actual_m = hashlib.sha256((raw_mission_md.rstrip() + "\n").encode("utf-8")).hexdigest()
        if not hmac.compare_digest(actual_m, expected_mission_md_sha256.strip().lower()):
            raise RoadmapPinError(
                f"mission.md constitution digest mismatch on {ref} "
                f"(expected {expected_mission_md_sha256[:12]}..., actual {actual_m[:12]}...)"
            )
    mission_md = raw_mission_md or ""
    interpretations_md = _show_at_commit("interpretations.md") or ""

    integrate_branch = _integration_branch_name(clean_mission)
    integrate_ref = f"refs/heads/{integrate_branch}"
    int_tip_proc = _git(
        clean_repo, "rev-parse", "--verify", "--quiet", "--end-of-options", integrate_ref
    )
    integration_tip = int_tip_proc.stdout.strip() if int_tip_proc.returncode == 0 else ""

    live_by_item: dict[str, dict[str, Any]] = {}
    for lr in live_runs:
        iid = str(lr.get("item_id") or "").strip()
        if iid:
            live_by_item[iid] = dict(lr)
    amended_set = {str(x).strip() for x in amended_items if str(x).strip()}
    escalated_set = {str(x).strip() for x in escalated_items if str(x).strip()}

    # Pass 1: gather branch + merged results and determine which items are green AND landed.
    branch_records: dict[str, list[dict[str, Any]]] = {}
    merged_records: dict[str, list[dict[str, Any]]] = {}
    landed_green: dict[str, dict[str, Any]] = {}

    for raw in raw_items:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            continue
        iid = raw["id"]
        branch_records[iid] = _list_board_results(clean_repo, ref, kind="branch", item_id=iid)
        mrecs = _list_board_results(clean_repo, ref, kind="merged", item_id=iid)
        merged_records[iid] = mrecs
        for rec in reversed(mrecs):
            tree = str(rec.get("tree") or "")
            if (
                _record_is_green(rec)
                and integration_tip
                and _is_ancestor(clean_repo, tree, integrate_ref)
            ):
                landed_green[iid] = rec
                break

    # Pass 2: compute authoritative status + stale evidence for each item.
    overlay_items: list[dict[str, Any]] = []
    for raw in raw_items:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            continue
        iid = raw["id"]
        deps = [str(d) for d in (raw.get("depends_on") or []) if isinstance(d, str)]
        missing_deps = [d for d in deps if d not in landed_green]
        brecs = branch_records.get(iid, [])
        mrecs = merged_records.get(iid, [])
        latest_branch = brecs[-1] if brecs else None
        latest_merged = mrecs[-1] if mrecs else None
        landed = landed_green.get(iid)
        live = live_by_item.get(iid)

        stale_files: list[str] = []
        if landed is not None:
            status = "merged"
            stale_files = _stale_files_since_merge(
                clean_repo,
                merged_tree=str(landed.get("tree") or ""),
                integration_tip=integration_tip,
            )
        elif live is not None:
            status = "running"
        elif iid in escalated_set:
            status = "blocked"
        elif iid in amended_set:
            status = "amended"
        elif latest_branch is not None and _record_is_green(latest_branch):
            status = "branch-green"
        elif missing_deps:
            status = "blocked"
        else:
            status = "pending"

        overlay_items.append(
            {
                "id": iid,
                "title": raw.get("title", ""),
                "depends_on": deps,
                "missing_dependencies": missing_deps,
                "acceptance": raw.get("acceptance"),
                "owner_hint": raw.get("owner_hint"),
                "status": status,
                "claimed": live is not None,
                "live_run": live,
                "latest_branch_result": latest_branch,
                "latest_merged_result": latest_merged,
                "landed_merged_result": landed,
                "stale_evidence": bool(stale_files),
                "stale_files": stale_files,
                "escalated": iid in escalated_set,
            }
        )

    append_ok, append_violations = verify_interpretations_append_only(
        clean_repo, mission_id=clean_mission, board_ref=board_ref
    )

    return {
        "mission_id": clean_mission,
        "board_ref": ref,
        "board_commit": board_commit,
        "integration_branch": integrate_branch,
        "integration_tip": integration_tip,
        "mission_md": mission_md,
        "interpretations_md": interpretations_md,
        "interpretations_append_only_ok": append_ok,
        "interpretations_violations": append_violations,
        "live_worktrees": _mission_live_worktrees(clean_repo, clean_mission),
        "items": overlay_items,
    }
