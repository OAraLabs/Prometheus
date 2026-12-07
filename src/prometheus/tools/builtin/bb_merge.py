"""The blackboard merge tool (experimental, off by default).

Blackboard protocol §7 (docs/contracts/blackboard.md): the coordinator
DECIDES a merge; this open tool ENFORCES it. The rules, in the tool,
not in instructions:

1. **The intent block is required as an argument.** No intent, no merge —
   the call is refused before any git command runs.
2. **Dependencies first.** Every item id in ``depends_on`` must carry a
   green post-merge acceptance result on the board, else the call is
   refused with the missing ids named.
3. **A conflict is a RESULT, never a resolution.** The merge runs with
   ``--no-commit --no-ff`` in a TEMPORARY worktree; a conflict aborts and
   returns the conflicted paths and the two refs. No strategy flag
   (``-X ours`` etc.) exists in this tool's vocabulary.
4. **Only the mission's integration branch.** ``into`` must be exactly
   ``bb/<mission>/integrate`` and the mission id must be non-empty —
   this tool never merges into ``main`` or any other ref.
5. **Accept-before-advance.** The merge commit is built in the temp
   worktree; the post-merge acceptance check (coding.acceptance, #967)
   runs on THAT commit; the integration ref moves with a compare-and-swap
   ``update-ref <ref> <merge> <old>`` ONLY when the check is green. On
   red the ref does not move and the result carries the red record —
   the integration branch is always green.

The operator's checkout is NEVER touched: no checkout, no merge, no
commit happens in it (review #2). ``repo`` is a declared WRITTEN
DIRECTORY path, so the gate's workspace boundary and denied-path floor
apply to it like any file-writing tool (review #2: an undeclared path
meant the gate saw no file_path and fell through to ALLOW anywhere on
disk).

The tool is registered only when ``blackboard.merge_tool.enabled`` is
true (literal true only; ships false), under the same gate as every
tool call.

Source: novel code for Prometheus, 2026-11-26.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from prometheus.coding.acceptance import (
    _BAD_REF_CHARS,
    _HEX40_RE,
    AcceptanceError,
    RoadmapPinAcceptanceError,
    read_roadmap_item,
    run_hardened_git,
    run_post_merge_acceptance,
    validate_confined_git_repo,
    validate_item_id,
    validate_mission_id,
)
from prometheus.permissions.path_schema import DIR_FIELD_WRITE
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

log = logging.getLogger(__name__)

_GIT_TIMEOUT = 120
_BOARD_REF = "refs/blackboard"


def merge_tool_enabled(config: Any) -> bool:
    """Literal true only — same shape as every experimental gate."""
    section = (config or {}).get("blackboard") if isinstance(config, dict) else None
    if not isinstance(section, dict):
        return False
    tool = section.get("merge_tool")
    if not isinstance(tool, dict):
        return False
    return tool.get("enabled", False) is True


class MergeIntent(BaseModel):
    """The worker's brief statement of what changed and why. REQUIRED."""

    what: str = Field(min_length=1, max_length=2000)
    why: str = Field(min_length=1, max_length=2000)


class BbMergeInput(BaseModel):
    repo: str = Field(
        json_schema_extra=DIR_FIELD_WRITE,
        description="Absolute path to the git repo the mission works on (written: the merge "
                    "commit and the board ref live in its object store)",
    )
    branch: str = Field(description="The worker branch to merge, bb/<mission>/<item>/<agent>")
    into: str = Field(description="The mission's integration branch — must be exactly bb/<mission>/integrate")
    item_id: str = Field(description="The roadmap item id this merge completes")
    intent: MergeIntent = Field(description="What changed and why — required, refused without it")
    depends_on: list[str] = Field(
        default_factory=list,
        description="Item ids that must already have a green post-merge result on the board",
    )
    mission: str = Field(default="", description="Mission id; defaults to the branch's bb/<mission>/ segment")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return run_hardened_git(repo, *args, timeout=_GIT_TIMEOUT)


def _validate_worker_branch(repo: Path, branch: str, mission: str) -> str | None:
    """Validate that *branch* is a safe worker branch strictly under ``bb/<mission>/``.

    Returns an error message on refusal, or ``None`` if valid. Never permits
    ``bb/<mission>/integrate``, ``main``, ``refs/...``, another mission's branch,
    option flags (leading ``-``), or git revision metacharacters.
    """
    prefix = f"bb/{mission}/"
    if (
        not branch
        or branch.startswith("-")
        or not branch.startswith(prefix)
        or branch == f"bb/{mission}/integrate"
        or ".." in branch
        or "@{" in branch
        or any(ch in _BAD_REF_CHARS or ord(ch) < 32 for ch in branch)
    ):
        return f"branch must be a worker branch under {prefix} (got {branch!r})"
    parts = branch.split("/")
    if len(parts) < 3 or any(
        not part or part.startswith(".") or part.endswith((".lock", "."))
        for part in parts
    ):
        return f"invalid worker branch name: {branch!r}"
    check = _git(repo, "check-ref-format", "--branch", branch)
    if check.returncode != 0:
        return f"invalid worker branch name: {branch!r}"
    return None


def _green_dependencies(repo: Path, board_ref: str, mission: str,
                        depends_on: list[str]) -> list[str]:
    """Item ids whose post-merge result is NOT green-AND-landed on the board.

    Reads direct ``results/merged/<item-id>/*.json`` record files from the board
    ref with ``git show`` — never checks the board out, and strictly skips
    untrusted command output blobs (``.output.txt``) and non-JSON files.
    A dependency is satisfied only when ALL hold:

    * the record is a JSON object with ``kind == "merged"`` and
      ``item_id == item``;
    * the record is green (daemon-computed ``passed: true``; strict integer
      exit-code fallback for pre-``passed`` records); AND
    * its ``tree`` (a 40-hex commit SHA) is an ANCESTOR of
      ``refs/heads/bb/<mission>/integrate`` — the merge actually landed.
    """
    ref = f"{board_ref}/{mission}"
    integrate = f"refs/heads/bb/{mission}/integrate"
    missing: list[str] = []
    for raw_item in depends_on:
        try:
            item = validate_item_id(raw_item)
        except AcceptanceError:
            missing.append(str(raw_item))
            continue
        dir_prefix = f"results/merged/{item}/"
        listing = _git(repo, "ls-tree", "-r", "-z", "--name-only", ref, "--", dir_prefix)
        names = [n for n in listing.stdout.split("\0") if n.strip()]
        if listing.returncode != 0 or not names:
            missing.append(item)
            continue
        green = False
        for name in names:
            # Only parse direct *.json result records — never *.output.txt or nested files.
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
            if not isinstance(rec, dict):
                continue
            if rec.get("kind") != "merged" or rec.get("item_id") != item:
                continue
            raw_exit = rec.get("exit_code")
            raw_expected = rec.get("expected_exit_code", 0)
            is_green = rec.get("passed") is True or (
                "passed" not in rec
                and type(raw_exit) is int
                and type(raw_expected) is int
                and raw_exit == raw_expected
            )
            if not is_green:
                continue
            tree = rec.get("tree")
            if not isinstance(tree, str) or not _HEX40_RE.fullmatch(tree.strip()):
                continue
            landed = _git(repo, "merge-base", "--is-ancestor", "--", tree.strip(), integrate)
            if landed.returncode == 0:
                green = True
                break
        if not green:
            missing.append(item)
    return missing


class BbMergeTool(BaseTool):
    name = "bb_merge"
    description = (
        "Merge a blackboard worker branch into the mission's integration branch "
        "(bb/<mission>/integrate only). Requires the intent block (what/why) and green "
        "post-merge results for every dependency. The merge is built in a temporary "
        "worktree; the post-merge acceptance check runs on the merge commit and the "
        "integration branch advances ONLY on green (accept-before-advance). A conflict "
        "or a red check is returned as a result — never resolved with a strategy flag. "
        "Experimental; the coordinator decides, this tool enforces."
    )
    input_model = BbMergeInput
    find_me = ("merge a worker branch", "complete a roadmap item")

    def __init__(
        self,
        *,
        pin_store: Any | None = None,
        expected_roadmap_sha256: str | None = None,
    ) -> None:
        self._pin_store = pin_store
        self._expected_roadmap_sha256 = expected_roadmap_sha256

    async def execute(self, arguments: BaseModel, context: ToolExecutionContext) -> ToolResult:
        args: BbMergeInput = arguments  # type: ignore[assignment]
        try:
            return await asyncio.to_thread(self._execute_sync, args)
        except AcceptanceError as exc:
            return ToolResult(output=str(exc), is_error=True)

    def _execute_sync(self, args: BbMergeInput) -> ToolResult:
        raw_repo_str = (args.repo or "").strip()
        raw_repo = Path(raw_repo_str).expanduser()
        if not raw_repo_str or not raw_repo.is_absolute():
            return ToolResult(
                output=f"repo must be an absolute path (got {args.repo!r})",
                is_error=True,
            )
        try:
            repo = validate_confined_git_repo(raw_repo)
        except AcceptanceError as exc:
            return ToolResult(output=str(exc), is_error=True)

        # Rule 1: the intent block. pydantic already refused an empty/missing
        # one at validation; this is the belt for a duck-typed caller.
        intent_what = args.intent.what.strip()
        intent_why = args.intent.why.strip()
        if not intent_what or not intent_why:
            return ToolResult(output="the intent block (what/why) is required to merge", is_error=True)

        branch = (args.branch or "").strip()
        into = (args.into or "").strip()
        raw_mission = (args.mission or "").strip() or (
            branch.split("/")[1] if branch.startswith("bb/") and len(branch.split("/")) > 2 else ""
        )
        # Rule 4: a mission id is required (the bare refs/blackboard would
        # block every per-mission ref), and the ONLY merge target is the
        # mission's integration branch — never main, never another ref.
        try:
            mission = validate_mission_id(raw_mission)
        except AcceptanceError as exc:
            return ToolResult(output=str(exc), is_error=True)
        try:
            item_id = validate_item_id(args.item_id)
        except AcceptanceError as exc:
            return ToolResult(output=str(exc), is_error=True)
        if into != f"bb/{mission}/integrate":
            return ToolResult(
                output=f"into must be the mission's integration branch bb/{mission}/integrate "
                       f"(got {args.into!r}); this tool never merges into any other ref",
                is_error=True,
            )
        branch_err = _validate_worker_branch(repo, branch, mission)
        if branch_err is not None:
            return ToolResult(output=branch_err, is_error=True)

        # Rule 2: daemon-side roadmap & constitution pin (when pin_store or
        # expected_roadmap_sha256 is injected by the daemon) + dependencies.
        expected_sha: str | None = self._expected_roadmap_sha256
        if self._pin_store is not None:
            ok, pin_obj, detail = self._pin_store.verify_roadmap(
                repo, mission, board_ref=_BOARD_REF
            )
            if not ok or pin_obj is None:
                return ToolResult(
                    output=f"roadmap_pin_mismatch: {detail}",
                    is_error=True,
                    metadata={"roadmap_pin_error": True},
                )
            if expected_sha is not None and expected_sha.strip().lower() != pin_obj.roadmap_sha256:
                return ToolResult(
                    output="roadmap_pin_mismatch: supplied pin digest disagrees with daemon pin store",
                    is_error=True,
                    metadata={"roadmap_pin_error": True},
                )
            expected_sha = pin_obj.roadmap_sha256

        # Board ref is pinned to refs/blackboard — never model-supplied — and
        # roadmap.json's own depends_on is ALWAYS enforced alongside any
        # caller-supplied depends_on so a caller cannot omit them.
        try:
            roadmap_item = read_roadmap_item(
                repo,
                mission=mission,
                item_id=item_id,
                board_ref=_BOARD_REF,
                expected_roadmap_sha256=expected_sha,
            )
        except RoadmapPinAcceptanceError as exc:
            return ToolResult(
                output=str(exc),
                is_error=True,
                metadata={"roadmap_pin_error": True},
            )
        except AcceptanceError as exc:
            return ToolResult(output=str(exc), is_error=True)
        raw_roadmap_deps = roadmap_item.get("depends_on")
        if raw_roadmap_deps is None:
            roadmap_deps: list[str] = []
        elif isinstance(raw_roadmap_deps, list) and all(isinstance(d, str) for d in raw_roadmap_deps):
            roadmap_deps = raw_roadmap_deps
        else:
            return ToolResult(
                output=f"malformed depends_on on roadmap for item {item_id!r}",
                is_error=True,
            )
        effective_depends = list(dict.fromkeys([*roadmap_deps, *args.depends_on]))
        not_green = _green_dependencies(repo, _BOARD_REF, mission, effective_depends)
        if not_green:
            return ToolResult(
                output="dependencies without a green post-merge result: " + ", ".join(not_green),
                is_error=True, metadata={"missing": not_green},
            )

        # The branches must exist under refs/heads/. The operator's working tree is
        # NEVER touched — no cleanliness requirement, no checkout: the merge is
        # built in a temporary worktree of the integration ref's tip.
        branch_ref = f"refs/heads/{branch}"
        integrate_ref = f"refs/heads/{into}"
        resolved_shas: dict[str, str] = {}
        for ref, label in ((branch_ref, branch), (integrate_ref, into)):
            check = _git(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}")
            sha = check.stdout.strip()
            if check.returncode != 0 or not _HEX40_RE.fullmatch(sha):
                return ToolResult(output=f"unknown branch or ref: {label}", is_error=True)
            resolved_shas[ref] = sha
        branch_sha = resolved_shas[branch_ref]
        old_tip = resolved_shas[integrate_ref]

        already = _git(repo, "merge-base", "--is-ancestor", "--", branch_sha, old_tip)
        if already.returncode == 0:
            return ToolResult(
                output=f"branch {branch} is already merged into {into}",
                is_error=True,
            )

        merge_id = f"m{uuid.uuid4().hex[:10]}"
        with tempfile.TemporaryDirectory(prefix="bb-merge-") as tmp:
            wt = Path(tmp) / "merge"
            add = _git(repo, "worktree", "add", "--detach", str(wt), old_tip)
            if add.returncode != 0:
                try:
                    _git(repo, "worktree", "prune")
                except (OSError, subprocess.SubprocessError):
                    pass
                return ToolResult(output=f"cannot check out {into}: {add.stderr.strip()}", is_error=True)
            try:
                # Rule 3: merge, conflict as a result. --no-ff keeps the
                # merge commit even when fast-forwardable, so the item's
                # merge is a named event in git log. Merge by resolved SHA
                # (verified 40-hex from refs/heads/<branch>) to avoid TOCTOU
                # and option injection.
                merge = _git(wt, "merge", "--no-ff", "--no-commit", branch_sha)
                if merge.returncode != 0:
                    conflicts = _git(wt, "diff", "--name-only", "--diff-filter=U").stdout.splitlines()
                    _git(wt, "merge", "--abort")
                    return ToolResult(
                        output=json.dumps({
                            "merged": False,
                            "conflict": [c for c in conflicts if c.strip()],
                            "branch": branch,
                            "into": into,
                            "detail": merge.stderr.strip() or merge.stdout.strip(),
                        }, indent=2),
                        is_error=True,
                        metadata={"conflict": conflicts},
                    )
                commit = _git(
                    wt,
                    "commit",
                    "--quiet",
                    "--no-verify",
                    "--no-gpg-sign",
                    "-m",
                    f"bb merge: {item_id} from {branch}\n\n"
                    f"what: {intent_what}\nwhy: {intent_why}",
                )
                if commit.returncode != 0:
                    _git(wt, "merge", "--abort")
                    detail = commit.stderr.strip() or commit.stdout.strip() or f"exit {commit.returncode}"
                    return ToolResult(output=f"merge commit failed: {detail}", is_error=True)
                merge_sha = _git(wt, "rev-parse", "HEAD").stdout.strip()
            finally:
                try:
                    _git(repo, "worktree", "remove", "--force", str(wt))
                except (OSError, subprocess.SubprocessError):
                    pass
                finally:
                    try:
                        _git(repo, "worktree", "prune")
                    except (OSError, subprocess.SubprocessError):
                        pass

        # Rule 5: accept-before-advance. The check runs on the MERGE COMMIT
        # (still referenced by nothing but this call — pin it on a temp ref
        # so gc cannot take it mid-check), through the coding sandbox, with
        # the command read from the roadmap (#967). The integration branch
        # moves ONLY on green, by compare-and-swap against the tip we read.
        pin = f"refs/bb-merge-pending/{merge_id}"
        pin_upd = _git(repo, "update-ref", pin, merge_sha)
        if pin_upd.returncode != 0:
            detail = pin_upd.stderr.strip() or pin_upd.stdout.strip() or f"exit {pin_upd.returncode}"
            return ToolResult(output=f"failed to pin merge commit: {detail}", is_error=True)
        intent_obj = {"what": intent_what, "why": intent_why}
        try:
            if self._pin_store is not None:
                ok_pre, pin_pre, detail_pre = self._pin_store.verify_roadmap(
                    repo, mission, board_ref=_BOARD_REF
                )
                if not ok_pre or pin_pre is None:
                    return ToolResult(
                        output=f"roadmap_pin_mismatch: {detail_pre}",
                        is_error=True,
                        metadata={"roadmap_pin_error": True},
                    )
                expected_sha = pin_pre.roadmap_sha256
            try:
                record = run_post_merge_acceptance(
                    repo, item_id=item_id, mission=mission,
                    integration_ref=pin, merge_id=merge_id, board_ref=_BOARD_REF,
                    intent=intent_obj,
                    expected_roadmap_sha256=expected_sha,
                )
            except RoadmapPinAcceptanceError as exc:
                return ToolResult(
                    output=json.dumps({
                        "merged": False, "item_id": item_id,
                        "commit": merge_sha, "into": into,
                        "acceptance": "could not run", "detail": str(exc),
                        "note": "the integration branch did not move",
                    }, indent=2),
                    is_error=True,
                    metadata={"roadmap_pin_error": True},
                )
            except AcceptanceError as exc:
                return ToolResult(
                    output=json.dumps({
                        "merged": False, "item_id": item_id,
                        "commit": merge_sha, "into": into,
                        "acceptance": "could not run", "detail": str(exc),
                        "note": "the integration branch did not move",
                    }, indent=2),
                    is_error=True,
                )
        finally:
            try:
                _git(repo, "update-ref", "-d", pin)
            except (OSError, subprocess.SubprocessError):
                pass

        if not record.get("passed"):
            return ToolResult(
                output=json.dumps({
                    "merged": False,
                    "item_id": item_id,
                    "commit": merge_sha,
                    "into": into,
                    "acceptance": "red — the integration branch did not move",
                    "merged_acceptance": record,
                }, indent=2),
                is_error=True,
                metadata={"item_id": item_id, "acceptance_passed": False},
            )

        # Green: advance the integration branch, compare-and-swap. A
        # concurrent mover of the ref means our merge is stale — refuse,
        # never clobber.
        upd = _git(repo, "update-ref", integrate_ref, merge_sha, old_tip)
        if upd.returncode != 0:
            return ToolResult(
                output=json.dumps({
                    "merged": False, "item_id": item_id, "commit": merge_sha,
                    "into": into,
                    "acceptance": "green, but the integration ref moved during the check",
                    "detail": upd.stderr.strip(),
                    "note": "compare-and-swap refused; re-run the merge against the new tip",
                }, indent=2),
                is_error=True,
            )
        return ToolResult(
            output=json.dumps({
                "merged": True,
                "item_id": item_id,
                "branch": branch,
                "into": into,
                "commit": merge_sha,
                "intent": intent_obj,
                "acceptance": "green — the integration branch advanced to the merge commit",
                "merged_acceptance": record,
            }, indent=2),
            metadata={"commit": merge_sha, "item_id": item_id, "acceptance_passed": True},
        )