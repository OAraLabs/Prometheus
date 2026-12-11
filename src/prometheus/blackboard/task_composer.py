"""Deterministic Task MD composer (`blackboard/0` §6) with mid-flight claim lock.

A task MD is built strictly from:
1. the item's row in ``roadmap.json`` (id, title, acceptance, dependencies);
2. the pinned ``mission.md`` text (identical for every worker);
3. interpretations in ``interpretations.md`` that touch this item (narrow fetch);
4. relevant board state (dependency merged commits/results, live sibling branches);
5. the acceptance contract verbatim (command + ``expected_exit_code``);
6. any queued steering directives.

It NEVER reads or chains from a previous ``tasks/<item-id>.md``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from prometheus.blackboard.board import (
    _DEFAULT_BOARD_REF,
    BlackboardError,
    compute_overlay,
)
from prometheus.coding.acceptance import (
    AcceptanceError,
    _write_board_files,
    validate_confined_git_repo,
    validate_item_id,
    validate_mission_id,
)

_ENTRY_HEADER_RE = re.compile(
    r"^##\s+\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\s+—\s+item\s+(\S+)\s+—",
    re.MULTILINE,
)


class TaskSpecLockedError(BlackboardError):
    """Raised when attempting to overwrite ``tasks/<item-id>.md`` while the item is claimed."""


def _extract_item_interpretations(interpretations_md: str, item_id: str) -> list[str]:
    """Narrow-fetch only interpretation entries referencing *item_id*."""
    if not interpretations_md.strip():
        return []
    matches = list(_ENTRY_HEADER_RE.finditer(interpretations_md))
    out: list[str] = []
    for idx, m in enumerate(matches):
        if m.group(1) != item_id:
            continue
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(interpretations_md)
        block = interpretations_md[start:end].strip()
        if block:
            out.append(block)
    return out


def compose_task_md(
    repo: str | Path,
    *,
    mission_id: str,
    item_id: str,
    live_runs: Iterable[Mapping[str, Any]] = (),
    steering_directives: Sequence[str] = (),
    board_ref: str = _DEFAULT_BOARD_REF,
    expected_roadmap_sha256: str | None = None,
    expected_mission_md_sha256: str | None = None,
) -> str:
    """Compose ``tasks/<item-id>.md`` strictly from roadmap + current board state (§6)."""
    try:
        clean_mission = validate_mission_id(mission_id)
        clean_item = validate_item_id(item_id)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    overlay = compute_overlay(
        repo,
        mission_id=clean_mission,
        live_runs=live_runs,
        board_ref=board_ref,
        expected_roadmap_sha256=expected_roadmap_sha256,
        expected_mission_md_sha256=expected_mission_md_sha256,
    )
    items_by_id = {it["id"]: it for it in overlay["items"]}
    item = items_by_id.get(clean_item)
    if item is None:
        raise BlackboardError(f"item {clean_item!r} not found on mission {clean_mission!r}")

    acceptance = item.get("acceptance")
    if isinstance(acceptance, dict):
        acc_cmd = str(acceptance.get("command") or "").strip()
        acc_exit = int(acceptance.get("expected_exit_code", 0))
    else:
        acc_cmd = str(acceptance or "").strip()
        acc_exit = 0

    deps = list(item.get("depends_on") or [])
    dep_lines: list[str] = []
    if deps:
        for dep_id in deps:
            dep_info = items_by_id.get(dep_id) or {}
            landed = dep_info.get("landed_merged_result")
            if isinstance(landed, dict):
                tree = str(landed.get("tree") or "")[:12]
                dep_lines.append(f"- `{dep_id}`: merged (`{tree}`)")
            else:
                dep_lines.append(f"- `{dep_id}`: {dep_info.get('status', 'unknown')}")
    else:
        dep_lines.append("- None")

    live_branches = [
        f"- `{wt['branch']}` (`{wt['head'][:10]}`)"
        for wt in overlay.get("live_worktrees", [])
        if wt.get("branch")
    ]
    if not live_branches:
        live_branches = ["- None"]

    relevant_interps = _extract_item_interpretations(
        str(overlay.get("interpretations_md") or ""), clean_item
    )

    sections: list[str] = [
        f"# Task: {clean_item} — {item.get('title', '')}",
        "",
        f"- **Mission:** `{clean_mission}`",
        f"- **Item ID:** `{clean_item}`",
        f"- **Integration branch:** `{overlay['integration_branch']}` (`{overlay['integration_tip'][:12]}`)",
    ]
    if item.get("owner_hint"):
        sections.append(f"- **Owner hint:** `{item['owner_hint']}`")
    sections.extend(
        [
            "",
            "## Mission Constitution (Pinned)",
            "",
            str(overlay.get("mission_md") or "").strip(),
            "",
            "## Dependencies",
            "",
            *dep_lines,
            "",
            "## Relevant Interpretations",
            "",
        ]
    )
    if relevant_interps:
        sections.append("\n\n".join(relevant_interps))
    else:
        sections.append("None.")

    sections.extend(
        [
            "",
            "## Live Mission Branches",
            "",
            *live_branches,
            "",
            "## Acceptance Contract (Verbatim)",
            "",
            "The post-merge acceptance gate will run this exact command on the integrated tree:",
            "",
            "```sh",
            acc_cmd,
            "```",
            "",
            f"- **Expected exit code:** `{acc_exit}`",
        ]
    )

    clean_steers = [s.strip() for s in steering_directives if isinstance(s, str) and s.strip()]
    if clean_steers:
        sections.extend(["", "## Queued Steering Directives", ""])
        for s in clean_steers:
            sections.append(f"- {s}")

    sections.extend(
        [
            "",
            "## Completion Requirements",
            "",
            "- Provide an explicit **intent block** (`what` and `why`) upon completion.",
            "- Never merge directly into `main` or the integration branch; report completion or escalate decision requests.",
            "",
        ]
    )
    return "\n".join(sections)


def write_task_md(
    repo: str | Path,
    *,
    mission_id: str,
    item_id: str,
    live_runs: Iterable[Mapping[str, Any]] = (),
    active_item_ids: Iterable[str] = (),
    steering_directives: Sequence[str] = (),
    board_ref: str = _DEFAULT_BOARD_REF,
    expected_roadmap_sha256: str | None = None,
    expected_mission_md_sha256: str | None = None,
) -> tuple[str, str]:
    """Compose and write ``tasks/<item-id>.md`` via CAS on the board ref (§6).

    Enforces the mid-flight claimed-item spec lock: refuses to overwrite the task MD
    while ``item_id`` is in ``active_item_ids``. Returns ``(board_path, task_md)``.
    """
    try:
        clean_repo = validate_confined_git_repo(repo)
        clean_mission = validate_mission_id(mission_id)
        clean_item = validate_item_id(item_id)
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc

    active_set = {str(x).strip() for x in active_item_ids if str(x).strip()}
    if clean_item in active_set:
        raise TaskSpecLockedError(
            f"item {clean_item!r} is currently claimed by an active run; "
            "queue a steering directive or add a follow-on item instead"
        )

    task_md = compose_task_md(
        clean_repo,
        mission_id=clean_mission,
        item_id=clean_item,
        live_runs=live_runs,
        steering_directives=steering_directives,
        board_ref=board_ref,
        expected_roadmap_sha256=expected_roadmap_sha256,
        expected_mission_md_sha256=expected_mission_md_sha256,
    )
    rel_path = f"tasks/{clean_item}.md"
    try:
        _write_board_files(
            clean_repo,
            board_ref=board_ref,
            mission=clean_mission,
            files={rel_path: task_md},
        )
    except AcceptanceError as exc:
        raise BlackboardError(str(exc)) from exc
    return rel_path, task_md
