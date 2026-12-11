"""Roadmap schema, strict parser, cycle detection, and ``roadmap.json`` generator.

Implements ``docs/contracts/blackboard.md`` §3:
- One source of truth: human-readable ``roadmap.md`` table -> generated ``roadmap.json``.
- Stable item ids (``<mission>.<n>`` when a mission id is provided), non-empty title,
  verified acyclic ``depends_on`` edges, machine-checkable ``acceptance`` command plus
  ``expected_exit_code`` (default 0), optional advisory ``owner_hint``.
- **No stored status column**: ``status`` is computed from board state + run events in
  open code, never stored on the roadmap. A roadmap with a ``status`` column is refused.
- Named ``RoadmapError`` on any malformation — never a partial parse.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from prometheus.coding.acceptance import AcceptanceError, validate_item_id, validate_mission_id

_REQUIRED_COLUMNS = frozenset({"id", "title", "depends_on", "acceptance"})
_OPTIONAL_COLUMNS = frozenset({"expected_exit_code", "owner_hint"})
_ALLOWED_COLUMNS = _REQUIRED_COLUMNS | _OPTIONAL_COLUMNS
_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_NONE_TOKENS = frozenset({"", "-", "—", "–", "none", "n/a", "null", "[]"})


class RoadmapError(ValueError):
    """Named error raised when ``roadmap.md`` or ``roadmap.json`` is malformed."""


@dataclass(frozen=True, slots=True)
class RoadmapItem:
    """One validated unit of work on a mission roadmap (§3)."""

    id: str
    title: str
    depends_on: tuple[str, ...]
    acceptance_command: str
    expected_exit_code: int = 0
    owner_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "depends_on": list(self.depends_on),
            "acceptance": {
                "command": self.acceptance_command,
                "expected_exit_code": self.expected_exit_code,
            },
        }
        if self.owner_hint is not None:
            out["owner_hint"] = self.owner_hint
        return out


def _split_md_row(line: str) -> list[str]:
    """Split a GitHub-flavored Markdown table row respecting escaped pipes ``\\|``."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    for ch in stripped:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if escaped:
        buf.append("\\")
    cells.append("".join(buf).strip())
    return cells


def _strip_code_ticks(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text.startswith("`") and text.endswith("`"):
        return text[1:-1].strip()
    return text


def _parse_depends_on(raw: str, *, row_num: int) -> tuple[str, ...]:
    cleaned = _strip_code_ticks(raw)
    if cleaned.lower() in _NONE_TOKENS:
        return ()
    deps: list[str] = []
    seen: set[str] = set()
    for part in cleaned.split(","):
        tok = _strip_code_ticks(part).strip()
        if not tok:
            continue
        try:
            dep_id = validate_item_id(tok)
        except AcceptanceError as exc:
            raise RoadmapError(f"row {row_num}: invalid dependency id {tok!r}: {exc}") from exc
        if dep_id not in seen:
            seen.add(dep_id)
            deps.append(dep_id)
    return tuple(deps)


def _parse_exit_code(raw: str | None, *, row_num: int) -> int:
    if raw is None:
        return 0
    cleaned = _strip_code_ticks(raw).strip()
    if not cleaned or cleaned in ("-", "—"):
        return 0
    if not re.fullmatch(r"-?[0-9]+", cleaned):
        raise RoadmapError(f"row {row_num}: expected_exit_code must be an integer (got {raw!r})")
    code = int(cleaned)
    if code < 0 or code > 255:
        raise RoadmapError(f"row {row_num}: expected_exit_code must be 0..255 (got {code})")
    return code


def topological_order(items: Sequence[RoadmapItem]) -> list[str]:
    """Return item ids in deterministic topological order; raises RoadmapError on cycles."""
    by_id = {item.id: item for item in items}
    indegree: dict[str, int] = {item.id: 0 for item in items}
    dependents: dict[str, list[str]] = {item.id: [] for item in items}
    for item in items:
        for dep in item.depends_on:
            if dep == item.id:
                raise RoadmapError(f"dependency cycle detected: item {item.id!r} depends on itself")
            if dep not in by_id:
                raise RoadmapError(f"item {item.id!r} depends on unknown item {dep!r}")
            indegree[item.id] += 1
            dependents[dep].append(item.id)

    queue = deque(sorted(iid for iid, deg in indegree.items() if deg == 0))
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in sorted(dependents[cur]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(items):
        stuck = sorted(iid for iid, deg in indegree.items() if deg > 0)
        raise RoadmapError(f"dependency cycle detected involving items: {', '.join(stuck)}")
    return order


def parse_roadmap_md(
    markdown: str,
    *,
    mission_id: str | None = None,
) -> list[RoadmapItem]:
    """Strictly parse a ``roadmap.md`` Markdown table into validated :class:`RoadmapItem`s.

    Raises :class:`RoadmapError` on any schema defect, stored ``status`` column,
    missing acceptance command, duplicate id, unknown dependency, or cycle.
    """
    if not isinstance(markdown, str) or not markdown.strip():
        raise RoadmapError("roadmap.md is empty")

    clean_mission: str | None = None
    if mission_id is not None:
        try:
            clean_mission = validate_mission_id(mission_id)
        except AcceptanceError as exc:
            raise RoadmapError(str(exc)) from exc

    lines = markdown.splitlines()
    table_start: int | None = None
    headers: list[str] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or "|" not in stripped:
            continue
        if idx + 1 >= len(lines):
            continue
        sep_line = lines[idx + 1].strip()
        if "|" not in sep_line:
            continue
        cand_headers = [c.strip().lower().replace(" ", "_") for c in _split_md_row(stripped)]
        cand_sep = _split_md_row(sep_line)
        if (
            len(cand_headers) == len(cand_sep)
            and len(cand_headers) >= 2
            and all(_SEP_CELL_RE.fullmatch(cell.strip()) for cell in cand_sep)
        ):
            table_start = idx + 2
            headers = cand_headers
            break

    if table_start is None:
        raise RoadmapError("roadmap.md contains no valid Markdown item table")

    if "status" in headers:
        raise RoadmapError(
            "roadmap.md must not contain a 'status' column — status is computed from board state (§3)"
        )
    if len(set(headers)) != len(headers):
        raise RoadmapError(f"roadmap.md has duplicate column headers: {headers}")
    unknown_cols = sorted(set(headers) - _ALLOWED_COLUMNS)
    if unknown_cols:
        raise RoadmapError(f"roadmap.md has unsupported column(s): {', '.join(unknown_cols)}")
    missing_cols = sorted(_REQUIRED_COLUMNS - set(headers))
    if missing_cols:
        raise RoadmapError(f"roadmap.md is missing required column(s): {', '.join(missing_cols)}")

    items: list[RoadmapItem] = []
    seen_ids: set[str] = set()
    col_idx = {name: i for i, name in enumerate(headers)}

    for row_offset, raw_line in enumerate(lines[table_start:], start=1):
        stripped = raw_line.strip()
        if not stripped:
            break
        if "|" not in stripped:
            break
        cells = _split_md_row(stripped)
        if len(cells) != len(headers):
            raise RoadmapError(
                f"row {row_offset}: expected {len(headers)} columns, got {len(cells)}"
            )

        raw_id = _strip_code_ticks(cells[col_idx["id"]])
        try:
            item_id = validate_item_id(raw_id)
        except AcceptanceError as exc:
            raise RoadmapError(f"row {row_offset}: invalid item id {raw_id!r}: {exc}") from exc
        if clean_mission is not None and not item_id.startswith(f"{clean_mission}."):
            raise RoadmapError(
                f"row {row_offset}: item id {item_id!r} must start with '{clean_mission}.' (§3)"
            )
        if item_id in seen_ids:
            raise RoadmapError(f"row {row_offset}: duplicate item id {item_id!r}")
        seen_ids.add(item_id)

        title = cells[col_idx["title"]].strip()
        if not title or "\n" in title or "\r" in title:
            raise RoadmapError(f"row {row_offset} ({item_id}): title must be a non-empty single line")

        deps = _parse_depends_on(cells[col_idx["depends_on"]], row_num=row_offset)
        acceptance_cmd = _strip_code_ticks(cells[col_idx["acceptance"]]).strip()
        if not acceptance_cmd or acceptance_cmd.lower() in _NONE_TOKENS:
            raise RoadmapError(
                f"row {row_offset} ({item_id}): acceptance must be a machine-checkable command (§3)"
            )

        expected_exit = _parse_exit_code(
            cells[col_idx["expected_exit_code"]] if "expected_exit_code" in col_idx else None,
            row_num=row_offset,
        )
        owner_hint: str | None = None
        if "owner_hint" in col_idx:
            raw_hint = _strip_code_ticks(cells[col_idx["owner_hint"]]).strip()
            if raw_hint and raw_hint.lower() not in _NONE_TOKENS:
                owner_hint = raw_hint

        items.append(
            RoadmapItem(
                id=item_id,
                title=title,
                depends_on=deps,
                acceptance_command=acceptance_cmd,
                expected_exit_code=expected_exit,
                owner_hint=owner_hint,
            )
        )

    if not items:
        raise RoadmapError("roadmap.md table contains zero items")

    # Validate dependency existence & acyclicity before returning anything.
    topological_order(items)
    return items


def render_roadmap_json(items: Sequence[RoadmapItem], *, mission_id: str) -> str:
    """Render deterministic ``roadmap.json`` from parsed :class:`RoadmapItem`s."""
    try:
        clean_mission = validate_mission_id(mission_id)
    except AcceptanceError as exc:
        raise RoadmapError(str(exc)) from exc
    topological_order(items)
    payload = {
        "schema_version": 1,
        "mission": clean_mission,
        "items": [item.to_dict() for item in items],
    }
    return json.dumps(payload, indent=2) + "\n"
