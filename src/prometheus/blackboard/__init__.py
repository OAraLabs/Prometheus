"""Open Blackboard protocol core (`blackboard/0`, off by default).

Implements the open-code half of ``docs/contracts/blackboard.md`` (D3, D4, D9,
D11, D17, D18, D22):
- ``roadmap``: strict ``roadmap.md`` parser, cycle detector, and ``roadmap.json`` generator (§3).
- ``board``: orphan-branch CAS git plumbing (``refs/blackboard/<mission>``), mission init,
  append-only ``interpretations.md``, owner-only roadmap amendments, branch-local acceptance
  records, computed status overlay, and stale-evidence detection (§2, §3, §4, §7).
- ``task_composer``: deterministic ``tasks/<item-id>.md`` generator from roadmap + board
  state (never from prior task MDs) with mid-flight claimed-item spec lock (§6).
- ``manager``: daemon-side Blackboard coordinator boundary backing ``/api/blackboard/*`` (§8).
"""

from __future__ import annotations

from prometheus.blackboard.board import (
    BlackboardError,
    amend_roadmap,
    append_interpretation,
    compute_overlay,
    init_mission,
    read_board_file,
    record_branch_acceptance,
    verify_interpretations_append_only,
)
from prometheus.blackboard.confinement import (
    BlackboardConfinementRefused,
    BlackboardPillarLauncher,
    ConfinedLaunchSpec,
    prepare_blackboard_pillar_floor,
    prepare_blackboard_worker_floor,
)
from prometheus.blackboard.pins import (
    MissionPin,
    MissionPinStore,
    RoadmapPinError,
    compute_mission_digest,
    compute_roadmap_digest,
)
from prometheus.blackboard.roadmap import (
    RoadmapError,
    RoadmapItem,
    parse_roadmap_md,
    render_roadmap_json,
    topological_order,
)
from prometheus.blackboard.task_composer import (
    TaskSpecLockedError,
    compose_task_md,
    write_task_md,
)
from prometheus.blackboard.workers import (
    BlackboardWorkerService,
    blackboard_workers_enabled,
)

__all__ = [
    "BlackboardConfinementRefused",
    "BlackboardError",
    "BlackboardPillarLauncher",
    "BlackboardWorkerService",
    "ConfinedLaunchSpec",
    "MissionPin",
    "MissionPinStore",
    "RoadmapError",
    "RoadmapItem",
    "RoadmapPinError",
    "TaskSpecLockedError",
    "amend_roadmap",
    "append_interpretation",
    "blackboard_workers_enabled",
    "compose_task_md",
    "compute_mission_digest",
    "compute_overlay",
    "compute_roadmap_digest",
    "init_mission",
    "parse_roadmap_md",
    "prepare_blackboard_pillar_floor",
    "prepare_blackboard_worker_floor",
    "read_board_file",
    "record_branch_acceptance",
    "render_roadmap_json",
    "topological_order",
    "verify_interpretations_append_only",
    "write_task_md",
]
