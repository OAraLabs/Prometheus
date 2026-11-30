"""``oara memory-repair`` — one-time repair for memory.db and the compiled wiki.

DRY RUN BY DEFAULT. Prints the exact counts for archiving junk facts/pages,
recomputing decayed confidence, and rewinding extractor cursors without touching
any files. Pass ``--apply`` (with the daemon stopped) to run after a WAL-safe
SQLite backup.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from prometheus.memory.repair import (
    DEFAULT_BASELINE_CONFIDENCE,
    DEFAULT_DECAY_RATE,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_STALE_DAYS,
    apply_memory_repair,
    plan_memory_repair,
)


def add_memory_repair_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "memory-repair",
        help="Archive junk facts/wiki pages, recompute decayed confidence, "
             "and rewind extraction cursors (dry run unless --apply)",
        description=(
            "One-time repair for memory.db and the compiled Prometheus wiki. "
            "Dry run by default; stop the daemon before passing --apply."
        ),
    )
    p.add_argument(
        "--apply", action="store_true",
        help="Apply the repair after taking a WAL-safe backup of memory.db.",
    )
    p.add_argument(
        "--memory-db", type=Path, default=None,
        help="Path to memory.db (defaults to <config_dir>/memory.db).",
    )
    p.add_argument(
        "--lcm-db", type=Path, default=None,
        help="Path to lcm.db for cursor rewind lookup (defaults to configured LCM DB).",
    )
    p.add_argument(
        "--wiki-root", type=Path, default=None,
        help="Path to wiki root (defaults to configured wiki.root).",
    )
    p.add_argument(
        "--archive-root", type=Path, default=None,
        help="Directory for archived junk facts/pages (defaults to <config_dir>/memory-archive).",
    )
    p.add_argument(
        "--rewind-since", type=str, default=None,
        help="Rewind extraction cursors to the first LCM message at or after YYYY-MM-DD (UTC).",
    )
    p.add_argument(
        "--rewind-to-rowid", type=int, default=None,
        help="Rewind extraction cursors explicitly to this LCM rowid.",
    )
    p.add_argument(
        "--no-rewind", action="store_true",
        help="Skip rewinding extractor_cursors.",
    )
    p.add_argument(
        "--no-archive", action="store_true",
        help="Skip archiving junk facts and wiki pages.",
    )
    p.add_argument(
        "--no-recompute", action="store_true",
        help="Skip recomputing decayed confidence.",
    )
    p.add_argument(
        "--baseline-confidence", type=float, default=DEFAULT_BASELINE_CONFIDENCE,
        help=f"Baseline confidence before elapsed stale decay (default {DEFAULT_BASELINE_CONFIDENCE}).",
    )
    p.add_argument(
        "--stale-days", type=int, default=DEFAULT_STALE_DAYS,
        help=f"Days unmentioned before decay starts (default {DEFAULT_STALE_DAYS}).",
    )
    p.add_argument(
        "--decay-rate", type=float, default=DEFAULT_DECAY_RATE,
        help=f"Confidence lost per 30 stale days (default {DEFAULT_DECAY_RATE}).",
    )
    p.add_argument(
        "--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE,
        help=f"Floor confidence threshold (default {DEFAULT_MIN_CONFIDENCE}).",
    )


def run_memory_repair(args: argparse.Namespace) -> int:
    plan = plan_memory_repair(
        memory_db=args.memory_db,
        lcm_db=args.lcm_db,
        wiki_root=args.wiki_root,
        archive_root=args.archive_root,
        baseline_confidence=args.baseline_confidence,
        stale_days=args.stale_days,
        decay_rate=args.decay_rate,
        min_confidence=args.min_confidence,
        rewind_to_rowid=args.rewind_to_rowid,
        rewind_since=args.rewind_since,
        no_rewind=args.no_rewind,
        no_archive=args.no_archive,
        no_recompute=args.no_recompute,
    )

    if not plan.memory_db.exists():
        print(f"memory.db not found at {plan.memory_db}")
        return 1

    print(f"memory-repair plan  ({plan.memory_db})")
    print(f"  active memories        {plan.total_memories:6d}")
    print(f"  junk facts to archive  {len(plan.junk_fact_ids):6d}")
    for reason, count in sorted(plan.junk_reasons.items()):
        print(f"    - {reason:24s} {count:5d}")
    print(f"  junk wiki pages        {len(plan.junk_wiki_pages):6d}  (moved to archive, never deleted)")
    print(f"  manual /note restore   {plan.manual_restore_count:6d}  (-> confidence 1.0)")
    print(f"  confidence recompute   {plan.confidence_recompute_count:6d}  (elapsed-time decay from {args.baseline_confidence})")
    print(
        f"  cursor rewind          {plan.cursors_to_rewind:6d} scope(s) -> rowid "
        f"{plan.rewind_target_rowid} ({plan.rewind_source}; global currently {plan.current_global_cursor})"
    )

    if not args.apply:
        print("\nDRY RUN — nothing modified. Stop the daemon and re-run with --apply.")
        return 0

    result = apply_memory_repair(
        plan,
        baseline_confidence=args.baseline_confidence,
        stale_days=args.stale_days,
        decay_rate=args.decay_rate,
        min_confidence=args.min_confidence,
        no_archive=args.no_archive,
        no_recompute=args.no_recompute,
        no_rewind=args.no_rewind,
    )
    print("\nAPPLIED:")
    print(f"  SQLite backup          {result.backup_path}")
    print(f"  archive directory      {result.archive_dir}")
    print(f"  archived facts         {result.archived_facts}")
    print(f"  archived wiki pages    {result.archived_wiki_pages}")
    print(f"  manual /note restored  {result.manual_restored}")
    print(f"  confidence recomputed  {result.confidence_recomputed}")
    print(f"  cursors rewound        {result.cursors_rewound} (to rowid {result.rewind_target_rowid})")
    if result.wiki_pages_regenerated:
        print(f"  wiki pages rebuilt     {result.wiki_pages_regenerated}")
    return 0
