#!/usr/bin/env python3
"""Fail when the repository tracks what it must not: anything under a ``.claude/`` folder, or a private machine name.

Run by CI (the ``quality`` job) and usable by hand: ``python scripts/check_tracked_files.py``. Exit 0 when clean, 1 with
one line per finding otherwise.

* **No tracked file under ``.claude/``**, at the top or in any subfolder: that folder holds a coding agent's private
  notes, worktrees and settings, and is ignored on purpose.
* **No private machine name or home path** in any tracked file. The names are not written here: the check knows each
  one only as the SHA-256 of its lowercased text and the shape of text it can be. Every window of that shape in a file
  (lowercased, overlapping) is hashed and compared, so a name is found inside a longer word too, and the list can grow
  without the repository ever naming what it guards against. A finding names the file and line, never the text.

Source: novel code for Prometheus, 2026-11.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

#: (the shape a forbidden text has, as a lookahead so overlapping windows are all seen; SHA-256 of its lowercased text)
FORBIDDEN: tuple[tuple[str, str], ...] = (
    (r"(?=(/home/[a-z0-9._-]{8}))", "ffe4303cabf1f17e5af18fcab9e60b4c05beacece33af423d73399241f47cc2b"),
    (r"(?=([a-z0-9]{3}-[0-9]{4}))", "1f375031bf84eb3455e243dafdf1f6e61b8c9b3ed09d993dff53ea2a77922132"),
)

#: A tracked file under a folder of this name is a finding.
PRIVATE_FOLDER = ".claude"


def private_folder_findings(paths: Iterable[str]) -> list[str]:
    """The tracked paths that are under a ``.claude/`` folder at any depth."""
    return [p for p in paths if PRIVATE_FOLDER in Path(p).parts[:-1]]


def text_findings(text: str, forbidden: tuple[tuple[str, str], ...] = FORBIDDEN) -> list[int]:
    """The line numbers (1-based) of *text* that hold a forbidden name, each line once."""
    low = text.lower()
    hits: set[int] = set()
    for shape, digest in forbidden:
        for m in re.finditer(shape, low):
            window = m.group(1)
            if hashlib.sha256(window.encode("utf-8")).hexdigest() == digest:
                hits.add(low.count("\n", 0, m.start()) + 1)
    return sorted(hits)


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def main(root: Path) -> int:
    findings: list[str] = []
    paths = tracked_files(root)
    for path in private_folder_findings(paths):
        findings.append(f"{path}: tracked under {PRIVATE_FOLDER}/ (that folder is private and ignored)")
    for path in paths:
        file = root / path
        if not file.is_file() or file.is_symlink():
            continue
        try:
            text = file.read_bytes().decode("utf-8", "replace")
        except OSError as exc:
            findings.append(f"{path}: could not be read ({exc.__class__.__name__})")
            continue
        for line in text_findings(text):
            findings.append(f"{path}:{line}: holds a private machine name or home path")
    for finding in findings:
        print(finding)
    if findings:
        print(f"check_tracked_files: {len(findings)} finding(s) in {len(paths)} tracked files", file=sys.stderr)
        return 1
    print(f"check_tracked_files: clean ({len(paths)} tracked files)")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent))
