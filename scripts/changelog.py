#!/usr/bin/env python3
"""Changelog fragments: one file per pull request, assembled into CHANGELOG.md at release time.

WHY
---
Every pull request used to add a line under ``## Unreleased`` in CHANGELOG.md. Two PRs open at once
then edit the same lines, so whichever merges second conflicts. On 2026-12-02, three PRs in a row each
had to merge main again only for that: one of them three times. A fragment is a file of its own, so
two PRs never touch the same lines.

HOW
---
* A PR adds ``changelog.d/<name>.md``. ``<name>`` is the PR number (``1002.md``), or a short slug
  of lowercase letters, digits and dashes when there is no number yet (``tensorfold-provider.md``).
* The file holds one or more entries in the CHANGELOG's own style: each starts with ``- ``; a longer
  entry continues on lines indented by two spaces. No headings: the release arranges sections.
* ``## Unreleased`` in CHANGELOG.md holds only the pointer line (``POINTER``), never entries.
  ``check`` enforces both rules and runs in the test suite (tests/test_changelog_fragments.py).
* At release time the release PR runs ``release <version>``. It writes the version's section from
  the fragments, PR numbers ascending and slugs after them, and deletes the fragments it used. The
  release captain then adds the section's headings (Security advisories, Also) by hand, as before.

    python scripts/changelog.py check
    python scripts/changelog.py preview
    python scripts/changelog.py release 0.9.29 [--date 2026-12-05]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNRELEASED = "## Unreleased"
POINTER = ("Entries for the next release are in [changelog.d/](changelog.d/), one file per pull request "
           "(see CONTRIBUTING.md).")
NAME_RE = re.compile(r"^(?:[0-9]+|[a-z0-9][a-z0-9-]{0,63})\.md$")
VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[a-z0-9.+-]*)$")
SKIP = {"README.md"}


@dataclass(frozen=True)
class Fragment:
    path: Path
    entries: str          # the file's text, stripped, ending without a newline

    @property
    def sort_key(self) -> tuple[int, int, str]:
        stem = self.path.stem
        return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def fragment_problems(path: Path) -> list[str]:
    """What is wrong with one fragment file, as messages naming it. Empty when it is fine."""
    name = path.name
    out: list[str] = []
    if not NAME_RE.match(name):
        out.append(f"{name}: name it <PR number>.md or <slug>.md (lowercase letters, digits, dashes)")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return out + [f"{name}: cannot be read as UTF-8 text ({exc})"]
    lines = text.strip("\n").splitlines()
    if not any(line.startswith("- ") for line in lines):
        out.append(f"{name}: has no entry (an entry starts with '- ')")
        return out
    if not lines[0].startswith("- "):
        out.append(f"{name}: line 1 must start an entry with '- '")
    for i, line in enumerate(lines, 1):
        if not line.strip() or line.startswith("- ") or line.startswith("  "):
            continue
        what = "a heading (the release adds headings)" if line.lstrip().startswith("#") else repr(line[:40])
        out.append(f"{name}:{i}: {what}; every line starts an entry with '- ' or continues one with two spaces")
    return out


def fragments(folder: Path) -> list[Fragment]:
    if not folder.is_dir():
        return []
    found = [Fragment(p, p.read_text(encoding="utf-8").strip("\n").rstrip())
             for p in folder.iterdir() if p.is_file() and p.suffix == ".md" and p.name not in SKIP]
    return sorted(found, key=lambda f: f.sort_key)


def unreleased_bounds(lines: list[str]) -> tuple[int, int]:
    """(index of the ``## Unreleased`` line, index of the next ``## `` line or len(lines))."""
    try:
        start = lines.index(UNRELEASED)
    except ValueError:
        raise SystemExit(f"CHANGELOG.md has no '{UNRELEASED}' line") from None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return start, end


def changelog_problems(changelog: Path) -> list[str]:
    lines = changelog.read_text(encoding="utf-8").splitlines()
    start, end = unreleased_bounds(lines)
    body = [line for line in lines[start + 1:end] if line.strip()]
    if body != [POINTER]:
        extra = [line for line in body if line != POINTER]
        what = f"has {len(extra)} line(s) of its own, starting {extra[0][:60]!r}" if extra else "lost its pointer line"
        return [f"CHANGELOG.md: '{UNRELEASED}' {what}. Put the entry in changelog.d/<PR number>.md instead "
                f"(see CONTRIBUTING.md); the section keeps only: {POINTER}"]
    return []


def check(root: Path) -> list[str]:
    folder = root / "changelog.d"
    out = changelog_problems(root / "CHANGELOG.md")
    if folder.is_dir():
        for p in sorted(folder.iterdir()):
            if p.name in SKIP:
                continue
            if not p.is_file() or p.suffix != ".md":
                out.append(f"changelog.d/{p.name}: only <name>.md files belong here")
                continue
            out += [f"changelog.d/{m}" for m in fragment_problems(p)]
    return out


def preview(root: Path) -> str:
    return "\n".join(f.entries for f in fragments(root / "changelog.d"))


def release(root: Path, version: str, date: str) -> list[Path]:
    """Write ``## <version> (<date>)`` from the fragments under the Unreleased pointer; delete the fragments.

    Refuses while ``check`` finds a problem, when there is nothing to release, or when the version already
    has a section. Returns the fragment paths it deleted."""
    if not VERSION_RE.match(version):
        raise SystemExit(f"not a version: {version!r}")
    _dt.date.fromisoformat(date)
    problems = check(root)
    if problems:
        raise SystemExit("fix these first:\n  " + "\n  ".join(problems))
    frags = fragments(root / "changelog.d")
    if not frags:
        raise SystemExit("changelog.d/ has no fragments: nothing to release")
    changelog = root / "CHANGELOG.md"
    lines = changelog.read_text(encoding="utf-8").splitlines()
    if any(line == f"## {version}" or line.startswith(f"## {version} ") for line in lines):
        raise SystemExit(f"CHANGELOG.md already has a section for {version}")
    _start, end = unreleased_bounds(lines)
    section = [f"## {version} ({date})", "", *"\n".join(f.entries for f in frags).splitlines(), ""]
    lines[end:end] = section
    changelog.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for f in frags:
        f.path.unlink()
    return [f.path for f in frags]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="fragments are well formed and '## Unreleased' holds no entries")
    sub.add_parser("preview", help="print the entries the next release would get")
    rel = sub.add_parser("release", help="write a version's section from the fragments and delete them")
    rel.add_argument("version")
    rel.add_argument("--date", default=_dt.date.today().isoformat())
    args = ap.parse_args(argv)
    if args.cmd == "check":
        problems = check(ROOT)
        for p in problems:
            print(p, file=sys.stderr)
        if not problems:
            print(f"changelog ok: {len(fragments(ROOT / 'changelog.d'))} fragment(s) for the next release")
        return 1 if problems else 0
    if args.cmd == "preview":
        print(preview(ROOT))
        return 0
    used = release(ROOT, args.version, args.date)
    print(f"CHANGELOG.md: wrote {args.version} ({args.date}) from {len(used)} fragment(s); deleted them:")
    for path in used:
        print(f"  {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
