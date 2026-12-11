#!/usr/bin/env python3
"""Render packaging/arch/PKGBUILD with the current version from pyproject.toml.

Usage:
    python packaging/arch/render-pkgbuild.py                # sync pkgver in place
    python packaging/arch/render-pkgbuild.py --sha256 <hex> # sync pkgver + sha256sums
    python packaging/arch/render-pkgbuild.py --check        # exit nonzero if out of sync
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
PKGBUILD_PATH = Path(__file__).resolve().parent / "PKGBUILD"


def read_project_version(pyproject: Path = PYPROJECT_PATH) -> str:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def update_pkgbuild_text(text: str, version: str, sha256: str | None = None) -> str:
    updated, count = re.subn(
        r"^pkgver=.*$",
        f"pkgver={version}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError("PKGBUILD is missing a pkgver= line")
    if sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}|SKIP", sha256):
            raise ValueError(f"invalid sha256 value: {sha256!r}")
        updated, scount = re.subn(
            r"^sha256sums=\('[^']*'\)$",
            f"sha256sums=('{sha256}')",
            updated,
            count=1,
            flags=re.MULTILINE,
        )
        if scount != 1:
            raise ValueError("PKGBUILD is missing a single-entry sha256sums= line")
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", default=None, help="64-hex SHA-256 of the tagged release tarball")
    parser.add_argument("--check", action="store_true", help="Verify pkgver matches pyproject.toml")
    args = parser.parse_args(argv)

    version = read_project_version()
    current = PKGBUILD_PATH.read_text(encoding="utf-8")
    rendered = update_pkgbuild_text(current, version, sha256=args.sha256)

    if args.check:
        if rendered != current:
            print(
                f"PKGBUILD pkgver is out of sync with pyproject.toml ({version}). "
                "Run `python packaging/arch/render-pkgbuild.py`.",
                file=sys.stderr,
            )
            return 1
        print(f"PKGBUILD is in sync (pkgver={version}).")
        return 0

    PKGBUILD_PATH.write_text(rendered, encoding="utf-8")
    print(f"Updated {PKGBUILD_PATH} (pkgver={version}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
