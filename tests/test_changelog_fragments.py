"""Changelog fragments (scripts/changelog.py): one file per pull request in changelog.d/, so two PRs never
edit the same CHANGELOG lines. The first test holds the repository itself to the rule, so a PR that adds an
entry under '## Unreleased' instead of a fragment fails here."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("changelog_script", ROOT / "scripts" / "changelog.py")
assert _spec is not None and _spec.loader is not None
cl = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cl          # dataclasses look their module up here
_spec.loader.exec_module(cl)


def test_the_repository_keeps_entries_in_fragments_not_under_unreleased() -> None:
    assert cl.check(ROOT) == []


def _repo(tmp_path: Path, unreleased: list[str], frags: dict[str, str]) -> Path:
    (tmp_path / "CHANGELOG.md").write_text("\n".join([
        "# Changelog", "", "Intro.", "", "## Unreleased", "", *unreleased, "",
        "## 0.9.28 (2026-12-01)", "", "- Old entry.", "",
    ]) + "\n", encoding="utf-8")
    folder = tmp_path / "changelog.d"
    folder.mkdir()
    (folder / "README.md").write_text("# not a fragment\n", encoding="utf-8")
    for name, text in frags.items():
        (folder / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_a_good_repository_passes(tmp_path: Path) -> None:
    root = _repo(tmp_path, [cl.POINTER], {"12.md": "- One.\n  Continued.\n\n- Two.\n", "slug-a.md": "- Three.\n"})
    assert cl.check(root) == []


def test_an_entry_under_unreleased_fails_and_says_where_it_goes(tmp_path: Path) -> None:
    root = _repo(tmp_path, [cl.POINTER, "", "- Added directly."], {})
    (msg,) = cl.check(root)
    assert "changelog.d/<PR number>.md" in msg and "Added directly" in msg


def test_a_lost_pointer_line_fails(tmp_path: Path) -> None:
    root = _repo(tmp_path, [], {})
    assert cl.check(root) and "pointer" in cl.check(root)[0]


@pytest.mark.parametrize(("name", "text", "says"), [
    ("12.md", "", "no entry"),
    ("12.md", "Just prose.\n", "no entry"),
    ("12.md", "- Entry.\n### Fixed\n", "heading"),
    ("12.md", "- Entry.\nnot indented\n", "two spaces"),
    ("12.md", "  - indented first\n- Entry.\n", "line 1"),
    ("Big_Name.md", "- Entry.\n", "name it"),
    ("12.txt", "- Entry.\n", "only <name>.md"),
])
def test_a_bad_fragment_is_named_with_its_problem(tmp_path: Path, name: str, text: str, says: str) -> None:
    root = _repo(tmp_path, [cl.POINTER], {name: text})
    problems = cl.check(root)
    assert problems and all(name in p for p in problems) and any(says in p for p in problems), problems


def test_release_writes_the_section_in_order_and_deletes_the_fragments(tmp_path: Path) -> None:
    root = _repo(tmp_path, [cl.POINTER], {"100.md": "- Hundred.\n", "9.md": "- Nine.\n  More.\n",
                                          "zeta.md": "- Slug.\n"})
    used = cl.release(root, "0.9.29", "2026-12-05")
    assert sorted(p.name for p in used) == ["100.md", "9.md", "zeta.md"]
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert ("## Unreleased\n\n" + cl.POINTER + "\n\n## 0.9.29 (2026-12-05)\n\n- Nine.\n  More.\n- Hundred.\n"
            "- Slug.\n\n## 0.9.28 (2026-12-01)") in text
    assert [p.name for p in (root / "changelog.d").iterdir()] == ["README.md"]
    assert cl.check(root) == []


def test_release_refuses_with_nothing_to_release_a_repeat_version_or_a_bad_fragment(tmp_path: Path) -> None:
    root = _repo(tmp_path, [cl.POINTER], {})
    with pytest.raises(SystemExit, match="nothing to release"):
        cl.release(root, "0.9.29", "2026-12-05")
    (root / "changelog.d" / "5.md").write_text("- Five.\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already has a section"):
        cl.release(root, "0.9.28", "2026-12-05")
    (root / "changelog.d" / "6.md").write_text("# heading\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="fix these first"):
        cl.release(root, "0.9.29", "2026-12-05")
    assert (root / "changelog.d" / "5.md").exists()


def test_preview_lists_the_next_release(tmp_path: Path) -> None:
    root = _repo(tmp_path, [cl.POINTER], {"2.md": "- Two.\n", "1.md": "- One.\n"})
    assert cl.preview(root) == "- One.\n- Two."
