"""``scripts/check_tracked_files.py``: no tracked file under ``.claude/``, and no private machine name in any tracked file.

The real names are known to the checker only by digest, so these tests drive it with a stand-in name of the same kind.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_tracked_files", ROOT / "scripts" / "check_tracked_files.py")
ctf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ctf)  # type: ignore[union-attr]

STAND_IN = (
    (r"(?=(/home/[a-z0-9._-]{7}))", hashlib.sha256(b"/home/example").hexdigest()),
    (r"(?=([a-z0-9]{3}-[0-9]{4}))", hashlib.sha256(b"box-1234").hexdigest()),
)


def test_a_name_is_found_in_any_case_inside_a_longer_word_and_on_its_line():
    text = "first line\nconfig at /HOME/Example/workspace\nthe BOX-1234ti host\nnothing here\n"
    assert ctf.text_findings(text, STAND_IN) == [2, 3]


def test_clean_text_and_near_misses_are_not_findings():
    text = "/home/exampl/x\n/home/examples is fine? no: it holds /home/example\nbox-12345 holds box-1234\nbo-1234\n"
    # /home/examples contains /home/example, and box-12345 contains box-1234: both ARE findings (a substring check).
    assert ctf.text_findings(text, STAND_IN) == [2, 3]
    assert ctf.text_findings("/home/demo/workspace\nhost-9999\n", STAND_IN) == []


def test_overlapping_windows_are_all_seen():
    assert ctf.text_findings("xbox-1234", STAND_IN) == [1]          # the window starts one character in


def test_a_tracked_file_under_a_private_folder_at_any_depth_is_a_finding():
    paths = [".claude/settings.json", "docs/.claude/notes.md", "src/a.py", ".claudeish/x", "tools/claude/x", ".claude"]
    assert ctf.private_folder_findings(paths) == [".claude/settings.json", "docs/.claude/notes.md"]


def test_the_real_digests_are_of_the_shapes_they_are_looked_for_in():
    for shape, digest in ctf.FORBIDDEN:
        assert shape.startswith("(?=(") and len(digest) == 64


def test_this_repository_is_clean():
    assert ctf.main(ROOT) == 0
