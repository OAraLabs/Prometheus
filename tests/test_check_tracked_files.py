"""``scripts/check_tracked_files.py``: no tracked file under ``.claude/``, and no private name in any tracked file.

The real names are known to the checker only by digest, so these tests drive it with stand-in names of each kind.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_tracked_files", ROOT / "scripts" / "check_tracked_files.py")
ctf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ctf)  # type: ignore[union-attr]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def checker() -> object:
    return ctf.Checker(
        shapes=((r"(?=(/home/[a-z0-9._-]{7}))", _sha("/home/example")), (r"(?=([a-z0-9]{3}-[0-9]{4}))", _sha("box-1234"))),
        words=((6, _sha("zorbex")), (9, _sha("quillwork"))),
        phrases=(_sha("ember forge"),),
    )


def test_a_shape_is_found_in_any_case_inside_a_longer_word_and_on_its_line():
    text = "first line\nconfig at /HOME/Example/workspace\nthe BOX-1234ti host\nnothing here\n"
    assert ctf.text_findings(text, checker()) == [2, 3]


def test_shape_near_misses_and_overlapping_windows():
    c = checker()
    assert ctf.text_findings("/home/examples holds /home/example\nbox-12345\nbo-1234\n", c) == [1, 2]
    assert ctf.text_findings("xbox-1234", c) == [1]
    assert ctf.text_findings("/home/demo/workspace\nhost-9999\n", c) == []


def test_a_word_is_found_in_any_case_inside_a_path_an_identifier_a_domain_or_a_longer_word():
    lines = ["mcp__zorbex__search", "/srv/ZorBex/app.ts", "user@quillworkstaffing.example", "theZORBEXes",
             "zorbe x", "quill work", "plain words only"]
    assert ctf.text_findings("\n".join(lines), checker()) == [1, 2, 3, 4]


def test_a_phrase_is_two_whole_words_with_only_whitespace_between():
    c = checker()
    assert ctf.text_findings("works at Ember  Forge\nEMBER\nFORGE here\n", c) == [1, 2]
    assert ctf.text_findings("ember-forge\nembers forge\nember forged\n", c) == []


def test_a_tracked_file_under_a_private_folder_at_any_depth_is_a_finding():
    paths = [".claude/settings.json", "docs/.claude/notes.md", "src/a.py", ".claudeish/x", "tools/claude/x", ".claude"]
    assert ctf.private_folder_findings(paths) == [".claude/settings.json", "docs/.claude/notes.md"]


def test_the_shipped_lists_are_digests_only():
    for shape, digest in ctf.FORBIDDEN_SHAPES:
        assert shape.startswith("(?=(") and len(digest) == 64
    for length, digest in ctf.FORBIDDEN_WORDS:
        assert length >= 5 and len(digest) == 64
    assert all(len(d) == 64 for d in ctf.FORBIDDEN_PHRASES)


def test_this_repository_is_clean():
    assert ctf.main(ROOT) == 0
