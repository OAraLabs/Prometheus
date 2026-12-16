"""Deterministic spoken-command & Unicode grammar tests for ``RuleChooser``."""

from __future__ import annotations

import pytest

from prometheus.computer.chooser import (
    KIND_CLICK,
    KIND_KEY,
    RuleChooser,
    goal_key,
    goal_kind_and_words,
    is_single_action_goal,
    normalise_key,
)
from prometheus.computer.types import CANDIDATE_ABSTAIN, ChoiceRequest


ROWS = [
    {"id": "click-1", "description": "Click the push button 'New tab'"},
    {"id": "click-2", "description": "Click the push button 'Save'"},
    {"id": "click-3", "description": "Click the push button 'Preferences'"},
    {"id": "click-4", "description": "Click the push button 'Open'"},
    {"id": "click-5", "description": "Click the toggle button 'Dark mode'"},
    {"id": "key-tab", "description": "Press tab"},
    {"id": "key-escape", "description": "Press escape"},
    {"id": "key-return", "description": "Press return"},
]


def _pick(goal: str, rows: list[dict[str, str]] = ROWS) -> str:
    req = ChoiceRequest(goal=goal, snapshot_id="s1", candidates=list(rows), history=[])
    return RuleChooser().choose(req).candidate_id


@pytest.mark.parametrize(
    ("goal", "expected_id"),
    [
        ("hey, can you press tab", "key-tab"),
        ("could you please hit esc", "key-escape"),
        ("go ahead and press the tab key", "key-tab"),
        ("okay just click save", "click-2"),
        ("would you please tap Save", "click-2"),
        ("go ahead and open Preferences", "click-3"),
        ("toggle dark mode", "click-5"),
        ("open", "click-4"),
        ("click open", "click-4"),
    ],
)
def test_spoken_lead_ins_and_object_verbs_resolve_deterministically(goal: str, expected_id: str):
    assert _pick(goal) == expected_id


@pytest.mark.parametrize(
    ("goal", "expected_key"),
    [
        ("can you press tab", "tab"),
        ("go ahead and hit enter", "return"),
        ("hey press the escape key", "escape"),
        ("press spacebar", "space"),
        ("press space bar", "space"),
        ("press page down", "pagedown"),
        ("hit page up", "pageup"),
        ("press up arrow", "up"),
        ("press arrow left", "left"),
        ("press back space", "backspace"),
    ],
)
def test_spoken_key_phrases_extract_canonical_key(goal: str, expected_key: str):
    assert goal_key(goal) == expected_key
    kind, words = goal_kind_and_words(goal)
    assert kind == KIND_KEY
    assert expected_key in words


def test_normalise_key_handles_spoken_aliases_and_bigrams():
    assert normalise_key("Enter") == "return"
    assert normalise_key("ESC") == "escape"
    assert normalise_key("page down") == "pagedown"
    assert normalise_key("arrow up") == "up"
    assert normalise_key("space bar") == "space"


def test_single_action_goal_with_lead_in_and_sequencing_guards():
    assert is_single_action_goal("go ahead and click save")
    assert is_single_action_goal("hey, can you press tab")
    assert is_single_action_goal("open preferences")
    # Sequencing after the lead-in still keeps multi-step goals multi-step
    assert not is_single_action_goal("go ahead and click save and send")
    assert not is_single_action_goal("can you press tab then escape")
    assert not is_single_action_goal("open")


def test_chooser_matches_unicode_obfuscated_and_accented_labels():
    obfuscated = [
        {"id": "click-1", "description": "Click the push button 'Sa\u200bve'"},
        {"id": "click-2", "description": "Click the push button 'Pr\u00e9f\u00e9rences'"},
    ]
    assert _pick("click save", obfuscated) == "click-1"
    assert _pick("open preferences", obfuscated) == "click-2"


def test_no_false_match_when_spoken_goal_is_ambiguous():
    kind, _ = goal_kind_and_words("hey can you just")
    assert kind is None
    assert _pick("hey can you just") == CANDIDATE_ABSTAIN
    assert goal_kind_and_words("open")[0] is None
    assert goal_kind_and_words("open preferences")[0] == KIND_CLICK
