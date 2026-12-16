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


def _pick(
    goal: str,
    rows: list[dict[str, str]] = ROWS,
    *,
    history: list[str] | None = None,
    prefer: tuple[str, ...] = (),
) -> str:
    req = ChoiceRequest(goal=goal, snapshot_id="s1", candidates=list(rows), history=list(history or []))
    return RuleChooser(prefer=prefer).choose(req).candidate_id


@pytest.mark.parametrize(
    ("goal", "expected_id"),
    [
        ("hey, can you press tab", "key-tab"),
        ("could you please hit esc", "key-escape"),
        ("go ahead and press the tab key", "key-tab"),
        ("press key tab", "key-tab"),
        ("press the key tab", "key-tab"),
        ("okay just click save", "click-2"),
        ("would you please tap Save", "click-2"),
        ("go ahead and click Preferences", "click-3"),
        ("toggle dark mode", "click-5"),
        ("open", "click-4"),
        ("click open", "click-4"),
    ],
)
def test_spoken_lead_ins_and_key_phrases_resolve_deterministically(goal: str, expected_id: str):
    assert _pick(goal) == expected_id


def test_bare_lead_in_words_are_not_stripped_without_following_verb():
    """'OK', 'please OK', 'OK button', 'Go ahead' must still match buttons named OK / Go ahead."""
    ok_rows = [
        {"id": "click-ok", "description": "Click the push button 'OK'"},
        {"id": "click-cancel", "description": "Click the push button 'Cancel'"},
    ]
    assert _pick("OK", ok_rows) == "click-ok"
    assert _pick("please OK", ok_rows) == "click-ok"
    assert _pick("OK button", ok_rows) == "click-ok"
    assert _pick("okay click OK", ok_rows) == "click-ok"

    go_rows = [
        {"id": "click-go", "description": "Click the push button 'Go ahead'"},
        {"id": "click-stop", "description": "Click the push button 'Stop'"},
    ]
    assert _pick("Go ahead", go_rows) == "click-go"


def test_sibling_label_disambiguating_words_are_preserved():
    file_rows = [
        {"id": "c-open", "description": "Click the push button 'Open file'"},
        {"id": "c-save", "description": "Click the push button 'Save file'"},
        {"id": "c-close", "description": "Click the push button 'Close file'"},
    ]
    assert _pick("open file", file_rows) == "c-open"

    check_rows = [
        {"id": "c-check", "description": "Click the push button 'Check all'"},
        {"id": "c-uncheck", "description": "Click the push button 'Uncheck all'"},
    ]
    assert _pick("check all", check_rows) == "c-check"
    assert _pick("uncheck all", check_rows) == "c-uncheck"

    sidebar_rows = [
        {"id": "c-toggle", "description": "Click the push button 'Toggle sidebar'"},
        {"id": "c-hide", "description": "Click the push button 'Hide sidebar'"},
    ]
    assert _pick("toggle sidebar", sidebar_rows) == "c-toggle"


@pytest.mark.parametrize(
    ("goal", "expected_key"),
    [
        ("can you press tab", "tab"),
        ("press key tab", "tab"),
        ("press the key tab", "tab"),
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


def test_press_non_key_after_key_word_stays_click():
    assert goal_key("press key") is None
    assert goal_key("press api key") is None
    assert goal_kind_and_words("press api key")[0] == KIND_CLICK


def test_sequenced_bigram_key_goals_tie_and_abstain():
    key_rows = [
        {"id": "key-tab", "description": "Press tab"},
        {"id": "key-pgdn", "description": "Press pagedown"},
        {"id": "key-space", "description": "Press space"},
        {"id": "key-bs", "description": "Press backspace"},
    ]
    assert _pick("press tab then press page down", key_rows) == CANDIDATE_ABSTAIN
    assert _pick("press tab then press back space", key_rows) == CANDIDATE_ABSTAIN


def test_normalise_key_handles_spoken_aliases_and_bigrams():
    assert normalise_key("Enter") == "return"
    assert normalise_key("ESC") == "escape"
    assert normalise_key("page down") == "pagedown"
    assert normalise_key("arrow up") == "up"
    assert normalise_key("space bar") == "space"


def test_single_action_goal_with_lead_in_and_sequencing_guards():
    assert is_single_action_goal("go ahead and click save")
    assert is_single_action_goal("hey, can you press tab")
    assert is_single_action_goal("press key tab")
    # Sequencing after the lead-in still keeps multi-step goals multi-step
    assert not is_single_action_goal("go ahead and click save and send")
    assert not is_single_action_goal("can you press tab then escape")
    assert not is_single_action_goal("OK")
    assert not is_single_action_goal("open")
    assert not is_single_action_goal("")
    assert not is_single_action_goal("   ...   ")


def test_chooser_matches_unicode_obfuscated_and_accented_labels_and_prefer():
    obfuscated = [
        {"id": "click-1", "description": "Click the push button 'Sa\u200bve'"},
        {"id": "click-2", "description": "Click the push button 'Pr\u00e9f\u00e9rences'"},
    ]
    assert _pick("click save", obfuscated) == "click-1"
    assert _pick("click preferences", obfuscated) == "click-2"
    assert _pick("save", obfuscated, prefer=("save",)) == "click-1"


def test_no_repeat_and_tie_abstention_with_lead_ins():
    assert _pick("hey can you click save", ROWS, history=["Click the push button 'Save'"]) == CANDIDATE_ABSTAIN
    tied = [
        {"id": "c1", "description": "Click the push button 'Save'"},
        {"id": "c2", "description": "Click the push button 'Save'"},
    ]
    assert _pick("go ahead and click save", tied) == CANDIDATE_ABSTAIN
    assert _pick("hey can you just", ROWS) == CANDIDATE_ABSTAIN
    assert _pick("", ROWS) == CANDIDATE_ABSTAIN
    assert _pick("   !!!   ", ROWS) == CANDIDATE_ABSTAIN
