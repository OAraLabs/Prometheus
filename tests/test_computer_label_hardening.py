"""Hardening for high-consequence computer-use labels and dialog context.

Covers:
1. Unicode Cf format characters (ZWSP, soft hyphen, word joiner, bidi overrides)
   and NFKC compatibility glyphs cannot split or hide risky words from
   ``high_consequence()`` or spoof ``cap_app_text()``.
2. Clicking a generic button ("OK", "Yes") inside an enclosing dialog/alert
   ancestor whose own label or direct static text carries a high-consequence
   word ("Delete account?", "Confirm payment") forces an approval prompt and
   is refused by the synchronous ``before_act`` fence under a remembered grant.
3. Cycle safety and non-dialog/CONTENT_NAMED_ROLES isolation (ordinary buttons
   outside risky dialogs still pass, and editable text boxes never trigger
   false positives).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.computer.task import (
    SessionConsent,
    _SeeingDriver,
    cap_app_text,
    high_consequence,
)
from prometheus.computer.types import Candidate, Element, Observation


# ── 1. Unicode Cf & NFKC normalization ──────────────────────────────────────

@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Se\u200bnd", "send"),              # ZERO WIDTH SPACE
        ("De\u00adlete", "delete"),          # SOFT HYPHEN
        ("P\u200day now", "pay"),            # ZERO WIDTH JOINER
        ("Sub\u2060mit", "submit"),          # WORD JOINER
        ("\u202eDelete\u202c", "delete"),    # BIDI RLO / PDF
        ("\uff33\uff45\uff4e\uff44", "send"),  # Fullwidth "Send"
        ("\U0001d403\U0001d41e\U0001d425\U0001d41e\U0001d42d\U0001d41e", "delete"),  # Math bold "Delete"
        ("Re\u200cmove item", "remove"),     # ZERO WIDTH NON-JOINER
        ("Con\ufeffirm", None),              # Typo still does not over-match
        ("Con\ufefffirm", "confirm"),        # BOM / ZWNBSP (Cf)
    ],
)
def test_high_consequence_catches_cf_and_nfkc_obfuscation(label: str, expected: str | None):
    assert high_consequence(label) == expected


def test_cap_app_text_strips_bidi_and_zero_width_format_chars():
    spoofed = "Cancel \u202e\u200bDelete\u202c"
    out = cap_app_text(spoofed)
    assert "\u202e" not in out
    assert "\u202c" not in out
    assert "\u200b" not in out
    assert out == "Cancel Delete"


# ── 2. Enclosing dialog / alert ancestor inspection ─────────────────────────

class _StubDriver:
    def __init__(self, obs: Observation) -> None:
        self._obs = obs

    def observe(self, target: str, app: str, pid: int, window_id: int) -> Observation:
        return self._obs

    def act(self, verb: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}


def _make_consent(obs: Observation) -> tuple[SessionConsent, _SeeingDriver, list[str]]:
    seeing = _SeeingDriver(_StubDriver(obs))
    seeing.observe(obs.target, obs.app, obs.pid, obs.window_id)
    prompts: list[str] = []

    class _FakeChannel:
        async def request_for_task(self, **kwargs: Any):
            prompts.append(kwargs.get("description", ""))
            from prometheus.permissions.approval_queue import ApprovalResult
            return ApprovalResult.DENIED

    runner = SimpleNamespace(
        limits=SimpleNamespace(max_approvals=5),
        channel=_FakeChannel(),
        live=None,
        _clock=lambda: 0.0,
        _audit_binding=lambda *a, **kw: None,
    )
    task = SimpleNamespace(
        stop_requested=False,
        approvals=0,
        task_id="t-1",
        session_id="s-1",
        chat_id="c-1",
    )
    binding = SimpleNamespace(covers=lambda extent, args: True)
    consent = SessionConsent(runner, task, binding, seeing)  # type: ignore[arg-type]
    return consent, seeing, prompts


def _click_args(obs: Observation, token: str) -> dict[str, Any]:
    return {
        "target": obs.target,
        "app": obs.app,
        "site": "-",
        "pid": obs.pid,
        "window_id": obs.window_id,
        "snapshot_id": obs.snapshot_id,
        "element_token": token,
        "delivery_mode": "background",
    }


def test_ok_button_inside_risky_dialog_forces_prompt_and_fence_refuses():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-1",
        elements=(
            Element(element_index=1, element_token="tok-dlg", role="dialog", label="Delete project permanently?"),
            Element(element_index=2, element_token="tok-ok", role="push button", label="OK", parent_index=1),
        ),
    )
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-ok")

    assert seeing.dialog_labels_for(args) == ("Delete project permanently?",)

    approved = asyncio.run(consent.approve("computer_click", "", arguments=args))
    assert approved is False
    assert len(prompts) == 1  # binding did NOT silently allow it

    # Synchronous before_act fence must also refuse if a remembered grant bypassed approve()
    cand = Candidate(
        candidate_id="click-2",
        tool_name="computer_click",
        arguments=args,
        description="Click the push button 'OK'",
        snapshot_id="snap-1",
        target_description="push button 'OK'",
    )
    assert consent.before_act(cand, extent=None, decision=None) is False
    assert "always asks" in consent.fence_reason


def test_ok_button_inside_unnamed_alert_with_static_text_child_forces_prompt():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-2",
        elements=(
            Element(element_index=10, element_token="tok-alert", role="alert", label=""),
            Element(
                element_index=11,
                element_token="tok-msg",
                role="static text",
                label="Con\u200bfirm wire transfer of $500?",
                parent_index=10,
            ),
            Element(element_index=12, element_token="tok-yes", role="push button", label="Yes", parent_index=10),
        ),
    )
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-yes")

    assert "Con\u200bfirm wire transfer of $500?" in seeing.dialog_labels_for(args)
    approved = asyncio.run(consent.approve("computer_click", "", arguments=args))
    assert approved is False
    assert len(prompts) == 1


def test_benign_button_in_benign_dialog_still_covered_by_binding():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-3",
        elements=(
            Element(element_index=1, element_token="tok-dlg", role="dialog", label="Preferences"),
            Element(element_index=2, element_token="tok-btn", role="push button", label="Appearance", parent_index=1),
        ),
    )
    consent, _seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-btn")

    approved = asyncio.run(consent.approve("computer_click", "", arguments=args))
    assert approved is True
    assert consent.consent == "binding"
    assert prompts == []


def test_cyclic_parent_index_does_not_loop_forever():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-cyc",
        elements=(
            Element(element_index=1, element_token="tok-a", role="dialog", label="Preferences", parent_index=2),
            Element(element_index=2, element_token="tok-b", role="push button", label="Next", parent_index=1),
        ),
    )
    _consent, seeing, _prompts = _make_consent(obs)
    assert seeing.dialog_labels_for(_click_args(obs, "tok-b")) == ("Preferences",)


def test_editable_text_box_sibling_in_dialog_is_not_treated_as_dialog_prompt():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-doc",
        elements=(
            Element(element_index=1, element_token="tok-dlg", role="dialog", label="Find"),
            Element(
                element_index=2,
                element_token="tok-doc",
                role="text box",
                label="Delete me from draft notes",
                parent_index=1,
            ),
            Element(element_index=3, element_token="tok-next", role="push button", label="Next", parent_index=1),
        ),
    )
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-next")
    assert seeing.dialog_labels_for(args) == ("Find",)
    assert asyncio.run(consent.approve("computer_click", "", arguments=args)) is True
    assert prompts == []
