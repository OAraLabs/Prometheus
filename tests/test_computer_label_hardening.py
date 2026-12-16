"""Hardening for high-consequence computer-use labels and dialog context.

Covers:
1. Unicode NFKD decomposition plus stripping Cf (zero-width, soft hyphen,
   word joiner, bidi overrides), Mn (combining marks, variation selectors,
   combining grapheme joiner), and non-whitespace Cc control characters
   cannot split or hide risky words from ``high_consequence()`` or spoof
   ``cap_app_text()``.
2. Clicking a generic button ("OK", "Yes") inside an enclosing dialog/alert
   ancestor — including prompt text nested inside layout panels or arriving
   from tokenless nodes in ``CuaDriverAdapter.observe()`` — forces an approval
   prompt (surfacing capped dialog context) and is refused by the synchronous
   ``before_act`` fence under a remembered grant.
3. Fail-closed behavior when an element-targeted action cannot resolve its
   element token/snapshot, while keeping tokenless key actions unaffected.
4. Cycle safety, negative ``parent_index`` sentinels, traversal bounds, and
   non-descending isolation of editable/content-named/document roles.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.computer import cua
from prometheus.computer.task import (
    SessionConsent,
    _MAX_DIALOG_DEPTH,
    _MAX_DIALOG_DESCENDANTS,
    _SeeingDriver,
    cap_app_text,
    high_consequence,
)
from prometheus.computer.types import Candidate, Element, Observation


# ── 1. Unicode NFKD / Cf / Mn / Cc normalization ────────────────────────────

@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Se\u200bnd", "send"),                  # ZERO WIDTH SPACE (Cf)
        ("De\u00adlete", "delete"),              # SOFT HYPHEN (Cf)
        ("P\u200day now", "pay"),                # ZERO WIDTH JOINER (Cf)
        ("Sub\u2060mit", "submit"),              # WORD JOINER (Cf)
        ("\u202eDelete\u202c", "delete"),        # BIDI RLO / PDF (Cf)
        ("\uff33\uff45\uff4e\uff44", "send"),    # Fullwidth "Send"
        ("\U0001d403\U0001d41e\U0001d425\U0001d41e\U0001d42d\U0001d41e", "delete"),  # Math bold "Delete"
        ("Re\u200cmove item", "remove"),         # ZERO WIDTH NON-JOINER (Cf)
        ("Con\ufeffirm", None),                  # Typo still does not over-match
        ("Con\ufefffirm", "confirm"),            # BOM / ZWNBSP (Cf)
        ("Se\u034fnd", "send"),                  # COMBINING GRAPHEME JOINER (Mn)
        ("De\ufe0flete", "delete"),              # VARIATION SELECTOR-16 (Mn)
        ("S\u0300end", "send"),                  # COMBINING GRAVE ACCENT (Mn)
        ("D\u00e9lete", "delete"),               # Precomposed Latin é (NFKD -> e + Mn)
        ("S\u0130gn", "sign"),                   # Turkish dotted İ (NFKD -> I + Mn)
        ("De\x00lete", "delete"),                # NUL control char (Cc)
        ("Con\ufb01rm", "confirm"),              # Ligature ﬁ (NFKD -> fi)
        ("Pay\x1b[31m", "pay"),                  # ANSI ESC control char (Cc)
        ("Send\nNow", "send"),                   # Whitespace Cc preserves word boundary
        ("No\tDelete", "delete"),                # Tab Cc preserves word boundary
    ],
)
def test_high_consequence_catches_unicode_and_control_obfuscation(label: str, expected: str | None):
    assert high_consequence(label) == expected


def test_cap_app_text_strips_bidi_zero_width_and_control_chars():
    spoofed = "Cancel \u202e\u200b\x1b[31mDelete\x08\x07\x00\u202c"
    out = cap_app_text(spoofed)
    for bad in ("\u202e", "\u202c", "\u200b", "\x1b", "\x08", "\x07", "\x00"):
        assert bad not in out
    assert out == "Cancel [31mDelete"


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


def _click_args(obs: Observation, token: str, *, snapshot_id: str | None = None) -> dict[str, Any]:
    return {
        "target": obs.target,
        "app": obs.app,
        "site": "-",
        "pid": obs.pid,
        "window_id": obs.window_id,
        "snapshot_id": obs.snapshot_id if snapshot_id is None else snapshot_id,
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
    assert "Delete project permanently?" in prompts[0]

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
    assert "\u200b" not in prompts[0]
    assert "Confirm wire transfer" in prompts[0]


def test_nested_dialog_prompt_text_in_layout_containers_forces_prompt():
    """GTK4/Qt/macOS/ARIA dialogs wrap prompt text and buttons in panels/boxes."""
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-nested",
        elements=(
            Element(element_index=1, element_token="tok-dlg", role="  Dialog  ", label=""),
            Element(element_index=2, element_token="tok-body", role="panel", label="", parent_index=1),
            Element(element_index=3, element_token="tok-box", role="group", label="", parent_index=2),
            Element(
                element_index=4,
                element_token="tok-txt",
                role="  StaticText ",
                label="Delete all backups permanently?",
                parent_index=3,
            ),
            Element(element_index=5, element_token="tok-bar", role="panel", label="", parent_index=1),
            Element(element_index=6, element_token="tok-ok", role="push button", label="OK", parent_index=5),
        ),
    )
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-ok")

    assert seeing.dialog_labels_for(args) == ("Delete all backups permanently?",)
    assert asyncio.run(consent.approve("computer_click", "", arguments=args)) is False
    assert len(prompts) == 1
    assert "Delete all backups permanently?" in prompts[0]

    cand = Candidate(
        candidate_id="click-6",
        tool_name="computer_click",
        arguments=args,
        description="Click the push button 'OK'",
        snapshot_id="snap-nested",
        target_description="push button 'OK'",
    )
    assert consent.before_act(cand, extent=None, decision=None) is False


def test_static_role_spelling_detected_in_dialog():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-static",
        elements=(
            Element(element_index=1, element_token="tok-dlg", role="dialog", label=""),
            Element(element_index=2, element_token="tok-txt", role="static", label="Confirm purchase", parent_index=1),
            Element(element_index=3, element_token="tok-ok", role="push button", label="Continue", parent_index=1),
        ),
    )
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-ok")
    assert seeing.dialog_labels_for(args) == ("Confirm purchase",)
    assert asyncio.run(consent.approve("computer_click", "", arguments=args)) is False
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


# ── 3. Fail-closed on unresolved element tokens ─────────────────────────────

def test_unresolved_element_token_or_snapshot_fails_closed():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-real",
        elements=(
            Element(element_index=1, element_token="tok-known", role="push button", label="Next"),
        ),
    )
    consent, _seeing, prompts = _make_consent(obs)

    # Unknown element_token
    bad_tok_args = _click_args(obs, "tok-unknown")
    assert asyncio.run(consent.approve("computer_click", "", arguments=bad_tok_args)) is False
    assert len(prompts) == 1
    cand_bad_tok = Candidate(
        candidate_id="c1",
        tool_name="computer_click",
        arguments=bad_tok_args,
        description="Click an element",
        snapshot_id="snap-real",
        target_description="push button 'Next'",
    )
    assert consent.before_act(cand_bad_tok, extent=None, decision=None) is False

    # Mismatched snapshot_id
    bad_snap_args = _click_args(obs, "tok-known", snapshot_id="snap-evicted")
    assert asyncio.run(consent.approve("computer_click", "", arguments=bad_snap_args)) is False
    assert len(prompts) == 2
    cand_bad_snap = Candidate(
        candidate_id="c2",
        tool_name="computer_click",
        arguments=bad_snap_args,
        description="Click an element",
        snapshot_id="snap-evicted",
        target_description="push button 'Next'",
    )
    assert consent.before_act(cand_bad_snap, extent=None, decision=None) is False

    # Tokenless binding key (Tab) still works without prompting
    key_args = {
        "target": obs.target,
        "app": obs.app,
        "site": "-",
        "pid": obs.pid,
        "window_id": obs.window_id,
        "key": "tab",
        "delivery_mode": "background",
    }
    assert asyncio.run(consent.approve("computer_press_key", "", arguments=key_args)) is True
    assert consent.consent == "binding"


# ── 4. Cycle safety, bounds, negative parent_index, content isolation ───────

def test_cyclic_parent_index_and_negative_sentinel_do_not_loop():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-cyc",
        elements=(
            Element(element_index=1, element_token="tok-a", role="dialog", label="Preferences", parent_index=2),
            Element(element_index=2, element_token="tok-b", role="push button", label="Next", parent_index=1),
            Element(element_index=3, element_token="tok-root", role="push button", label="Top", parent_index=-1),
        ),
    )
    _consent, seeing, _prompts = _make_consent(obs)
    assert seeing.dialog_labels_for(_click_args(obs, "tok-b")) == ("Preferences",)
    assert seeing.dialog_labels_for(_click_args(obs, "tok-root")) == ()


def test_dialog_traversal_respects_depth_and_descendant_bounds():
    # Deep chain exceeding _MAX_DIALOG_DEPTH + wide dialog exceeding _MAX_DIALOG_DESCENDANTS
    elems: list[Element] = [
        Element(element_index=0, element_token="tok-0", role="dialog", label="Outer"),
    ]
    for i in range(1, _MAX_DIALOG_DEPTH + 10):
        elems.append(Element(element_index=i, element_token=f"tok-{i}", role="panel", label="", parent_index=i - 1))
    leaf_idx = _MAX_DIALOG_DEPTH + 10
    elems.append(Element(element_index=leaf_idx, element_token="tok-leaf", role="push button", label="OK", parent_index=leaf_idx - 1))

    # Wide dialog
    wide_dlg = leaf_idx + 1
    elems.append(Element(element_index=wide_dlg, element_token="tok-wdlg", role="dialog", label="Wide"))
    for j in range(1, _MAX_DIALOG_DESCENDANTS + 40):
        idx = wide_dlg + j
        elems.append(Element(element_index=idx, element_token=f"tok-w{j}", role="static text", label=f"Item {j}", parent_index=wide_dlg))
    wide_btn = wide_dlg + _MAX_DIALOG_DESCENDANTS + 45
    elems.append(Element(element_index=wide_btn, element_token="tok-wbtn", role="push button", label="OK", parent_index=wide_dlg))

    obs = Observation(target="local", app="Notes", pid=42, window_id=7, snapshot_id="snap-bound", elements=tuple(elems))
    _consent, seeing, _prompts = _make_consent(obs)
    assert seeing.dialog_labels_for(_click_args(obs, "tok-leaf")) == ()
    wide_labels = seeing.dialog_labels_for(_click_args(obs, "tok-wbtn"))
    assert len(wide_labels) <= 64


def test_editable_and_document_subtrees_inside_dialog_are_not_inspected():
    obs = Observation(
        target="local",
        app="Notes",
        pid=42,
        window_id=7,
        snapshot_id="snap-doc",
        elements=(
            Element(element_index=1, element_token="tok-dlg", role="dialog", label="Find"),
            Element(element_index=2, element_token="tok-tb", role="text box", label="Delete me from draft notes", parent_index=1),
            Element(element_index=3, element_token="tok-entry", role="entry", label="Send message", parent_index=1),
            Element(element_index=4, element_token="tok-in-entry", role="static text", label="Delete inside entry", parent_index=3),
            Element(element_index=5, element_token="tok-web", role="document web", label="Preview", parent_index=1),
            Element(element_index=6, element_token="tok-in-web", role="static text", label="Confirm wire transfer", parent_index=5),
            Element(element_index=7, element_token="tok-next", role="push button", label="Next", parent_index=1),
        ),
    )
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-next")
    assert seeing.dialog_labels_for(args) == ("Find",)
    assert asyncio.run(consent.approve("computer_click", "", arguments=args)) is True
    assert prompts == []


# ── 5. CuaDriverAdapter tokenless nodes preservation ────────────────────────

def test_cua_adapter_preserves_tokenless_dialog_ancestry_and_redacts_content(monkeypatch):
    """Real AT-SPI/AX walks often omit element_token on dialogs, panels, and
    static text nodes. CuaDriverAdapter.observe() must keep them in
    context_nodes so dialog_labels_for() still catches destructive prompts,
    while stripping labels from content-named/editable nodes."""
    raw_nodes = [
        SimpleNamespace(element_index=1, element_token=None, role="dialog", label="", parent_index=None),
        SimpleNamespace(element_index=2, element_token=None, role="panel", label="", parent_index=1),
        SimpleNamespace(
            element_index=3,
            element_token=None,
            role="static text",
            label="Delete account permanently?",
            parent_index=2,
        ),
        SimpleNamespace(
            element_index=4,
            element_token=None,
            role="text box",
            label="Secret user note: transfer funds",
            parent_index=2,
        ),
        SimpleNamespace(element_index=5, element_token=None, role="panel", label="", parent_index=1),
        SimpleNamespace(
            element_index=6,
            element_token="tok-ok",
            role="push button",
            label="OK",
            value=None,
            actions=("click",),
            enabled=True,
            selected=None,
            in_web_content=False,
            parent_index=5,
        ),
    ]

    class _FakeSdk:
        class GetWindowStateInput:
            def __init__(self, **kw: Any) -> None:
                self.kw = kw

        class CuaDriver:
            @staticmethod
            def create():
                return _FakeRawDriver()

    class _FakeRawDriver:
        def is_available(self) -> bool:
            return True

        async def get_window_state(self, _inp: Any) -> Any:
            return SimpleNamespace(
                snapshot_id="snap-cua",
                app_name="Notes",
                elements=raw_nodes,
                degraded=False,
                truncated=False,
                elements_complete=True,
                total_element_count=len(raw_nodes),
                returned_element_count=len(raw_nodes),
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(cua, "_require_sdk", lambda: _FakeSdk)
    adapter = cua.CuaDriverAdapter(target="local")
    adapter.start()
    try:
        obs = adapter.observe("local", "Notes", 42, 7)
    finally:
        adapter.shutdown()

    # Only the token-bearing button is in addressable elements
    assert [e.element_index for e in obs.elements] == [6]
    # All 6 nodes are preserved structurally in context_nodes, with text box label redacted
    assert len(obs.context_nodes) == 6
    by_idx = {n.element_index: n for n in obs.context_nodes}
    assert by_idx[4].label == ""
    assert by_idx[3].label == "Delete account permanently?"

    # End-to-end: _SeeingDriver + SessionConsent catches OK via tokenless dialog ancestry
    consent, seeing, prompts = _make_consent(obs)
    args = _click_args(obs, "tok-ok")
    assert seeing.dialog_labels_for(args) == ("Delete account permanently?",)
    assert asyncio.run(consent.approve("computer_click", "", arguments=args)) is False
    assert len(prompts) == 1
    assert "Delete account permanently?" in prompts[0]
