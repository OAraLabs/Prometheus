"""Mock-HTTPS contract, security, and integration tests for ``NocaDriverAdapter``."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from prometheus.computer.candidates import build_candidates
from prometheus.computer.chooser import RuleChooser
from prometheus.computer.driver import (
    HALF_OK,
    HALF_UNAVAILABLE,
    ActionOutcomeUnknown,
    DriverBusy,
    DriverUnavailable,
    StaleSnapshot,
)
from prometheus.computer.integration import (
    DRIVER_NOCA,
    STATE_DOWN,
    STATE_READY,
    ComputerIntegration,
)
from prometheus.computer.loop import ComputerUseLoop
from prometheus.computer.noca import (
    MAX_NOCA_RESPONSE_BYTES,
    NocaDriverAdapter,
    NocaTargetConfig,
    load_noca_token,
    validate_noca_base_url,
)
from prometheus.computer.task import _SeeingDriver, high_consequence
from prometheus.computer.thumbnails import decide_capture
from prometheus.permissions.checker import PermissionMode, SecurityGate


TOKEN = "noca-test-secret-token-xyz"
TINY_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24).decode("ascii")


def _ok(data: Any) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "request_id": "req-1", "data": data, "warnings": []})


def _err(status: int, code: str, message: str = "") -> httpx.Response:
    return httpx.Response(
        status,
        json={"ok": False, "request_id": "req-err", "error": {"code": code, "message": message}},
    )


def _node(
    *,
    ref: str = "",
    parent_ref: str | None = None,
    role: str = "AXButton",
    name: str = "",
    value: Any = None,
    actions: list[str] | None = None,
    bounds: dict[str, float] | None = None,
    states: list[str] | None = None,
    protected: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ref": ref,
        "depth": 1,
        "role": role,
        "name": {"status": "present", "value": name} if name else {"status": "not_collected"},
        "description": {"status": "not_collected"},
        "value": {"status": "present", "value": value} if value is not None else {"status": "not_collected"},
        "text": {"status": "not_collected"},
        "states": states or [],
        "actions": actions or [],
        "child_count": 0,
        "returned_child_refs": [],
        "has_retained_children": False,
        "enabled": True,
        "visible": True,
        "protected": protected,
    }
    if parent_ref is not None:
        out["parent_ref"] = parent_ref
    if bounds is not None:
        out["bounds"] = bounds
    return out


class _MockController:
    """In-memory NOCA computer_controller HTTP responder for offline CI tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.ready: bool = True
        self.roots: list[dict[str, Any]] = [
            {
                "root_id": "win-notes-1",
                "root_generation": 1,
                "kind": "window",
                "provider": "macos_ax",
                "pid": 4242,
                "app_name": "Notes",
                "bundle_id": "com.apple.Notes",
                "title": "Scratchpad",
                "active": True,
                "focused": True,
                "transient": False,
                "capabilities": ["semantic_observe", "semantic_action", "visual_observe"],
            }
        ]
        self.outline: list[dict[str, Any]] = [
            _node(ref="r-root", role="AXWindow", name="Scratchpad"),
            _node(
                ref="r-save",
                parent_ref="r-root",
                role="AXButton",
                name="Save",
                actions=["press"],
                bounds={"x": 100.2, "y": 40.8, "width": 84.0, "height": 28.0},
            ),
            _node(
                ref="r-field",
                parent_ref="r-root",
                role="AXTextField",
                name="Title",
                value="Draft",
                actions=["set_text"],
                bounds={"x": 20.0, "y": 90.0, "width": 300.0, "height": 32.0},
            ),
        ]
        self.truncated = False
        self.state_seq = 0
        self.action_handler: Any = None
        self.screenshot_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        # Enforce bearer auth on every single request
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return _err(401, "invalid_bearer", "missing or invalid token")

        body = json.loads(request.content.decode("utf-8")) if request.content else None
        self.calls.append((request.method, request.url.path, body))

        if request.url.path == "/health/ready":
            return _ok({"ready": self.ready, "reason": "" if self.ready else "accessibility_not_authorized"})

        if request.url.path == "/accessibility/windows":
            pid_q = request.url.params.get("pid")
            roots = self.roots
            if pid_q is not None:
                roots = [r for r in roots if r.get("pid") == int(pid_q)]
            return _ok({"roots": roots})

        if request.url.path == "/accessibility/snapshot":
            self.state_seq += 1
            sid = f"state-{self.state_seq}"
            summary = {
                "header": {"state_id": sid, "lane": "semantic", "root_id": "win-notes-1"},
                "view": "tree",
                "outline": self.outline,
                "counts": {
                    "retained_nodes": len(self.outline),
                    "returned_nodes": len(self.outline),
                    "filtered_nodes": 0,
                    "truncated_nodes": 1 if self.truncated else 0,
                },
                "truncation": (
                    {"truncated": True, "reason": "node_limit", "frontier_refs": []}
                    if self.truncated
                    else {"truncated": False, "frontier_refs": []}
                ),
                "retained": True,
            }
            if body and body.get("retain") is False:
                return _ok({"retained": False, "export": {**summary, "retained": False}})
            return _ok({"retained": True, "state": summary})

        if request.url.path == "/screenshot/":
            self.screenshot_calls += 1
            return _ok({
                "state": {
                    "image": {
                        "disposition": "inline",
                        "media_type": "image/png",
                        "base64": TINY_PNG_B64,
                        "decoded_bytes": len(base64.b64decode(TINY_PNG_B64)),
                    },
                    "geometry": {"image_width_px": 480, "image_height_px": 320},
                    "cursor": {"system_cursor_included": False, "composition_confirmed": True},
                }
            })

        if request.url.path in ("/accessibility/action", "/keyboard/keyPress", "/keyboard/type", "/mouse/scroll"):
            if callable(self.action_handler):
                return self.action_handler(request.url.path, body)
            return _ok({
                "transaction_id": "tx-1",
                "base_state_id": body["state_id"],
                "lane": "semantic",
                "results": [
                    {
                        "index": 0,
                        "execution": {"status": "dispatched"},
                        "verification": {"status": "verified_execution"},
                    }
                ],
            })

        return _err(404, "not_found", request.url.path)


def _adapter(ctrl: _MockController, *, target: str = "mac") -> NocaDriverAdapter:
    return NocaDriverAdapter(
        target=target,
        base_url="https://127.0.0.1:8000",
        token=TOKEN,
        transport=httpx.MockTransport(ctrl.handler),
    )


# ── 1. URL, TLS, loopback, token-file, redirect & redaction security ────────

def test_base_url_enforces_https_no_credentials_and_loopback_default():
    assert validate_noca_base_url("https://127.0.0.1:8000/") == "https://127.0.0.1:8000"
    assert validate_noca_base_url("https://localhost:8000") == "https://localhost:8000"
    assert validate_noca_base_url("https://[::1]:8000") == "https://[::1]:8000"
    assert validate_noca_base_url("https://host.openshell.internal:8000") == "https://host.openshell.internal:8000"

    with pytest.raises(ValueError, match="https://"):
        validate_noca_base_url("http://127.0.0.1:8000")
    with pytest.raises(ValueError, match="credentials"):
        validate_noca_base_url("https://user:pass@127.0.0.1:8000")
    with pytest.raises(ValueError, match="query"):
        validate_noca_base_url("https://127.0.0.1:8000/?foo=1")
    with pytest.raises(ValueError, match="non-loopback"):
        validate_noca_base_url("https://target.example:8000", allow_remote=False)

    assert validate_noca_base_url("https://target.example:8000", allow_remote=True) == "https://target.example:8000"


def test_load_noca_token_strips_tab_scopes_and_repr_never_leaks_token(tmp_path: Path):
    tf = tmp_path / "noca.token"
    tf.write_text("# comment\n\nsecret-tok-123\tcomputer.observe.semantic,computer.act.semantic\n", encoding="utf-8")
    assert load_noca_token(token_file=tf) == "secret-tok-123"

    adapter = NocaDriverAdapter(
        target="mac",
        base_url="https://127.0.0.1:8000",
        token="super-secret-value",
    )
    assert "super-secret-value" not in repr(adapter)

    with pytest.raises(DriverUnavailable):
        load_noca_token(token_file=tmp_path / "missing.token")


def test_redirects_and_oversized_responses_are_refused():
    def _redirect(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    a = NocaDriverAdapter(
        target="mac",
        base_url="https://127.0.0.1:8000",
        token=TOKEN,
        transport=httpx.MockTransport(_redirect),
    )
    with pytest.raises(DriverUnavailable, match="redirect"):
        a.start()

    def _huge(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * (MAX_NOCA_RESPONSE_BYTES + 1))

    a2 = NocaDriverAdapter(
        target="mac",
        base_url="https://127.0.0.1:8000",
        token=TOKEN,
        transport=httpx.MockTransport(_huge),
    )
    with pytest.raises(DriverUnavailable, match="exceeded"):
        a2.start()


def test_missing_ca_file_fails_closed(tmp_path: Path):
    a = NocaDriverAdapter(
        target="mac",
        base_url="https://127.0.0.1:8000",
        ca_file=tmp_path / "does-not-exist.pem",
        token=TOKEN,
    )
    with pytest.raises(DriverUnavailable, match="CA file"):
        a.start()


# ── 2. Discovery, observe, bounds, protected redaction & dialog ancestry ────

def test_discovery_and_observe_translate_macos_ax_and_bounds():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        apps = a.list_apps()
        assert len(apps) == 1
        assert apps[0].pid == 4242
        assert apps[0].name == "Notes"
        assert apps[0].bundle_id == "com.apple.Notes"

        wins = a.list_windows(pid=4242)
        assert len(wins) == 1
        wid = wins[0].window_id

        obs = a.observe("mac", "CallerClaimIgnored", 4242, wid)
        assert obs.app == "Notes"  # D19: authoritative controller app_name, not caller claim
        assert obs.snapshot_id == "state-1"
        assert obs.unusable_reason is None

        save = next(e for e in obs.elements if e.element_token == "r-save")
        assert save.role == "push button"
        assert save.label == "Save"
        assert save.bounds == (100, 41, 84, 28)

        # Chooser view must NEVER leak bounds
        cands = build_candidates(obs)
        save_cand = next(c for c in cands if c.arguments.get("element_token") == "r-save")
        assert set(save_cand.chooser_view().keys()) == {"id", "description"}


def test_observe_refuses_unknown_window_without_focused_fallback():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        obs = a.observe("mac", "Notes", 9999, 77)
        assert obs.unusable_reason is not None
        assert obs.snapshot_id == ""


def test_protected_nodes_redacted_and_tokenless_dialog_ancestry_preserved():
    ctrl = _MockController()
    ctrl.outline = [
        _node(ref="r-dlg", role="AXDialog", name=""),
        _node(ref="r-box", parent_ref="r-dlg", role="AXGroup", name=""),
        _node(ref="", parent_ref="r-box", role="AXStaticText", name="Delete workspace permanently?"),
        _node(ref="r-ok", parent_ref="r-box", role="AXButton", name="OK", actions=["press"]),
        _node(ref="r-pw", parent_ref="r-box", role="AXSecureTextField", name="Master Password", value="hunter2", protected=True),
    ]
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id
        seeing = _SeeingDriver(a)
        obs = seeing.observe("mac", "Notes", 4242, wid)

        pw = next(e for e in obs.elements if e.element_token == "r-pw")
        assert pw.role == "password text"
        assert pw.label == ""
        assert pw.value is None

        # Tokenless AXStaticText inside AXDialog -> AXGroup is preserved in context_nodes
        dlabels = seeing.dialog_labels_for({"snapshot_id": obs.snapshot_id, "element_token": "r-ok"})
        assert dlabels == ("Delete workspace permanently?",)
        assert high_consequence(dlabels[0]) == "delete"


# ── 3. Actions, stale state, error mapping, narrow verb boundary ────────────

def test_actions_dispatch_exact_noca_contracts_and_enforce_staleness():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id
        obs = a.observe("mac", "Notes", 4242, wid)

        # Click uses semantic press
        res = a.act("click", {
            "target": "mac", "app": "Notes", "pid": 4242, "window_id": wid,
            "snapshot_id": obs.snapshot_id, "element_token": "r-save",
            "delivery_mode": "background",
        })
        assert res["effect"] == "CONFIRMED"
        assert res["confirmed_by_driver"] is True
        assert res["delivery_enforced"] is True
        assert ctrl.calls[-1][1] == "/accessibility/action"
        assert ctrl.calls[-1][2]["action"] == {"action": "press", "target": {"ref": "r-save"}}

        # set_value uses semantic set_text
        a.act("set_value", {
            "target": "mac", "app": "Notes", "pid": 4242, "window_id": wid,
            "snapshot_id": obs.snapshot_id, "element_token": "r-field", "text": "Hello",
        })
        assert ctrl.calls[-1][1] == "/accessibility/action"
        assert ctrl.calls[-1][2]["action"] == {"action": "set_text", "target": {"ref": "r-field"}, "text": "Hello"}

        # press_key uses /keyboard/keyPress
        kres = a.act("press_key", {
            "target": "mac", "app": "Notes", "pid": 4242, "window_id": wid,
            "snapshot_id": obs.snapshot_id, "key": "tab",
        })
        assert kres["delivery_enforced"] is False
        assert ctrl.calls[-1][1] == "/keyboard/keyPress"

        # Stale snapshot rejected locally BEFORE wire call
        before_count = len(ctrl.calls)
        with pytest.raises(StaleSnapshot):
            a.act("click", {
                "target": "mac", "app": "Notes", "pid": 4242, "window_id": wid,
                "snapshot_id": "state-old", "element_token": "r-save",
            })
        assert len(ctrl.calls) == before_count

        # Unimplemented/dangerous verbs refused
        for bad_verb in ("browser_javascript", "clipboard_read", "drag", "hotkey"):
            with pytest.raises(DriverUnavailable, match="not implemented"):
                a.act(bad_verb, {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id})


def test_server_error_codes_map_honestly():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id
        obs = a.observe("mac", "Notes", 4242, wid)

        ctrl.action_handler = lambda _p, _b: _err(409, "state_stale", "moved on")
        with pytest.raises(StaleSnapshot):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})

        # Re-observe, test worker_busy -> DriverBusy
        obs = a.observe("mac", "Notes", 4242, wid)
        ctrl.action_handler = lambda _p, _b: _err(503, "worker_busy", "busy")
        with pytest.raises(DriverBusy):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})

        # Test unknown dispatch status -> ActionOutcomeUnknown (and invalidates snapshot)
        ctrl.action_handler = lambda _p, _b: _ok({
            "results": [{"index": 0, "execution": {"status": "unknown"}}]
        })
        with pytest.raises(ActionOutcomeUnknown):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})
        # Snapshot was forgotten after unknown outcome
        with pytest.raises(StaleSnapshot):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})


# ── 4. Password-safe capture + thumbnails.decide_capture ────────────────────

def test_capture_skips_screenshot_when_protected_or_truncated_and_succeeds_when_clean():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id

        # Protected password node -> NEVER calls /screenshot/, decide_capture returns password_field
        ctrl.outline.append(_node(ref="r-pw", role="AXSecureTextField", name="Password", protected=True))
        cap_pw = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 0
        reason, img = decide_capture(cap_pw, app_names=("notes",))
        assert reason == "password_field" and img is None

        # Truncated walk -> NEVER calls /screenshot/, decide_capture returns incomplete_walk
        ctrl.outline.pop()
        ctrl.truncated = True
        cap_trunc = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 0
        reason, img = decide_capture(cap_trunc, app_names=("notes",))
        assert reason == "incomplete_walk" and img is None

        # Clean walk -> fetches inline PNG and passes decide_capture
        ctrl.truncated = False
        cap_ok = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 1
        reason, img = decide_capture(cap_ok, app_names=("notes",))
        assert reason is None and img is not None
        assert img["mime_type"] == "image/png"


# ── 5. End-to-end ComputerUseLoop & ComputerIntegration (driver: noca) ──────

def test_computer_use_loop_runs_with_noca_preconditions_without_x11():
    ctrl = _MockController()
    gate = SecurityGate(mode=PermissionMode.DEFAULT, audit_logger=None)
    approved_calls: list[str] = []

    async def _approve(tool_name: str, _reason: str, *, arguments: dict[str, Any]) -> bool:
        approved_calls.append(tool_name)
        return True

    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id
        pre = a.check_preconditions()
        assert pre and pre.act.state == HALF_OK

        loop = ComputerUseLoop(
            driver=a,
            chooser=RuleChooser(),
            gate=gate,
            approve=_approve,
            skip_preconditions=False,  # Exercises NocaDriverAdapter.check_preconditions()!
        )
        step = asyncio.run(loop.step("click Save", "mac", "Notes", 4242, wid))
        assert step.status == "executed"
        assert step.driver_result is not None
        assert step.driver_result["effect"] == "CONFIRMED"
        assert approved_calls == ["computer_click"]

        # When controller flips ready=False, loop blocks before observe/act
        ctrl.ready = False
        pre_down = a.check_preconditions()
        assert not pre_down and pre_down.act.state == HALF_UNAVAILABLE
        step_blocked = asyncio.run(loop.step("click Save", "mac", "Notes", 4242, wid))
        assert step_blocked.status == "blocked"


def test_computer_integration_noca_config_validation_and_probe(tmp_path: Path):
    ctrl = _MockController()
    tok_file = tmp_path / "noca.tok"
    tok_file.write_text(f"{TOKEN}\tcomputer.observe.semantic\n", encoding="utf-8")

    # Happy path: driver: noca with local loopback HTTPS target
    integ = ComputerIntegration.from_config(
        {
            "computer_use": {
                "enabled": True,
                "driver": DRIVER_NOCA,
                "targets": {
                    "mac": {
                        "kind": "local",
                        "connection": {
                            "base_url": "https://127.0.0.1:8000",
                            "token_file": str(tok_file),
                        },
                    }
                },
            }
        },
        adapter_factory=lambda target: _adapter(ctrl, target=target),
    )
    snap = asyncio.run(integ.probe(force=True))
    assert snap["state"] == STATE_READY
    assert integ.local_target() == "mac"
    assert integ.driver() is not None
    integ.close()

    # Refusal: remote target without allow_remote: true
    bad_remote = ComputerIntegration.from_config({
        "computer_use": {
            "enabled": True,
            "driver": "noca",
            "targets": {
                "vm": {
                    "kind": "remote",
                    "connection": {"base_url": "https://vm.example:8000", "token_file": str(tok_file)},
                }
            },
        }
    })
    snap_bad = asyncio.run(bad_remote.probe(force=True))
    assert snap_bad["state"] == STATE_DOWN
    assert any("allow_remote" in e for e in bad_remote.config_errors)

    # Refusal: http:// cleartext rejected in config
    bad_http = ComputerIntegration.from_config({
        "computer_use": {
            "enabled": True,
            "driver": "noca",
            "targets": {
                "mac": {
                    "kind": "local",
                    "connection": {"base_url": "http://127.0.0.1:8000", "token_file": str(tok_file)},
                }
            },
        }
    })
    assert any("https://" in e for e in bad_http.config_errors)

    # Refusal: unknown driver name
    bad_drv = ComputerIntegration.from_config({
        "computer_use": {"enabled": True, "driver": "mystery", "targets": {"local": {"kind": "local"}}}
    })
    assert any("unsupported" in e for e in bad_drv.config_errors)
