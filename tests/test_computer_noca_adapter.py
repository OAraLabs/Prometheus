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

    def __init__(self, *, provider: str = "macos_ax") -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.ready_payload: Any = {"ready": True, "reason": ""}
        self.roots: list[dict[str, Any]] = [
            {
                "root_id": "win-notes-1",
                "root_generation": 1,
                "kind": "window",
                "provider": provider,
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
        self.omit_truncation = False
        self.count_mismatch = False
        self.snapshot_root_id_override: str | None = None
        self.shot_root_id_override: str | None = None
        self.state_seq = 0
        self.action_handler: Any = None
        self.screenshot_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return _err(401, "invalid_bearer", f"bad bearer {TOKEN}")

        body = json.loads(request.content.decode("utf-8")) if request.content else None
        self.calls.append((request.method, request.url.path, body))

        if request.url.path == "/health/ready":
            return _ok(self.ready_payload)

        if request.url.path == "/accessibility/windows":
            pid_q = request.url.params.get("pid")
            roots = self.roots
            if pid_q is not None:
                roots = [r for r in roots if r.get("pid") == int(pid_q)]
            return _ok({"roots": roots})

        if request.url.path == "/accessibility/snapshot":
            self.state_seq += 1
            sid = f"state-{self.state_seq}"
            rid = self.snapshot_root_id_override or "win-notes-1"
            summary: dict[str, Any] = {
                "header": {"state_id": sid, "lane": "semantic", "root_id": rid},
                "root_id": rid,
                "view": "tree",
                "outline": self.outline,
                "counts": {
                    "retained_nodes": len(self.outline) + (2 if self.count_mismatch else 0),
                    "returned_nodes": len(self.outline),
                    "filtered_nodes": 0,
                    "truncated_nodes": 1 if self.truncated else 0,
                },
                "retained": True,
            }
            if not self.omit_truncation:
                summary["truncation"] = (
                    {"truncated": True, "reason": "node_limit", "frontier_refs": []}
                    if self.truncated
                    else {"truncated": False, "frontier_refs": []}
                )
            if body and body.get("retain") is False:
                return _ok({"retained": False, "export": {**summary, "retained": False}})
            return _ok({"retained": True, "state": summary})

        if request.url.path == "/screenshot/":
            self.screenshot_calls += 1
            shot_rid = self.shot_root_id_override or "win-notes-1"
            return _ok({
                "state": {
                    "header": {"root_id": shot_rid},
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


# ── 1. URL, TLS, trust_env, loopback, token/path redaction, streaming cap ───

def test_base_url_enforces_https_strict_host_port_and_loopback_default():
    assert validate_noca_base_url("https://127.0.0.1:8000/") == "https://127.0.0.1:8000"
    assert validate_noca_base_url("https://localhost:8000") == "https://localhost:8000"
    assert validate_noca_base_url("https://[::1]:8000") == "https://[::1]:8000"
    assert validate_noca_base_url("https://host.openshell.internal:8000") == "https://host.openshell.internal:8000"

    for bad in (
        "http://127.0.0.1:8000",
        "https://user:pass@127.0.0.1:8000",
        "https://127.0.0.1:8000/?foo=1",
        "https://127.0.0.1:8000/api",
        "https://127.0.0.1:8000/;x=1",
        "https://127.0.0.1:abc",
        "https://127.0.0.1:99999",
        "https://127.0.0.1.:8000",
        "https://127.0.0.1:8000\r\nX-Injected: 1",
        "https://127.0.0.1\\evil.example:8000",
        "https://target.example:8000",
    ):
        with pytest.raises(ValueError):
            validate_noca_base_url(bad, allow_remote=False)

    assert validate_noca_base_url("https://target.example:8000", allow_remote=True) == "https://target.example:8000"


def test_httpx_client_disables_trust_env_so_ambient_proxies_are_ignored(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.evil.example:8888")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.evil.example:8888")
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        assert a._client is not None
        assert a._client._trust_env is False


def test_token_and_ca_errors_omit_secrets_and_local_paths(tmp_path: Path):
    tf = tmp_path / "secret-dir-token.txt"
    tf.write_text("# comment\n\nsecret-tok-123\tcomputer.observe.semantic\n", encoding="utf-8")
    assert load_noca_token(token_file=tf) == "secret-tok-123"

    adapter = NocaDriverAdapter(target="mac", base_url="https://127.0.0.1:8000", token="super-secret-value")
    assert "super-secret-value" not in repr(adapter)

    missing_ca = tmp_path / "private-user-ca.pem"
    a_ca = NocaDriverAdapter(target="mac", base_url="https://127.0.0.1:8000", ca_file=missing_ca, token=TOKEN)
    with pytest.raises(DriverUnavailable) as exc_ca:
        a_ca.start()
    assert str(tmp_path) not in str(exc_ca.value)
    assert "private-user-ca.pem" not in str(exc_ca.value)

    missing_tok = tmp_path / "private-user-tok.txt"
    with pytest.raises(DriverUnavailable) as exc_tok:
        load_noca_token(token_file=missing_tok)
    assert str(tmp_path) not in str(exc_tok.value)

    # Controller error echoing bearer token must be scrubbed
    ctrl = _MockController()
    a_bad_tok = NocaDriverAdapter(
        target="mac",
        base_url="https://127.0.0.1:8000",
        token="wrong-secret-tok",
        transport=httpx.MockTransport(
            lambda _req: _err(401, "invalid_bearer", "rejected wrong-secret-tok")
        ),
    )
    with pytest.raises(DriverUnavailable) as exc_auth:
        a_bad_tok.start()
    assert "wrong-secret-tok" not in str(exc_auth.value)
    assert "[REDACTED]" in str(exc_auth.value)


def test_redirects_3xx_without_location_and_streaming_size_cap_are_refused():
    # 302 with Location
    a1 = NocaDriverAdapter(
        target="mac", base_url="https://127.0.0.1:8000", token=TOKEN,
        transport=httpx.MockTransport(lambda _r: httpx.Response(302, headers={"Location": "https://evil.example/steal"})),
    )
    with pytest.raises(DriverUnavailable, match="redirect"):
        a1.start()

    # 304 / 302 without Location
    a2 = NocaDriverAdapter(
        target="mac", base_url="https://127.0.0.1:8000", token=TOKEN,
        transport=httpx.MockTransport(lambda _r: httpx.Response(304)),
    )
    with pytest.raises(DriverUnavailable, match="redirect"):
        a2.start()

    # Streaming chunk overflow aborts before buffering unbounded memory
    class _ChunkedStream(httpx.SyncByteStream):
        def __init__(self) -> None:
            self.chunks_yielded = 0

        def __iter__(self):
            chunk = b"x" * (1024 * 1024)
            for _ in range(100):  # 100 MB if unbounded
                self.chunks_yielded += 1
                yield chunk

    stream = _ChunkedStream()
    a3 = NocaDriverAdapter(
        target="mac", base_url="https://127.0.0.1:8000", token=TOKEN,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=stream)),
    )
    with pytest.raises(DriverUnavailable, match="exceeded"):
        a3.start()
    assert stream.chunks_yielded <= (MAX_NOCA_RESPONSE_BYTES // (1024 * 1024)) + 2


def test_health_ready_fails_closed_on_missing_or_non_true_ready():
    for payload in ({}, {"ready": None}, {"ready": "true"}, {"ready": False, "reason": "no_ax"}, "ok"):
        ctrl = _MockController()
        ctrl.ready_payload = payload
        with pytest.raises(DriverUnavailable, match="not ready"):
            _adapter(ctrl).start()


# ── 2. Discovery, live D19 observe, provider web-flag, bounds, dialogs ──────

def test_discovery_and_observe_translate_macos_ax_bounds_and_fail_closed_web_flag():
    ctrl = _MockController(provider="macos_ax")
    with _adapter(ctrl) as a:
        apps = a.list_apps()
        assert len(apps) == 1 and apps[0].pid == 4242 and apps[0].name == "Notes"

        wid = a.list_windows(pid=4242)[0].window_id
        obs = a.observe("mac", "CallerClaimIgnored", 4242, wid)
        assert obs.app == "Notes"
        assert obs.snapshot_id == "state-1"
        # macOS AX does not reliably flag web content -> None (fail closed)
        assert obs.web_content_seen is None

        save = next(e for e in obs.elements if e.element_token == "r-save")
        assert save.role == "push button" and save.label == "Save"
        assert save.bounds == (100, 41, 84, 28)
        assert save.in_web_content is None

        # Chooser view NEVER leaks bounds
        cands = build_candidates(obs)
        save_cand = next(c for c in cands if c.arguments.get("element_token") == "r-save")
        assert set(save_cand.chooser_view().keys()) == {"id", "description"}

    # Linux AT-SPI provider CAN positively report non-web content
    ctrl_linux = _MockController(provider="linux_atspi")
    with _adapter(ctrl_linux, target="box") as a_lin:
        wid_l = a_lin.list_windows()[0].window_id
        obs_l = a_lin.observe("box", "Notes", 4242, wid_l)
        assert obs_l.web_content_seen is False


def test_observe_rechecks_live_root_and_rejects_mismatched_header_root_id():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id

        # Vanished window is caught even though list_windows() saw it earlier
        ctrl.roots = []
        obs_gone = a.observe("mac", "Notes", 4242, wid)
        assert obs_gone.unusable_reason is not None and obs_gone.snapshot_id == ""

        # Restore window, simulate controller returning snapshot for another root
        ctrl.roots = [
            {
                "root_id": "win-notes-1", "root_generation": 1, "kind": "window",
                "provider": "macos_ax", "pid": 4242, "app_name": "Notes",
                "title": "Scratchpad", "active": True, "focused": True, "transient": False,
                "capabilities": ["semantic_observe"],
            }
        ]
        ctrl.snapshot_root_id_override = "win-other-99"
        obs_mismatch = a.observe("mac", "Notes", 4242, wid)
        assert obs_mismatch.unusable_reason is not None and "unexpected root" in obs_mismatch.unusable_reason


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
        assert pw.role == "password text" and pw.label == "" and pw.value is None

        dlabels = seeing.dialog_labels_for({"snapshot_id": obs.snapshot_id, "element_token": "r-ok"})
        assert dlabels == ("Delete workspace permanently?",)
        assert high_consequence(dlabels[0]) == "delete"


# ── 3. Actions, unusable snapshot refusal, strict args & error mapping ──────

def test_actions_dispatch_strict_args_and_enforce_staleness_and_unusable():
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
        assert res["effect"] == "CONFIRMED" and res["delivery_enforced"] is True

        # set_value requires string text (None rejected)
        with pytest.raises(DriverUnavailable, match="string text"):
            a.act("set_value", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-field", "text": None})

        # press_key enforces ALLOWED_KEYS (arbitrary combos rejected)
        with pytest.raises(DriverUnavailable, match="disallowed key"):
            a.act("press_key", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "key": "cmd+q"})

        # scroll validates direction and amount bounds (and rejects bool)
        with pytest.raises(DriverUnavailable, match="direction"):
            a.act("scroll", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-root", "direction": "diagonal", "amount": 1})
        with pytest.raises(DriverUnavailable, match="between 1 and 50"):
            a.act("scroll", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-root", "direction": "down", "amount": 999})
        with pytest.raises(DriverUnavailable, match="integer"):
            a.act("scroll", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-root", "direction": "down", "amount": True})

        # Unusable empty observation refuses subsequent act()
        ctrl.outline = []
        bad_obs = a.observe("mac", "Notes", 4242, wid)
        assert bad_obs.unusable_reason is not None
        with pytest.raises(DriverUnavailable, match="unusable"):
            a.act("press_key", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": bad_obs.snapshot_id, "key": "tab"})


def test_failed_mutation_forgets_snapshot_while_busy_preserves_it():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id
        obs = a.observe("mac", "Notes", 4242, wid)

        # worker_busy -> DriverBusy, snapshot stays live
        ctrl.action_handler = lambda _p, _b: _err(503, "worker_busy", "busy")
        with pytest.raises(DriverBusy):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})

        # Post-action verification failed -> DriverUnavailable AND snapshot is forgotten
        ctrl.action_handler = lambda _p, _b: _ok({
            "results": [{"index": 0, "execution": {"status": "dispatched"}, "verification": {"status": "failed"}}]
        })
        with pytest.raises(DriverUnavailable, match="verification"):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})
        with pytest.raises(StaleSnapshot):
            a.act("click", {"target": "mac", "pid": 4242, "window_id": wid, "snapshot_id": obs.snapshot_id, "element_token": "r-save"})


# ── 4. Positive-evidence password-safe capture ──────────────────────────────

def test_capture_enforces_positive_evidence_password_and_root_id_floors():
    ctrl = _MockController()
    with _adapter(ctrl) as a:
        wid = a.list_windows()[0].window_id

        # Empty outline -> never requests screenshot, fails closed as incomplete_walk
        saved_outline = list(ctrl.outline)
        ctrl.outline = []
        cap_empty = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 0
        assert decide_capture(cap_empty, app_names=("notes",))[0] == "incomplete_walk"

        # Missing truncation report -> never requests screenshot
        ctrl.outline = list(saved_outline)
        ctrl.omit_truncation = True
        cap_notrunc = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 0
        assert decide_capture(cap_notrunc, app_names=("notes",))[0] == "incomplete_walk"
        ctrl.omit_truncation = False

        # retained_nodes != returned_nodes -> never requests screenshot
        ctrl.count_mismatch = True
        cap_mismatch = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 0
        assert decide_capture(cap_mismatch, app_names=("notes",))[0] == "incomplete_walk"
        ctrl.count_mismatch = False

        # Node with state "protected" -> never requests screenshot, password_field
        ctrl.outline.append(_node(ref="r-sec", role="AXTextField", name="PIN", states=["protected"]))
        cap_pw = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert ctrl.screenshot_calls == 0
        assert decide_capture(cap_pw, app_names=("notes",))[0] == "password_field"
        ctrl.outline.pop()

        # Mismatched root_id on screenshot -> window_changed
        ctrl.shot_root_id_override = "win-wrong"
        cap_wrong = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        assert decide_capture(cap_wrong, app_names=("notes",))[0] == "window_changed"
        ctrl.shot_root_id_override = None

        # Clean complete walk -> inline PNG passes decide_capture
        cap_ok = a.capture("mac", "Notes", 4242, wid, max_dimension=480)
        reason, img = decide_capture(cap_ok, app_names=("notes",))
        assert reason is None and img is not None and img["mime_type"] == "image/png"


# ── 5. End-to-end ComputerUseLoop & ComputerIntegration (driver: noca) ──────

def test_computer_use_loop_and_non_empty_precondition_reason():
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
            driver=a, chooser=RuleChooser(), gate=gate, approve=_approve,
            skip_preconditions=False,
        )
        step = asyncio.run(loop.step("click Save", "mac", "Notes", 4242, wid))
        assert step.status == "executed"
        assert step.driver_result is not None and step.driver_result["effect"] == "CONFIRMED"
        assert approved_calls == ["computer_click"]

        # When controller flips ready=False, pre.reason AND step_blocked.reason are non-empty!
        ctrl.ready_payload = {"ready": False, "reason": "accessibility_not_authorized"}
        pre_down = a.check_preconditions()
        assert not pre_down and pre_down.act.state == HALF_UNAVAILABLE
        assert "accessibility_not_authorized" in pre_down.reason
        step_blocked = asyncio.run(loop.step("click Save", "mac", "Notes", 4242, wid))
        assert step_blocked.status == "blocked"
        assert "accessibility_not_authorized" in step_blocked.reason


def test_computer_integration_noca_config_validation_and_bounds(tmp_path: Path):
    ctrl = _MockController()
    tok_file = tmp_path / "noca.tok"
    tok_file.write_text(f"{TOKEN}\tcomputer.observe.semantic\n", encoding="utf-8")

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
                            "max_nodes": 500,
                            "max_depth": 15,
                        },
                    }
                },
            }
        },
        adapter_factory=lambda target: _adapter(ctrl, target=target),
    )
    snap = asyncio.run(integ.probe(force=True))
    assert snap["state"] == STATE_READY
    assert snap["supported_versions"] == ["noca-https"]
    assert integ.local_target() == "mac"
    integ.close()

    # Non-numeric / null / bool timeout_s never crashes from_config
    bad_timeout = ComputerIntegration.from_config({
        "computer_use": {
            "enabled": True,
            "driver": "noca",
            "targets": {
                "mac": {
                    "kind": "local",
                    "connection": {"base_url": "https://127.0.0.1:8000", "timeout_s": None},
                }
            },
        }
    })
    assert any("timeout_s" in e for e in bad_timeout.config_errors)

    # Multiple NOCA targets explicitly refused instead of silently choosing one
    multi = ComputerIntegration.from_config({
        "computer_use": {
            "enabled": True,
            "driver": "noca",
            "targets": {
                "mac": {"kind": "local", "connection": {"base_url": "https://127.0.0.1:8000"}},
                "win": {"kind": "remote", "connection": {"base_url": "https://win.example:8000", "allow_remote": True}},
            },
        }
    })
    assert any("multiple NOCA targets" in e for e in multi.config_errors)
    snap_multi = asyncio.run(multi.probe(force=True))
    assert snap_multi["state"] == STATE_DOWN

    # NocaTargetConfig validates max_nodes/max_depth bounds and rejects bool
    with pytest.raises(ValueError):
        NocaTargetConfig.from_mapping({"base_url": "https://127.0.0.1:8000", "max_nodes": True})
    with pytest.raises(ValueError):
        NocaTargetConfig.from_mapping({"base_url": "https://127.0.0.1:8000", "max_depth": 999})
