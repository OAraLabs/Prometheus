"""Prometheus says so when nothing can answer an approval prompt, and builds
ApprovalQueue for Beacon/web installs even without Telegram.

``security.approval_queue.enabled`` ships false, and the queue is built only when
at least one answering surface is active (Telegram gateway or the web control
plane for Beacon Desktop/iOS). Without a queue ``request_approval`` returns False
at once, so every call that needs an approval is refused in seconds as
"Permission denied" and none is ever listed to approve. ``oara doctor`` and the
daemon's startup warning both read ``permissions/approval_channel.py``, so they
cannot disagree.
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import pytest

from prometheus.cli.doctor import check_approval_channel
from prometheus.permissions.approval_channel import approval_channel_gap, web_approval_block_reason
from prometheus.permissions.approval_queue import ApprovalQueue, ApprovalResult
from prometheus.permissions.checker import SecurityGate
from prometheus.sentinel.signals import SignalBus

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402


def _config(mode="default", *, enabled=False, telegram=False, web=False):
    return {
        "security": {"permission_mode": mode, "approval_queue": {"enabled": enabled}},
        "gateway": {"telegram_enabled": telegram},
        "web": {"enabled": web},
    }


@pytest.fixture(autouse=True)
def _isolate_approval_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep tests independent of runner XDG_CONFIG_HOME and earlier tests' launch-env snapshot.

    With ``PROMETHEUS_ENV_FILE`` and ``XDG_CONFIG_HOME`` gone the env file is ``~/.config/prometheus/env``, so ``HOME``
    is a per-test folder: the runner's real env file is never read. A test that sets its own ``HOME`` still wins.
    """
    from prometheus.security import env_scrub as _scrub

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for var in (
        "XDG_CONFIG_HOME",
        "PROMETHEUS_ENV_FILE",
        "PROMETHEUS_API_TOKEN",
        "PROMETHEUS_API_TOKEN_FILE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())


# ── the shipped default ──────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["default", "strict", "cautious"])
def test_a_mode_that_asks_with_no_queue_is_a_gap_and_names_the_key(mode):
    gap = approval_channel_gap(_config(mode))
    assert gap is not None
    assert "security.approval_queue.enabled is false" in gap.message
    assert "Permission denied" in gap.message
    assert "approval_queue.enabled: true" in gap.fix and "autonomous" in gap.fix
    assert "web.enabled: true" in gap.fix and "Beacon" in gap.fix


def test_an_empty_config_is_the_shipped_default_and_a_gap():
    assert approval_channel_gap({}) is not None
    assert approval_channel_gap(None) is not None


def test_autonomous_asks_nothing_so_there_is_nothing_to_answer():
    assert approval_channel_gap(_config("autonomous")) is None


# ── what the daemon would build ──────────────────────────────────────────────

def test_a_queue_with_the_telegram_gateway_is_no_gap():
    assert approval_channel_gap(_config("cautious", enabled=True, telegram=True)) is None


def test_a_queue_with_web_enabled_without_telegram_is_no_gap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Web-only + token in canonical ~/.config/prometheus/env + active bash read floor -> safe."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PROMETHEUS_ENV_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_API_TOKEN_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_API_TOKEN", raising=False)
    env_file = tmp_path / ".config" / "prometheus" / "env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("PROMETHEUS_API_TOKEN=safe-floored-token\n", encoding="utf-8")

    cfg = _config("cautious", enabled=True, telegram=False, web=True)
    assert web_approval_block_reason(cfg, read_floor_active=True) is None
    assert approval_channel_gap(cfg, read_floor_active=True) is None


def test_web_only_deliberate_open_refuses_queue_and_gap_says_why(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PROMETHEUS_API_TOKEN", raising=False)
    cfg = {
        "security": {"permission_mode": "cautious", "approval_queue": {"enabled": True}},
        "gateway": {"telegram_enabled": False},
        "web": {"enabled": True, "api_token": ""},
    }
    reason = web_approval_block_reason(cfg, read_floor_active=True)
    assert reason is not None and "deliberately open" in reason
    gap = approval_channel_gap(cfg, read_floor_active=True)
    assert gap is not None and "deliberately open" in gap.message


def test_web_only_shell_readable_token_refuses_queue_and_gap_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from prometheus.permissions import confinement as _c
    from prometheus.security import env_scrub as _scrub

    monkeypatch.setattr(_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    # Case 1: web.api_token set inline in prometheus.yaml (string, integer, or whitespace)
    for bad_token in ("inline-secret-in-yaml", 12345678, "   "):
        cfg_inline = {
            "security": {"permission_mode": "cautious", "approval_queue": {"enabled": True}},
            "gateway": {"telegram_enabled": False},
            "web": {"enabled": True, "api_token": bad_token},
        }
        assert web_approval_block_reason(cfg_inline, read_floor_active=True) is not None
        assert approval_channel_gap(cfg_inline, read_floor_active=True) is not None

    # Case 2: PROMETHEUS_ENV_FILE moved outside ~/.config/*/*env — blocked BOTH pre-mint (empty) and post-mint
    moved_empty = tmp_path / "outside-empty-env"
    monkeypatch.setenv("PROMETHEUS_ENV_FILE", str(moved_empty))
    cfg_moved = _config("cautious", enabled=True, telegram=False, web=True)
    assert web_approval_block_reason(cfg_moved, read_floor_active=True) is not None
    assert approval_channel_gap(cfg_moved, read_floor_active=True) is not None

    moved_empty.write_text("PROMETHEUS_API_TOKEN=moved-token\n", encoding="utf-8")
    assert web_approval_block_reason(cfg_moved, read_floor_active=True) is not None
    assert approval_channel_gap(cfg_moved, read_floor_active=True) is not None

    # Case 3 (H1): PROMETHEUS_API_TOKEN or PROMETHEUS_API_TOKEN_FILE inherited from launch env
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PROMETHEUS_ENV_FILE", raising=False)
    env_file = tmp_path / ".config" / "prometheus" / "env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("PROMETHEUS_API_TOKEN=tok\n", encoding="utf-8")
    for launch_var in ("PROMETHEUS_API_TOKEN", "PROMETHEUS_API_TOKEN_FILE"):
        monkeypatch.setattr(_scrub, "_LAUNCH_ENV_SECRET_NAMES", (launch_var,))
        reason_launch = web_approval_block_reason(cfg_moved, read_floor_active=True)
        assert reason_launch is not None and "launch environment" in reason_launch
        assert approval_channel_gap(cfg_moved, read_floor_active=True) is not None
    monkeypatch.setattr(_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())

    # Case 4: bash read floor NOT active -> shell can read even the canonical env file
    reason_no_floor = web_approval_block_reason(cfg_moved, read_floor_active=False)
    assert reason_no_floor is not None and "bash read floor" in reason_no_floor
    assert approval_channel_gap(cfg_moved, read_floor_active=False) is not None

    # Case 5 (H2): stale / incomplete Linux AppArmor profile (STATE_ACTIVE with STALE PROFILE or outside profile)
    for stale_detail in (
        "profile prometheus-bash; STALE PROFILE: ~/.config can be renamed out from under the env rule (#766)",
        "profile prometheus-bash; renaming ~/.config refused; devices.db is outside the profile's rules",
    ):
        monkeypatch.setattr(
            _c,
            "floor_report",
            lambda **kw: {"bash_read_floor": {"state": _c.STATE_ACTIVE, "detail": stale_detail}},
        )
        reason_stale = web_approval_block_reason(cfg_moved)
        assert reason_stale is not None and "complete active bash read floor" in reason_stale
        assert approval_channel_gap(cfg_moved) is not None


def test_telegram_setups_unchanged_even_with_open_or_inline_web_token():
    cfg = {
        "security": {"permission_mode": "cautious", "approval_queue": {"enabled": True}},
        "gateway": {"telegram_enabled": True},
        "web": {"enabled": True, "api_token": ""},
    }
    assert approval_channel_gap(cfg, read_floor_active=False) is None


def test_the_queue_enabled_without_telegram_or_web_is_a_gap_that_says_why():
    gap = approval_channel_gap(_config("cautious", enabled=True, telegram=False, web=False))
    assert gap is not None
    assert "web.enabled" in gap.message
    assert "telegram_enabled" in gap.message


# ── what the daemon knows at boot ────────────────────────────────────────────

def test_a_queue_that_was_built_is_no_gap_whatever_the_config_says():
    assert approval_channel_gap(_config("cautious"), queue_built=True) is None


def test_telegram_configured_but_the_queue_not_built_says_the_gateway_did_not_start():
    gap = approval_channel_gap(_config("cautious", enabled=True, telegram=True), queue_built=False)
    assert gap is not None and "Telegram gateway did not start" in gap.message


def test_web_configured_but_the_queue_not_built_says_the_web_control_plane_did_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PROMETHEUS_ENV_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_API_TOKEN_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_API_TOKEN", raising=False)
    env_file = tmp_path / ".config" / "prometheus" / "env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("PROMETHEUS_API_TOKEN=safe-floored-token\n", encoding="utf-8")

    gap = approval_channel_gap(
        _config("cautious", enabled=True, web=True), queue_built=False, read_floor_active=True
    )
    assert gap is not None and "web control plane did not start" in gap.message


def test_both_configured_but_the_queue_not_built_names_both():
    gap = approval_channel_gap(_config("cautious", enabled=True, telegram=True, web=True), queue_built=False)
    assert gap is not None and "neither the web control plane nor the Telegram gateway started" in gap.message


def test_the_daemon_reports_the_gap_and_fails_closed_when_web_refused():
    # The wiring: startup warning reads the same function the doctor row does,
    # web_approval_block_reason runs off the event loop via asyncio.to_thread,
    # and _web_refused / async web_task exit tear down + withdraw pending approvals fail-closed.
    import prometheus.daemon as daemon

    source = inspect.getsource(daemon)
    assert "approval_channel_gap(" in source
    assert "queue_built=" in source
    assert "security_gate._approval_queue = None" in source
    assert "asyncio.to_thread(web_approval_block_reason" in source
    assert "web_task.add_done_callback" in source
    assert "withdraw_pending_for_shutdown" in source


# ── oara doctor ──────────────────────────────────────────────────────────────

def test_doctor_warns_with_the_fix_on_the_shipped_default():
    row = check_approval_channel(_config("cautious"))
    assert row.status == "warning"
    assert "Permission denied" in row.message
    assert row.fix and "approval_queue.enabled: true" in row.fix


def test_doctor_is_ok_when_something_can_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from prometheus.permissions import approval_channel as _ac
    from prometheus.security import env_scrub as _scrub

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PROMETHEUS_ENV_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_API_TOKEN_FILE", raising=False)
    monkeypatch.delenv("PROMETHEUS_API_TOKEN", raising=False)
    monkeypatch.setattr(_scrub, "_LAUNCH_ENV_SECRET_NAMES", ())
    env_file = tmp_path / ".config" / "prometheus" / "env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("PROMETHEUS_API_TOKEN=safe-floored-token\n", encoding="utf-8")
    monkeypatch.setattr(_ac, "_read_floor_complete", lambda _cfg: (True, "active"))

    assert check_approval_channel(_config("cautious", enabled=True, telegram=True)).status == "ok"
    assert check_approval_channel(_config("cautious", enabled=True, web=True)).status == "ok"
    assert check_approval_channel(_config("autonomous")).status == "ok"


def test_doctor_lists_the_row():
    import prometheus.cli.doctor as doctor

    assert "check_approval_channel(config)" in inspect.getsource(doctor)


# ── Telegram-free ApprovalQueue end-to-end & fail-closed invariants ──────────

def test_telegram_free_approval_queue_still_requires_security_gate():
    with pytest.raises(ValueError, match="SecurityGate"):
        ApprovalQueue(security_gate=None, telegram_adapter=None)


@pytest.mark.asyncio
async def test_telegram_free_queue_emits_signal_and_resolves_via_approve_and_deny(tmp_path: Path):
    from prometheus.permissions.approver import in_process

    gate = SecurityGate(mode="cautious")
    queue = ApprovalQueue(security_gate=gate, telegram_adapter=None, timeout_seconds=5)
    gate._approval_queue = queue
    bus = SignalBus()
    seen: list[str] = []

    async def _on_sig(sig):
        seen.append(sig.kind)

    bus.subscribe("*", _on_sig)
    queue.signal_bus = bus

    who = in_process("beacon-operator")
    task = asyncio.create_task(queue.request_approval("bash", "echo ok", grant_command="echo ok"))
    await asyncio.sleep(0.02)
    assert len(queue.pending) == 1
    req_id = next(iter(queue.pending))
    assert "approval_pending" in seen

    ok = await queue.approve(req_id, by=who)
    assert ok is True
    result = await task
    assert result == ApprovalResult.APPROVED
    await asyncio.sleep(0.02)
    assert "approval_resolved" in seen

    # Deny path
    task2 = asyncio.create_task(queue.request_approval("bash", "rm -rf /tmp/x", grant_command="rm -rf /tmp/x"))
    await asyncio.sleep(0.02)
    req_id2 = next(iter(queue.pending))
    ok2 = await queue.deny(req_id2, by=who)
    assert ok2 is True
    assert await task2 == ApprovalResult.DENIED


@pytest.mark.asyncio
async def test_telegram_free_queue_times_out_fail_closed(tmp_path: Path):
    gate = SecurityGate(mode="cautious")
    queue = ApprovalQueue(security_gate=gate, telegram_adapter=None, timeout_seconds=0.05)
    gate._approval_queue = queue

    res = await queue.request_approval("bash", "curl https://example.com", grant_command="curl https://example.com")
    assert res == ApprovalResult.TIMEOUT
    assert not queue.pending


def test_telegram_free_queue_rest_operator_approves_and_scoped_device_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path))
    gate = SecurityGate(mode="cautious")
    queue = ApprovalQueue(security_gate=gate, telegram_adapter=None, timeout_seconds=30)
    gate._approval_queue = queue

    store = DeviceStore(tmp_path / "devices.db")
    scoped_token = store.mint(name="scoped-phone", platform="ios")["token"]
    app = create_app(
        {"web": {"enabled": True, "api_token": "op-secret-tok"}},
        approval_queue=queue,
        device_store=store,
    )
    client = TestClient(app)

    # Seed one pending operator-session request directly on the queue
    from prometheus.permissions.approval_queue import PendingAction
    action = PendingAction(
        request_id="deadbeef",
        tool_name="bash",
        description="echo hi",
        session_id="desktop:owner-sess",
    )
    queue._register(action)

    # Scoped device cannot approve another session's request
    r_scoped = client.post(
        "/api/approvals/deadbeef/approve",
        headers={"Authorization": f"Bearer {scoped_token}"},
        json={},
    )
    assert r_scoped.status_code in (403, 404)
    assert "deadbeef" in queue.pending

    # Operator can inspect and approve via REST without Telegram
    r_list = client.get("/api/approvals", headers={"Authorization": "Bearer op-secret-tok"})
    assert r_list.status_code == 200
    items = r_list.json()
    assert isinstance(items, list)
    assert any(p["request_id"] == "deadbeef" for p in items)

    r_ok = client.post(
        "/api/approvals/deadbeef/approve",
        headers={"Authorization": "Bearer op-secret-tok"},
        json={},
    )
    assert r_ok.status_code == 200
    assert action._event.is_set()
    assert action._result == ApprovalResult.APPROVED
