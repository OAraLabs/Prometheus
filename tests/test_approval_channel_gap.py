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
from prometheus.permissions.approval_channel import approval_channel_gap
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


def test_a_queue_with_web_enabled_without_telegram_is_no_gap():
    assert approval_channel_gap(_config("cautious", enabled=True, telegram=False, web=True)) is None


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


def test_web_configured_but_the_queue_not_built_says_the_web_control_plane_did_not_start():
    gap = approval_channel_gap(_config("cautious", enabled=True, web=True), queue_built=False)
    assert gap is not None and "web control plane did not start" in gap.message


def test_both_configured_but_the_queue_not_built_names_both():
    gap = approval_channel_gap(_config("cautious", enabled=True, telegram=True, web=True), queue_built=False)
    assert gap is not None and "neither the web control plane nor the Telegram gateway started" in gap.message


def test_the_daemon_reports_the_gap_and_fails_closed_when_web_refused():
    # The wiring: startup warning reads the same function the doctor row does,
    # and _web_refused tears down an unanswerable web-only queue fail-closed.
    import prometheus.daemon as daemon

    source = inspect.getsource(daemon)
    assert "approval_channel_gap(" in source
    assert "queue_built=" in source
    assert "security_gate._approval_queue = None" in source


# ── oara doctor ──────────────────────────────────────────────────────────────

def test_doctor_warns_with_the_fix_on_the_shipped_default():
    row = check_approval_channel(_config("cautious"))
    assert row.status == "warning"
    assert "Permission denied" in row.message
    assert row.fix and "approval_queue.enabled: true" in row.fix


def test_doctor_is_ok_when_something_can_answer():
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
