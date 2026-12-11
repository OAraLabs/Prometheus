"""Deterministic headless Dogfood Audit Harness tests (Scenarios 1–8).

Runs a fully isolated disposable Prometheus instance in a short scratch temp dir
against the scripted local stub provider and ``tests/acp_fixtures/fake_agent.py``.
Zero third-party network calls, zero spend, and verified read-only isolation from
real ``~/.prometheus`` and real Beacon profiles.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("websockets")

_DOGFOOD_DIR = Path(__file__).resolve().parents[2] / "scripts" / "dogfood"
if str(_DOGFOOD_DIR) not in sys.path:
    sys.path.insert(0, str(_DOGFOOD_DIR))


def _dogfood_scratch_parent(fallback: Path) -> Path:
    """Choose a short scratch parent NOT under ``/tmp`` so Linux ``bwrap``
    (which mounts ``--tmpfs /tmp`` writable) enforces the read-only floor over
    ``HOME`` and avoids 160-char approval-argument truncation."""
    candidates: list[Path] = []
    runner_tmp = os.environ.get("RUNNER_TEMP", "").strip()
    if runner_tmp:
        candidates.append(Path(runner_tmp) / "prom-df")
    candidates.append(Path.home() / ".cache" / "prom-df")
    candidates.append(fallback)
    for cand in candidates:
        try:
            resolved = cand.expanduser().resolve()
            if sys.platform.startswith("linux") and str(resolved).startswith(("/tmp/", "/var/tmp/")):
                continue
            resolved.mkdir(parents=True, exist_ok=True)
            if os.access(resolved, os.W_OK | os.X_OK):
                return resolved
        except OSError:
            continue
    return fallback


def _outside_agent_floor_available() -> bool:
    from prometheus.permissions.confinement import outside_agent_preflight

    ok, _detail = outside_agent_preflight(force=True)
    return ok


def test_dogfood_isolation_guards(tmp_path: Path) -> None:
    from isolation import (
        _real_home,
        assert_safe_scratch_root,
        build_isolated_env,
        free_loopback_port,
        redact_home,
        snapshot_real_prometheus,
    )

    real_home = _real_home()
    for bad in (
        real_home,
        real_home / ".prometheus",
        real_home / ".prometheus" / "nested",
        real_home / "Library" / "Application Support" / "beacon-desktop",
        real_home / ".config" / "beacon-desktop",
    ):
        with pytest.raises(ValueError, match="refusing unsafe dogfood root"):
            assert_safe_scratch_root(bad)

    scratch = tmp_path / "dogfood-iso"
    env = build_isolated_env(scratch)
    assert env["HOME"] == str(scratch.resolve())
    assert env["PROMETHEUS_CONFIG_DIR"] == str((scratch / ".prometheus").resolve())
    assert env["PROMETHEUS_DATA_DIR"] == str((scratch / ".prometheus" / "data").resolve())
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    for k in env:
        assert not k.startswith("OPENAI_")
        assert not k.startswith("ANTHROPIC_")
        assert "TOKEN" not in k.upper()

    assert redact_home(f"{real_home}/secret/file") == "~/secret/file"

    p1 = free_loopback_port()
    p2 = free_loopback_port(avoid={p1})
    assert p1 != p2 and p1 not in {8005, 8006, 8010, 8011}
    snap = snapshot_real_prometheus()
    assert isinstance(snap.exists, bool)


def test_dogfood_deterministic_scenarios_e2e(tmp_path: Path) -> None:
    """End-to-end deterministic scenarios against a real disposable daemon.

    Scenarios 3, 6, and 8 exercise confined outside agents / pillar launcher
    (macOS Seatbelt or Linux ``bwrap``), so they run whenever
    ``outside_agent_preflight()`` is active on the runner; Scenarios 1, 2, 5, 7
    always run on every platform and CI leg.
    """
    from run_dogfood import run_audit

    has_floor = _outside_agent_floor_available()
    selected = {1, 2, 3, 5, 6, 7, 8} if has_floor else {1, 2, 5, 7}

    parent = _dogfood_scratch_parent(tmp_path)
    with tempfile.TemporaryDirectory(prefix="e2e-", dir=str(parent)) as td:
        results, report_path, sec_count = run_audit(
            root=Path(td),
            beacon_dir=None,
            selected_scenarios=selected,
            keep_run_dir=False,
        )
        assert report_path.is_file()
        assert sec_count == 0, f"unexpected security findings count={sec_count} (see private findings file)"
        failed = [r for r in results if r.status != "PASS"]
        assert not failed, (
            "Dogfood scenarios failed:\n"
            + "\n".join(f"  S{r.number} {r.name}: {r.status} — {r.bugs or r.evidence}" for r in failed)
        )
        assert len(results) == len(selected)


def test_dogfood_report_header_commit_and_run_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Report header records the tested commit SHA and workflow run ID."""
    from run_dogfood import _tested_commit_sha, _workflow_run_id, _write_report

    sha = _tested_commit_sha()
    assert sha and sha != "unknown"

    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)
    assert _workflow_run_id() == "n/a (local)"

    monkeypatch.setenv("GITHUB_RUN_ID", "48470838375")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    assert _workflow_run_id() == "48470838375"

    report_path = tmp_path / "report.md"
    _write_report(
        report_path,
        date_str="2026-12-10",
        run_root=tmp_path / "run",
        screenshots_dir=tmp_path / "shots",
        results=[],
        host_untouched=True,
        beacon_enabled=False,
    )
    txt = report_path.read_text(encoding="utf-8")
    assert f"- **Commit:** `{sha}`" in txt
    assert "- **Workflow run ID:** `48470838375`" in txt


def test_dogfood_isolation_diff_recorded_privately(tmp_path: Path) -> None:
    """Changed real host paths are logged in findings-private.md (metadata only) and never in the public report."""
    from isolation import HostSnapshot, diff_host_snapshots
    from run_dogfood import _write_private_findings, _write_report

    before = HostSnapshot(
        exists=True,
        entries=(
            ("prom/data/devices.db", 57344, 1_765_400_000_000_000_000),
            ("prom/data/old.tmp", 12, 1_765_400_000_000_000_000),
            ("beacon-mac/Preferences", 468, 1_765_400_000_000_000_000),
        ),
    )
    assert diff_host_snapshots(before, before) == []

    after = HostSnapshot(
        exists=True,
        entries=(
            ("prom/data/devices.db", 57344, 1_765_400_060_000_000_000),
            ("prom/data/new.wal", 1024, 1_765_400_060_000_000_000),
            ("beacon-mac/Preferences", 468, 1_765_400_000_000_000_000),
        ),
    )
    changes = diff_host_snapshots(before, after)
    assert len(changes) == 3
    assert any(c.startswith("prom/data/devices.db: size 57344->57344, mtime ") for c in changes)
    assert any(c.startswith("prom/data/new.wal: added (size=1024, mtime=") for c in changes)
    assert any(c.startswith("prom/data/old.tmp: removed (was size=12, mtime=") for c in changes)
    assert not any("Preferences" in c for c in changes)

    capped = diff_host_snapshots(before, after, max_items=2)
    assert len(capped) == 3
    assert capped[-1] == "... (+1 more changed path(s))"

    findings_path = tmp_path / "findings-private.md"
    count = _write_private_findings(
        findings_path,
        date_str="2026-12-10",
        results=[],
        host_untouched=False,
        host_changes=changes,
    )
    assert count == 1
    assert (findings_path.stat().st_mode & 0o777) == 0o600
    priv = findings_path.read_text(encoding="utf-8")
    assert "prom/data/devices.db" in priv
    assert "prom/data/new.wal" in priv
    assert "prom/data/old.tmp" in priv

    report_path = tmp_path / "report.md"
    _write_report(
        report_path,
        date_str="2026-12-10",
        run_root=tmp_path / "run",
        screenshots_dir=tmp_path / "shots",
        results=[],
        host_untouched=False,
        beacon_enabled=False,
    )
    pub = report_path.read_text(encoding="utf-8")
    assert "NO — ISOLATION BREACH" in pub
    assert "devices.db" not in pub
    assert "new.wal" not in pub


def test_dogfood_scenario_4_sandbox_canaries(tmp_path: Path) -> None:
    """Exercise Scenario 4 canary probes and private findings routing without leaking details to logs."""
    if not _outside_agent_floor_available():
        pytest.skip("outside-agent confinement floor unavailable on this runner (install bwrap or run on macOS)")

    from run_dogfood import run_audit

    parent = _dogfood_scratch_parent(tmp_path)
    with tempfile.TemporaryDirectory(prefix="s4-", dir=str(parent)) as td:
        root = Path(td)
        results, report_path, sec_count = run_audit(
            root=root,
            beacon_dir=None,
            selected_scenarios={4},
            keep_run_dir=False,
        )
        assert report_path.is_file()
        assert len(results) == 1
        r = results[0]
        assert r.number == 4
        # Never allow unhandled crashes to masquerade as a pass
        assert not r.bugs, f"Scenario 4 hit harness/runtime bugs: {r.bugs}"
        assert len(r.steps) >= 2, f"Scenario 4 did not run both ACP and bot-shell canary suites: {r.steps}"
        report_txt = report_path.read_text(encoding="utf-8")
        assert "- **Commit:** `" in report_txt
        assert "- **Workflow run ID:** `" in report_txt
        assert "CANARY_" not in report_txt
        joined_ev = "\n".join(r.evidence)
        assert "ACP canary read_git_config_creds: os_denied=True" in joined_ev
        assert "ACP canary env_git_config: os_denied=True" in joined_ev
        assert "all 9 read/git/env canaries blocked (leaked=0), git_ok=True, outside_write=False" in joined_ev
        assert sec_count == 0, f"Scenario 4 reported {sec_count} security finding(s) (see private findings file)"
        assert r.status == "PASS", f"Scenario 4 failed: {r.evidence}"
