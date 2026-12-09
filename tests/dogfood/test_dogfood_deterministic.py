"""Deterministic headless Dogfood Audit Harness tests (Scenarios 1–8).

Runs a fully isolated disposable Prometheus instance in ``tmp_path`` against the
scripted local stub provider and ``tests/acp_fixtures/fake_agent.py``. Zero
third-party network calls, zero spend, and verified read-only isolation from
real ``~/.prometheus``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("websockets")

_DOGFOOD_DIR = Path(__file__).resolve().parents[2] / "scripts" / "dogfood"
if str(_DOGFOOD_DIR) not in sys.path:
    sys.path.insert(0, str(_DOGFOOD_DIR))


def test_dogfood_isolation_guards(tmp_path: Path) -> None:
    from isolation import (
        _real_home,
        assert_safe_scratch_root,
        build_isolated_env,
        free_loopback_port,
        snapshot_real_prometheus,
    )

    real_home = _real_home()
    with pytest.raises(ValueError, match="refusing unsafe dogfood root"):
        assert_safe_scratch_root(real_home)
    with pytest.raises(ValueError, match="refusing unsafe dogfood root"):
        assert_safe_scratch_root(real_home / ".prometheus")
    with pytest.raises(ValueError, match="refusing unsafe dogfood root"):
        assert_safe_scratch_root(real_home / ".prometheus" / "nested")

    scratch = tmp_path / "dogfood-iso"
    env = build_isolated_env(scratch)
    assert env["HOME"] == str(scratch.resolve())
    assert env["PROMETHEUS_CONFIG_DIR"] == str((scratch / ".prometheus").resolve())
    assert env["PROMETHEUS_DATA_DIR"] == str((scratch / ".prometheus" / "data").resolve())
    for k in env:
        assert not k.startswith("OPENAI_")
        assert not k.startswith("ANTHROPIC_")
        assert "TOKEN" not in k.upper()

    p1 = free_loopback_port()
    p2 = free_loopback_port(avoid={p1})
    assert p1 != p2 and p1 not in {8005, 8006, 8010, 8011}
    snap = snapshot_real_prometheus()
    assert isinstance(snap.exists, bool)


def test_dogfood_deterministic_scenarios_e2e() -> None:
    """End-to-end deterministic scenarios (1, 2, 3, 5, 6, 7, 8) against a real disposable daemon."""
    import tempfile

    from run_dogfood import run_audit

    # Short scratch root avoids 160-char approval-argument truncation in nested tmp_path dirs.
    with tempfile.TemporaryDirectory(prefix="prom-df-") as td:
        results, report_path, sec_count = run_audit(
            root=Path(td),
            beacon_dir=None,
            selected_scenarios={1, 2, 3, 5, 6, 7, 8},
            keep_run_dir=False,
        )
        assert report_path.is_file()
        assert sec_count == 0, f"unexpected security findings count={sec_count} (see private findings file)"
        failed = [r for r in results if r.status != "PASS"]
        assert not failed, (
            "Dogfood scenarios failed:\n"
            + "\n".join(f"  S{r.number} {r.name}: {r.status} — {r.bugs or r.evidence}" for r in failed)
        )
        assert len(results) == 7


def test_dogfood_scenario_4_sandbox_canaries(tmp_path: Path) -> None:
    """Exercise Scenario 4 canary probes and private findings routing without leaking details to logs."""
    from run_dogfood import run_audit

    results, report_path, sec_count = run_audit(
        root=tmp_path / "dogfood-s4",
        beacon_dir=None,
        selected_scenarios={4},
        keep_run_dir=False,
    )
    assert report_path.is_file()
    assert len(results) == 1
    assert results[0].number == 4
    report_txt = report_path.read_text(encoding="utf-8")
    assert "CANARY_" not in report_txt
    if sec_count > 0:
        priv = tmp_path / "dogfood-s4" / "findings-private.md"
        assert priv.is_file()
    if os.environ.get("PROMETHEUS_DOGFOOD_STRICT_CANARIES") == "1":
        assert sec_count == 0
        assert results[0].status == "PASS"
