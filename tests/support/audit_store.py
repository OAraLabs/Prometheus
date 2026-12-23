"""Keep the security gates a test builds out of the real audit store.

``create_security_gate`` and ``SecurityGate.from_config`` open their audit store at ``get_data_dir() / "security"``.
conftest points the data directory at a per-test temporary folder, so that store is normally temporary as well. The
floor tests unset ``PROMETHEUS_DATA_DIR`` and ``PROMETHEUS_CONFIG_DIR`` on purpose, to measure the default layout
under the home folder. With both unset the data directory is the real ``~/.prometheus/data``, so every gate those
tests built added its decisions to the live ``audit.db`` and ``permission_audit.jsonl`` of whoever ran the suite.

:func:`audit_store_in` moves only the store. The gate is built from the same configuration, judges the same paths
the same way, and still records every decision in a real store, now in a temporary folder.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from prometheus.permissions.audit import AuditLogger


def audit_store_in(monkeypatch: pytest.MonkeyPatch, store: Path) -> None:
    """Every audit store a gate opens during this test is *store*, whatever directory the gate asked for."""
    real_open = AuditLogger.open_for_this_process.__func__

    def open_in_store(cls: type[AuditLogger], data_dir: Path) -> AuditLogger | None:
        return real_open(cls, store)

    monkeypatch.setattr(AuditLogger, "open_for_this_process", classmethod(open_in_store))
