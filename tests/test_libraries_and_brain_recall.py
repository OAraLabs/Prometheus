"""Tests for multi-library Reference Libraries (`libraries:`) and fail-open `brain` Extension passive recall.

Uses 100% synthetic temporary fixtures and a real local HTTP server for the
extension endpoint (no mocked network calls, no personal paths or data).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from prometheus.config.paths import (
    ReferenceLibrary,
    get_libraries,
    resolve_libraries,
    set_libraries,
    set_vault_root,
)
from prometheus.memory.recall import (
    BrainExtensionRecallClient,
    MemoryRecall,
    RecallConfig,
    resolve_brain_extension,
)
from prometheus.memory.store import MemoryStore
from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin.vault import (
    VaultReadInput,
    VaultReadTool,
    VaultSearchInput,
    VaultSearchTool,
    set_brain_extension,
)


@pytest.fixture(autouse=True)
def _reset_library_globals():
    yield
    set_libraries(None)
    set_vault_root(None)
    set_brain_extension(None)


def _make_library(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def test_resolve_libraries_validation_and_backwards_compat(tmp_path: Path) -> None:
    lib_a = tmp_path / "lib-a"
    lib_b = tmp_path / "lib-b"

    # Multi-library config resolves in order and skips enabled: false
    libs = resolve_libraries({
        "libraries": [
            {"name": "alpha", "path": str(lib_a), "description": "Primary docs"},
            {"name": "disabled-lib", "path": str(tmp_path / "x"), "enabled": False},
            {"name": "beta", "path": str(lib_b), "description": "Secondary playbook"},
        ]
    })
    assert [l.name for l in libs] == ["alpha", "beta"]
    assert libs[0].path == lib_a
    assert libs[1].description == "Secondary playbook"

    # Backwards-compatible fallback to vault.root when libraries: is absent
    fallback = resolve_libraries({"vault": {"root": str(lib_a)}})
    assert len(fallback) == 1
    assert fallback[0].name == "default"
    assert fallback[0].path == lib_a

    # Invalid or duplicate names rejected loudly
    with pytest.raises(ValueError, match="Invalid reference library name"):
        resolve_libraries({"libraries": [{"name": "Bad Name!", "path": str(lib_a)}]})
    with pytest.raises(ValueError, match="Duplicate reference library name"):
        resolve_libraries({
            "libraries": [
                {"name": "alpha", "path": str(lib_a)},
                {"name": "alpha", "path": str(lib_b)},
            ]
        })


def test_multi_library_search_read_scoping_and_confinement(tmp_path: Path) -> None:
    lib_eng = _make_library(
        tmp_path / "eng",
        {
            "wiki/index.md": "# Engineering\n- [Runtime](sources/Runtime.md) — local agent runtime\n",
            "wiki/sources/Runtime.md": "# Runtime\nUses deterministic state machine and local storage.\n",
        },
    )
    lib_ops = _make_library(
        tmp_path / "ops",
        {
            "wiki/index.md": "# Operations\n- [Playbook](sources/Playbook.md) — team escalation playbook\n",
            "wiki/sources/Playbook.md": "# Playbook\nNever auto-send external notifications without approval.\n",
        },
    )

    set_libraries([
        ReferenceLibrary(name="eng", path=lib_eng, description="Engineering"),
        ReferenceLibrary(name="ops", path=lib_ops, description="Operations"),
    ])
    assert [l.name for l in get_libraries()] == ["eng", "ops"]

    ctx = ToolExecutionContext(cwd=tmp_path)
    search = VaultSearchTool()
    reader = VaultReadTool()

    # Cross-library search finds ops result tagged [library:ops]
    res_all = asyncio.run(search.execute(VaultSearchInput(query="external notifications approval"), ctx))
    assert not res_all.is_error
    assert "[library:ops]" in res_all.output
    assert "Playbook" in res_all.output

    # Scoped search restricted to eng library does NOT return ops pages
    res_eng = asyncio.run(search.execute(VaultSearchInput(query="external notifications approval", library="eng"), ctx))
    assert not res_eng.is_error
    assert "No matches" in res_eng.output

    # Unknown library fails loud and names attached libraries
    res_unknown = asyncio.run(search.execute(VaultSearchInput(query="runtime", library="nonexistent"), ctx))
    assert res_unknown.is_error
    assert "eng" in res_unknown.output and "ops" in res_unknown.output

    # Reading from named library works and refuses cross-library traversal
    read_ok = asyncio.run(reader.execute(VaultReadInput(path="wiki/sources/Playbook.md", library="ops"), ctx))
    assert not read_ok.is_error
    assert "Never auto-send external notifications" in read_ok.output

    read_escape = asyncio.run(
        reader.execute(VaultReadInput(path="../eng/wiki/sources/Runtime.md", library="ops"), ctx)
    )
    assert read_escape.is_error
    assert "Refused" in read_escape.output


def _start_mock_brain_server(expected_token: str, *, mode: str = "ok") -> tuple[HTTPServer, str, list[dict]]:
    seen_requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            auth = self.headers.get("Authorization") or ""
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_requests.append({"path": self.path, "auth": auth, "body": body})

            if expected_token and auth != f"Bearer {expected_token}":
                self.send_response(401)
                self.end_headers()
                return
            if mode == "slow":
                time.sleep(0.5)
            if mode == "error":
                self.send_response(500)
                self.end_headers()
                return
            if self.path == "/v1/search":
                payload = json.dumps({
                    "hits": [
                        {
                            "library": "eng",
                            "rel_path": "wiki/sources/Runtime.md",
                            "title": "Runtime",
                            "breadcrumb": "Runtime > Architecture",
                            "byte_offset": 120,
                            "score": 1.42,
                            "snippet": "Deterministic local state machine.",
                        }
                    ],
                    "neighbors": [
                        {
                            "library": "eng",
                            "rel_path": "wiki/sources/Storage.md",
                            "title": "Storage",
                            "summary": "SQLite WAL persistence layer.",
                        }
                    ],
                }).encode("utf-8")
            elif mode == "silent":
                payload = json.dumps({"triggered": False, "rendered": ""}).encode("utf-8")
            else:
                payload = json.dumps({
                    "triggered": True,
                    "rendered": "[Memory & Reference Library Recall]\n- [library:eng] Runtime > Overview: Local deterministic engine.",
                }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", seen_requests


def test_brain_extension_passive_recall_merge_auth_and_fail_open(tmp_path: Path, monkeypatch) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    store.persist_memory(
        "concept",
        "Deployments",
        "Deployment freezes run every Friday afternoon.",
        1.0,
        source_event_ids=["test-evt"],
        manual=True,
    )

    # 1. Happy path: bearer token sent, extension recall merges cleanly with core /note fact
    monkeypatch.setenv("TEST_BRAIN_EXT_TOKEN", "tok-synthetic-0001")
    srv, url, seen = _start_mock_brain_server("tok-synthetic-0001", mode="ok")
    try:
        cfg = {
            "extensions": {
                "brain": {
                    "url": url,
                    "kind": "brain",
                    "token_env": "TEST_BRAIN_EXT_TOKEN",
                    "timeout_s": 1.0,
                }
            },
            "memory": {"recall": {"enabled": True, "brain_timeout_s": 0.5, "brain_max_chars": 1200}},
        }
        recall_cfg = RecallConfig.from_config(cfg)
        ext = resolve_brain_extension(cfg, recall_cfg)
        assert isinstance(ext, BrainExtensionRecallClient)

        mr = MemoryRecall(store=store, config=recall_cfg, brain_extension=ext)
        block = mr.recall("tell me about Deployments and Runtime")
        assert "Deployment freezes run every Friday afternoon." in block
        assert "[library:eng] Runtime > Overview" in block
        assert len(seen) == 1
        assert seen[0]["path"] == "/v1/recall"
        assert seen[0]["auth"] == "Bearer tok-synthetic-0001"
    finally:
        srv.shutdown()

    # 2. Silence gate respected (triggered: false -> returns "" when core also has no match)
    srv_sil, url_sil, _ = _start_mock_brain_server("tok-synthetic-0001", mode="silent")
    try:
        cfg_sil = {"extensions": {"brain": {"url": url_sil, "kind": "brain", "token_env": "TEST_BRAIN_EXT_TOKEN"}}}
        ext_sil = resolve_brain_extension(cfg_sil)
        mr_sil = MemoryRecall(store=store, brain_extension=ext_sil)
        assert mr_sil.recall("completely unrelated banana query") == ""
    finally:
        srv_sil.shutdown()

    # 3. Fail-open on HTTP 500 and timeout: core memory.db recall still succeeds without raising
    srv_err, url_err, _ = _start_mock_brain_server("tok-synthetic-0001", mode="error")
    try:
        cfg_err = {"extensions": {"brain": {"url": url_err, "kind": "brain", "token_env": "TEST_BRAIN_EXT_TOKEN"}}}
        mr_err = MemoryRecall(store=store, brain_extension=resolve_brain_extension(cfg_err))
        out = mr_err.recall("when are Deployment freezes?")
        assert "Deployment freezes run every Friday afternoon." in out
    finally:
        srv_err.shutdown()

    srv_slow, url_slow, _ = _start_mock_brain_server("tok-synthetic-0001", mode="slow")
    try:
        cfg_slow = {
            "extensions": {"brain": {"url": url_slow, "kind": "brain", "token_env": "TEST_BRAIN_EXT_TOKEN"}},
            "memory": {"recall": {"brain_timeout_s": 0.08}},
        }
        rc_slow = RecallConfig.from_config(cfg_slow)
        mr_slow = MemoryRecall(store=store, config=rc_slow, brain_extension=resolve_brain_extension(cfg_slow, rc_slow))
        out_slow = mr_slow.recall("when are Deployment freezes?")
        assert "Deployment freezes run every Friday afternoon." in out_slow
    finally:
        srv_slow.shutdown()


def test_vault_search_delegates_to_brain_extension_and_fails_open(tmp_path: Path, monkeypatch) -> None:
    lib_eng = _make_library(
        tmp_path / "eng",
        {
            "wiki/index.md": "# Engineering\n- [Runtime](sources/Runtime.md) — local runtime\n",
            "wiki/sources/Runtime.md": "# Runtime\nFallback keyword match content.\n",
        },
    )
    set_libraries([ReferenceLibrary(name="eng", path=lib_eng)])
    monkeypatch.setenv("TEST_BRAIN_SEARCH_TOKEN", "tok-search-0001")

    # 1. Extension online -> vault_search returns hybrid graph hits + PPR neighbors
    srv, url, seen = _start_mock_brain_server("tok-search-0001", mode="ok")
    try:
        cfg = {"extensions": {"brain": {"url": url, "kind": "brain", "token_env": "TEST_BRAIN_SEARCH_TOKEN"}}}
        set_brain_extension(resolve_brain_extension(cfg))
        st = VaultSearchTool()
        res = asyncio.run(st.execute(VaultSearchInput(query="state machine", library="eng"), ToolExecutionContext(cwd=tmp_path)))
        assert not res.is_error
        assert "Brain graph search" in res.output
        assert "[library:eng] Runtime > Architecture" in res.output
        assert "Related graph neighbors (PPR):" in res.output
        assert "[[Storage]]" in res.output
        assert seen[-1]["path"] == "/v1/search"
        assert seen[-1]["auth"] == "Bearer tok-search-0001"
    finally:
        srv.shutdown()

    # 2. Extension offline/error -> vault_search fails open cleanly to built-in keyword search
    srv_err, url_err, _ = _start_mock_brain_server("tok-search-0001", mode="error")
    try:
        cfg_err = {"extensions": {"brain": {"url": url_err, "kind": "brain", "token_env": "TEST_BRAIN_SEARCH_TOKEN"}}}
        set_brain_extension(resolve_brain_extension(cfg_err))
        st = VaultSearchTool()
        res_fb = asyncio.run(st.execute(VaultSearchInput(query="Fallback keyword match", library="eng"), ToolExecutionContext(cwd=tmp_path)))
        assert not res_fb.is_error
        assert "[library:eng] Runtime" in res_fb.output
    finally:
        srv_err.shutdown()
