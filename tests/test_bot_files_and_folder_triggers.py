"""Tests for Bot Workspace Files API (confinement, symlink refusal) and Local Folder File-Drop Triggers."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.bots import (  # noqa: E402
    BotFolderWatchScheduler,
    BotManifestError,
    BotRegistry,
    BotRunner,
    BotSpendLedger,
    BotTurnExecution,
    create_bot,
    detect_power_widening,
    list_bot_workspace_files,
    parse_bot_manifest,
    read_bot_workspace_file,
    serialize_manifest_yaml,
)
from prometheus.bots.folder_watch import BotWorkspacePathError  # noqa: E402
from prometheus.engine import pause as _pause  # noqa: E402
from prometheus.web.bots_routes import register_bots_routes  # noqa: E402


def _bot_payload(
    bot_id: str,
    *,
    exposure: str = "internal",
    profile: str = "minimal",
    watch_folders: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": bot_id,
        "name": f"Bot {bot_id}",
        "deployment": "light",
        "exposure": exposure,
        "memory": "isolated",
        "profile": profile,
        "enabled": True,
        "soul_text": f"You are {bot_id}.",
        "model": {"backend": "local", "plan": "local", "model": "qwen-local"},
        "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 10},
        **({"watch_folders": watch_folders} if watch_folders is not None else {}),
    }


def test_bot_workspace_files_list_read_and_symlink_confinement(tmp_path: Path) -> None:
    ws = tmp_path / "bot_ws"
    ws.mkdir()
    sub = ws / "drafts"
    sub.mkdir()
    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")

    (ws / "report.md").write_text("# Daily Report\nAll clear.\n", encoding="utf-8")
    (sub / "reply.txt").write_text("Hello world", encoding="utf-8")
    (ws / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    os.symlink(secret, ws / "evil_link.txt")
    os.symlink(tmp_path, ws / "evil_dir")

    listing = list_bot_workspace_files(ws)
    names = [e["name"] for e in listing["entries"]]
    assert "drafts" in names
    assert "report.md" in names
    assert "blob.bin" in names
    # Symlinks are never listed
    assert "evil_link.txt" not in names
    assert "evil_dir" not in names
    # Directories come first
    assert listing["entries"][0]["type"] == "dir"

    sub_list = list_bot_workspace_files(ws, "drafts")
    assert sub_list["path"] == "drafts"
    assert [e["name"] for e in sub_list["entries"]] == ["reply.txt"]

    # Read regular UTF-8 file
    preview = read_bot_workspace_file(ws, "drafts/reply.txt")
    assert preview["path"] == "drafts/reply.txt"
    assert preview["binary"] is False
    assert preview["truncated"] is False
    assert preview["content"] == "Hello world"

    # Binary detection
    bin_preview = read_bot_workspace_file(ws, "blob.bin")
    assert bin_preview["binary"] is True
    assert bin_preview["content"] == ""

    # Truncation cap + multi-byte UTF-8 boundary safety (must not misclassify as binary)
    (ws / "big.txt").write_text("A" * 500, encoding="utf-8")
    trunc = read_bot_workspace_file(ws, "big.txt", max_bytes=100)
    assert trunc["truncated"] is True
    assert len(trunc["content"]) == 100

    (ws / "utf8.txt").write_text("é" * 60, encoding="utf-8")  # 120 bytes (2 bytes per char)
    trunc_utf8 = read_bot_workspace_file(ws, "utf8.txt", max_bytes=15)  # splits a 2-byte char
    assert trunc_utf8["truncated"] is True
    assert trunc_utf8["binary"] is False
    assert trunc_utf8["content"] == "é" * 7

    # FIFO / named pipe refused immediately without blocking (O_NONBLOCK + S_ISREG)
    if hasattr(os, "mkfifo"):
        fifo_path = ws / "hang.fifo"
        os.mkfifo(fifo_path)
        with pytest.raises(BotWorkspacePathError, match="regular files"):
            read_bot_workspace_file(ws, "hang.fifo")

    # Refusals: traversal, absolute path, symlink file, intermediate symlink dir, backslash
    for bad_path in ("../host_secret.txt", "/etc/passwd", "evil_link.txt", "evil_dir/host_secret.txt", "drafts\\reply.txt"):
        with pytest.raises(BotWorkspacePathError):
            read_bot_workspace_file(ws, bad_path)
    with pytest.raises(BotWorkspacePathError):
        list_bot_workspace_files(ws, "evil_dir")


def test_bot_files_http_routes_and_owner_only_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.web.route_access import OPERATOR_ONLY

    assert ("GET", "/api/bots/{bot_id}/files") in OPERATOR_ONLY
    assert ("GET", "/api/bots/{bot_id}/files/read") in OPERATOR_ONLY

    bots_dir = tmp_path / "bots"
    manifest = create_bot(bots_dir, _bot_payload("docs-bot"))
    manifest.workspace.mkdir(parents=True, exist_ok=True)
    (manifest.workspace / "brief.md").write_text("Brief content", encoding="utf-8")

    app = FastAPI()
    monkeypatch.setattr("prometheus.config.paths.data_dir_path", lambda: tmp_path / "data")
    monkeypatch.setattr("prometheus.bots.runtime.default_spend_ledger_path", lambda: tmp_path / "data" / "bot_spend_ledger.db")
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = TestClient(app)

    res = client.get("/api/bots/docs-bot/files")
    assert res.status_code == 200
    assert [e["name"] for e in res.json()["entries"]] == ["brief.md"]

    read_res = client.get("/api/bots/docs-bot/files/read", params={"path": "brief.md"})
    assert read_res.status_code == 200
    assert read_res.json()["content"] == "Brief content"

    esc = client.get("/api/bots/docs-bot/files/read", params={"path": "../bot.yaml"})
    assert esc.status_code == 403

    missing_bot = client.get("/api/bots/no-such-bot/files")
    assert missing_bot.status_code == 404

    # Adding watch_folders via PUT /api/bots/{id} requires 409 confirmation (power widening)
    drop_dir = tmp_path / "drop_put"
    drop_dir.mkdir()
    put_res = client.put(
        "/api/bots/docs-bot",
        json={"watch_folders": [{"id": "inbox", "path": str(drop_dir), "prompt": "Check files"}]},
    )
    assert put_res.status_code == 409
    assert put_res.json()["code"] == "power_widening_requires_confirm"


def test_watch_folders_manifest_validation_and_widening(tmp_path: Path) -> None:
    drop_dir = tmp_path / "invoices"
    drop_dir.mkdir()
    ws = tmp_path / "bookkeeper" / "workspace"

    # Valid internal bot watch_folders round-trip
    m = parse_bot_manifest(
        {
            "id": "bookkeeper",
            "name": "Bookkeeper",
            "soul": "SOUL.md",
            "workspace": str(ws),
            "profile": "minimal",
            "exposure": "internal",
            "model": {"backend": "local", "plan": "local", "model": "qwen-local"},
            "watch_folders": [
                {
                    "id": "drop-pdf",
                    "path": str(drop_dir),
                    "glob": "*.pdf",
                    "prompt": "Summarize new invoices into workspace/summary.md.",
                    "cooldown_seconds": 30,
                }
            ],
        },
        bots_dir=tmp_path,
    )
    assert len(m.watch_folders) == 1
    assert m.watch_folders[0].glob == "*.pdf"
    assert m.watch_folders[0].cooldown_seconds == 30
    dumped = serialize_manifest_yaml(m)
    assert "watch_folders:" in dumped
    assert "drop-pdf" in dumped

    # Internet-facing bots CANNOT declare watch_folders
    with pytest.raises(BotManifestError, match="internet-facing bots cannot declare watch_folders"):
        parse_bot_manifest(
            {
                "id": "public-bot",
                "name": "Public",
                "soul": "SOUL.md",
                "workspace": str(tmp_path / "public-bot" / "workspace"),
                "profile": "minimal",
                "exposure": "internet-facing",
                "allowed_tools": ["read_file"],
                "model": {"backend": "local", "plan": "local", "model": "qwen-local"},
                "watch_folders": [
                    {"id": "w1", "path": str(drop_dir), "prompt": "hi"},
                ],
            },
            bots_dir=tmp_path,
        )

    # Sensitive directories, symlinks, bad globs, and bad cooldowns refused fail-closed
    from prometheus.security.path_guard import volume_folds_case

    symlink_dir = tmp_path / "sym_drop"
    os.symlink(drop_dir, symlink_dir)
    bad_entries: list[dict[str, Any]] = [
        {"id": "w1", "path": str(Path.home() / ".ssh"), "prompt": "hi"},
        {"id": "w1", "path": str(Path.home()), "prompt": "hi"},
        {"id": "w1", "path": "/System/Volumes/Data" + str(Path.home()), "prompt": "hi"},
        {"id": "w1", "path": str(symlink_dir), "prompt": "hi"},
        {"id": "w1", "path": str(drop_dir), "glob": "../secret*", "prompt": "hi"},
        {"id": "w1", "path": str(drop_dir), "glob": "sub/*.pdf", "prompt": "hi"},
        {"id": "w1", "path": str(drop_dir), "cooldown_seconds": 5, "prompt": "hi"},
        {"id": "w1", "path": str(drop_dir), "cooldown_seconds": True, "prompt": "hi"},
    ]
    if volume_folds_case(Path.home()):
        bad_entries.append({"id": "w1", "path": str(Path.home()).upper(), "prompt": "hi"})
    for bad_entry in bad_entries:
        with pytest.raises(BotManifestError):
            parse_bot_manifest(
                {
                    "id": "badwatch",
                    "name": "Bad Watch",
                    "soul": "SOUL.md",
                    "workspace": str(tmp_path / "badwatch" / "workspace"),
                    "profile": "minimal",
                    "exposure": "internal",
                    "model": {"backend": "local", "plan": "local", "model": "qwen-local"},
                    "watch_folders": [bad_entry],
                },
                bots_dir=tmp_path,
            )

    # Power-widening detects newly added watch_folders
    old_m = parse_bot_manifest(
        {
            "id": "bookkeeper",
            "name": "Bookkeeper",
            "soul": "SOUL.md",
            "workspace": str(ws),
            "profile": "minimal",
            "exposure": "internal",
            "model": {"backend": "local", "plan": "local", "model": "qwen-local"},
        },
        bots_dir=tmp_path,
    )
    assert detect_power_widening(old_m, m)


@pytest.mark.asyncio
async def test_folder_watch_scheduler_seed_settle_cooldown_and_pause(tmp_path: Path) -> None:
    prev_pause = _pause.installed()
    pause_state = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(pause_state)
    ledger = BotSpendLedger(tmp_path / "spend.db")
    try:
        drop_dir = tmp_path / "inbox_drop"
        drop_dir.mkdir()
        (drop_dir / "old.pdf").write_text("already here", encoding="utf-8")

        bots_dir = tmp_path / "bots"
        create_bot(
            bots_dir,
            _bot_payload(
                "intake",
                watch_folders=[
                    {
                        "id": "pdfs",
                        "path": str(drop_dir),
                        "glob": "*.pdf",
                        "prompt": "Process dropped PDFs.",
                        "cooldown_seconds": 60,
                    }
                ],
            ),
        )

        calls: list[tuple[str, str]] = []

        async def _exec(_m: Any, sid: str, prompt: str, _turns: int, _soul: str) -> BotTurnExecution:
            calls.append((sid, prompt))
            return BotTurnExecution(reply="processed", model="qwen-local")

        reg = BotRegistry(bots_dir)
        runner = BotRunner(registry=reg, spend_ledger=ledger, turn_executor=_exec)
        watcher = BotFolderWatchScheduler(runner, min_settle_seconds=2.0)

        t0 = time.time()
        # 1. Seed does NOT fire for pre-existing old.pdf
        assert await watcher.tick(now=t0, seed_only=True) == []
        assert await watcher.tick(now=t0 + 10.0, wait=True) == []
        assert calls == []

        # 2. Hidden, temp, non-matching, and symlink files are ignored
        (drop_dir / ".DS_Store.pdf").write_text("hidden", encoding="utf-8")
        (drop_dir / "partial.pdf.tmp").write_text("temp", encoding="utf-8")
        (drop_dir / "notes.txt").write_text("wrong glob", encoding="utf-8")
        outside = tmp_path / "outside.pdf"
        outside.write_text("secret", encoding="utf-8")
        os.symlink(outside, drop_dir / "linked.pdf")
        assert await watcher.tick(now=t0 + 20.0, wait=True) == []
        assert calls == []

        # 3. Drop a real PDF with mtime = t0 + 25.0:
        #    - At t0 + 25.5 (age 0.5s < 2.0s settle): waits!
        #    - At t0 + 28.0 (age 3.0s >= 2.0s settle): fires ONCE with <untrusted_file_event>
        inv = drop_dir / "invoice-001.pdf"
        inv.write_text("pdf bytes", encoding="utf-8")
        os.utime(inv, (t0 + 25.0, t0 + 25.0))
        assert await watcher.tick(now=t0 + 25.5, wait=True) == []
        assert calls == []

        fired = await watcher.tick(now=t0 + 28.0, wait=True)
        assert len(fired) == 1
        assert fired[0]["status"] == "completed"
        assert calls[0][0] == "bot:intake:folder-pdfs"
        assert "<untrusted_file_event_" in calls[0][1]
        assert "invoice-001.pdf" in calls[0][1]

        # 4. Drop another PDF within cooldown (t0 + 40 < t0 + 28 + 60): held until cooldown expires
        inv2 = drop_dir / "invoice-002.pdf"
        inv2.write_text("pdf 2", encoding="utf-8")
        os.utime(inv2, (t0 + 35.0, t0 + 35.0))
        assert await watcher.tick(now=t0 + 40.0, wait=True) == []
        assert len(calls) == 1

        # After cooldown expires (t0 + 90): fires once for invoice-002.pdf
        fired2 = await watcher.tick(now=t0 + 90.0, wait=True)
        assert len(fired2) == 1
        assert "invoice-002.pdf" in calls[1][1]

        # 5. Pause Everything (including a short pause/resume BETWEEN polls) never replays drops
        pause_state.pause(by="owner", reason="test")
        inv3 = drop_dir / "invoice-during-pause.pdf"
        inv3.write_text("paused", encoding="utf-8")
        os.utime(inv3, (t0 + 160.0, t0 + 160.0))
        pause_state.resume(by="owner")
        import json

        parsed_pause = json.loads(pause_state.path.read_text(encoding="utf-8"))
        parsed_pause["resumed_at"] = t0 + 165.0
        pause_state.path.write_text(json.dumps(parsed_pause), encoding="utf-8")
        assert await watcher.tick(now=t0 + 170.0, wait=True) == []
        assert len(calls) == 2
    finally:
        ledger.close()
        _pause.install(prev_pause)


def test_workspace_and_watch_folder_scans_do_not_leak_fds(tmp_path: Path) -> None:
    """Repeated list/read/scan calls must not leak file descriptors."""
    from prometheus.bots.folder_watch import _scan_watch_folder
    from prometheus.bots.manifest import BotWatchFolderSpec

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sample.txt").write_text("hello", encoding="utf-8")
    watch = BotWatchFolderSpec(id="fd-test", path=str(ws.resolve()), glob="*", prompt="check")

    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    if not fd_dir.is_dir():
        pytest.skip("no /dev/fd or /proc/self/fd on this platform")

    def _open_fd_count() -> int:
        return len(os.listdir(fd_dir))

    list_bot_workspace_files(ws)
    read_bot_workspace_file(ws, "sample.txt")
    _scan_watch_folder(watch)

    before = _open_fd_count()
    for _ in range(20):
        list_bot_workspace_files(ws)
        read_bot_workspace_file(ws, "sample.txt")
        snap = _scan_watch_folder(watch)
        assert snap is not None and "sample.txt" in snap
    after = _open_fd_count()
    assert after <= before + 2, f"FD leak detected: before={before}, after={after}"


def test_server_capabilities_lists_bot_files_and_folder_triggers() -> None:
    from prometheus.web.ws_server import WebSocketBridge

    bridge = WebSocketBridge.__new__(WebSocketBridge)
    bridge.config = {}
    caps = bridge._server_capabilities()
    assert "bot_folder_triggers" in caps
    assert "bot_files" in caps

