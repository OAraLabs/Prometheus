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
        watcher = BotFolderWatchScheduler(runner)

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
        assert await watcher.tick(now=t0 + 30.0, wait=True) == []
        assert calls == []

        # 3. A PDF dropped with a month-old date (as Finder or cp -p keep it): the first poll that
        #    sees it waits; the next poll that sees it unchanged fires ONCE.
        inv = drop_dir / "invoice-001.pdf"
        inv.write_text("pdf bytes", encoding="utf-8")
        os.utime(inv, (t0 - 30 * 86400, t0 - 30 * 86400))
        assert await watcher.tick(now=t0 + 40.0, wait=True) == []
        assert calls == []

        fired = await watcher.tick(now=t0 + 50.0, wait=True)
        assert len(fired) == 1
        assert fired[0]["status"] == "completed"
        assert calls[0][0] == "bot:intake:folder-pdfs"
        assert "<untrusted_file_event_" in calls[0][1]
        assert "invoice-001.pdf" in calls[0][1]

        # 4. Another PDF, settled within the cooldown (t0 + 70 < t0 + 50 + 60): held until it expires
        (drop_dir / "invoice-002.pdf").write_text("pdf 2", encoding="utf-8")
        assert await watcher.tick(now=t0 + 60.0, wait=True) == []
        assert await watcher.tick(now=t0 + 70.0, wait=True) == []
        assert len(calls) == 1

        fired2 = await watcher.tick(now=t0 + 110.0, wait=True)
        assert len(fired2) == 1
        assert "invoice-002.pdf" in calls[1][1]

        # 5. A short pause and resume BETWEEN two polls: the drop it covered never fires
        pause_state.pause(by="owner", reason="test")
        (drop_dir / "invoice-during-pause.pdf").write_text("paused", encoding="utf-8")
        pause_state.resume(by="owner")
        assert await watcher.tick(now=t0 + 200.0, wait=True) == []
        assert await watcher.tick(now=t0 + 210.0, wait=True) == []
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


# --- Review #2 of #1095: folder triggers with ordinary files (moved in from the review) ---------

import asyncio  # noqa: E402
from functools import partial  # noqa: E402

import prometheus.bots.folder_watch as fw  # noqa: E402
from prometheus.bots import LocalInferenceGate  # noqa: E402

NOW = time.time()
OLD = NOW - 30 * 86400


@pytest.fixture(autouse=True)
def _restore_installed_pause() -> Any:
    prev = _pause.installed()
    yield
    _pause.install(prev)


def _setup(tmp_path: Path, execute):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    pause = _pause.PauseState(tmp_path / "pause.json")
    _pause.install(pause)
    bots = tmp_path / "bots"
    create_bot(bots, {
        "id": "bot-a", "name": "Bot A", "deployment": "light", "soul_text": "x", "profile": "minimal",
        "exposure": "internal", "memory": "isolated", "enabled": True,
        "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 10},
        "model": {"backend": "local", "plan": "local", "model": "q"},
        "watch_folders": [{"id": "inbox", "path": str(inbox), "prompt": "Summarize each file.",
                           "cooldown_seconds": 10}],
    })
    registry = BotRegistry(bots)
    registry.reload()
    gate = LocalInferenceGate()
    runner = BotRunner(registry=registry, spend_ledger=BotSpendLedger(), turn_executor=execute, local_gate=gate,
                       config_provider=dict)
    return inbox, pause, gate, runner, BotFolderWatchScheduler(runner)


def _drop(path: Path, text: str = "data", mtime: float | None = None) -> None:
    path.write_text(text)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _recorder(prompts: list[str]):
    async def _execute(_m, _sid, prompt, _turns, _soul):
        prompts.append(prompt)
        return BotTurnExecution(reply="ok", model="q")
    return _execute


async def _polls(sched, start: float, count: int, step: float = 15.0) -> None:
    for i in range(count):
        await sched.tick(now=start + i * step, wait=True)


async def test_an_old_document_dropped_in_fires_even_after_an_earlier_pause(tmp_path: Path) -> None:
    """Finder, cp -p, unzip and mv keep a file's date. A pause used once, ever, must not make old files invisible."""
    prompts: list[str] = []
    inbox, pause, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    pause.pause(by="t")
    pause.resume(by="t")
    await sched.tick(seed_only=True)
    _drop(inbox / "invoice.pdf", mtime=OLD)
    await _polls(sched, NOW + 60, 4)
    assert len(prompts) == 1 and "invoice.pdf" in prompts[0]


async def test_a_file_dropped_between_two_polls_with_a_short_pause_is_still_not_replayed(tmp_path: Path) -> None:
    """The rule the mtime check was for, which must keep holding: a drop covered by a short pause never fires."""
    prompts: list[str] = []
    inbox, pause, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    await sched.tick(seed_only=True)
    await sched.tick()
    pause.pause(by="t")
    _drop(inbox / "during-pause.pdf")
    pause.resume(by="t")
    await _polls(sched, time.time() + 30, 4)
    assert prompts == []


async def test_a_copy_in_progress_waits_until_it_stops_changing(tmp_path: Path) -> None:
    """A copy that already carries its old date is not settled: only "unchanged since the last poll" is."""
    prompts: list[str] = []
    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    await sched.tick(seed_only=True)
    for i, size in enumerate((10, 500, 1000)):
        _drop(inbox / "big.mov", "x" * size, mtime=OLD)
        await sched.tick(now=NOW + i * 15, wait=True)
    await _polls(sched, NOW + 60, 4)
    assert len(prompts) == 1 and "(1000 bytes)" in prompts[0]


async def test_a_bot_that_saves_into_its_watched_folder_does_not_run_forever(tmp_path: Path) -> None:
    runs = [0]
    clock = [NOW]
    holder: list[Path] = []

    async def _execute(_m, _sid, _prompt, _turns, _soul):
        runs[0] += 1
        _drop(holder[0] / f"summary-{runs[0]}.md", mtime=clock[0])
        return BotTurnExecution(reply="ok", model="q")

    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _execute)
    holder.append(inbox)
    await sched.tick(seed_only=True)
    _drop(inbox / "notes.txt", mtime=NOW - 5)
    for i in range(80):  # 20 minutes
        clock[0] = NOW + i * 15
        await sched.tick(now=clock[0], wait=True)
    assert 1 <= runs[0] <= 10, f"{runs[0]} runs in 20 minutes from one dropped file"


async def test_drops_during_a_busy_model_become_one_run_with_every_file(tmp_path: Path) -> None:
    prompts: list[str] = []
    inbox, _pause_state, gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    await sched.tick(seed_only=True)
    async with gate.interactive():
        for i in range(8):
            _drop(inbox / f"f{i}.txt", mtime=NOW + i * 20)
            await sched.tick(now=NOW + i * 20 + 10)
        await asyncio.sleep(0.1)
        assert len(sched._inflight) <= 1, f"{len(sched._inflight)} runs queued for one folder"
    await sched.drain()
    await _polls(sched, NOW + 600, 4)
    text = "\n".join(prompts)
    assert len(prompts) <= 2 and all(f"f{i}.txt" in text for i in range(8))


async def test_the_folder_history_reports_the_turn_limit(tmp_path: Path) -> None:
    async def _execute(_m, _sid, _prompt, _turns, _soul):
        return BotTurnExecution(reply="ok", model="q", stop_reason="max_turns")

    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _execute)
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt", mtime=NOW - 5)
    await _polls(sched, NOW + 10, 3)
    assert [h["status"] for h in sched.history] == ["max_turns"]


async def test_the_run_is_recorded_as_started_by_the_folder_not_the_owner(tmp_path: Path) -> None:
    seen: list[str | None] = []
    inbox, _pause_state, _gate, runner, sched = _setup(tmp_path, _recorder([]))
    await sched.tick(seed_only=True)

    async def _spy(*_a, **kw):
        seen.append(kw.get("delegated_by"))
        raise RuntimeError("stop here")

    runner.run_turn = _spy
    _drop(inbox / "a.txt", mtime=NOW - 5)
    await _polls(sched, NOW + 10, 3)
    assert seen == ["folder:inbox"]


async def test_a_folder_past_the_scan_cap_never_reports_old_files_as_new(tmp_path: Path, monkeypatch) -> None:
    prompts: list[str] = []
    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    monkeypatch.setattr(fw, "_scan_watch_folder", partial(fw._scan_watch_folder, max_entries=50))
    for i in range(60):
        _drop(inbox / f"old-{i:03}.txt", mtime=OLD)
    await sched.tick(seed_only=True)
    for i in range(12):
        (inbox / f"old-{i:03}.txt").unlink()
    await _polls(sched, NOW + 20, 4)
    assert prompts == []


async def test_a_watched_folder_that_stops_being_valid_does_not_unload_the_bot(tmp_path: Path) -> None:
    """Saving such a folder stays refused. One that turns into a link later costs that trigger, not the whole bot."""
    inbox, _pause_state, _gate, runner, sched = _setup(tmp_path, _recorder([]))
    await sched.tick(seed_only=True)
    moved = tmp_path / "moved"
    inbox.rename(moved)
    inbox.symlink_to(moved)
    await sched.tick(now=NOW + 10)
    assert [m.id for m in runner.registry.list_manifests()] == ["bot-a"]


# --- Follow-ups to Review #2's items -----------------------------------------------------------


async def test_an_owner_file_during_the_backoff_still_runs_and_resets_it(tmp_path: Path) -> None:
    """Item 3: the backoff only delays; a file the owner drops is never dropped and ends the backoff."""
    prompts: list[str] = []
    clock = [NOW]
    holder: list[Path] = []

    async def _execute(_m, _sid, prompt, _turns, _soul):
        prompts.append(prompt)
        _drop(holder[0] / f"summary-{len(prompts)}.md", mtime=clock[0])
        return BotTurnExecution(reply="ok", model="q")

    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _execute)
    holder.append(inbox)
    await sched.tick(seed_only=True)
    _drop(inbox / "notes.txt")
    for i in range(20):  # 5 minutes: the bot's own summaries back off
        clock[0] = NOW + i * 15
        await sched.tick(now=clock[0], wait=True)
    before = len(prompts)
    state = next(iter(sched._states.values()))
    assert state.self_streak >= 2
    _drop(inbox / "owner-report.pdf")
    clock[0] = NOW + 20 * 15
    await sched.tick(now=clock[0], wait=True)  # first seen
    clock[0] = NOW + 21 * 15
    await sched.tick(now=clock[0], wait=True)  # unchanged: runs at once, no backoff wait
    assert any("owner-report.pdf" in p for p in prompts[before:])
    assert state.self_streak == 0


async def test_an_unreadable_folder_is_logged_once_and_again_when_it_recovers(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Items 7 and 9: a folder past the scan cap is not watched, said once, and watched again once it shrinks."""
    import logging

    prompts: list[str] = []
    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    monkeypatch.setattr(fw, "_scan_watch_folder", partial(fw._scan_watch_folder, max_entries=5))
    await sched.tick(seed_only=True)
    for i in range(8):
        _drop(inbox / f"x-{i}.txt")
    with caplog.at_level(logging.INFO, logger="prometheus.bots.folder_watch"):
        await _polls(sched, NOW + 10, 5)
        not_watching = [r for r in caplog.records if "not watching" in r.getMessage()]
        assert len(not_watching) == 1 and "more than 5 entries" in not_watching[0].getMessage()
        for i in range(8):
            (inbox / f"x-{i}.txt").unlink()
        _drop(inbox / "after.txt")
        await _polls(sched, NOW + 100, 3)
    assert sum("watching" in r.getMessage() and "again" in r.getMessage() for r in caplog.records) == 1
    assert len(prompts) == 1 and "after.txt" in prompts[0]


def test_a_folder_that_became_a_link_is_shown_kept_and_refused_on_save(tmp_path: Path) -> None:
    """Item 8: at load only that trigger is off (with its reason); saving it stays refused; disabling always works."""
    from prometheus.bots import load_bot_manifest, set_bot_enabled, update_bot
    from prometheus.web.bots_routes import _serialize_bot

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        _bot_payload("intake", watch_folders=[{"id": "inbox", "path": str(inbox), "prompt": "Summarize."}]),
    )
    saved_path = str(inbox.resolve())
    moved = tmp_path / "moved"
    inbox.rename(moved)
    inbox.symlink_to(moved)

    reg = BotRegistry(bots_dir)
    reg.reload()
    (m,) = reg.list_manifests()
    (w,) = m.watch_folders
    assert w.unavailable_reason and "symlink" in w.unavailable_reason
    assert w.path == saved_path
    payload = _serialize_bot(m, ledger=BotSpendLedger(), grants_count=0, paused=False)
    assert "symlink" in payload["watch_folders"][0]["unavailable_reason"]
    manifest_file = bots_dir / "intake" / "bot.yaml"

    # Strict everywhere a manifest is saved: an unrelated edit is refused while the folder is broken.
    with pytest.raises(BotManifestError, match="symlink"):
        update_bot(bots_dir, "intake", {"name": "Renamed"})
    import yaml

    with pytest.raises(BotManifestError, match="symlink"):
        parse_bot_manifest(
            yaml.safe_load(manifest_file.read_text(encoding="utf-8")),
            source_path=manifest_file,
            bots_dir=bots_dir,
        )

    # Disabling works and writes the saved entry back unchanged.
    set_bot_enabled(bots_dir, "intake", enabled=False)
    assert saved_path in manifest_file.read_text(encoding="utf-8")
    reloaded = load_bot_manifest(manifest_file, bots_dir=bots_dir, lenient_watch_paths=True)
    assert reloaded.enabled is False and reloaded.watch_folders[0].unavailable_reason

    # The owner can remove the broken trigger.
    updated, _reasons = update_bot(bots_dir, "intake", {"watch_folders": []})
    assert updated.watch_folders == ()


# --- Independent review of the Review #2 fix: shared folders, pause inside a tick, end-scan failure ---


def _scan_hook(monkeypatch, action):
    """Run *action* once, inside the next scan, before the folder is read (after the tick started)."""
    real = fw._scan_watch_folder
    armed = [True]

    def _wrapped(watch, **kw):
        if armed[0]:
            armed[0] = False
            action()
        return real(watch, **kw)

    monkeypatch.setattr(fw, "_scan_watch_folder", _wrapped)


async def test_a_pause_resume_and_drop_inside_one_tick_never_fires(tmp_path: Path, monkeypatch) -> None:
    prompts: list[str] = []
    inbox, pause, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    await sched.tick(seed_only=True)
    await sched.tick(now=NOW)

    def _pause_drop_resume() -> None:
        pause.pause(by="t")
        _drop(inbox / "during-pause.pdf")
        pause.resume(by="t")

    _scan_hook(monkeypatch, _pause_drop_resume)
    await _polls(sched, NOW + 30, 4)
    assert prompts == []


async def test_a_pause_and_drop_inside_one_tick_never_fires_after_the_resume(tmp_path: Path, monkeypatch) -> None:
    prompts: list[str] = []
    inbox, pause, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    await sched.tick(seed_only=True)
    await sched.tick(now=NOW)

    def _pause_then_drop() -> None:
        pause.pause(by="t")
        _drop(inbox / "dropped-while-paused.pdf")

    _scan_hook(monkeypatch, _pause_then_drop)
    await _polls(sched, NOW + 30, 4)
    pause.resume(by="t")
    await _polls(sched, NOW + 300, 4)
    assert prompts == []


async def _shared_folder_runs(
    tmp_path: Path, specs: list[tuple[str, list[dict[str, Any]]]], *, run_seconds: float | None = None, polls: int = 240
) -> int:
    inbox = tmp_path / "inbox"
    runs = [0]
    _pause.install(_pause.PauseState(tmp_path / "pause.json"))

    async def _execute(m, _sid, _prompt, _turns, _soul):
        runs[0] += 1
        if run_seconds:
            await asyncio.sleep(run_seconds / 2)
        _drop(inbox / f"{m.id}-out-{runs[0]}.md")
        if run_seconds:
            await asyncio.sleep(run_seconds / 2)
        return BotTurnExecution(reply="ok", model="q")

    bots = tmp_path / "bots"
    for bot_id, watches in specs:
        create_bot(bots, {
            "id": bot_id, "name": bot_id, "deployment": "light", "soul_text": "x", "profile": "minimal",
            "exposure": "internal", "memory": "isolated", "enabled": True,
            "limits": {"spend_daily_usd": 50.0, "max_turns_per_run": 10},
            "model": {"backend": "local", "plan": "local", "model": "q"},
            "watch_folders": watches,
        })
    registry = BotRegistry(bots)
    registry.reload()
    runner = BotRunner(registry=registry, spend_ledger=BotSpendLedger(), turn_executor=_execute,
                       local_gate=LocalInferenceGate(), config_provider=dict)
    sched = BotFolderWatchScheduler(runner)
    await sched.tick(seed_only=True)
    _drop(inbox / "notes.txt")
    for i in range(polls):
        if run_seconds:
            await sched.tick(now=NOW + i * 15)
            # A finished task stays in the set until its callback runs, so count only the ones going.
            assert sum(not t.done() for t in sched._inflight) <= 1, "two runs at once for one folder"
            await asyncio.sleep(0.02)
        else:
            await sched.tick(now=NOW + i * 15, wait=True)
    await sched.drain()
    return runs[0]


async def test_two_watches_of_one_bot_on_one_folder_back_off_together(tmp_path: Path) -> None:
    (tmp_path / "inbox").mkdir()
    inbox = str(tmp_path / "inbox")
    watches = [{"id": "w1", "path": inbox, "prompt": "p", "cooldown_seconds": 10},
               {"id": "w2", "path": inbox, "prompt": "q", "cooldown_seconds": 10}]
    assert await _shared_folder_runs(tmp_path, [("bot-a", watches)]) <= 20  # one watch alone: 8 an hour


async def test_two_bots_on_one_folder_back_off_together(tmp_path: Path) -> None:
    (tmp_path / "inbox").mkdir()
    w = {"id": "w", "path": str(tmp_path / "inbox"), "prompt": "p", "cooldown_seconds": 10}
    assert await _shared_folder_runs(tmp_path, [("bot-a", [w]), ("bot-b", [w])]) <= 20
    # With runs that take real time the two bots could overlap and restart each other: they must not.
    (tmp_path / "rt").mkdir()
    rt = tmp_path / "rt"
    (rt / "inbox").mkdir()
    w_rt = {**w, "path": str(rt / "inbox")}
    assert await _shared_folder_runs(rt, [("bot-a", [w_rt]), ("bot-b", [w_rt])], run_seconds=0.01, polls=80) <= 12


async def test_a_catch_all_and_a_narrow_watch_on_one_folder_run_one_at_a_time(tmp_path: Path) -> None:
    """Runs take real time here, so overlap would show: never two at once, and the backoff still holds."""
    (tmp_path / "inbox").mkdir()
    inbox = str(tmp_path / "inbox")
    watches = [{"id": "everything", "path": inbox, "prompt": "p", "cooldown_seconds": 10},
               {"id": "markdown", "path": inbox, "glob": "*.md", "prompt": "q", "cooldown_seconds": 10}]
    assert await _shared_folder_runs(tmp_path, [("bot-a", watches)], run_seconds=0.01, polls=80) <= 12


async def test_turning_a_watch_off_and_on_during_a_run_never_starts_a_second(tmp_path: Path, caplog) -> None:
    import logging

    release = asyncio.Event()
    started: list[str] = []

    async def _execute(_m, _sid, prompt, _turns, _soul):
        started.append(prompt)
        await release.wait()
        return BotTurnExecution(reply="ok", model="q")

    from prometheus.bots import update_bot

    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _execute)
    bots = tmp_path / "bots"

    async def _ticks(start: float, count: int) -> None:
        for i in range(count):
            await sched.tick(now=start + i * 15)
            await asyncio.sleep(0.02)

    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    await _ticks(NOW, 2)
    assert len(sched._inflight) == 1
    _drop(inbox / "held.txt")
    await _ticks(NOW + 30, 2)
    w = {"id": "inbox", "path": str(inbox), "prompt": "Summarize each file.", "cooldown_seconds": 10}
    update_bot(bots, "bot-a", {"watch_folders": [{**w, "enabled": False}]})
    with caplog.at_level(logging.INFO, logger="prometheus.bots.folder_watch"):
        await _ticks(NOW + 60, 1)
    assert any("will not start a run" in r.getMessage() for r in caplog.records)  # said, not silent
    update_bot(bots, "bot-a", {"watch_folders": [w]}, confirm=True)
    await _ticks(NOW + 75, 1)
    _drop(inbox / "b.txt")
    await _ticks(NOW + 90, 3)
    assert len(sched._inflight) <= 1 and len(started) == 1
    release.set()
    await sched.drain(timeout=5)
    await _polls(sched, NOW + 600, 4)
    assert any("b.txt" in p for p in started[1:])


async def test_a_run_whose_end_scan_fails_still_cannot_loop(tmp_path: Path, monkeypatch) -> None:
    """With no scan to show what a run wrote, the next poll's new files count as the run's."""
    runs = [0]
    clock = [NOW]
    holder: list[Path] = []

    async def _execute(_m, _sid, _prompt, _turns, _soul):
        runs[0] += 1
        _drop(holder[0] / f"summary-{runs[0]}.md", mtime=clock[0])
        return BotTurnExecution(reply="ok", model="q")

    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _execute)
    holder.append(inbox)

    async def _no_scan(_self, _watch):
        return None

    monkeypatch.setattr(BotFolderWatchScheduler, "_scan_quietly", _no_scan)
    await sched.tick(seed_only=True)
    _drop(inbox / "notes.txt")
    for i in range(80):
        clock[0] = NOW + i * 15
        await sched.tick(now=clock[0], wait=True)
    assert 1 <= runs[0] <= 10, f"{runs[0]} runs in 20 minutes"


# --- Follow-up to #1095 Review #2: runs that never start, and bots that start each other ---------

from prometheus.bots import BotBudgetExceededError  # noqa: E402
from prometheus.bots.local_queue import LocalModelQueueTimeout  # noqa: E402


def _statuses(sched) -> list[str]:
    return [h["status"] for h in sched.history]


async def test_files_of_a_run_refused_over_budget_go_with_the_next_run(tmp_path: Path) -> None:
    prompts: list[str] = []
    inbox, _pause_state, _gate, runner, sched = _setup(tmp_path, _recorder(prompts))
    over = [True]
    real_check = runner.spend_ledger.check_budget

    def _check(manifest, *, now=None):
        if over[0]:
            raise BotBudgetExceededError("bot 'bot-a' reached daily spend limit ($5.00 / $5.00)")
        return real_check(manifest, now=now)

    runner.spend_ledger.check_budget = _check
    await sched.tick(seed_only=True)
    _drop(inbox / "invoice.pdf")
    await _polls(sched, NOW, 240)  # an hour, polled every 15 s, while over budget
    refused = _statuses(sched)
    assert prompts == []
    assert set(refused) == {"budget_exceeded"}
    # It keeps the file and retries, but the wait doubles each time: not every cooldown.
    assert 3 <= len(refused) <= 9, refused
    assert all(h["kept_for_next_run"] == 1 for h in sched.history)
    starts = [h["started_at"] for h in sched.history]
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    # Each retry waits the 10 s cooldown doubled once more (seen at the next 15 s poll).
    assert all(gap >= 10 * 2 ** (k + 1) for k, gap in enumerate(gaps)), gaps
    over[0] = False
    await _polls(sched, NOW + 86_400, 3)
    assert len(prompts) == 1 and "invoice.pdf" in prompts[0]


async def test_files_of_a_run_refused_by_pause_everything_go_with_the_first_run_after_resume(tmp_path: Path) -> None:
    prompts: list[str] = []
    inbox, pause, _gate, _runner, sched = _setup(tmp_path, _recorder(prompts))
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    await sched.tick(now=NOW)
    receipts = await sched.tick(now=NOW + 15)
    assert [r["status"] for r in receipts] == ["dispatched"]
    pause.pause(by="t")  # lands after the dispatch, before the run starts
    await sched.drain()
    assert _statuses(sched) == ["paused"] and sched.history[0]["kept_for_next_run"] == 1
    await _polls(sched, NOW + 30, 4)
    assert prompts == []
    pause.resume(by="t")
    await _polls(sched, NOW + 600, 3)
    assert len(prompts) == 1 and "a.txt" in prompts[0]


async def test_files_of_a_run_that_gave_up_waiting_for_the_local_model_go_with_the_next_run(
    tmp_path: Path, monkeypatch
) -> None:
    import prometheus.bots.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_MIN_LOCAL_QUEUE_TIMEOUT_SECONDS", 0.0)
    prompts: list[str] = []
    inbox, _pause_state, gate, runner, sched = _setup(tmp_path, _recorder(prompts))
    runner._config_provider = lambda: {"bots": {"local_queue_timeout_seconds": 0.2}}
    held, release = asyncio.Event(), asyncio.Event()

    async def _hold_the_local_model() -> None:
        async with gate.background():
            held.set()
            await release.wait()

    holder = asyncio.create_task(_hold_the_local_model())
    await held.wait()
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    await _polls(sched, NOW, 3)
    assert _statuses(sched) == ["timed_out"]
    assert "local model" in sched.history[0]["error"] and sched.history[0]["kept_for_next_run"] == 1
    release.set()
    await holder
    await _polls(sched, NOW + 600, 3)
    assert len(prompts) == 1 and "a.txt" in prompts[0]


@pytest.mark.parametrize(
    "error",
    [
        _pause.Paused(_pause.PauseInfo(since=NOW, by="t")),
        BotBudgetExceededError("bot 'bot-a' reached daily spend limit"),
        LocalModelQueueTimeout("bot 'bot-a' gave up after waiting 2 h for the local model"),
    ],
    ids=["paused", "budget", "local-queue"],
)
async def test_a_run_that_began_is_never_retried(tmp_path: Path, error: BaseException) -> None:
    """Once the run has started it may have acted: the same refusals after the start are final."""
    prompts: list[str] = []

    async def _execute(_m, _sid, prompt, _turns, _soul):
        prompts.append(prompt)
        raise error

    inbox, _pause_state, _gate, _runner, sched = _setup(tmp_path, _execute)
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    await _polls(sched, NOW, 40)
    assert len(prompts) == 1
    assert "kept_for_next_run" not in sched.history[0]


async def test_the_runner_reports_when_a_run_begins_and_not_for_a_refusal(tmp_path: Path) -> None:
    prompts: list[str] = []
    _inbox, pause, _gate, runner, _sched = _setup(tmp_path, _recorder(prompts))
    began: list[str] = []
    await runner.run_turn("bot-a", "hello", on_run_start=lambda: began.append("x"))
    assert began == ["x"] and len(prompts) == 1
    pause.pause(by="t")
    with pytest.raises(_pause.Paused):
        await runner.run_turn("bot-a", "hello", on_run_start=lambda: began.append("y"))
    assert began == ["x"]


def _over_budget(runner) -> list[bool]:
    over = [True]
    real_check = runner.spend_ledger.check_budget

    def _check(manifest, *, now=None):
        if over[0]:
            raise BotBudgetExceededError(f"bot {manifest.id!r} reached daily spend limit ($5.00 / $5.00)")
        return real_check(manifest, now=now)

    runner.spend_ledger.check_budget = _check
    return over


async def test_after_a_long_spell_over_budget_the_next_run_is_not_held_back(tmp_path: Path) -> None:
    """The doubling only lasts while the reason does: once the budget allows, files go at the next poll."""
    prompts: list[str] = []
    inbox, _pause_state, _gate, runner, sched = _setup(tmp_path, _recorder(prompts))
    over = _over_budget(runner)
    await sched.tick(seed_only=True)
    _drop(inbox / "a.pdf")
    await _polls(sched, NOW, 720, step=60.0)  # 12 hours over budget
    assert prompts == [] and len(sched.history) >= 8
    over[0] = False
    _drop(inbox / "b.pdf")
    await _polls(sched, NOW + 720 * 60, 1, step=60.0)
    assert len(prompts) == 1 and "a.pdf" in prompts[0]  # the first poll after the budget allows
    await _polls(sched, NOW + 721 * 60, 2, step=60.0)
    assert len(prompts) == 2 and "b.pdf" in prompts[1]  # a new drop: settled, then run


async def test_refused_runs_do_not_count_as_runs_the_bot_started_itself(tmp_path: Path) -> None:
    """A file the bot saved into its own folder waits one doubled cooldown, not one more per refusal."""
    prompts: list[str] = []

    async def _execute(_m, _sid, prompt, _turns, _soul):
        prompts.append(prompt)
        if len(prompts) == 1:
            _drop(inbox / "notes-from-the-run.md")
        return BotTurnExecution(reply="ok", model="q")

    inbox, _pause_state, _gate, runner, sched = _setup(tmp_path, _execute)
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    await _polls(sched, NOW, 3)
    assert len(prompts) == 1
    over = _over_budget(runner)
    await _polls(sched, NOW + 60, 240, step=60.0)
    refusals = len(sched.history) - 1
    assert refusals >= 5
    over[0] = False
    await _polls(sched, NOW + 60 + 240 * 60, 2, step=60.0)
    assert len(prompts) == 2 and "notes-from-the-run.md" in prompts[1]


async def test_a_run_put_back_with_its_files_gone_does_not_back_off(tmp_path: Path, monkeypatch) -> None:
    import prometheus.bots.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_MIN_LOCAL_QUEUE_TIMEOUT_SECONDS", 0.0)
    prompts: list[str] = []
    inbox, _pause_state, gate, runner, sched = _setup(tmp_path, _recorder(prompts))
    runner._config_provider = lambda: {"bots": {"local_queue_timeout_seconds": 0.3}}
    held, release = asyncio.Event(), asyncio.Event()

    async def _hold_the_local_model() -> None:
        async with gate.background():
            held.set()
            await release.wait()

    holder = asyncio.create_task(_hold_the_local_model())
    await held.wait()
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    await sched.tick(now=NOW)
    assert [r["status"] for r in await sched.tick(now=NOW + 15)] == ["dispatched"]
    (inbox / "a.txt").unlink()
    await sched.tick(now=NOW + 30)  # sees it gone while the run waits for the local model
    await sched.drain()
    release.set()
    await holder
    assert _statuses(sched) == ["timed_out"] and sched.history[0]["kept_for_next_run"] == 0
    state = next(iter(sched._states.values()))
    assert state.unstarted_streak == 0


async def test_a_trigger_stuck_on_the_local_model_does_not_keep_a_shared_folder_from_another_bot(
    tmp_path: Path, monkeypatch
) -> None:
    import prometheus.bots.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_MIN_LOCAL_QUEUE_TIMEOUT_SECONDS", 0.0)
    ran: list[str] = []

    async def _execute(m, _sid, _prompt, _turns, _soul):
        ran.append(m.id)
        return BotTurnExecution(reply="ok", model="q")

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    _pause.install(_pause.PauseState(tmp_path / "pause.json"))
    bots = tmp_path / "bots"
    for bot_id, backend in (("bot-a", "local"), ("bot-b", "cloud")):
        create_bot(bots, {
            "id": bot_id, "name": bot_id, "deployment": "light", "soul_text": "x", "profile": "minimal",
            "exposure": "internal", "memory": "isolated", "enabled": True,
            "limits": {"spend_daily_usd": 5.0, "max_turns_per_run": 10},
            "model": {"backend": backend, "plan": backend, "model": "q"},
            "watch_folders": [{"id": "in", "path": str(inbox), "prompt": "p", "cooldown_seconds": 10}],
        })
    registry = BotRegistry(bots)
    registry.reload()
    gate = LocalInferenceGate()
    runner = BotRunner(registry=registry, spend_ledger=BotSpendLedger(), turn_executor=_execute, local_gate=gate,
                       config_provider=lambda: {"bots": {"local_queue_timeout_seconds": 0.1}})
    sched = BotFolderWatchScheduler(runner)
    held, release = asyncio.Event(), asyncio.Event()

    async def _hold_the_local_model() -> None:
        async with gate.background():
            held.set()
            await release.wait()

    holder = asyncio.create_task(_hold_the_local_model())
    await held.wait()
    await sched.tick(seed_only=True)
    _drop(inbox / "a.txt")
    # bot-a comes first, takes the folder and gives up on the local model; then bot-b must get a turn.
    await _polls(sched, NOW, 5, step=7200.0)
    release.set()
    await holder
    assert "bot-b" in ran
    assert _statuses(sched)[0] == "timed_out"
