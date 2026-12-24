"""Tests for LSP client (Sprint 20: JSON-RPC over stdin/stdout)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prometheus.lsp.client import (
    Diagnostic,
    DocumentSymbol,
    HoverInfo,
    LSPClient,
    LSPError,
    Location,
    _parse_locations,
    _parse_symbols,
    _parse_workspace_edit,
    _path_to_uri,
    _uri_to_path,
)
from prometheus.lsp.languages import LSPServerDef


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def server_def():
    return LSPServerDef(
        language_id="python",
        extensions=[".py"],
        command=["pyright-langserver", "--stdio"],
        root_markers=["pyproject.toml", ".git"],
    )


@pytest.fixture
def mock_process():
    """Create a mock asyncio subprocess for testing."""
    proc = AsyncMock()
    proc.pid = 12345
    proc.returncode = None
    proc.stdin = MagicMock()
    proc.stdin.write = MagicMock()
    proc.stdout = AsyncMock()
    proc.stderr = AsyncMock()
    proc.kill = AsyncMock()
    proc.wait = AsyncMock()
    return proc


# ------------------------------------------------------------------
# URI helpers
# ------------------------------------------------------------------

def test_path_to_uri(tmp_path):
    # A path with no symlink in it on any host. _path_to_uri resolves, and a
    # literal "/home/will" resolves to /System/Volumes/Data/home/will on
    # macOS, where /home is a symlink.
    target = tmp_path.resolve() / "test.py"
    uri = _path_to_uri(str(target))
    assert uri == f"file://{target}"


def test_uri_to_path():
    path = _uri_to_path("file:///home/will/test.py")
    assert path == "/home/will/test.py"


def test_uri_to_path_passthrough():
    path = _uri_to_path("/home/will/test.py")
    assert path == "/home/will/test.py"


# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------

def test_location_str():
    loc = Location(path="/src/main.py", line=42, col=5)
    assert str(loc) == "/src/main.py:42:5"


def test_diagnostic_severity_str():
    d = Diagnostic(path="f.py", line=1, col=1, severity=1, message="bad")
    assert d.severity_str == "ERROR"
    d2 = Diagnostic(path="f.py", line=1, col=1, severity=2, message="warn")
    assert d2.severity_str == "WARNING"
    d3 = Diagnostic(path="f.py", line=1, col=1, severity=3, message="info")
    assert d3.severity_str == "INFO"
    d4 = Diagnostic(path="f.py", line=1, col=1, severity=4, message="hint")
    assert d4.severity_str == "HINT"


def test_diagnostic_str():
    d = Diagnostic(path="f.py", line=10, col=1, severity=1, message="Type error")
    assert str(d) == "ERROR L10: Type error"


def test_hover_info_str():
    h = HoverInfo(contents="def foo() -> int")
    assert str(h) == "def foo() -> int"


def test_document_symbol_str():
    s = DocumentSymbol(
        name="MyClass", kind=5, range_start_line=10, range_end_line=50,
        detail="(BaseModel)",
    )
    assert "Class" in str(s)
    assert "MyClass" in str(s)
    assert "(BaseModel)" in str(s)


# ------------------------------------------------------------------
# Response parsers
# ------------------------------------------------------------------

def test_parse_locations_none():
    assert _parse_locations(None) == []


def test_parse_locations_single_location():
    result = {
        "uri": "file:///src/main.py",
        "range": {"start": {"line": 9, "character": 4}},
    }
    locs = _parse_locations(result)
    assert len(locs) == 1
    assert locs[0].path == "/src/main.py"
    assert locs[0].line == 10
    assert locs[0].col == 5


def test_parse_locations_list():
    result = [
        {"uri": "file:///a.py", "range": {"start": {"line": 0, "character": 0}}},
        {"uri": "file:///b.py", "range": {"start": {"line": 5, "character": 2}}},
    ]
    locs = _parse_locations(result)
    assert len(locs) == 2
    assert locs[0].line == 1
    assert locs[1].line == 6


def test_parse_locations_location_link():
    result = [
        {
            "targetUri": "file:///target.py",
            "targetRange": {"start": {"line": 14, "character": 0}},
            "targetSelectionRange": {"start": {"line": 14, "character": 4}},
        },
    ]
    locs = _parse_locations(result)
    assert len(locs) == 1
    assert locs[0].path == "/target.py"
    assert locs[0].line == 15
    assert locs[0].col == 5


def test_parse_symbols_hierarchical():
    result = [
        {
            "name": "MyClass",
            "kind": 5,
            "range": {"start": {"line": 0}, "end": {"line": 20}},
            "children": [
                {
                    "name": "method",
                    "kind": 6,
                    "range": {"start": {"line": 5}, "end": {"line": 10}},
                    "children": [],
                },
            ],
        },
    ]
    symbols = _parse_symbols(result)
    assert len(symbols) == 1
    assert symbols[0].name == "MyClass"
    assert symbols[0].kind_str == "Class"
    assert len(symbols[0].children) == 1
    assert symbols[0].children[0].name == "method"


def test_parse_symbols_flat():
    result = [
        {
            "name": "foo",
            "kind": 12,
            "location": {
                "uri": "file:///test.py",
                "range": {"start": {"line": 3}, "end": {"line": 8}},
            },
            "containerName": "module",
        },
    ]
    symbols = _parse_symbols(result)
    assert len(symbols) == 1
    assert symbols[0].name == "foo"
    assert symbols[0].kind_str == "Function"


def test_parse_workspace_edit_changes():
    result = {
        "changes": {
            "file:///a.py": [
                {"range": {"start": {"line": 4}, "end": {"line": 4}}, "newText": "new_name"},
                {"range": {"start": {"line": 10}, "end": {"line": 10}}, "newText": "new_name"},
            ],
        },
    }
    edits = _parse_workspace_edit(result)
    assert "/a.py" in edits
    assert len(edits["/a.py"]) == 2


def test_parse_workspace_edit_document_changes():
    result = {
        "documentChanges": [
            {
                "textDocument": {"uri": "file:///b.py", "version": 1},
                "edits": [
                    {"range": {"start": {"line": 0}, "end": {"line": 0}}, "newText": "x"},
                ],
            },
        ],
    }
    edits = _parse_workspace_edit(result)
    assert "/b.py" in edits
    assert len(edits["/b.py"]) == 1


# ------------------------------------------------------------------
# Client — initialize handshake (mocked)
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_client_sends_initialize(server_def, mock_process, tmp_path):
    """Client sends initialize and receives a response."""
    # Simulate server responding to initialize
    init_response = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"capabilities": {"textDocumentSync": 1}},
    }).encode("utf-8")
    header = f"Content-Length: {len(init_response)}\r\n\r\n".encode("ascii")

    reader = asyncio.StreamReader()
    reader.feed_data(header + init_response)

    mock_process.stdout = reader

    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        client = LSPClient(server_def, tmp_path)
        # Start will hang waiting for initialize response — we feed it above
        # but _reader_loop will start reading. We need to be careful with the event loop.
        # Instead of full start(), test the request/response mechanics directly.
        client._process = mock_process
        client._process.stdout = reader
        client._reader_task = asyncio.create_task(client._reader_loop())

        # Send a request and verify the response comes back
        result = await client._send_request("initialize", {"processId": 123})
        assert result == {"capabilities": {"textDocumentSync": 1}}

        client._reader_task.cancel()
        try:
            await client._reader_task
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_client_handles_error_response(server_def, mock_process, tmp_path):
    """Client raises LSPError when server returns an error."""
    error_response = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "error": {"code": -32600, "message": "Invalid Request"},
    }).encode("utf-8")
    header = f"Content-Length: {len(error_response)}\r\n\r\n".encode("ascii")

    reader = asyncio.StreamReader()
    reader.feed_data(header + error_response)

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = reader
    client._reader_task = asyncio.create_task(client._reader_loop())

    with pytest.raises(LSPError, match="Invalid Request"):
        await client._send_request("bad_method", {})

    client._reader_task.cancel()
    try:
        await client._reader_task
    except asyncio.CancelledError:
        pass


@pytest.mark.asyncio
async def test_client_stores_diagnostics(server_def, mock_process, tmp_path):
    """Client stores diagnostics from publishDiagnostics notifications."""
    notification = json.dumps({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": "file:///test/main.py",
            "diagnostics": [
                {
                    "range": {"start": {"line": 9, "character": 4}, "end": {"line": 9, "character": 10}},
                    "severity": 1,
                    "message": "Type 'str' not assignable to 'int'",
                    "source": "pyright",
                },
                {
                    "range": {"start": {"line": 14, "character": 0}, "end": {"line": 14, "character": 5}},
                    "severity": 2,
                    "message": "Unused import",
                    "source": "pyright",
                },
            ],
        },
    }).encode("utf-8")
    header = f"Content-Length: {len(notification)}\r\n\r\n".encode("ascii")

    reader = asyncio.StreamReader()
    reader.feed_data(header + notification)
    reader.feed_eof()

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = reader
    client._reader_task = asyncio.create_task(client._reader_loop())
    await client._reader_task  # runs until EOF

    diags = client._diagnostics.get("/test/main.py", [])
    assert len(diags) == 2
    assert diags[0].severity == 1
    assert diags[0].line == 10
    assert "str" in diags[0].message
    assert diags[1].severity == 2


@pytest.mark.asyncio
async def test_client_handles_server_crash(server_def, mock_process, tmp_path):
    """Client handles server process dying gracefully."""
    reader = asyncio.StreamReader()
    reader.feed_eof()  # simulate crash

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = reader
    client._reader_task = asyncio.create_task(client._reader_loop())

    # Should complete without error
    await client._reader_task
    assert len(client._pending) == 0


@pytest.mark.asyncio
async def test_client_shutdown_sends_messages(server_def, mock_process, tmp_path):
    """Client shutdown sends shutdown + exit messages."""
    # Prepare response for shutdown request
    shutdown_resp = json.dumps({
        "jsonrpc": "2.0", "id": 1, "result": None,
    }).encode("utf-8")
    header = f"Content-Length: {len(shutdown_resp)}\r\n\r\n".encode("ascii")

    reader = asyncio.StreamReader()
    reader.feed_data(header + shutdown_resp)
    reader.feed_eof()

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = reader
    client._initialized = True
    client._reader_task = asyncio.create_task(client._reader_loop())

    await client.stop()

    # Verify stdin.write was called (for shutdown request + exit notification)
    assert mock_process.stdin.write.call_count >= 1
    assert mock_process.kill.called


@pytest.mark.asyncio
async def test_client_server_request_gets_null_reply(server_def, mock_process, tmp_path):
    """Client replies with null to server-to-client requests."""
    server_request = json.dumps({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "window/workDoneProgress/create",
        "params": {"token": "abc"},
    }).encode("utf-8")
    header = f"Content-Length: {len(server_request)}\r\n\r\n".encode("ascii")

    reader = asyncio.StreamReader()
    reader.feed_data(header + server_request)
    reader.feed_eof()

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = reader
    client._reader_task = asyncio.create_task(client._reader_loop())
    await client._reader_task

    # Should have written a response back
    calls = mock_process.stdin.write.call_args_list
    assert len(calls) >= 1
    # Find the response in the written data
    for call in calls:
        data = call[0][0]
        if b'"id": 99' in data or b'"id":99' in data:
            assert b'"result": null' in data or b'"result":null' in data
            break


# ------------------------------------------------------------------
# P8.8 — stderr is drained, never fills its 64 KiB pipe buffer
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stderr_loop_drains_every_line(server_def, mock_process, tmp_path):
    """A chatty server's stderr is fully consumed by _stderr_loop.

    The defect: stderr was piped with no reader, so the OS pipe buffer filled
    at 64 KiB and blocked the server mid-write — it stopped answering stdout
    too. Draining it line-by-line is what keeps that buffer empty. Feed well
    over 64 KiB and assert the loop reads all of it to EOF (a blocked buffer
    would leave the loop hung, which the await would surface as a timeout).
    """
    err = asyncio.StreamReader()
    # 1500 lines x ~80 bytes = ~120 KiB, comfortably past the 64 KiB buffer.
    for i in range(1500):
        err.feed_data(f"[pyright] verbose diagnostic line number {i} padding padding\n".encode())
    err.feed_eof()

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stderr = err

    # Must reach EOF and return — not hang on a full buffer.
    await asyncio.wait_for(client._stderr_loop(), timeout=2.0)
    assert err.at_eof()


@pytest.mark.asyncio
async def test_stderr_loop_tolerates_missing_stderr(server_def, mock_process, tmp_path):
    """No stderr stream (DEVNULL config) is a clean no-op, not a crash."""
    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stderr = None
    await asyncio.wait_for(client._stderr_loop(), timeout=1.0)  # returns immediately


@pytest.mark.asyncio
async def test_start_spawns_stderr_drain_task(server_def, mock_process, tmp_path):
    """start() wires up _stderr_task alongside the reader task."""
    init_response = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {}}}).encode()
    header = f"Content-Length: {len(init_response)}\r\n\r\n".encode("ascii")

    stdout = asyncio.StreamReader()
    stdout.feed_data(header + init_response)
    stderr = asyncio.StreamReader()
    stderr.feed_eof()
    mock_process.stdout = stdout
    mock_process.stderr = stderr

    with patch("asyncio.create_subprocess_exec", return_value=mock_process):
        client = LSPClient(server_def, tmp_path)
        await client.start()
        try:
            assert client._stderr_task is not None
            assert not client._stderr_task.done() or stderr.at_eof()
        finally:
            await client.stop()


# ------------------------------------------------------------------
# P8.9 — a dead reader marks the client not-alive and fails waiters
#        with a catchable LSPError, not an escaping CancelledError
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reader_death_marks_client_not_alive(server_def, mock_process, tmp_path):
    """When stdout hits EOF the reader is gone, so is_alive must go False.

    Before the fix is_alive stayed True (it only checked process.returncode
    and _initialized), so the orchestrator kept handing out a corpse and every
    later call waited the full 30 s timeout.
    """
    stdout = asyncio.StreamReader()
    stdout.feed_eof()  # server died

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = stdout
    client._initialized = True
    assert client.is_alive  # alive before the reader runs

    client._reader_task = asyncio.create_task(client._reader_loop())
    await client._reader_task  # runs to EOF and exits

    assert not client.is_alive  # reader death is now visible


@pytest.mark.asyncio
async def test_pending_request_fails_with_lsperror_not_cancellederror(
    server_def, mock_process, tmp_path,
):
    """A waiter in flight when the reader dies gets LSPError, catchable.

    The old code called future.cancel(), so the awaiter saw CancelledError —
    a BaseException that sails through the `except Exception` handlers up the
    stack and aborts the user's whole turn. It must be an LSPError now.
    """
    stdout = asyncio.StreamReader()  # stays open, no response fed yet

    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = stdout
    client._reader_task = asyncio.create_task(client._reader_loop())

    waiter = asyncio.create_task(client._send_request("textDocument/hover", {}))
    await asyncio.sleep(0)  # let the request register in _pending

    stdout.feed_eof()  # kill the reader while the request is outstanding
    await client._reader_task

    with pytest.raises(LSPError, match="connection lost"):
        await waiter


@pytest.mark.asyncio
async def test_malformed_frame_marks_dead_and_does_not_leak_cancel(
    server_def, mock_process, tmp_path,
):
    """A frame that breaks the parser exits the loop loudly, is_alive False,
    and any pending waiter receives a catchable LSPError."""
    stdout = asyncio.StreamReader()
    client = LSPClient(server_def, tmp_path)
    client._process = mock_process
    client._process.stdout = stdout
    client._reader_task = asyncio.create_task(client._reader_loop())

    waiter = asyncio.create_task(client._send_request("initialize", {}))
    await asyncio.sleep(0)

    # A header that readexactly cannot satisfy -> IncompleteReadError path.
    stdout.feed_data(b"Content-Length: 9999\r\n\r\n")
    stdout.feed_eof()
    await client._reader_task

    assert not client.is_alive
    with pytest.raises(LSPError):
        await waiter


@pytest.mark.asyncio
async def test_a_server_gets_no_controlling_terminal(tmp_path, monkeypatch):
    """Its own session, so it never holds a controlling terminal: a daemon started in a terminal is not one a
    language server can type into. (Interactive ``oara`` starts no language server; this guards a daemon run.)"""
    seen: dict = {}

    async def spawn(*argv, **kw):
        seen.update(kw)
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr("prometheus.lsp.client.asyncio.create_subprocess_exec", spawn)
    client = LSPClient(LSPServerDef(language_id="x", extensions=[".x"], command=["x"], root_markers=[]), tmp_path)
    with pytest.raises(FileNotFoundError):
        await client.start()
    assert seen["start_new_session"] is True
