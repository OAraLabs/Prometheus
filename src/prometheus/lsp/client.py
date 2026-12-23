"""LSP client — JSON-RPC 2.0 over stdin/stdout.

Manages a single connection to one running language server process.
Modeled after OpenCode's ``client.ts`` pattern.

Key design choices:
- Full document sync (no incremental) — simpler, good enough for agent edits
- Diagnostics cached from ``textDocument/publishDiagnostics`` notifications
- Async reader loop dispatches responses and notifications
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from prometheus.lsp.languages import EXTENSION_TO_LANGUAGE, LSPServerDef
from prometheus.security import safe_fs

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Data classes for LSP responses
# ------------------------------------------------------------------

@dataclass
class Location:
    """A source location returned by definition/references."""
    path: str
    line: int  # 1-indexed
    col: int   # 1-indexed

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.col}"


@dataclass
class Diagnostic:
    """A compiler diagnostic (error/warning/info)."""
    path: str
    line: int   # 1-indexed
    col: int    # 1-indexed
    severity: int  # 1=Error 2=Warning 3=Info 4=Hint
    message: str
    source: str = ""

    @property
    def severity_str(self) -> str:
        return {1: "ERROR", 2: "WARNING", 3: "INFO", 4: "HINT"}.get(
            self.severity, "UNKNOWN"
        )

    def __str__(self) -> str:
        return f"{self.severity_str} L{self.line}: {self.message}"


@dataclass
class HoverInfo:
    """Hover information (type, docs)."""
    contents: str

    def __str__(self) -> str:
        return self.contents


@dataclass
class DocumentSymbol:
    """A symbol in a document (function, class, variable, etc.)."""
    name: str
    kind: int
    range_start_line: int  # 1-indexed
    range_end_line: int    # 1-indexed
    detail: str = ""
    children: list[DocumentSymbol] = field(default_factory=list)

    @property
    def kind_str(self) -> str:
        return _SYMBOL_KINDS.get(self.kind, "Unknown")

    def __str__(self) -> str:
        detail = f" ({self.detail})" if self.detail else ""
        return f"{self.kind_str} {self.name}{detail} L{self.range_start_line}-{self.range_end_line}"


_SYMBOL_KINDS: dict[int, str] = {
    1: "File", 2: "Module", 3: "Namespace", 4: "Package",
    5: "Class", 6: "Method", 7: "Property", 8: "Field",
    9: "Constructor", 10: "Enum", 11: "Interface", 12: "Function",
    13: "Variable", 14: "Constant", 15: "String", 16: "Number",
    17: "Boolean", 18: "Array", 19: "Object", 20: "Key",
    21: "Null", 22: "EnumMember", 23: "Struct", 24: "Event",
    25: "Operator", 26: "TypeParameter",
}


class LSPError(Exception):
    """Error returned by the language server."""

    def __init__(self, error: dict) -> None:
        self.code = error.get("code", -1)
        self.data = error.get("data")
        super().__init__(error.get("message", "LSP error"))


# ------------------------------------------------------------------
# URI helpers
# ------------------------------------------------------------------

def as_given(path: Path | str) -> Path:
    """An absolute path exactly as handed over (normalised, NOT resolved), a relative one resolved.

    The lsp tool hands over the path the gate checked, already resolved. Resolving it again here would follow a
    link swapped in after the check (the server spawn alone takes seconds), and the file's text, or the file the
    server opens by URI, would be another one (security/safe_fs.py, GHSA-wgcv-xw9m-9q9q). A link along the path
    as given makes the read below fail instead.
    """
    p = Path(path)
    return Path(os.path.normpath(p)) if p.is_absolute() else p.resolve()


def _path_to_uri(path: Path | str) -> str:
    p = as_given(path)
    return f"file://{p}"


def _uri_to_path(uri: str) -> str:
    # Servers percent-encode (a space arrives as %20). Undecoded, diagnostics
    # for such a path were stored under a key no lookup ever used.
    if uri.startswith("file://"):
        return unquote(uri[7:])
    return uri


# ------------------------------------------------------------------
# LSP Client
# ------------------------------------------------------------------

class LSPClient:
    """Manages a connection to one running language server."""

    def __init__(self, server_def: LSPServerDef, project_root: Path) -> None:
        self.server_def = server_def
        self.project_root = project_root
        self._process: asyncio.subprocess.Process | None = None
        self._request_id: int = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._diagnostics: dict[str, list[Diagnostic]] = {}
        self._diag_seq: dict[str, int] = {}  # path → publishDiagnostics received
        self._open_files: dict[str, int] = {}  # path → version
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._initialized: bool = False
        self._server_capabilities: dict[str, Any] = {}
        #: Set when the stdout reader loop exits for ANY reason — EOF (server
        #: died) or a malformed frame. Part of ``is_alive``: a client whose
        #: reader is gone can never answer another request, and before this
        #: flag existed it kept reporting alive while every call waited out
        #: the full 30 s timeout. The orchestrator reuses clients gated on
        #: ``is_alive``, so this flag is also what makes it respawn instead.
        self._reader_dead: bool = False

    @property
    def is_alive(self) -> bool:
        return (
            self._process is not None
            and self._process.returncode is None
            and self._initialized
            and not self._reader_dead
        )

    # -- lifecycle ------------------------------------------------

    async def start(self) -> None:
        """Spawn the server process and perform the LSP initialize handshake."""
        self._process = await asyncio.create_subprocess_exec(
            *self.server_def.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.project_root),
            # Own session, so it never holds a controlling terminal: if the daemon was started in a terminal, a
            # language server must not be able to type into it. (Interactive `oara` starts no language server.)
            start_new_session=True,
        )
        self._reader_task = asyncio.create_task(self._reader_loop())
        # Every language server logs to stderr. A PIPE nobody reads fills at
        # 64 KiB and blocks the server mid-write — it stops answering stdout
        # too, so every later LSP call waits out the full 30 s timeout while
        # the process still looks alive. Drain it continuously; the lines are
        # the server's own diagnostics, so keep them in our log at debug.
        self._stderr_task = asyncio.create_task(self._stderr_loop())

        root_uri = _path_to_uri(self.project_root)
        result = await self._send_request("initialize", {
            "processId": self._process.pid,
            "rootUri": root_uri,
            "workspaceFolders": [{"name": "workspace", "uri": root_uri}],
            "capabilities": {
                "textDocument": {
                    "synchronization": {"didOpen": True, "didChange": True},
                    "publishDiagnostics": {"versionSupport": True},
                    "hover": {"contentFormat": ["plaintext", "markdown"]},
                    "definition": {},
                    "references": {},
                    "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                    "rename": {"prepareSupport": False},
                },
                "workspace": {
                    "workspaceFolders": True,
                    "configuration": True,
                },
            },
            "initializationOptions": self.server_def.initialization_options or {},
        })
        self._server_capabilities = (result or {}).get("capabilities", {})

        self._send_notification("initialized", {})

        # Send config if server definition provides initialization options
        if self.server_def.initialization_options:
            self._send_notification(
                "workspace/didChangeConfiguration",
                {"settings": self.server_def.initialization_options},
            )

        self._initialized = True
        log.info(
            "LSP server started: %s (root=%s)",
            self.server_def.language_id,
            self.project_root,
        )

    async def stop(self) -> None:
        """Gracefully shut down the server."""
        if self._process and self._initialized:
            try:
                await asyncio.wait_for(
                    self._send_request("shutdown", None), timeout=5,
                )
                self._send_notification("exit", None)
            except Exception:
                log.debug("LSP shutdown handshake failed", exc_info=True)

        if self._reader_task:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass

        if self._stderr_task:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except asyncio.CancelledError:
                pass

        if self._process:
            try:
                self._process.kill()
                await self._process.wait()
            except Exception:
                pass

        self._initialized = False
        log.info("LSP server stopped: %s", self.server_def.language_id)

    # -- document notifications -----------------------------------

    async def did_open(self, filepath: str | Path) -> None:
        """Notify the server a document was opened (full content sync)."""
        path = str(as_given(filepath))
        # Read through no link (security/safe_fs.py, GHSA-wgcv-xw9m-9q9q): the text goes to the language server.
        content = safe_fs.read_text(Path(path), errors="replace")
        uri = _path_to_uri(path)
        ext = Path(path).suffix.lower()
        lang_id = EXTENSION_TO_LANGUAGE.get(ext, "plaintext")

        if path in self._open_files:
            # Already open — send didChange with new content
            self._open_files[path] += 1
            self._send_notification("textDocument/didChange", {
                "textDocument": {"uri": uri, "version": self._open_files[path]},
                "contentChanges": [{"text": content}],
            })
        else:
            self._open_files[path] = 0
            self._send_notification("textDocument/didOpen", {
                "textDocument": {
                    "uri": uri,
                    "languageId": lang_id,
                    "version": 0,
                    "text": content,
                },
            })

    async def did_change(self, filepath: str | Path) -> None:
        """Notify the server a document changed on disk."""
        path = str(as_given(filepath))
        if path not in self._open_files:
            await self.did_open(filepath)
            return
        # Read through no link (security/safe_fs.py, GHSA-wgcv-xw9m-9q9q): the text goes to the language server.
        content = safe_fs.read_text(Path(path), errors="replace")
        self._open_files[path] += 1
        self._send_notification("textDocument/didChange", {
            "textDocument": {
                "uri": _path_to_uri(path),
                "version": self._open_files[path],
            },
            "contentChanges": [{"text": content}],
        })

    async def did_close(self, filepath: str | Path) -> None:
        """Notify the server a document was closed."""
        path = str(as_given(filepath))
        self._open_files.pop(path, None)
        self._send_notification("textDocument/didClose", {
            "textDocument": {"uri": _path_to_uri(path)},
        })

    # -- protocol methods -----------------------------------------

    async def get_definition(
        self, filepath: str, line: int, col: int,
    ) -> list[Location]:
        """Get definition location(s). Line/col are 1-indexed."""
        await self.did_open(filepath)
        result = await self._send_request("textDocument/definition", {
            "textDocument": {"uri": _path_to_uri(filepath)},
            "position": {"line": line - 1, "character": col - 1},
        })
        return _parse_locations(result)

    async def get_references(
        self, filepath: str, line: int, col: int,
    ) -> list[Location]:
        """Get all references. Line/col are 1-indexed."""
        await self.did_open(filepath)
        result = await self._send_request("textDocument/references", {
            "textDocument": {"uri": _path_to_uri(filepath)},
            "position": {"line": line - 1, "character": col - 1},
            "context": {"includeDeclaration": True},
        })
        return _parse_locations(result)

    async def get_hover(
        self, filepath: str, line: int, col: int,
    ) -> HoverInfo | None:
        """Get hover information (type, docs). Line/col are 1-indexed."""
        await self.did_open(filepath)
        result = await self._send_request("textDocument/hover", {
            "textDocument": {"uri": _path_to_uri(filepath)},
            "position": {"line": line - 1, "character": col - 1},
        })
        if not result or "contents" not in result:
            return None
        contents = result["contents"]
        if isinstance(contents, str):
            return HoverInfo(contents=contents)
        if isinstance(contents, dict):
            return HoverInfo(contents=contents.get("value", str(contents)))
        if isinstance(contents, list):
            parts = []
            for item in contents:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("value", ""))
            return HoverInfo(contents="\n".join(parts))
        return HoverInfo(contents=str(contents))

    async def get_diagnostics(
        self, filepath: str, *, wait_s: float | None = None,
    ) -> list[Diagnostic] | None:
        """Diagnostics the server published for a file, or ``None`` if it published none.

        ``[]`` and ``None`` are different answers: ``[]`` is the server saying
        the file is clean, ``None`` is the server not having said anything.

        With *wait_s*, the file's current content is sent first and the call
        waits up to that long for a publish newer than the call, so the answer
        describes what is on disk now rather than an earlier version.
        """
        path = str(as_given(filepath))
        if wait_s is not None:
            seen = self._diag_seq.get(path, 0)
            await self.did_open(path)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + wait_s
            while self._diag_seq.get(path, 0) <= seen:
                if not self.is_alive:
                    raise LSPError({"message": "server stopped while waiting for diagnostics"})
                if loop.time() >= deadline:
                    return None
                await asyncio.sleep(0.05)
        if path not in self._diagnostics:
            return None
        return list(self._diagnostics[path])

    async def get_document_symbols(self, filepath: str) -> list[DocumentSymbol]:
        """Get document symbols (outline)."""
        await self.did_open(filepath)
        result = await self._send_request("textDocument/documentSymbol", {
            "textDocument": {"uri": _path_to_uri(filepath)},
        })
        if not result:
            return []
        return _parse_symbols(result)

    async def rename_symbol(
        self, filepath: str, line: int, col: int, new_name: str,
    ) -> dict[str, list[dict]]:
        """Rename a symbol across the workspace. Returns a workspace edit.

        Line/col are 1-indexed. Returns ``{path: [{range, newText}]}``.
        """
        await self.did_open(filepath)
        result = await self._send_request("textDocument/rename", {
            "textDocument": {"uri": _path_to_uri(filepath)},
            "position": {"line": line - 1, "character": col - 1},
            "newName": new_name,
        })
        if not result:
            return {}
        return _parse_workspace_edit(result)

    # -- JSON-RPC transport ---------------------------------------

    async def _send_request(self, method: str, params: Any) -> Any:
        """Send a request and wait for the response."""
        if not self._process or self._process.returncode is not None:
            raise LSPError({"message": "Server process not running"})
        self._request_id += 1
        rid = self._request_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[rid] = future

        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        self._write_message(msg)

        try:
            return await asyncio.wait_for(future, timeout=30)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            raise LSPError({"message": f"Request timed out: {method}"})

    def _send_notification(self, method: str, params: Any) -> None:
        """Send a notification (no response expected)."""
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write_message(msg)

    def _write_message(self, msg: dict) -> None:
        """Write a JSON-RPC message with Content-Length framing."""
        if not self._process or not self._process.stdin:
            return
        body = json.dumps(msg).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self._process.stdin.write(header + body)

    async def _stderr_loop(self) -> None:
        """Drain the server's stderr so its 64 KiB pipe buffer never fills.

        A language server that blocks writing to a full stderr pipe stops
        reading stdin and stops answering on stdout — an undrained PIPE turns
        a chatty server into a dead one. Lines are logged at debug: they are
        the server's own diagnostics, useful when an LSP call misbehaves.
        """
        assert self._process is not None
        stream = self._process.stderr
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    return  # EOF — server exited
                log.debug(
                    "LSP stderr (%s): %s",
                    self.server_def.language_id,
                    line.decode("utf-8", errors="replace").rstrip(),
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("LSP stderr drain ended", exc_info=True)

    async def _reader_loop(self) -> None:
        """Read and dispatch messages from the server's stdout."""
        assert self._process and self._process.stdout
        reader = self._process.stdout
        try:
            while True:
                # Read headers until blank line
                content_length = 0
                while True:
                    line = await reader.readline()
                    if not line:
                        return  # EOF — server died
                    decoded = line.decode("ascii", errors="replace").strip()
                    if not decoded:
                        break
                    if decoded.lower().startswith("content-length:"):
                        content_length = int(decoded.split(":", 1)[1].strip())

                if content_length == 0:
                    continue

                body = await reader.readexactly(content_length)
                try:
                    msg = json.loads(body)
                except json.JSONDecodeError:
                    log.warning("LSP: invalid JSON from server")
                    continue

                if "id" in msg and "method" not in msg:
                    # Response to our request
                    rid = msg["id"]
                    future = self._pending.pop(rid, None)
                    if future and not future.done():
                        if "error" in msg:
                            future.set_exception(LSPError(msg["error"]))
                        else:
                            future.set_result(msg.get("result"))
                elif "method" in msg and "id" not in msg:
                    # Server notification
                    self._handle_notification(msg["method"], msg.get("params", {}))
                elif "method" in msg and "id" in msg:
                    # Server-to-client request — acknowledge with null
                    self._write_message({
                        "jsonrpc": "2.0", "id": msg["id"], "result": None,
                    })
        except asyncio.CancelledError:
            raise
        except asyncio.IncompleteReadError:
            log.warning(
                "LSP reader (%s): server closed stdout mid-frame",
                self.server_def.language_id,
            )
        except Exception:
            log.warning(
                "LSP reader (%s): loop died — client marked not-alive",
                self.server_def.language_id, exc_info=True,
            )
        finally:
            # The reader is gone: no response can ever arrive again. Mark the
            # client dead so is_alive is False (the orchestrator will respawn
            # instead of reusing a corpse), and fail every waiter with an
            # LSPError they can catch. cancel() was the old behaviour and it
            # leaked CancelledError — a BaseException — through the callers'
            # `except Exception` handlers and aborted the whole user turn.
            # A deliberate stop() cancels the TASK; CancelledError re-raises
            # through here (finally still runs), leaving the dying client
            # marked dead and its waiters holding a catchable LSPError —
            # correct, because the client is going away either way.
            self._reader_dead = True
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(
                        LSPError({"message": "LSP server connection lost"}),
                    )
            self._pending.clear()

    def _handle_notification(self, method: str, params: dict) -> None:
        """Handle server-to-client notifications."""
        if method == "textDocument/publishDiagnostics":
            uri = params.get("uri", "")
            path = _uri_to_path(uri)
            self._diagnostics[path] = [
                Diagnostic(
                    path=path,
                    line=d["range"]["start"]["line"] + 1,
                    col=d["range"]["start"]["character"] + 1,
                    severity=d.get("severity", 1),
                    message=d.get("message", ""),
                    source=d.get("source", ""),
                )
                for d in params.get("diagnostics", [])
            ]
            self._diag_seq[path] = self._diag_seq.get(path, 0) + 1


# ------------------------------------------------------------------
# Response parsers
# ------------------------------------------------------------------

def _parse_locations(result: Any) -> list[Location]:
    """Parse definition/references response into Location list."""
    if result is None:
        return []
    if isinstance(result, dict):
        result = [result]
    locations: list[Location] = []
    for item in result:
        if "targetUri" in item:
            # LocationLink
            uri = item["targetUri"]
            pos = item.get("targetSelectionRange", item.get("targetRange", {})).get("start", {})
        elif "uri" in item:
            # Location
            uri = item["uri"]
            pos = item.get("range", {}).get("start", {})
        else:
            continue
        locations.append(Location(
            path=_uri_to_path(uri),
            line=pos.get("line", 0) + 1,
            col=pos.get("character", 0) + 1,
        ))
    return locations


def _parse_symbols(result: list) -> list[DocumentSymbol]:
    """Parse documentSymbol response."""
    symbols: list[DocumentSymbol] = []
    for item in result:
        if "range" in item:
            # Hierarchical DocumentSymbol
            children = _parse_symbols(item.get("children", []))
            symbols.append(DocumentSymbol(
                name=item["name"],
                kind=item.get("kind", 0),
                range_start_line=item["range"]["start"]["line"] + 1,
                range_end_line=item["range"]["end"]["line"] + 1,
                detail=item.get("detail", ""),
                children=children,
            ))
        elif "location" in item:
            # Flat SymbolInformation
            loc = item["location"]
            rng = loc.get("range", {})
            symbols.append(DocumentSymbol(
                name=item["name"],
                kind=item.get("kind", 0),
                range_start_line=rng.get("start", {}).get("line", 0) + 1,
                range_end_line=rng.get("end", {}).get("line", 0) + 1,
                detail=item.get("containerName", ""),
            ))
    return symbols


def _parse_workspace_edit(result: dict) -> dict[str, list[dict]]:
    """Parse workspace/edit into ``{path: [{range, newText}]}``."""
    edits_by_file: dict[str, list[dict]] = {}
    changes = result.get("changes", {})
    for uri, edits in changes.items():
        path = _uri_to_path(uri)
        edits_by_file[path] = [
            {
                "start_line": e["range"]["start"]["line"] + 1,
                "end_line": e["range"]["end"]["line"] + 1,
                "newText": e.get("newText", ""),
            }
            for e in edits
        ]

    # documentChanges format
    for doc_change in result.get("documentChanges", []):
        if "textDocument" not in doc_change:
            continue
        path = _uri_to_path(doc_change["textDocument"]["uri"])
        edits_by_file[path] = [
            {
                "start_line": e["range"]["start"]["line"] + 1,
                "end_line": e["range"]["end"]["line"] + 1,
                "newText": e.get("newText", ""),
            }
            for e in doc_change.get("edits", [])
        ]
    return edits_by_file
