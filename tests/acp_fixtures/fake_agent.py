#!/usr/bin/env python3
"""Minimal fake ACP v2 agent for confinement tests (env canary, file floors, child process kill).

Speaks NDJSON JSON-RPC 2.0 over stdio. Never performs network calls; only runs
local inspection commands requested by ``tests/test_acp_client.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_CHILDREN: list[subprocess.Popen[bytes]] = []


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _handle_prompt(text: str) -> dict:
    if text == "env":
        return {"env": dict(os.environ), "pid": os.getpid(), "pgid": os.getpgrp()}
    if text.startswith("read:"):
        target = Path(text[len("read:") :])
        try:
            data = target.read_text(encoding="utf-8")
            return {"ok": True, "data": data}
        except OSError as exc:
            return {"ok": False, "error": type(exc).__name__, "errno": exc.errno}
    if text.startswith("write:"):
        target = Path(text[len("write:") :])
        try:
            target.write_text("written-by-fake-agent\n", encoding="utf-8")
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": type(exc).__name__, "errno": exc.errno}
    if text == "spawn_child":
        # Deliberately stays in the same process group (no start_new_session) so group kill must reap it.
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _CHILDREN.append(child)
        return {"pid": os.getpid(), "pgid": os.getpgrp(), "child_pid": child.pid}
    return {"echo": text}


def main() -> int:
    session_id = "fake-sess-1"
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize" and req_id is not None:
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": 2,
                    "info": {"name": "fake-acp-agent", "version": "0"},
                    "capabilities": {},
                },
            })
        elif method == "session/new" and req_id is not None:
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": session_id}})
        elif method == "session/prompt" and req_id is not None:
            blocks = params.get("prompt") or []
            text = blocks[0].get("text", "") if blocks else ""
            payload = _handle_prompt(text)
            _send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": json.dumps(payload)},
                    },
                },
            })
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"messageId": "m-1", "stopReason": "end_turn"},
            })
        elif method == "session/cancel":
            # Notification — no response.
            continue
        elif req_id is not None:
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"unknown method {method!r}"},
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
