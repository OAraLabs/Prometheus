#!/usr/bin/env python3
"""Minimal fake ACP v2 agent for confinement tests (env canary, file floors, child process kill).

Speaks NDJSON JSON-RPC 2.0 over stdio. Never performs network calls; only runs
local inspection commands requested by ``tests/test_acp_client.py``.
"""

from __future__ import annotations

import json
import os
import socket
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
    if text.startswith("mkdir_write:"):
        target = Path(text[len("mkdir_write:") :])
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("written-by-fake-agent\n", encoding="utf-8")
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": type(exc).__name__, "errno": exc.errno}
    if text.startswith("connect_unix:"):
        sock_path = text[len("connect_unix:") :]
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(1.0)
            s.connect(sock_path)
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": type(exc).__name__, "errno": exc.errno}
        finally:
            s.close()
    if text.startswith("scan_proc:"):
        rest = text[len("scan_proc:") :]
        daemon_pid_str, _, canary = rest.partition(":")
        direct_ok = False
        direct_found = False
        try:
            raw = Path(f"/proc/{daemon_pid_str}/environ").read_bytes()
            direct_ok = True
            direct_found = canary.encode("utf-8") in raw
        except OSError:
            pass
        found_canary = direct_found
        scanned: list[str] = []
        proc_root = Path("/proc")
        if proc_root.is_dir():
            for entry in proc_root.iterdir():
                if not entry.name.isdigit():
                    continue
                scanned.append(entry.name)
                try:
                    raw = (entry / "environ").read_bytes()
                    if canary.encode("utf-8") in raw:
                        found_canary = True
                except OSError:
                    continue
        return {
            "direct_ok": direct_ok,
            "found_canary": found_canary,
            "scanned_pids": scanned,
        }
    if text == "run_ps":
        try:
            proc = subprocess.run(["/bin/ps", "-Eww"], capture_output=True, text=True, timeout=5)
            return {"ok": proc.returncode == 0, "rc": proc.returncode}
        except OSError as exc:
            return {"ok": False, "error": type(exc).__name__, "errno": exc.errno}
    if text.startswith("rename:"):
        rest = text[len("rename:") :]
        src, _, dst = rest.partition("->")
        try:
            os.rename(src, dst)
            return {"ok": True}
        except OSError as exc:
            return {"ok": False, "error": type(exc).__name__, "errno": exc.errno}
    if text == "spawn_child" or text.startswith("spawn_child:"):
        lockfile = text[len("spawn_child:") :] if text.startswith("spawn_child:") else ""
        if lockfile:
            # Acquire an exclusive flock on lockfile inside the child so the host test can
            # verify liveness/death even across --unshare-pid boundaries.
            helper = (
                "import fcntl, sys, time; "
                "f = open(sys.argv[1], 'w'); "
                "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); "
                "print('LOCKED', flush=True); "
                "time.sleep(60)"
            )
            child = subprocess.Popen(
                [sys.executable, "-c", helper, lockfile],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            assert child.stdout is not None
            child.stdout.readline()
        else:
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
