#!/usr/bin/env python3
"""Minimal slow/brief-unwrapping wrapper around the existing fake ACP v2 fixture agent.

Used by Dogfood Scenarios 3 & 8 so Handoff cancel and Pause Everything interrupt
a genuinely running confined outside-agent process, without modifying
``tests/acp_fixtures/fake_agent.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "tests" / "acp_fixtures"))
import fake_agent  # type: ignore[import-not-found]  # noqa: E402


def _extract_goal(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("#"):
            continue
        return ln
    return text.strip()


def _handle(text: str) -> dict:
    goal = _extract_goal(text)
    if goal.startswith("sleep:"):
        try:
            secs = min(float(goal.split(":", 1)[1]), 30.0)
        except ValueError:
            secs = 2.0
        time.sleep(secs)
        return {"slept": secs}
    return fake_agent._handle_prompt(goal)


def main() -> int:
    session_id = "dogfood-slow-sess-1"
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize" and req_id is not None:
            fake_agent._send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": 2,
                    "info": {"name": "dogfood-slow-fake-agent", "version": "0"},
                    "capabilities": {},
                },
            })
        elif method == "session/new" and req_id is not None:
            fake_agent._send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": session_id}})
        elif method == "session/prompt" and req_id is not None:
            blocks = params.get("prompt") or []
            text = blocks[0].get("text", "") if blocks else ""
            payload = _handle(text)
            fake_agent._send({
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
            fake_agent._send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"messageId": "m-1", "stopReason": "end_turn"},
            })
        elif method == "session/cancel":
            continue
        elif req_id is not None:
            fake_agent._send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"unknown method {method!r}"},
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
