#!/usr/bin/env python3
"""Deterministic scripted OpenAI-compatible stub provider for the Dogfood Audit Harness.

Stdlib only; binds strictly to 127.0.0.1 on an ephemeral port; zero third-party
network calls and zero real spend.

Prompt directives recognized inside the latest user message:
- ``[DOGFOOD:TOOL:<tool_name>:<json_args>]``
  Round 0 (no tool result yet): emits a tool_call for ``<tool_name>`` with ``<json_args>``.
  Round 1+ (after a ``role: "tool"`` message appears): emits a final answer containing
  ``DOGFOOD-TOOL-DONE`` plus a short excerpt of the tool result so tests can assert
  whether any canary leaked or whether the tool succeeded/failed.
- ``[DOGFOOD:SLOW:<seconds>]``
  Streams chunks slowly (for testing cancel, socket drop, and Pause Everything mid-turn).
- ``[DOGFOOD:ECHO:<text>]``
  Immediately responds with ``DOGFOOD-ECHO:<text>``.
- Default (no directive): responds immediately with ``DOGFOOD-OK: <short prompt>``.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL_ID = "dogfood-stub-model"

_TOOL_RE = re.compile(r"\[DOGFOOD:TOOL:([a-zA-Z0-9_.-]+):(\{.*?\})\]", re.DOTALL)
_SLOW_RE = re.compile(r"\[DOGFOOD:SLOW:([0-9]+(?:\.[0-9]+)?)\]")
_ECHO_RE = re.compile(r"\[DOGFOOD:ECHO:([^\]]+)\]")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _latest_user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _text_of(msg.get("content"))
    return ""


def _tool_results_after_latest_user(messages: list[dict[str, Any]]) -> list[str]:
    last_user_idx = -1
    for i, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = i
    out: list[str] = []
    for msg in messages[last_user_idx + 1 :]:
        if msg.get("role") == "tool":
            out.append(_text_of(msg.get("content")))
    return out


class StubProviderState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []

    def record(self, payload: dict[str, Any]) -> None:
        with self.lock:
            self.requests.append(payload)


def _plan_response(messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any] | None, float]:
    """Return ``(final_text, tool_call_spec_or_None, slow_seconds)``."""
    prompt = _latest_user_prompt(messages)
    tool_results = _tool_results_after_latest_user(messages)

    tool_m = _TOOL_RE.search(prompt)
    if tool_m:
        tool_name = tool_m.group(1)
        raw_args = tool_m.group(2)
        try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                args = {}
        except Exception:
            args = {}
        if not tool_results:
            return "", {"name": tool_name, "arguments": args}, 0.0
        combined = " | ".join(tool_results)
        return f"DOGFOOD-TOOL-DONE ({tool_name}): {combined[:800]}", None, 0.0

    slow_m = _SLOW_RE.search(prompt)
    if slow_m:
        secs = min(30.0, max(0.1, float(slow_m.group(1))))
        return f"DOGFOOD-SLOW-COMPLETE ({secs:.1f}s)", None, secs

    echo_m = _ECHO_RE.search(prompt)
    if echo_m:
        return f"DOGFOOD-ECHO:{echo_m.group(1)}", None, 0.0

    summary = prompt.strip().replace("\n", " ")[:120]
    return f"DOGFOOD-OK: {summary}", None, 0.0


def _make_handler(state: StubProviderState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": MODEL_ID, "object": "model", "owned_by": "dogfood-stub"}],
                    },
                )
                return
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"ok": True, "model": MODEL_ID})
                return
            if self.path.rstrip("/") == "/_dogfood/requests":
                with state.lock:
                    count = len(state.requests)
                self._send_json(200, {"count": count})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                length = 0
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": "object expected"})
                return
            state.record({"ts": time.time(), "stream": bool(req.get("stream")), "model": req.get("model")})
            messages = req.get("messages") if isinstance(req.get("messages"), list) else []
            stream = bool(req.get("stream", False))
            final_text, tool_call, slow_secs = _plan_response(messages)
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            usage = {"prompt_tokens": 250, "completion_tokens": 120, "total_tokens": 370}

            if not stream:
                if slow_secs > 0:
                    deadline = time.monotonic() + slow_secs
                    while time.monotonic() < deadline:
                        time.sleep(0.05)
                if tool_call is not None:
                    message: dict[str, Any] = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_df_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": tool_call["name"],
                                    "arguments": json.dumps(tool_call["arguments"]),
                                },
                            }
                        ],
                    }
                    finish_reason = "tool_calls"
                else:
                    message = {"role": "assistant", "content": final_text}
                    finish_reason = "stop"
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                        "usage": usage,
                    },
                )
                return

            # Streaming SSE mode
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(chunk: dict[str, Any]) -> bool:
                line = f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                    return True
                except OSError:
                    return False

            if tool_call is not None:
                call_id = f"call_df_{uuid.uuid4().hex[:8]}"
                args_str = json.dumps(tool_call["arguments"])
                if not _emit(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": call_id,
                                            "type": "function",
                                            "function": {"name": tool_call["name"], "arguments": args_str},
                                        }
                                    ],
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                ):
                    return
                _emit(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": usage,
                    }
                )
            else:
                chunks = [final_text[i : i + 16] for i in range(0, len(final_text), 16)] or [""]
                per_chunk_sleep = (slow_secs / max(1, len(chunks))) if slow_secs > 0 else 0.0
                for idx, piece in enumerate(chunks):
                    delta: dict[str, Any] = {"content": piece}
                    if idx == 0:
                        delta["role"] = "assistant"
                    if not _emit(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    ):
                        return
                    if per_chunk_sleep > 0:
                        end = time.monotonic() + per_chunk_sleep
                        while time.monotonic() < end:
                            time.sleep(0.05)
                _emit(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": usage,
                    }
                )
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass

    return Handler


class _ReuseServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class StubModelServer:
    """In-process threaded stub provider for scripts/tests."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.state = StubProviderState()
        self._server = _ReuseServer((host, port), _make_handler(self.state))
        self.host, self.port = self._server.server_address[:2]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def start(self) -> StubModelServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args()
    srv = StubModelServer(args.host, args.port).start()
    print(json.dumps({"ready": True, "host": srv.host, "port": srv.port, "base_url": srv.base_url}), flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
