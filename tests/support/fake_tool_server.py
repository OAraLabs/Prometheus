"""A small OpenAI-compatible server on loopback, for ``providers.tool_check``: it answers a chat request the way a
real one does when tool calls work, and in each way they are known to go wrong. No model, no real server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

NAME = "get_city_weather"
ARGS = '{"city": "Paris"}'
RAW = f"<tool_call>\n<function={NAME}>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"


class FakeToolServer:
    """``mode`` says how it answers; ``requests`` is every request it got, as (path, body, headers)."""

    def __init__(self, mode: str = "works", *, models: list[dict[str, Any]] | None = None, port: int = 0) -> None:
        self.mode = mode
        self.models = models if models is not None else [{"id": "my-tune", "root": "/models/my-tune"}]
        self.requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                outer.requests.append((self.path, {}, dict(self.headers)))
                self._send(200, json.dumps({"object": "list", "data": outer.models}).encode())

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body, dict(self.headers)))
                status, message, finish = outer.answer(body)
                try:
                    if status != 200:
                        self._send(status, json.dumps({"error": {"message": "no", "code": status}}).encode())
                    elif body.get("stream"):
                        self._send(200, _stream(message, finish), "text/event-stream")
                    else:
                        choice = {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}
                        self._send(200, json.dumps({"choices": [choice]}).encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass   # the client stopped waiting

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def chats(self) -> list[dict[str, Any]]:
        return [body for path, body, _ in self.requests if path.endswith("/chat/completions")]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> FakeToolServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def answer(self, body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
        """(status, message, finish reason)"""
        mode, stream = self.mode, bool(body.get("stream"))
        if mode.startswith("http_"):          # the same status for every request: not about tools
            return int(mode[5:]), {}, ""
        if not body.get("tools"):
            return 200, {"content": "Hello."}, "stop"
        if mode.startswith("refuses_"):       # only for a request that offers a tool
            return int(mode[8:]), {}, ""
        if mode == "hangs":
            time.sleep(1.5)
        call = {"id": "c1", "type": "function", "function": {"name": NAME, "arguments": ARGS}}
        ok = {"content": None, "tool_calls": [call]}
        if mode.endswith("_stream_only"):     # plain is fine, streamed is not
            if not stream:
                return 200, ok, "tool_calls"
            mode = mode.removesuffix("_stream_only")
        changed = lambda **kw: {"content": None, "tool_calls": [{**call, "function": {**call["function"], **kw}}]}  # noqa: E731
        return 200, *{
            "works": (ok, "tool_calls"),
            "hangs": (ok, "tool_calls"),
            "works_after_planning_in_markup": ({**ok, "reasoning": f"I will write {RAW}"}, "tool_calls"),
            "raw_answer": ({"content": RAW}, "stop"),
            "raw_json_answer": ({"content": f'{{"name": "{NAME}", "arguments": {ARGS}}}'}, "stop"),
            "raw_call_answer": ({"content": f'[{NAME}(city="Paris")]'}, "stop"),
            "raw_reasoning": ({"content": None, "reasoning": RAW}, "stop"),
            "raw_reasoning_content": ({"content": None, "reasoning_content": RAW}, "stop"),
            "damaged": (changed(arguments='{"city": "Par'), "tool_calls"),
            "no_arguments": (changed(arguments=""), "tool_calls"),
            "name_twice": (changed(name=NAME + NAME), "tool_calls"),
            "cut_off": (changed(arguments='{"city": "Par'), "length"),
            "talks": ({"content": f"I would use the {NAME} tool for that."}, "stop"),
            "empty": ({"content": ""}, "stop"),
        }[mode]


def _stream(message: dict[str, Any], finish: str) -> bytes:
    """The message in small pieces: the arguments of a call arrive a few characters at a time."""
    deltas: list[dict[str, Any]] = []
    for field in ("reasoning", "reasoning_content", "content"):
        text = message.get(field) or ""
        deltas += [{field: text[i:i + 7]} for i in range(0, len(text), 7)]
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call["function"]
        deltas.append({"tool_calls": [{"index": i, "id": call["id"], "function": {"name": fn["name"], "arguments": ""}}]})
        deltas += [{"tool_calls": [{"index": i, "function": {"arguments": fn["arguments"][j:j + 4]}}]}
                   for j in range(0, len(fn["arguments"]), 4)]
    chunks = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
