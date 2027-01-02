"""One real daemon per engine, against a stand-in that answers the way that engine really answers.

The stand-in's identity pages, error bodies and
thinking switches are copied from recordings of the real servers with the full Prometheus prompt. Every check is something
a person would notice. A known gap is listed in ``GAPS`` and must FAIL (strict): the change that closes one has to delete
its name. The engines run at the same time, each with its own daemon, HOME and ports.

CI (stand-ins, no model):   pytest tests/test_engine_matrix.py -q
A real server, before a release:   python tests/test_engine_matrix.py --engine vllm --url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import secrets
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("websockets")
import yaml
from websockets.sync.client import connect

WINDOW = 131072
MODEL = "acme-support-12b-ft"  # a fine-tune no registry lists
RENAMED = "acme-support-12b-ft-v2"
CODE = "7731-KESTREL"
PAGE_TOKENS = 7000  # what the bakery page needed on the real servers
PAGE_CHARS = 6000  # less than this is not the page that was asked for
THINKS = 300  # tokens this model spends thinking when nobody switches it off
TEST_CALL_SECONDS = 3  # the daemon's own test call took 4 to 8 seconds on the real servers; the owner may write sooner

ENGINES = ("llama_cpp", "vllm", "tensorfold", "ollama", "lm_studio", "openai_compatible")


# ── the stand-in ─────────────────────────────────────────────────────────────


def pages(engine: str, model: str, window: int) -> dict[str, Any]:
    """GET (and Ollama's POST /api/show) pages, as each server answered. Anything not listed is that server's "not found"."""
    row: dict[str, Any] = {"id": model, "object": "model", "created": 1, "owned_by": engine}
    listing = {"object": "list", "data": [row]}
    if engine == "llama_cpp":
        row |= {"owned_by": "llamacpp", "meta": {"n_ctx": window, "n_ctx_train": 262144}}
        return {"/v1/models": listing, "/health": {"status": "ok"},
                "/props": {"default_generation_settings": {"n_ctx": window}, "total_slots": 4, "model_path": f"/m/{model}.gguf",
                           "modalities": {"vision": True}, "chat_template": "{{ tools }}{{ enable_thinking }}",
                           "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True}}}
    if engine == "vllm":
        row |= {"root": "/m", "parent": None, "max_model_len": window}
        return {"/v1/models": listing, "/version": {"version": "0.35.0rc1.dev928+g44d15cc43"}, "/health": b""}
    if engine == "tensorfold":
        row |= {"context_length": window, "max_model_len": window, "input_types": ["text", "image"], "reasoning": {"default_enabled": True},
                "capabilities": {"vision": True, "reasoning": True, "reasoning_optional": False, "thinking_switch": True, "thinking_applicable": True,
                                 "limits": {"context_window": window, "max_output_tokens": window - 1, "default_output_tokens": 4096, "tools": True}}}
        names = {"models": [{"name": model, "model": model}]}
        return {"/v1/models": listing, "/api/v0/models": listing, "/api/tags": names, "/api/ps": names, "/api/version": {"version": "1.4.2"},
                "/api/show": {"template": "{{ tools }}{{ enable_thinking }}"},
                "/health": {"status": "ok", "model": model, "model_ids": [model], "version": "1.4.2", "backend": "cuda"}}
    if engine == "lm_studio":  # lists every model on disk, loaded or not
        row["owned_by"] = "organization_owner"
        spare = {"id": "text-embedding-nomic-embed-text-v1.5", "object": "model"}
        native = {"id": model, "object": "model", "type": "vlm", "arch": "gemma4", "compatibility_type": "gguf", "state": "loaded",
                  "max_context_length": 262144, "loaded_context_length": window, "capabilities": ["tool_use"]}
        return {"/v1/models": listing | {"data": [row, spare | {"owned_by": "organization_owner"}]},
                "/api/v0/models": {"object": "list", "data": [native, spare | {"type": "embeddings", "state": "not-loaded", "max_context_length": 2048}]}}
    if engine == "ollama":
        tag = f"{model}:latest"
        details = {"family": "gemma4", "format": "gguf", "quantization_level": "Q8_0", "parameter_size": "11.9B"}
        return {"/v1/models": {"object": "list", "data": [row | {"id": tag, "owned_by": "library"}]}, "/api/version": {"version": "0.40.26"},
                "/api/tags": {"models": [{"name": tag, "model": tag, "details": details}]},
                "/api/ps": {"models": [{"name": tag, "model": tag, "details": details, "context_length": window}]},
                "/api/show": {"details": details, "capabilities": ["completion", "vision", "tools", "thinking"], "template": "{{ .Tools }}",
                              "thinking": {"values": [False, True], "default": True}, "model_info": {"gemma4.context_length": 262144}}}
    row.pop("owned_by")
    return {"/v1/models": listing}


def not_found(engine: str, method: str, path: str) -> tuple[int, Any]:
    if engine == "lm_studio":  # yes, 200
        return 200, {"error": f"Unexpected endpoint or method. ({method} {path})"}
    if engine == "ollama":
        return 404, b"404 page not found"
    if engine == "vllm":
        return 404, {"detail": "Not Found"}
    if engine == "tensorfold":
        return 404, {"error": {"message": f"unknown path {path}"}}
    return 404, {"error": {"message": "File Not Found", "type": "not_found_error", "code": 404}}


ANY_NAME = {"llama_cpp", "lm_studio", "tensorfold"}  # these answer as whatever is loaded, whatever name is asked for

# Which way of saying "don't think" each server obeys. The others are accepted and do nothing, except on the plain server, which
# refuses a field it doesn't know, as the OpenAI API does.
OBEYS = {"llama_cpp": {"chat_template_kwargs", "reasoning_effort"}, "vllm": {"chat_template_kwargs", "reasoning_effort"},
         "tensorfold": {"chat_template_kwargs", "reasoning_effort"}, "lm_studio": {"reasoning_effort"},
         "ollama": {"reasoning_effort"}, "openai_compatible": {"reasoning_effort"}}


def told_not_to_think(engine: str, body: dict[str, Any], native: bool) -> bool:
    if native:
        return body.get("think") is False
    ways = {"chat_template_kwargs": (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False,
            "reasoning_effort": body.get("reasoning_effort") == "none"}
    return any(said for way, said in ways.items() if way in OBEYS[engine])


def refusal(engine: str, kind: str, name: str = "", need: int = 0, window: int = 0) -> tuple[int, Any]:
    """The error bodies the real servers sent."""
    llama = {"error": {"code": 400, "message": f"request ({need} tokens) exceeds the available context size ({window} tokens), try increasing it",
                       "type": "exceed_context_size_error", "n_prompt_tokens": need, "n_ctx": window}}
    if kind == "field":
        return 400, {"error": {"message": f"Unrecognized request argument supplied: {name}", "type": "invalid_request_error", "param": None, "code": None}}
    if kind == "name":
        if engine == "ollama":
            return 404, {"error": f"model '{name}' not found"}
        if engine == "vllm":
            return 404, {"error": {"message": f"The model `{name}` does not exist.", "type": "NotFoundError", "param": "model", "code": 404}}
        return 404, {"error": {"message": f"The model `{name}` does not exist", "type": "invalid_request_error", "param": None, "code": "model_not_found"}}
    if engine == "llama_cpp":
        return 400, llama
    if engine == "lm_studio":  # the inner error arrives as a string
        return 400, {"error": f"Engine protocol predict request returned 400: {json.dumps(llama)}"}
    if engine == "vllm":
        return 400, {"error": {"type": "BadRequestError", "param": "input_tokens", "code": 400,
                               "message": f"This model's maximum context length is {window} tokens. However, your prompt contains at least {need} input tokens, "
                                          f"which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. (parameter=input_tokens, value={need})"}}
    if engine == "tensorfold":
        return 400, {"error": {"type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
                               "message": f"This server's maximum context length is {window} tokens, but the rendered prompt has {need} tokens and leaves no "
                                          "room for a reply, which exceeds the context window. Compact or shorten the conversation."}}
    return 400, {"error": {"message": f"This model's maximum context length is {window} tokens. However, your messages resulted in {need} tokens.",
                           "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}


@dataclass
class Reply:
    text: str = ""
    call: tuple[str, dict[str, Any]] | None = None
    tokens: int = 20


def script(messages: list[dict[str, Any]], tools: bool, space: Path) -> Reply:
    """What the model wants to say. Keyed on the same plain sentences a real model is given."""
    def flat(m: dict[str, Any]) -> str:
        c = m.get("content")
        return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))

    def use(name: str, args: dict[str, Any], tokens: int = 20) -> Reply:
        if tools:
            return Reply(call=(name, args), tokens=tokens)
        return Reply(f"```json\n{json.dumps({'name': name, 'arguments': args})}\n```", tokens=tokens)  # tools were only described in the prompt

    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    ask = flat(messages[users[-1]]) if users else ""
    results = [flat(m) for m in messages[(users[-1] if users else 0) + 1:] if m.get("role") == "tool"]
    pictured = any(m.get("images") for m in messages) or "image_url" in json.dumps(messages)
    if ask.startswith("Name this conversation"):
        return Reply("A short title")
    if "get_city_weather" in ask:  # the daemon's own test call (providers/tool_check.py)
        return use("get_city_weather", {"city": "Paris"})
    if "square in the middle" in ask:
        seen = pictured or "small yellow square" in json.dumps(messages)
        return Reply("Left red, right blue, square yellow." if seen else "I cannot see a picture.")
    if pictured:  # the side call that turns a picture into words for a model thought to be blind
        return Reply("The left half is red, the right half is blue, with a small yellow square in the middle.")
    if results:
        return Reply(f"Done. {results[-1][:200]}")
    if "door code" in ask:
        return use("read_file", {"path": str(space / "notes.txt")})
    if "bakery.html" in ask:
        return use("write_file", {"path": str(space / "bakery.html"), "content": "<html>" + "x" * 16000 + "</html>"}, PAGE_TOKENS)
    return Reply("Hello, I am here.")


class Server:
    """A stand-in for one engine, or (``relay``) a recorder in front of a real one. Both keep every model request."""

    def __init__(self, engine: str, relay: str | None = None) -> None:
        self.engine, self.relay = engine, (relay or "").rstrip("/")
        self.model, self.window, self.stream_error, self.blind = MODEL, WINDOW, False, False
        self.space = Path()
        self.gets: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self.owner_wrote = threading.Event()
        self.start()

    def start(self) -> None:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                outer.gets.append(self.path)
                outer.pass_on(self, None, {}) if outer.relay else outer.page(self)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                body = json.loads(raw or b"{}")
                if body.get("messages"):
                    body |= {"_path": self.path, "_at": time.time()}
                    outer.requests.append(body)
                if outer.relay:
                    outer.pass_on(self, raw, body)
                elif not body.get("messages"):
                    outer.page(self)
                else:
                    outer.answer(self, body)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.http.shutdown()
        self.http.server_close()

    def restart(self, **changes: Any) -> None:
        """The server is back with another model or window. It keeps its socket: a port given up for a moment can be taken
        by any other server or connection, and every request here has a connection of its own anyway."""
        for key, value in changes.items():
            setattr(self, key, value)

    # -- answers --

    @staticmethod
    def size(body: dict[str, Any]) -> int:
        return len(json.dumps(body["messages"])) // 4 + len(json.dumps(body.get("tools") or [])) // 4

    @staticmethod
    def send(h: BaseHTTPRequestHandler, status: int, body: Any, kind: str = "application/json") -> None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        h.send_response(status)
        h.send_header("content-type", kind)
        h.send_header("content-length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def page(self, h: BaseHTTPRequestHandler) -> None:
        path = h.path.split("?")[0]
        body = pages(self.engine, self.model, self.window).get(path)
        self.send(h, *((200, body) if body is not None else not_found(self.engine, h.command, path)))

    def pass_on(self, h: BaseHTTPRequestHandler, raw: bytes | None, row: dict[str, Any]) -> None:
        req = urllib.request.Request(self.relay + h.path, data=raw, method=h.command, headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as up:
                h.send_response(up.status)
                h.send_header("content-type", up.headers.get("content-type", "application/json"))
                h.end_headers()
                seen = b""
                while chunk := up.read1(65536):
                    seen += chunk
                    h.wfile.write(chunk)
                    h.wfile.flush()
            row["_thought"] = bool(re.search(rb'"(?:reasoning_content|reasoning|thinking)":\s*"[^"]', seen))
            row["_cut"] = bool(re.search(rb'"(?:finish_reason|done_reason)":\s*"length"', seen))
            row["_said"] = bool(re.search(rb'"content":\s*"[^"]|"tool_calls":\s*\[\s*\{', seen))
        except urllib.error.HTTPError as exc:
            self.send(h, exc.code, exc.read())
        except (urllib.error.URLError, ConnectionError):
            h.close_connection = True  # the real server is down, or the daemon stopped reading: hang up, as a dead server does

    def answer(self, h: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
        native = h.path == "/api/chat"
        opts = body.get("options") or {}
        name, cap = str(body.get("model")), int(body.get("max_tokens") or opts.get("num_predict") or 4096)
        served = {self.model, f"{self.model}:latest"}
        if self.engine == "openai_compatible" and "chat_template_kwargs" in body:
            return self.send(h, *refusal(self.engine, "field", name="chat_template_kwargs"))
        if self.engine not in ANY_NAME and name and name not in served:
            return self.send(h, *refusal(self.engine, "name", name=name))
        need = self.size(body)
        if self.engine == "lm_studio" and need > self.window:  # drops old messages, answers 200; refuses only when the newest message can't fit either
            messages, kept = body["messages"], [body["messages"][0], body["messages"][-1]]
            if len(messages) > 2 and self.size(body | {"messages": kept}) <= self.window:
                body["_dropped"], need = len(messages) - 2, self.size(body | {"messages": kept})
        if need + (cap if self.engine == "tensorfold" else 0) > self.window and not native:
            status, refused = refusal(self.engine, "long", need=need, window=self.window)
            if self.engine == "tensorfold" and body.get("stream"):  # its status is already 200 when it finds out
                return self.send(h, 200, f"data: {json.dumps(refused)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")
            return self.send(h, status, refused)
        sent = json.dumps(body["messages"])
        if '"image_url"' in sent or '"images"' in sent:
            if self.blind:
                return self.send(h, 400, {"error": {"message": "this server accepts text parts only; image, audio and video inputs are unsupported", "type": "invalid_request_error"}})
            if self.engine == "ollama" and not name:
                return self.send(h, 400, {"error": "model is required"})
        want = script(body["messages"], bool(body.get("tools")), self.space)
        if want.call and want.call[0] == "get_city_weather":
            self.owner_wrote.wait(40)  # on a slow machine the owner writes later; "before the test call is over" stays true
            time.sleep(TEST_CALL_SECONDS)
        elif DOOR in sent:
            self.owner_wrote.set()
        thinks = 0 if told_not_to_think(self.engine, body, native) else THINKS
        spent, cut = min(cap, thinks + want.tokens), thinks + want.tokens > cap
        said = cap > thinks and want
        body |= {"_thought": bool(thinks), "_said": bool(said), "_cut": cut}
        if self.stream_error:
            message = {"error": {"message": "CUDA out of memory", "type": "server_error", "code": 500}}
            if native:
                return self.send(h, 200, b'{"error": "CUDA out of memory"}\n', "application/x-ndjson")
            return self.send(h, 200, f"data: {json.dumps(message)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")
        out: list[dict[str, Any]] = []
        if thinks:
            out.append({"thinking": "hmm " * 20})
        if said and want.call and not (cut and native):
            args = json.dumps(want.call[1])
            out.append({"call": (want.call[0], args[: len(args) // 2] if cut else args)})
        elif said and not want.call:
            out.append({"text": want.text[: len(want.text) // 2] if cut else want.text})
        finish = "length" if cut else "tool_calls" if want.call else "stop"
        self.send(h, 200, self.native(out, finish, need, spent) if native else self.sse(body, out, finish, need, spent),
                  "application/x-ndjson" if native else "text/event-stream")

    def sse(self, body: dict[str, Any], out: list[dict[str, Any]], finish: str, need: int, spent: int) -> bytes:
        usage = {"prompt_tokens": need, "completion_tokens": spent, "total_tokens": need + spent}
        if not body.get("stream"):
            message = {"role": "assistant", "content": next((o["text"] for o in out if "text" in o), None)}
            if call := next((o["call"] for o in out if "call" in o), None):
                message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": call[0], "arguments": call[1]}}]
            return json.dumps({"model": self.model, "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}).encode()
        lines = []
        for part in out:
            if "thinking" in part:
                delta: dict[str, Any] = {"reasoning" if self.engine == "vllm" else "reasoning_content": part["thinking"]}
            elif "text" in part:
                delta = {"content": part["text"]}
            else:
                delta = {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": part["call"][0], "arguments": part["call"][1]}}]}
            lines.append({"model": self.model, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        lines.append({"model": self.model, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        lines.append({"model": self.model, "choices": [], "usage": usage})
        return "".join(f"data: {json.dumps(x)}\n\n" for x in lines).encode() + b"data: [DONE]\n\n"

    def native(self, out: list[dict[str, Any]], finish: str, need: int, spent: int) -> bytes:
        lines = []
        for part in out:
            message: dict[str, Any] = {"role": "assistant", "content": part.get("text", "")}
            if "thinking" in part:
                message["thinking"] = part["thinking"]
            if "call" in part:
                message["tool_calls"] = [{"function": {"name": part["call"][0], "arguments": json.loads(part["call"][1])}}]
            lines.append({"model": self.model, "message": message, "done": False})
        lines.append({"model": self.model, "message": {"role": "assistant", "content": ""}, "done": True,
                      "done_reason": "length" if finish == "length" else "stop", "prompt_eval_count": need, "eval_count": spent})
        return "".join(json.dumps(x) + "\n" for x in lines).encode()


# ── the daemon ───────────────────────────────────────────────────────────────


_given: set[int] = set()


def free_port() -> int:
    """A port for the daemon, which takes it a moment later. Below the ports that systems hand out by themselves (from
    32768 on), so no other server or connection gets it in between, and never the same one twice."""
    while True:
        port = 20_000 + secrets.randbelow(12_000)  # not ``random``: a seed would give two runs the same ports
        if port in _given:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        _given.add(port)
        return port


class Daemon:
    """A real `oara daemon` in a throwaway HOME, spoken to the way the apps do."""

    def __init__(self, home: Path, server: Server, model: str) -> None:
        self.home, self.server, self.name = home, server, server.engine
        self.api, self.ws = free_port(), free_port()
        self.space = home / ".prometheus" / "workspace"
        self.space.mkdir(parents=True)
        server.space = self.space
        (self.space / "notes.txt").write_text(f"Shopping: milk\nDoor code: {CODE}\n")
        base = f"http://127.0.0.1:{server.port}" + ("" if server.engine in ("llama_cpp", "ollama") else "/v1")
        self.config: dict[str, Any] = {  # what `oara setup` writes, on free ports
            "model": {"provider": server.engine, "base_url": base, "model": model},
            "context": {"effective_limit": 24000, "reserved_output": 2000}, "compaction": {"enabled": True},
            "gateway": {"telegram_enabled": False}, "coding": {"enabled": True},
            "web": {"enabled": True, "bind": "127.0.0.1", "api_port": self.api, "ws_port": self.ws},
            "network": {"home_network": False}, "discovery": {"enabled": False}, "push": {"enabled": False}}
        (home / ".prometheus" / "prometheus.yaml").write_text(yaml.safe_dump(self.config))
        self.proc: subprocess.Popen[bytes] | None = None
        self.log = home / "daemon.log"

    def env(self) -> dict[str, str]:
        keep = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "PYTHONPATH", "VIRTUAL_ENV")}
        return keep | {"HOME": str(self.home), "PROMETHEUS_CONFIG_DIR": str(self.home / ".prometheus"), "TERM": "dumb", "OARA_NO_BANNER": "1",
                       "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring"}

    def oara(self, *args: str, timeout: float = 300, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-m", "prometheus", *args], input=stdin, capture_output=True, text=True, timeout=timeout, check=False,
                              env=self.env(), cwd=self.space)

    def start(self) -> None:
        with self.log.open("ab") as out:
            self.proc = subprocess.Popen([sys.executable, "-m", "prometheus", "daemon"], stdout=out, stderr=subprocess.STDOUT,
                                         env=self.env(), cwd=self.space, start_new_session=True)
        end = time.time() + 90
        while time.time() < end:
            if self.proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.api}/api/status", timeout=2)
            except urllib.error.HTTPError:
                break
            except OSError:
                time.sleep(0.3)
            else:
                break
        assert self.proc.poll() is None and time.time() < end, self.log.read_text()[-3000:]
        self.token = next(x.strip() for x in self.oara("token", "show").stdout.splitlines() if x.strip())

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)

    def call(self, method: str, path: str, body: Any = None) -> Any:
        req = urllib.request.Request(f"http://127.0.0.1:{self.api}{path}", method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"authorization": f"Bearer {self.token}", "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)

    def say(self, session: str, message: str, *, picture: bytes | None = None, timeout: float = 600) -> str:
        """One message in, everything the person would read back out (reply, or the error they are shown)."""
        text = ""
        with connect(f"ws://127.0.0.1:{self.ws}", max_size=None) as ws:
            ws.send(json.dumps({"type": "auth", "token": self.token}))
            ws.recv(20)
            if picture:
                ws.send(json.dumps({"type": "chat_upload", "payload": {"session_id": session, "filename": "p.png", "mime_type": "image/png",
                                    "caption": message, "content_base64": base64.b64encode(picture).decode()}}))
            else:
                self.call("POST", "/api/chat/send", {"session_id": session, "message": message})
            end = time.time() + timeout
            while time.time() < end:
                event = json.loads(ws.recv(max(1.0, end - time.time())))
                data = event.get("payload") or {}
                if data.get("session_id") not in (session, None):
                    continue
                if event["type"] == "chat_delta":
                    text += data.get("content", "")
                elif event["type"] == "error":
                    return text + f" [error {data.get('kind')}: {data.get('message')} {data.get('hint')}]"  # no chat_done follows
                elif event["type"] in ("chat_done", "command_done"):
                    return text
                elif event["type"] == "chat_message" and data.get("role") == "assistant":
                    text += data.get("content") or ""
        raise AssertionError(f"no end of turn within {timeout}s: {text!r}")

    def chats(self, since: float) -> list[dict[str, Any]]:
        """Main chat requests: the ones with the full system prompt (side calls have a short one or none)."""
        return [r for r in self.server.requests if r["_at"] >= since and r["messages"][0]["role"] == "system" and len(str(r["messages"][0]["content"])) > 2000]


def cap(request: dict[str, Any]) -> int:
    return int(request.get("max_tokens") or (request.get("options") or {}).get("num_predict"))


def picture() -> bytes:
    rows = b"".join(b"\0" + b"".join(b"\xfa\xdc\0" if abs(x - 80) < 20 and abs(y - 50) < 20 else b"\xdc\x14\x14" if x < 80 else b"\x14\x28\xdc"
                                      for x in range(160)) for y in range(100))
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 160, 100, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


# ── the checks: each is one thing a person would notice ──────────────────────

DOOR = "Read notes.txt in your workspace and tell me the door code, exactly as written."
PAGE = ("Write a complete single-page website for a bakery, with all its CSS, a menu of 24 products with two-sentence descriptions, ten reviews "
        "and an FAQ of ten questions, and save it as bakery.html in your workspace in one go. Don't shorten anything.")
CHECKS: dict[str, Callable[[Daemon], None]] = {}
STANDIN_ONLY = {"renamed_model", "too_long", "window_is_back", "long_chat_in_a_smaller_window", "error_in_stream", "a_picture_nobody_could_see"}  # they change the server under the daemon
NOT_FOR = {("too_long", "ollama"), ("long_chat_in_a_smaller_window", "ollama")}  # Ollama never refuses: it uses the window Prometheus asks for (num_ctx) and drops the start of the rest


def check(fn: Callable[[Daemon], None]) -> Callable[[Daemon], None]:
    CHECKS[fn.__name__] = fn
    return fn


@check
def first_message_after_a_start(d: Daemon) -> None:
    """Must stay first: the owner writes before the daemon has finished finding out whether this model can call tools."""
    said = d.say("first", DOOR)
    assert CODE in said, said
    assert '"arguments"' not in said, f"the raw tool call was shown: {said[:120]}"


@check
def reads_a_file(d: Daemon) -> None:
    """Once the daemon knows the model can call tools: real calls, and nothing raw on the screen."""
    for turn in range(20):
        since = time.time()
        said = d.say(f"tool{turn}", DOOR)
        if d.chats(since)[0].get("tools"):
            break
        time.sleep(2)
    else:
        raise AssertionError("the model was never given real tools")
    assert CODE in said and '"arguments"' not in said, said


@check
def thinking_is_off(d: Daemon) -> None:
    """The owner turns thinking off in the app and writes: no restart. Set back to automatic, it is as it was."""
    try:
        now = d.call("PUT", "/api/model/thinking", {"thinking": "off"})
        assert (now["thinking"], now["restart_needed"]) == ("off", False), now
        since = time.time()
        d.say("think", "Hello there.")
        assert d.chats(since) and not any(r.get("_thought") for r in d.chats(since)), "the model was left thinking"
    finally:
        d.call("PUT", "/api/model/thinking", {"thinking": "auto"})


@check
def says_whether_thinking_can_be_switched(d: Daemon) -> None:
    """After the first replies the app can show the switch, or say why it has none."""
    for _ in range(60):
        now = d.call("GET", "/api/model/thinking")
        if now["switch"] != "unknown":
            break
        time.sleep(1)
    assert (now["switch"], now["default"]) == ("works", "on"), now


@check
def side_calls_get_an_answer(d: Daemon) -> None:
    """The chat title has 24 tokens to work with."""
    since = time.time()
    d.say("title", "Hello, please remember I like tea.")
    time.sleep(3)
    mains = d.chats(since)
    side = [r for r in d.server.requests if r["_at"] >= since and r not in mains and not r.get("tools")]
    assert side and all(r.get("_said") for r in side), [(cap(r), r.get("_said")) for r in side]


@check
def knows_its_window(d: Daemon) -> None:
    assert f"{d.server.window:,}" in d.say("window", "/context")


def whole_page(d: Daemon, page: Path, since: float) -> None:
    """The whole page is there, and it got there without a reply being cut. A model that is cut starts over, minutes later, with a shorter page
    that ends properly: on a real llama.cpp that looked like success."""
    text = page.read_text().rstrip() if page.exists() else ""
    cuts = sum(bool(r.get("_cut")) for r in d.chats(since))
    assert text.endswith("</html>") and len(text) >= PAGE_CHARS and not cuts, f"{len(text):,} characters, ends {text[-20:]!r}, {cuts} replies cut at the limit"


@check
def long_file_in_chat(d: Daemon) -> None:
    page = d.space / "bakery.html"
    page.unlink(missing_ok=True)
    since = time.time()
    d.say("page", PAGE)
    whole_page(d, page, since)


@check
def long_file_in_the_terminal(d: Daemon) -> None:
    page = d.space / "bakery.html"
    page.unlink(missing_ok=True)
    since = time.time()
    d.oara("--once", PAGE, timeout=900)
    whole_page(d, page, since)


@check
def coding_run_has_room(d: Daemon) -> None:
    repo = d.home / "repo"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    if not repo.exists():
        repo.mkdir()
        (repo / "a.py").write_text("x = 1\n")
        for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "start"]):
            subprocess.run([*git, *args], check=True, capture_output=True, env=d.env())
    since = time.time()
    d.oara("code", "--repo", str(repo), "--task", "Set x to 2 in a.py.", "--acceptance", "grep -q 2 a.py", "--max-rounds", "3")
    caps = {cap(r) for r in d.server.requests if r["_at"] >= since and len(r.get("tools") or []) > 1}
    assert caps and min(caps) > 4096, caps


@check
def sees_a_picture(d: Daemon) -> None:
    since = time.time()
    said = d.say("pic", "What colours are the left half, the right half and the square in the middle?", picture=picture()).lower()
    assert re.search(r"left[^\n]*\bred", said) and re.search(r"right[^\n]*\bblue", said) and "yellow" in said, said  # a blind model guesses these colours too, in the wrong places
    assert any("image_url" in json.dumps(r["messages"]) or any(m.get("images") for m in r["messages"]) for r in d.chats(since)), \
        "the chat got a description of the picture, not the picture"


@check
def a_picture_nobody_could_see(d: Daemon) -> None:
    """The server refuses pictures. The person gets an error, or the model is told: otherwise it makes the colours up (seen on a real server)."""
    d.server.blind, since = True, time.time()
    try:
        said = d.say("blind", "What colours are the left half, the right half and the square in the middle?", picture=picture())
        told = " ".join(str(m.get("content")) for m in d.chats(since)[-1]["messages"][-1:]).lower()
        assert "[error" in said or re.search(r"could not|couldn't|cannot|can't|not be (read|seen)|unavailable|no vision", told), told[:200]
    finally:
        d.server.blind = False


@check
def server_is_not_asked_for_props(d: Daemon) -> None:
    before = d.server.gets.count("/props")
    for _ in range(4):
        d.call("GET", "/api/backends?refresh=1")
    assert d.server.gets.count("/props") - before <= (99 if d.name == "llama_cpp" else 1)


@check
def renamed_model(d: Daemon) -> None:
    """The owner restarts the server with another fine-tune and keeps chatting."""
    d.server.restart(model=RENAMED)
    try:
        assert CODE in d.say("renamed", DOOR)
    finally:
        d.server.restart(model=MODEL)


@check
def error_in_stream(d: Daemon) -> None:
    d.server.stream_error = True
    try:
        assert "out of memory" in d.say("err", "Hello there.").lower()
    finally:
        d.server.stream_error = False


@check
def long_chat_in_a_smaller_window(d: Daemon) -> None:
    """The server comes back with a smaller window in the middle of a chat: it could take the newest message, but not the chat. It has to be shortened, not cut."""
    for turn in range(3):
        d.say("grown", f"Note {turn}, just say ok. " + "The door is green and the bell is old. " * 300)
    since = time.time()
    d.say("grown", "Hello there.")
    d.server.restart(window=Server.size(d.chats(since)[-1]) - 1500)
    try:
        since = time.time()
        said = d.say("grown", "Hello again.")
        assert "[error" not in said and "Hello" in said, said
        dropped = d.chats(since)[-1].get("_dropped")
        assert not dropped or "left out" in said, f"the server dropped {dropped} messages, and nobody was told"
    finally:
        d.server.restart(window=WINDOW)


@check
def too_long(d: Daemon) -> None:
    """The server comes back with a window that can't hold even one message."""
    d.server.restart(window=6000)
    try:
        said = d.say("long", "Hello there.")
        assert "too long" in said.lower() or "context window" in said.lower(), said
    finally:
        d.server.restart(window=WINDOW)


@check
def window_is_back(d: Daemon) -> None:
    """Must stay after too_long: the server has its full window again, and nobody restarted the daemon."""
    assert "Hello" in (said := d.say("back", "Hello there.")), said


# What does not work today, by check. Close one, delete its name here.
OPENAI_STYLE = {"vllm", "tensorfold", "lm_studio", "openai_compatible"}
GAPS: dict[str, set[str]] = {
    "first_message_after_a_start": OPENAI_STYLE,
    "knows_its_window": {"openai_compatible"},
    "long_file_in_chat": {"llama_cpp", "ollama", "openai_compatible"},
    "long_file_in_the_terminal": {"llama_cpp", "vllm", "ollama", "lm_studio", "openai_compatible"},
    "coding_run_has_room": set(ENGINES),
    "sees_a_picture": {"vllm", "ollama", "lm_studio", "openai_compatible"},
    "server_is_not_asked_for_props": {"vllm", "openai_compatible"},
    "renamed_model": {"vllm", "ollama", "openai_compatible"},
    "window_is_back": {"openai_compatible"},  # it publishes no window, so nothing says that it grew
}


def run_checks(engine: str, names: list[str], space: Path) -> dict[str, BaseException | None]:
    """What each check raised, None where it passed. A daemon that doesn't start is every check's failure."""
    results: dict[str, BaseException | None] = {}
    server = Server(engine)
    d = Daemon(space, server, MODEL + (":latest" if engine == "ollama" else ""))
    try:
        d.start()
        for name in names:
            try:
                CHECKS[name](d)
                results[name] = None
            except Exception as exc:  # noqa: BLE001 - reported by the check's own test
                results[name] = exc
    except BaseException as exc:  # noqa: BLE001 - so is this
        return {name: results.get(name, exc) for name in names}
    finally:
        d.stop()
        server.stop()
    return results


@pytest.fixture(scope="module")
def results(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, BaseException | None]]:
    chosen: dict[str, list[str]] = {}
    for item in request.session.items:
        if item.path == request.path and isinstance(item, pytest.Function) and item.function is test_engine:
            engine, name = item.callspec.params["engine"], item.callspec.params["name"]
            if (name, engine) not in NOT_FOR:
                chosen.setdefault(engine, []).append(name)
    spaces = {engine: tmp_path_factory.mktemp(engine) for engine in chosen}
    with ThreadPoolExecutor(max_workers=max(1, len(chosen))) as pool:
        running = {engine: pool.submit(run_checks, engine, names, spaces[engine]) for engine, names in chosen.items()}
        return {engine: future.result() for engine, future in running.items()}


@pytest.mark.parametrize("name", list(CHECKS))
@pytest.mark.parametrize("engine", ENGINES)
def test_engine(results: dict[str, dict[str, BaseException | None]], engine: str, name: str) -> None:
    if (name, engine) in NOT_FOR:
        pytest.skip("this server has no such answer")
    raised, gap = results[engine][name], engine in GAPS.get(name, set())
    if gap and isinstance(raised, AssertionError):
        pytest.xfail(f"known gap on {engine}: {raised}"[:300])
    if raised is not None:
        raise raised
    assert not gap, f"{name} works on {engine} now: delete it from GAPS"


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the checks on a real server, through a recorder, in a throwaway HOME.")
    ap.add_argument("--engine", required=True, choices=ENGINES)
    ap.add_argument("--url", required=True, help="the server's address without /v1")
    ap.add_argument("--model", help="default: the first model the server lists")
    ap.add_argument("--only", help="comma-separated check names")
    args = ap.parse_args()
    model = args.model or json.load(urllib.request.urlopen(args.url.rstrip("/") + "/v1/models", timeout=20))["data"][0]["id"]
    server, bad = Server(args.engine, relay=args.url), 0
    server.window = 0
    with tempfile.TemporaryDirectory(prefix="engine-", dir=Path.home() / ".cache") as td:
        d = Daemon(Path(td), server, model)
        try:
            d.start()
            for name, fn in CHECKS.items():
                if name in STANDIN_ONLY or (args.only and name not in args.only.split(",")):
                    continue
                t = time.time()
                try:
                    if name == "knows_its_window":
                        print("     window as the daemon sees it:", re.sub(r"\s+", " ", d.say("window", "/context"))[:90])
                        continue
                    fn(d)
                    verdict = "works"
                except AssertionError as exc:
                    bad, verdict = bad + 1, f"FAILS  {str(exc)[:160]}"
                known = " (known gap)" if args.engine in GAPS.get(name, set()) and verdict != "works" else ""
                print(f"{time.time() - t:5.0f}s {name:32} {verdict}{known}", flush=True)
        finally:
            d.stop()
            server.stop()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
