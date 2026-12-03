"""Tests for generic Extension approval-preview, tool_target grants, and request-id wiring."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from pydantic import BaseModel, ConfigDict
import pytest

from prometheus.engine.agent_loop import LoopContext, _execute_tool_call
from prometheus.engine.tool_context import APPROVAL_REQUEST_ID
from prometheus.extensions.registry import ExtensionEntry, ExtensionRegistry, load_extension_registry
from prometheus.mcp.adapter import McpToolAdapter
from prometheus.mcp.runtime import McpRuntime, _McpSession
from prometheus.mcp.types import McpCatalogTool
from prometheus.permissions.approval_queue import ApprovalQueue
from prometheus.permissions.approver import DEVICE, Approver
from prometheus.permissions.checker import (
    SecurityGate,
    TOOL_TARGET_KIND,
    extract_mcp_tool_targets,
)
from prometheus.gateway.commands import approve_detail
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolRegistry, ToolResult

pytest.importorskip("fastapi")
from prometheus.web.server import create_app  # noqa: E402


class _PreviewServer:
    """Tiny local HTTP server serving /integration/manifest + /v1/approval-preview for tests."""

    def __init__(self, handler_fn, *, advertise_preview: bool = True):
        self._handler_fn = handler_fn
        self._advertise_preview = advertise_preview
        self.received: list[dict[str, Any]] = []
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    encoded = b'{"ok": true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
                if self.path == "/integration/manifest":
                    body = {
                        "schema": "prometheus-extension-manifest/1",
                        "name": "widgets",
                        "version": "1.0.0",
                        "kind": "extension",
                        "capabilities": [],
                        "read_paths": ["/v1/approval-preview"] if outer._advertise_preview else [],
                    }
                    encoded = json.dumps(body).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                outer.received.append({"path": self.path, "headers": dict(self.headers), "body": payload})
                status, body = outer._handler_fn(self.path, payload)
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class _AnyArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


class _FakeMcpTool(BaseTool):
    """Minimal MCP-shaped tool for testing _execute_tool_call target extraction + request_id lifecycle."""

    input_model = _AnyArgs

    def __init__(self, name: str):
        self._name = name
        self.seen_request_ids: list[str | None] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Fake MCP tool for loop wiring tests"

    async def execute(self, arguments: Any, context: Any) -> ToolResult:
        self.seen_request_ids.append(APPROVAL_REQUEST_ID.get())
        return ToolResult(output="ok")


def test_find_for_mcp_server_matches_direct_sanitized_and_alias():
    reg = load_extension_registry(
        {
            "extensions": {
                "widgets": {"url": "http://127.0.0.1:19001", "mcp_server": "acme-widgets"},
                "my-tool": {"url": "http://127.0.0.1:19002"},
                "off": {"url": "http://127.0.0.1:19003", "enabled": False},
            }
        }
    )
    assert reg.find_for_mcp_server("widgets") is not None
    assert reg.find_for_mcp_server("widgets").name == "widgets"
    assert reg.find_for_mcp_server("acme_widgets") is not None
    assert reg.find_for_mcp_server("acme_widgets").name == "widgets"
    assert reg.find_for_mcp_server("my_tool") is not None
    assert reg.find_for_mcp_server("my_tool").name == "my-tool"
    assert reg.find_for_mcp_server("off") is None
    assert reg.find_for_mcp_server("unknown") is None


def test_extract_mcp_tool_targets_handles_single_and_list():
    assert extract_mcp_tool_targets({"target": "item.alpha"}) == ("item.alpha",)
    assert extract_mcp_tool_targets({"targets": ["item.a", "item.b"]}) == ("item.a", "item.b")
    assert extract_mcp_tool_targets({"entity_id": "dev.1"}) == ("dev.1",)
    assert extract_mcp_tool_targets({"entity_ids": ["dev.1", "dev.2"]}) == ("dev.1", "dev.2")
    assert extract_mcp_tool_targets({"unrelated": "x"}) == ()
    assert extract_mcp_tool_targets(None) == ()


@pytest.mark.asyncio
async def test_security_gate_approval_preview_and_narrow_tool_target_grant():
    def _preview(path: str, payload: dict[str, Any]):
        assert path == "/v1/approval-preview"
        args = payload.get("arguments") or {}
        mode = args.get("mode", "ordinary")
        if mode == "ordinary":
            return 200, {
                "tier": "ordinary",
                "action": "toggle",
                "devices": [{"id": "item.alpha", "name": "Alpha", "relaxed": False}],
            }
        if mode == "sensitive_relaxed":
            return 200, {
                "tier": "sensitive",
                "action": "adjust",
                "devices": [{"id": "item.beta", "name": "Beta", "relaxed": True}],
            }
        if mode == "sensitive_unrelaxed":
            return 200, {
                "tier": "sensitive",
                "action": "adjust",
                "devices": [{"id": "item.gamma", "name": "Gamma", "relaxed": False}],
            }
        if mode == "bulk":
            return 200, {
                "tier": "ordinary",
                "action": "toggle",
                "devices": [
                    {"id": "item.alpha", "name": "Alpha"},
                    {"id": "item.beta", "name": "Beta"},
                ],
            }
        return 200, {
            "tier": "critical",
            "action": "unlock",
            "devices": [{"id": "item.vault", "name": "Vault", "relaxed": True}],
        }

    srv = _PreviewServer(_preview)
    try:
        reg = ExtensionRegistry(
            {"widgets": ExtensionEntry(name="widgets", url=srv.url, mcp_server="acme-widgets")}
        )
        gate = SecurityGate()
        queue = ApprovalQueue(security_gate=gate)
        gate._approval_queue = queue
        gate.attach_extension_registry(reg)
        owner = Approver(DEVICE, "dev-1", "Beacon")

        async def _run_case(mode: str, target_id: str, verb: str = "always"):
            APPROVAL_REQUEST_ID.set(None)
            task = asyncio.create_task(
                gate.request_approval(
                    "mcp__acme_widgets__operate",
                    "MCP tool call",
                    arguments={"mode": mode, "target": target_id},
                )
            )
            for _ in range(50):
                if queue.list_pending():
                    break
                await asyncio.sleep(0.01)
            pending = queue.list_pending()
            assert len(pending) == 1
            act = pending[0]
            card = act.card
            grant_target = act.grant_tool_target
            req_id = act.request_id
            arg = req_id if verb == "once" else f"{verb} {req_id}"
            await approve_detail(queue, arg, by=owner)
            approved = await task
            assert approved is True
            return card, grant_target, req_id

        # 1. Ordinary single target -> card populated + narrow tool_target grant minted
        card, gt, _ = await _run_case("ordinary", "item.alpha", verb="always")
        assert card is not None and card["tier"] == "ordinary"
        assert gt == "item.alpha"
        assert any(
            g.kind == TOOL_TARGET_KIND
            and g.tool_name == "mcp__acme_widgets__operate"
            and g.value == "item.alpha"
            for g in gate.list_grants()
        )

        # 2. Sensitive + relaxed single target -> grant minted
        card, gt, _ = await _run_case("sensitive_relaxed", "item.beta", verb="always")
        assert card is not None and card["tier"] == "sensitive"
        assert gt == "item.beta"
        assert any(g.value == "item.beta" for g in gate.list_grants())

        # 3. Sensitive + unrelaxed -> card populated, NO grant minted
        card, gt, _ = await _run_case("sensitive_unrelaxed", "item.gamma", verb="always")
        assert card is not None and card["tier"] == "sensitive"
        assert gt is None
        assert not any(g.value == "item.gamma" for g in gate.list_grants())

        # 4. Bulk -> card populated, NO grant minted
        card, gt, _ = await _run_case("bulk", "item.alpha", verb="always")
        assert card is not None and len(card["devices"]) == 2
        assert gt is None

        # 5. Critical -> card populated, NO grant minted even if relaxed=True
        card, gt, _ = await _run_case("critical", "item.vault", verb="always")
        assert card is not None and card["tier"] == "critical"
        assert gt is None
        assert not any(g.value == "item.vault" for g in gate.list_grants())
    finally:
        srv.close()


@pytest.mark.asyncio
async def test_security_gate_approval_preview_degrades_gracefully_on_error():
    srv = _PreviewServer(lambda path, payload: (500, {"detail": "boom"}))
    try:
        reg = ExtensionRegistry({"widgets": ExtensionEntry(name="widgets", url=srv.url)})
        gate = SecurityGate()
        queue = ApprovalQueue(security_gate=gate)
        gate._approval_queue = queue
        gate.attach_extension_registry(reg)

        task = asyncio.create_task(
            gate.request_approval("mcp__widgets__operate", "MCP call", arguments={"target": "item.1"})
        )
        for _ in range(50):
            if queue.list_pending():
                break
            await asyncio.sleep(0.01)
        pending = queue.list_pending()
        assert len(pending) == 1
        assert pending[0].card is None
        assert pending[0].grant_tool_target is None
        await queue.approve(pending[0].request_id, by=Approver(DEVICE, "dev-1", "Beacon"))
        assert await task is True
    finally:
        srv.close()


@pytest.mark.asyncio
async def test_mcp_adapter_forwards_approval_request_id_for_http_only():
    http_runtime = McpRuntime(
        {
            "ext_http": {"transport": "streamable-http", "url": "http://127.0.0.1:9999/mcp"},
            "ext_stdio": {"transport": "stdio", "command": "true"},
        }
    )
    http_runtime._sessions["ext_http"] = _McpSession(
        server_name="ext_http", session=AsyncMock(), transport_type="streamable-http", _exit_stack=AsyncMock()
    )
    http_runtime._sessions["ext_stdio"] = _McpSession(
        server_name="ext_stdio", session=AsyncMock(), transport_type="stdio", _exit_stack=AsyncMock()
    )
    assert http_runtime.is_http_server("ext_http") is True
    assert http_runtime.is_http_server("ext_stdio") is False
    assert http_runtime.is_http_server("missing") is False

    seen_calls: list[dict[str, Any]] = []

    async def _fake_call_tool(server_name: str, tool_name: str, kwargs: dict[str, Any], **extra):
        seen_calls.append({"server": server_name, "tool": tool_name, "extra": extra})
        return "done"

    http_runtime.call_tool = _fake_call_tool  # type: ignore[method-assign]

    http_adapter = McpToolAdapter(
        http_runtime,
        McpCatalogTool(
            server_name="ext_http",
            safe_server_name="ext_http",
            tool_name="operate",
            description="op",
            input_schema={},
        ),
        "mcp__ext_http__operate",
    )
    stdio_adapter = McpToolAdapter(
        http_runtime,
        McpCatalogTool(
            server_name="ext_stdio",
            safe_server_name="ext_stdio",
            tool_name="operate",
            description="op",
            input_schema={},
        ),
        "mcp__ext_stdio__operate",
    )

    tok = APPROVAL_REQUEST_ID.set("req-12345678")
    tctx = ToolExecutionContext(cwd=Path("."))
    try:
        res_http = await http_adapter.execute(http_adapter.input_model(), tctx)
        res_stdio = await stdio_adapter.execute(stdio_adapter.input_model(), tctx)
    finally:
        APPROVAL_REQUEST_ID.reset(tok)

    assert res_http.is_error is False
    assert res_stdio.is_error is False
    assert seen_calls[0]["extra"] == {"turn_headers": {"X-Prometheus-Request-Id": "req-12345678"}}
    assert seen_calls[1]["extra"] == {}


@pytest.mark.asyncio
async def test_agent_loop_execute_tool_call_respects_tool_target_grant_and_clears_request_id():
    srv = _PreviewServer(
        lambda path, payload: (
            200,
            {
                "tier": "ordinary",
                "action": "toggle",
                "devices": [{"id": payload["arguments"]["target"], "name": "Device"}],
            },
        )
    )
    try:
        reg = ExtensionRegistry({"widgets": ExtensionEntry(name="widgets", url=srv.url)})
        gate = SecurityGate()
        queue = ApprovalQueue(security_gate=gate)
        gate._approval_queue = queue
        gate.attach_extension_registry(reg)

        tool_name = "mcp__widgets__operate"
        fake_tool = _FakeMcpTool(tool_name)
        registry = ToolRegistry()
        registry.register(fake_tool)
        adapter = MagicMock()
        adapter.validate_and_repair.side_effect = lambda n, i, *a, **kw: (n, i, [])
        ctx = LoopContext(
            adapter=adapter,
            provider="test",
            model="test",
            system_prompt="",
            max_tokens=100,
            tool_registry=registry,
            permission_checker=gate,
            session_id="web:owner-test",
        )

        # Call 1 on item.alpha -> prompts, owner approves "always" -> request_id forwarded & cleared
        t1 = asyncio.create_task(
            _execute_tool_call(
                ctx,
                tool_name,
                "tu-1",
                {"target": "item.alpha"},
                effective_session_id="web:owner-test",
            )
        )
        for _ in range(50):
            if queue.list_pending():
                break
            await asyncio.sleep(0.01)
        pending = queue.list_pending()
        assert len(pending) == 1
        req1 = pending[0].request_id
        assert pending[0].card is not None
        assert pending[0].grant_tool_target == "item.alpha"
        await approve_detail(queue, f"always {req1}", by=Approver(DEVICE, "dev-1", "Beacon"))
        res1 = await t1
        assert res1.is_error is False
        assert fake_tool.seen_request_ids == [req1]
        assert APPROVAL_REQUEST_ID.get() is None  # cleared in finally

        # Call 2 on item.alpha -> auto-allowed by exact tool_target grant, NO prompt, NO stale request_id
        res2 = await _execute_tool_call(
            ctx,
            tool_name,
            "tu-2",
            {"target": "item.alpha"},
            effective_session_id="web:owner-test",
        )
        assert res2.is_error is False
        assert queue.list_pending() == []
        assert fake_tool.seen_request_ids == [req1, None]

        # Call 3 on item.beta -> STILL prompts (grant is exact to item.alpha only)
        dec_beta = gate.evaluate(tool_name, tool_targets=("item.beta",), origin="user")
        assert dec_beta.action == "APPROVE"
        assert dec_beta.requires_confirmation is True

        # Call 4 bulk mixing remembered + unremembered -> STILL prompts
        dec_mix = gate.evaluate(tool_name, tool_targets=("item.alpha", "item.beta"), origin="user")
        assert dec_mix.action == "APPROVE"
        assert dec_mix.requires_confirmation is True
    finally:
        srv.close()


def test_create_app_attaches_extension_registry_to_security_gate():
    gate = SecurityGate()
    queue = ApprovalQueue(security_gate=gate)
    gate._approval_queue = queue
    app = create_app(
        config={
            "extensions": {
                "widgets": {"url": "http://127.0.0.1:19123"},
            }
        },
        approval_queue=queue,
    )
    assert app.state.extension_registry is not None
    assert getattr(gate, "_extension_registry", None) is app.state.extension_registry
