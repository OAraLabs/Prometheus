"""Tests for BrowserTool snapshot form attributes, sensitive-field redaction, and select action."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import AsyncMock

import pytest

from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin import browser as browser_mod
from prometheus.tools.builtin.browser import BrowserAction, BrowserInput, BrowserTool

_TEST_HTML = """<!doctype html>
<html>
<head><title>Form Security &amp; Select Test</title></head>
<body>
  <form id="demo-form">
    <input id="company" name="company" type="text" placeholder="Acme Corp" value="Northstar Robotics" />
    <input id="agree" name="agree" type="checkbox" checked />
    <input id="pw" name="pw" type="password" placeholder="Password" value="SUPER_SECRET_PW_1" />
    <input id="curpw" name="curpw" type="text" autocomplete="current-password" value="SUPER_SECRET_CURPW_2" />
    <input id="newpw" name="newpw" type="text" autocomplete="new-password" value="SUPER_SECRET_NEWPW_3" />
    <input id="otp" name="otp" type="text" autocomplete="one-time-code" value="OTP_998877" />
    <input id="cc" name="cc" type="text" autocomplete="cc-number" value="4111-2222-3333-4444" />
    <input id="csc" name="csc" type="text" autocomplete="section-billing cc-csc" value="CVV_899" />
    <input id="csrf" name="csrf" type="hidden" value="HIDDEN_CSRF_TOKEN_XYZ" />
    <textarea id="secret_ta" name="secret_ta" autocomplete="one-time-code">TA_SECRET_OTP</textarea>
    <select id="dept" name="department">
      <option value="ops">Operations</option>
      <option value="infra">Infrastructure</option>
      <option value="sec">Security</option>
    </select>
  </form>
</body>
</html>
"""


@pytest.fixture()
def loopback_form_url():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            body = _TEST_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}/form.html"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# Unit tests (run even without Playwright installed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_select_action_requires_selector_and_value(monkeypatch: pytest.MonkeyPatch) -> None:
    # Patch availability so this unit test runs in CI environments without playwright installed.
    monkeypatch.setattr(browser_mod, "async_playwright", object())
    tool = BrowserTool()
    ctx = ToolExecutionContext(cwd=".", metadata={"session_id": "s-select-unit"})

    r1 = await tool.execute(BrowserInput(action=BrowserAction.select, value="infra"), ctx)
    assert r1.is_error is True
    assert "selector" in r1.output

    r2 = await tool.execute(BrowserInput(action=BrowserAction.select, selector="#dept"), ctx)
    assert r2.is_error is True
    assert "value" in r2.output


@pytest.mark.asyncio
async def test_select_action_calls_select_option_and_falls_back_to_label(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(browser_mod, "async_playwright", object())
    tool = BrowserTool()
    ctx = ToolExecutionContext(cwd=".", metadata={"session_id": "s-select-mock"})

    fake_page = AsyncMock()
    fake_page.select_option = AsyncMock(
        side_effect=[RuntimeError("Page.select_option: did not find some options"), ["infra"]]
    )
    monkeypatch.setattr(tool, "_ensure_page", AsyncMock(return_value=fake_page))

    res = await tool.execute(
        BrowserInput(action=BrowserAction.select, selector="#dept", value="Infrastructure"),
        ctx,
    )
    assert res.is_error is False
    assert "infra" in res.output
    assert fake_page.select_option.await_count == 2
    assert fake_page.select_option.await_args_list[0].kwargs["value"] == "Infrastructure"
    assert fake_page.select_option.await_args_list[1].kwargs["label"] == "Infrastructure"


@pytest.mark.asyncio
async def test_select_action_does_not_retry_label_on_missing_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing selector must fail once without waiting 5 s a second time."""
    monkeypatch.setattr(browser_mod, "async_playwright", object())
    tool = BrowserTool()
    ctx = ToolExecutionContext(cwd=".", metadata={"session_id": "s-select-missing"})

    fake_page = AsyncMock()
    fake_page.select_option = AsyncMock(
        side_effect=TimeoutError('Page.select_option: Timeout 5000ms exceeded.\nCall log:\n  - waiting for locator("#missing")')
    )
    monkeypatch.setattr(tool, "_ensure_page", AsyncMock(return_value=fake_page))

    res = await tool.execute(
        BrowserInput(action=BrowserAction.select, selector="#missing", value="ops"),
        ctx,
    )
    assert res.is_error is True
    assert fake_page.select_option.await_count == 1


# ---------------------------------------------------------------------------
# Real Playwright tests (snapshot attributes, sensitive-value redaction, <select>)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_snapshot_includes_form_attrs_and_never_leaks_sensitive_values(loopback_form_url: str) -> None:
    pytest.importorskip("playwright.async_api")
    tool = BrowserTool()
    ctx = ToolExecutionContext(cwd=".", metadata={"session_id": "s-pw-snapshot"})
    try:
        nav = await tool.execute(BrowserInput(action=BrowserAction.navigate, url=loopback_form_url), ctx)
        assert nav.is_error is False, nav.output

        snap = await tool.execute(BrowserInput(action=BrowserAction.snapshot), ctx)
        assert snap.is_error is False, snap.output
        out = snap.output

        # Form attributes exposed so agent can build selectors without shelling out
        assert "id=company" in out
        assert "name=company" in out
        assert "type=text" in out
        assert 'placeholder="Acme Corp"' in out
        assert "checked=true" in out
        assert "id=dept" in out
        assert "name=department" in out
        assert "id=pw" in out
        assert "type=password" in out

        # SECURITY: sensitive field values MUST NEVER appear in snapshot output
        for secret in (
            "SUPER_SECRET_PW_1",
            "SUPER_SECRET_CURPW_2",
            "SUPER_SECRET_NEWPW_3",
            "OTP_998877",
            "4111-2222-3333-4444",
            "CVV_899",
            "HIDDEN_CSRF_TOKEN_XYZ",
            "TA_SECRET_OTP",
        ):
            assert secret not in out, f"Leaked sensitive value {secret!r} into browser snapshot!"
    finally:
        await tool.execute(BrowserInput(action=BrowserAction.close), ctx)


@pytest.mark.asyncio
async def test_select_action_drives_real_html_select_element(loopback_form_url: str) -> None:
    pytest.importorskip("playwright.async_api")
    tool = BrowserTool()
    ctx = ToolExecutionContext(cwd=".", metadata={"session_id": "s-pw-select"})
    try:
        nav = await tool.execute(BrowserInput(action=BrowserAction.navigate, url=loopback_form_url), ctx)
        assert nav.is_error is False, nav.output

        # Select by option value
        res_val = await tool.execute(
            BrowserInput(action=BrowserAction.select, selector="#dept", value="infra"),
            ctx,
        )
        assert res_val.is_error is False, res_val.output
        assert "infra" in res_val.output

        snap1 = await tool.execute(BrowserInput(action=BrowserAction.snapshot), ctx)
        assert 'value="infra" selected' in snap1.output

        # Select by visible label fallback
        res_lbl = await tool.execute(
            BrowserInput(action=BrowserAction.select, selector="#dept", value="Security"),
            ctx,
        )
        assert res_lbl.is_error is False, res_lbl.output
        assert "sec" in res_lbl.output

        snap2 = await tool.execute(BrowserInput(action=BrowserAction.snapshot), ctx)
        assert 'value="sec" selected' in snap2.output
    finally:
        await tool.execute(BrowserInput(action=BrowserAction.close), ctx)
