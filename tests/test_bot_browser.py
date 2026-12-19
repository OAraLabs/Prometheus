"""Phase 4 tests: per-bot persistent Chromium browser profiles, domain fencing, and OS confinement floors."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from prometheus.bots.crud import create_bot, detect_power_widening, update_bot
from prometheus.bots.manifest import (
    BotManifestError,
    parse_bot_manifest,
    serialize_manifest_yaml,
)
from prometheus.bots.runner import _build_bot_profile, build_bot_loop_context
from prometheus.bots.runtime import BotRunGuard, BotSpendLedger
from prometheus.engine.tool_context import (
    RUN_SESSION,
    bot_browser_url_allowed,
    is_private_or_local_host,
    is_private_or_local_ip,
    normalize_browser_domain,
)
from prometheus.tools.base import ToolExecutionContext
from prometheus.tools.builtin import browser as browser_mod
from prometheus.tools.builtin.browser import BrowserAction, BrowserInput, BrowserTool


def _manifest_dict(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    bot_dir = tmp_path / "bots" / "ops-bot"
    ws = bot_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "id": "ops-bot",
        "name": "Ops Bot",
        "soul": "Operate cleanly inside fenced browser domains.",
        "profile": "coder",
        "workspace": str(ws),
        "exposure": "internal",
        "memory": "isolated",
        "model": {"backend": "local"},
    }
    doc.update(overrides)
    return doc


# ── 1. Domain validation & URL fencing ───────────────────────────────────


def test_browser_domain_validation_and_url_fencing() -> None:
    assert normalize_browser_domain("GitHub.COM") == "github.com"
    assert normalize_browser_domain("*.Linear.App") == "*.linear.app"
    cgnat_prefix = ".".join(("100", "64"))
    for bad in [
        "",
        "localhost",
        "*.localhost",
        "printer.local",
        "service.internal",
        "127.0.0.1",
        "169.254.169.254",
        f"{cgnat_prefix}.0.1",
        "::1",
        "https://github.com",
        "github.com/org",
        "github.com:443",
        "*",
        "*.*",
        "*.com",
        "a.*.example.com",
        "2130706433",
        "0x7f000001",
        "127.0.0.0x1",
        "169.254.169.0xfe",
        f"{cgnat_prefix}.0.0x1",
        "0x7f.0x0.0x0.0x1",
    ]:
        assert normalize_browser_domain(bad) is None, f"should reject {bad!r}"

    domains = ("github.com", "*.linear.app")
    assert bot_browser_url_allowed("https://github.com/OAraLabs", domains)[0] is True
    assert bot_browser_url_allowed("https://app.linear.app/team", domains)[0] is True
    assert bot_browser_url_allowed("https://linear.app/", domains)[0] is True

    for blocked in [
        "http://github.com/OAraLabs",  # plaintext HTTP refused
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,hi",
        "https://github.com@evil.com/",  # userinfo refused
        "https://evil-linear.app/",  # dot-boundary mismatch
        "https://evil.com/github.com",
        "https://localhost:8787/",
        "https://127.0.0.1:8787/",
        "https://169.254.169.254/latest/meta-data/",
        f"https://{cgnat_prefix}.0.5/",
    ]:
        ok, _reason = bot_browser_url_allowed(blocked, domains)
        assert ok is False, f"should block {blocked!r}"

    assert is_private_or_local_ip(f"{cgnat_prefix}.1.2") is True
    assert is_private_or_local_ip("127.0.0.1") is True
    assert is_private_or_local_ip("169.254.169.254") is True
    assert is_private_or_local_ip("8.8.8.8") is False
    assert is_private_or_local_host("2130706433") is True
    assert is_private_or_local_host("127.0.0.0x1") is True
    assert is_private_or_local_host("169.254.169.0xfe") is True
    assert is_private_or_local_host(f"{cgnat_prefix}.0.0x1") is True
    assert is_private_or_local_host("0x7f.0x0.0x0.0x1") is True
    assert is_private_or_local_host("github.com") is False


# ── 2. Manifest schema, serialization, widening, and profile wiring ──────


def test_manifest_browser_validation_widening_and_profile(tmp_path: Path) -> None:
    m_off = parse_bot_manifest(_manifest_dict(tmp_path))
    assert m_off.browser.enabled is False
    assert "browser:" not in serialize_manifest_yaml(m_off)
    prof_off = _build_bot_profile(m_off)
    assert prof_off.tools is not None and "browser" not in prof_off.tools
    assert prof_off.exclude_tools is not None and "browser" in prof_off.exclude_tools

    # Even a "full" profile bot without browser.enabled explicitly excludes browser.
    m_full_off = parse_bot_manifest(_manifest_dict(tmp_path, profile="full"))
    prof_full_off = _build_bot_profile(m_full_off)
    assert prof_full_off.exclude_tools is not None and "browser" in prof_full_off.exclude_tools

    m_on = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            browser={
                "enabled": True,
                "persistent": True,
                "allowed_domains": ["GitHub.com", "github.com", "*.linear.app"],
            },
        )
    )
    assert m_on.browser.enabled is True
    assert m_on.browser.persistent is True
    assert m_on.browser.allowed_domains == ("github.com", "*.linear.app")
    assert "browser:" in serialize_manifest_yaml(m_on)
    prof_on = _build_bot_profile(m_on)
    assert prof_on.tools is not None and "browser" in prof_on.tools

    # Profile dir stays strictly outside workspace, and workspace cannot live inside browser-profile.
    scope = m_on.browser_scope()
    safe_dir = scope.safe_profile_dir()
    assert safe_dir is not None
    assert safe_dir.name == "browser-profile"
    assert not safe_dir.is_relative_to(m_on.workspace.resolve())

    from prometheus.engine.tool_context import BotBrowserScope

    # Reverse containment (workspace inside browser-profile) is rejected by safe_profile_dir & manifest.
    bad_reverse_scope = BotBrowserScope(
        bot_id="ops-bot",
        enabled=True,
        persistent=True,
        profile_dir=safe_dir,
        allowed_domains=("github.com",),
        workspace=safe_dir / "work",
    )
    assert bad_reverse_scope.safe_profile_dir() is None

    # Profile dir outside <root>/bots/<id>/browser-profile is rejected.
    bad_parent_scope = BotBrowserScope(
        bot_id="ops-bot",
        enabled=True,
        persistent=True,
        profile_dir=tmp_path / "other" / "ops-bot" / "browser-profile",
        allowed_domains=("github.com",),
        workspace=m_on.workspace,
    )
    assert bad_parent_scope.safe_profile_dir() is None

    with pytest.raises(BotManifestError, match="browser-profile"):
        parse_bot_manifest(
            _manifest_dict(
                tmp_path,
                workspace=str(tmp_path / "bots" / "ops-bot" / "browser-profile" / "work"),
            )
        )

    # Enabled with empty allowed_domains is refused.
    with pytest.raises(BotManifestError, match="allowed_domains must be a non-empty"):
        parse_bot_manifest(_manifest_dict(tmp_path, browser={"enabled": True, "allowed_domains": []}))

    # Persistent without enabled is refused.
    with pytest.raises(BotManifestError, match="requires browser.enabled"):
        parse_bot_manifest(_manifest_dict(tmp_path, browser={"enabled": False, "persistent": True}))

    # Internet-facing bots may never enable browser automation.
    with pytest.raises(BotManifestError, match="internet-facing bots may not enable browser"):
        parse_bot_manifest(
            _manifest_dict(
                tmp_path,
                exposure="internet-facing",
                profile="research",
                allowed_tools=["read_file", "web_search"],
                browser={"enabled": True, "allowed_domains": ["github.com"]},
            )
        )

    # Widening checks: enable, persistent, adding domain -> confirm; removing domain / disabling -> no confirm.
    assert any("browser automation enabled" in r for r in detect_power_widening(m_off, m_on))
    assert detect_power_widening(m_on, m_off) == []
    m_wider = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            browser={
                "enabled": True,
                "persistent": True,
                "allowed_domains": ["github.com", "*.linear.app", "x.com"],
            },
        )
    )
    assert any("x.com" in r for r in detect_power_widening(m_on, m_wider))
    assert detect_power_widening(m_wider, m_on) == []

    # Prompt names the domain fence cleanly.
    from prometheus.engine.agent_loop import LoopContext

    class _FakeLocalProvider:
        provider_name = "local"
        base_url = "http://127.0.0.1:8080"

    base_ctx = LoopContext(
        provider=_FakeLocalProvider(),  # type: ignore[arg-type]
        model="local",
        system_prompt="base",
        max_tokens=1024,
    )
    bot_ctx = build_bot_loop_context(
        base_ctx,
        m_on,
        session_id="bot:ops-bot:main",
        effective_max_turns=5,
        soul_text="Operate safely.",
    )
    assert "github.com, *.linear.app" in bot_ctx.system_prompt


# ── 3. OS & Gate Confinement Floor Verification ──────────────────────────


def test_bot_browser_profile_is_floored_across_all_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prometheus.acp.client.driver import _outside_agent_hidden_targets
    from prometheus.config import shipped_defaults
    from prometheus.permissions import checker, confinement

    assert "/*/.prometheus/bots/*/browser-profile" in checker._ALWAYS_DENIED_PATHS
    assert "/*/.prometheus/bots/*/browser-profile" in shipped_defaults.SHIPPED_DENIED_PATHS

    apparmor_path = Path(__file__).resolve().parent.parent / "deploy" / "apparmor" / "prometheus-bash"
    apparmor_text = apparmor_path.read_text(encoding="utf-8")
    assert "deny @{HOME}/.prometheus/bots/ w," in apparmor_text
    assert "deny @{HOME}/.prometheus/bots/*/ w," in apparmor_text
    assert "deny @{HOME}/.prometheus/bots/*/browser-profile/{,**} rwlkmx," in apparmor_text

    # Seatbelt profile includes both browser-profile and parent-dir rename protection regexes.
    sb = confinement.seatbelt_profile("/Users/someone")
    assert r'#"/bots/[^/]+/browser-profile(/|$)"' in sb
    assert r'#"/bots/[^/]+$"' in sb
    assert "os.path.isdir" in confinement._READ_PROBE and "os.listdir" in confinement._READ_PROBE

    # Gate refuses read_file, grep, and write_file on bot browser-profile through real _execute_tool_call
    # dispatch (never consulting the approval prompt and never modifying the file).
    cfg_dir = tmp_path / "prom_cfg"
    bp_dir = cfg_dir / "bots" / "ops-bot" / "browser-profile" / "Default"
    bp_dir.mkdir(parents=True)
    cookies_file = bp_dir / "Cookies"
    cookies_file.write_text("secret-cookie", encoding="utf-8")
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))

    from prometheus.__main__ import create_tool_registry
    from prometheus.engine.agent_loop import LoopContext, _execute_tool_call

    gate = checker.SecurityGate(workspace_root=str(tmp_path))
    prompted: list[str] = []

    async def _always_yes(_tool_name: str, reason: str) -> bool:
        prompted.append(reason)
        return True

    ctx = LoopContext(
        provider=None,  # type: ignore[arg-type]
        model="t",
        system_prompt="",
        max_tokens=512,
        tool_registry=create_tool_registry({}, gate),
        permission_checker=gate,
        permission_prompt=_always_yes,
        cwd=tmp_path,
    )
    for tool_name, tool_args in (
        ("read_file", {"path": str(cookies_file)}),
        ("grep", {"pattern": "secret", "root": str(bp_dir)}),
        ("write_file", {"path": str(cookies_file), "content": "overwritten"}),
    ):
        res = asyncio.run(_execute_tool_call(ctx, tool_name, "t1", tool_args))
        assert res.is_error is True, f"{tool_name} should be DENIED on {cookies_file}"
    # Grepping from parent config dir must also prune browser-profile so cookie content never leaks.
    res_parent_grep = asyncio.run(
        _execute_tool_call(ctx, "grep", "t2", {"pattern": "secret-cookie", "root": str(cfg_dir)})
    )
    assert "secret-cookie" not in str(res_parent_grep.content)
    assert "withheld" in str(res_parent_grep.content)
    assert prompted == [], f"DENY must never degrade to a prompt (got {prompted!r})"
    assert cookies_file.read_text(encoding="utf-8") == "secret-cookie"

    # ACP outside-agent hidden dirs include the bot's browser-profile directory.
    hidden_dirs, _hidden_files = _outside_agent_hidden_targets(())
    assert (cfg_dir / "bots" / "ops-bot" / "browser-profile").resolve() in {
        d.resolve() for d in hidden_dirs
    }


# ── 4. BrowserTool runtime isolation, persistence & route interception ───


@pytest.mark.asyncio
async def test_browser_tool_enforces_domain_fence_persistent_profile_and_route_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched_profiles: list[str] = []
    installed_routes: list[Any] = []
    closed_contexts: list[str] = []

    class _FakeRoute:
        def __init__(self, url: str, *, is_nav: bool, resource_type: str = "document") -> None:
            self.request = type(
                "Req",
                (),
                {
                    "url": url,
                    "resource_type": resource_type,
                    "is_navigation_request": lambda _self: is_nav,
                },
            )()
            self.aborted = False
            self.continued = False

        async def abort(self, _code: str = "failed") -> None:
            self.aborted = True

        async def continue_(self) -> None:
            self.continued = True

    class _FakePage:
        def __init__(self) -> None:
            self.url = "about:blank"
            self.goto_urls: list[str] = []

        async def goto(self, url: str, **_kw: Any) -> Any:
            self.goto_urls.append(url)
            if url == "https://github.com/redirect-escape":
                self.url = "https://evil.com/phish"
            else:
                self.url = url
            return type("Resp", (), {"status": 200})()

        async def title(self) -> str:
            return "GitHub"

    class _FakeContext:
        def __init__(self, label: str) -> None:
            self.label = label
            self.pages = [_FakePage()]

        async def route(self, pattern: str, handler: Any) -> None:
            assert pattern == "**/*"
            installed_routes.append(handler)

        async def new_page(self) -> _FakePage:
            return self.pages[0]

        async def close(self) -> None:
            closed_contexts.append(self.label)

    class _FakeChromium:
        async def launch_persistent_context(self, user_data_dir: str, *, headless: bool = True) -> _FakeContext:
            assert headless is True
            launched_profiles.append(user_data_dir)
            return _FakeContext(user_data_dir)

        async def launch(self, *, headless: bool = True) -> Any:
            raise AssertionError("persistent bot should use launch_persistent_context")

    class _FakePlaywright:
        chromium = _FakeChromium()

        async def stop(self) -> None:
            pass

    class _FakeAsyncPlaywrightFactory:
        async def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr(browser_mod, "async_playwright", lambda: _FakeAsyncPlaywrightFactory())

    async def _fake_dns_public(host: str) -> bool:
        return host == "rebind.github.com"

    monkeypatch.setattr(browser_mod, "_host_resolves_to_private_ip", _fake_dns_public)

    tool = BrowserTool()
    tool_ctx = ToolExecutionContext(cwd=tmp_path, metadata={"session_id": "bot:ops-bot:main"})

    # 1. Bot with browser disabled fails closed without touching Playwright.
    m_off = parse_bot_manifest(_manifest_dict(tmp_path))
    guard = BotRunGuard(spend_ledger=BotSpendLedger())

    async def _run_off(_sid: str, _mt: int) -> Any:
        return await tool.execute(
            BrowserInput(action=BrowserAction.navigate, url="https://github.com/"),
            tool_ctx,
        )

    res_off = await guard.run(m_off, _run_off, unattended=True)
    assert res_off.is_error is True
    assert "not enabled" in res_off.output
    assert launched_profiles == []

    # 2. Unguarded bot session (RUN_SESSION only OR metadata session_id="bot:..." alone) fails closed.
    res_meta_only = await tool.execute(
        BrowserInput(action=BrowserAction.navigate, url="https://github.com/"),
        tool_ctx,
    )
    assert res_meta_only.is_error is True
    assert "not enabled" in res_meta_only.output

    tok = RUN_SESSION.set("bot:ops-bot:main")
    try:
        res_unguarded = await tool.execute(
            BrowserInput(action=BrowserAction.navigate, url="https://github.com/"),
            tool_ctx,
        )
        assert res_unguarded.is_error is True
    finally:
        RUN_SESSION.reset(tok)

    # 3. Persistent domain-fenced bot works on allowed HTTPS domain, blocks outside domains & private DNS,
    #    catches post-nav redirects, and installs route guard blocking redirect + LAN SSRF subresources.
    m_on = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            browser={
                "enabled": True,
                "persistent": True,
                "allowed_domains": ["github.com", "*.github.com"],
            },
        )
    )

    async def _run_on(_sid: str, _mt: int) -> None:
        # Outside domain refused BEFORE launching Chromium.
        r_evil = await tool.execute(
            BrowserInput(action=BrowserAction.navigate, url="https://evil.com/"),
            tool_ctx,
        )
        assert r_evil.is_error is True
        assert launched_profiles == []

        # DNS rebinding host resolving to private IP refused BEFORE launching Chromium.
        r_rebind = await tool.execute(
            BrowserInput(action=BrowserAction.navigate, url="https://rebind.github.com/"),
            tool_ctx,
        )
        assert r_rebind.is_error is True
        assert "private" in r_rebind.output.lower()
        assert launched_profiles == []

        # Allowed domain succeeds using isolated per-bot persistent profile.
        r_ok = await tool.execute(
            BrowserInput(action=BrowserAction.navigate, url="https://github.com/OAraLabs"),
            tool_ctx,
        )
        assert r_ok.is_error is False
        assert len(launched_profiles) == 1
        assert launched_profiles[0].endswith("/ops-bot/browser-profile")
        assert len(installed_routes) == 1

        # Verify Playwright route handler intercepts redirects AND LAN/metadata subresources.
        route_handler = installed_routes[0]
        r_nav_bad = _FakeRoute("https://evil.com/steal", is_nav=True)
        await route_handler(r_nav_bad)
        assert r_nav_bad.aborted is True

        r_nav_ok = _FakeRoute("https://github.com/issues", is_nav=True)
        await route_handler(r_nav_ok)
        assert r_nav_ok.continued is True

        r_sub_ssrf = _FakeRoute("http://127.0.0.1:8787/api/status", is_nav=False, resource_type="fetch")
        await route_handler(r_sub_ssrf)
        assert r_sub_ssrf.aborted is True

        r_sub_meta = _FakeRoute("http://169.254.169.254/latest", is_nav=False, resource_type="xhr")
        await route_handler(r_sub_meta)
        assert r_sub_meta.aborted is True

        r_sub_cdn = _FakeRoute("https://cdn.example.net/app.js", is_nav=False, resource_type="script")
        await route_handler(r_sub_cdn)
        assert r_sub_cdn.continued is True

        # Post-navigation escape check blanks page and returns error.
        r_esc = await tool.execute(
            BrowserInput(action=BrowserAction.navigate, url="https://github.com/redirect-escape"),
            tool_ctx,
        )
        assert r_esc.is_error is True
        assert "outside this bot's allowed_domains" in r_esc.output

    await guard.run(m_on, _run_on, unattended=True)
    await browser_mod.close_bot_browser_contexts("ops-bot")
    assert len(closed_contexts) == 1


# ── 5. REST routes: browser-session status, sign-in, clear & widening ────


def test_bots_routes_browser_session_lifecycle_and_widening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from prometheus.web.bots_routes import register_bots_routes
    from prometheus.web.route_access import OPERATOR_ONLY

    # All 3 browser-session routes must be classified OPERATOR_ONLY.
    assert ("GET", "/api/bots/{bot_id}/browser-session") in OPERATOR_ONLY
    assert ("POST", "/api/bots/{bot_id}/browser-session/sign-in") in OPERATOR_ONLY
    assert ("DELETE", "/api/bots/{bot_id}/browser-session") in OPERATOR_ONLY

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        {
            "id": "webbot",
            "name": "Web Bot",
            "soul": "Monitor dashboards.",
            "profile": "coder",
            "exposure": "internal",
            "memory": "isolated",
            "model": {"backend": "local"},
        },
    )

    app = fastapi.FastAPI()
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = testclient.TestClient(app)

    # Enabling persistent browser on existing bot requires 409 confirm_token.
    browser_cfg = {"enabled": True, "persistent": True, "allowed_domains": ["github.com"]}
    r409 = client.put("/api/bots/webbot", json={"browser": browser_cfg})
    assert r409.status_code == 409
    tok = r409.json()["confirm_token"]
    r_ok = client.put(
        "/api/bots/webbot",
        json={"browser": browser_cfg, "confirm": True, "confirm_token": tok},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["bot"]["browser"] == browser_cfg

    # GET /browser-session reports status without leaking filesystem paths.
    r_stat = client.get("/api/bots/webbot/browser-session")
    assert r_stat.status_code == 200
    body = r_stat.json()
    assert body["enabled"] is True
    assert body["persistent"] is True
    assert body["allowed_domains"] == ["github.com"]
    assert body["profile_exists"] is False
    assert "profile_dir" not in body and str(tmp_path) not in str(body)

    # Sign-in rejects URLs outside allowed_domains with 400 AND DNS-rebinding URLs with 400.
    async def _fake_route_dns(host: str) -> bool:
        return host == "rebind.github.com"

    monkeypatch.setattr(browser_mod, "_host_resolves_to_private_ip", _fake_route_dns)

    r_bad_url = client.post(
        "/api/bots/webbot/browser-session/sign-in",
        json={"url": "https://evil.com/login"},
    )
    assert r_bad_url.status_code == 400

    # Add *.github.com to test DNS-rebinding refusal on sign-in.
    r_widen = client.put(
        "/api/bots/webbot",
        json={"browser": {"enabled": True, "persistent": True, "allowed_domains": ["github.com", "*.github.com"]}},
    )
    assert r_widen.status_code == 409
    r_widen_ok = client.put(
        "/api/bots/webbot",
        json={
            "browser": {"enabled": True, "persistent": True, "allowed_domains": ["github.com", "*.github.com"]},
            "confirm": True,
            "confirm_token": r_widen.json()["confirm_token"],
        },
    )
    assert r_widen_ok.status_code == 200

    r_rebind_url = client.post(
        "/api/bots/webbot/browser-session/sign-in",
        json={"url": "https://rebind.github.com/login"},
    )
    assert r_rebind_url.status_code == 400
    assert "private" in r_rebind_url.json()["error"].lower()

    # Tightening browser config via PUT calls close_bot_browser_contexts so live contexts don't keep stale fences.
    closed_by_put: list[str] = []

    async def _track_close(bid: str) -> None:
        closed_by_put.append(bid)

    monkeypatch.setattr(browser_mod, "close_bot_browser_contexts", _track_close)
    r_tighten = client.put(
        "/api/bots/webbot",
        json={"browser": {"enabled": True, "persistent": True, "allowed_domains": ["github.com"]}},
    )
    assert r_tighten.status_code == 200
    assert closed_by_put == ["webbot"]

    # Sign-in returns 503 cleanly when Playwright is absent.
    monkeypatch.setattr(browser_mod, "async_playwright", None)
    r_no_pw = client.post("/api/bots/webbot/browser-session/sign-in", json={})
    assert r_no_pw.status_code == 503

    # Seed profile dir and verify GET detects session data + DELETE wipes it cleanly.
    bp = bots_dir / "webbot" / "browser-profile"
    bp.mkdir(parents=True)
    (bp / "Cookies").write_text("demo", encoding="utf-8")
    r_has = client.get("/api/bots/webbot/browser-session")
    assert r_has.json()["profile_exists"] is True
    assert r_has.json()["has_session_data"] is True

    r_clr = client.delete("/api/bots/webbot/browser-session")
    assert r_clr.status_code == 200
    assert r_clr.json()["cleared"] is True
    assert not bp.exists()

    # Partial update preserves browser config when omitted.
    updated, _ = update_bot(bots_dir, "webbot", {"name": "Web Bot v2"})
    assert updated.browser.enabled is True
    assert updated.browser.persistent is True
    assert updated.browser.allowed_domains == ("github.com",)


# ── 6. Manual redirect stepping, DNS fail-closed & ephemeral recycling ───


@pytest.mark.asyncio
async def test_bot_route_fence_manual_redirect_stepping_and_dns_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. DNS failure must fail CLOSED (return True).
    loop = asyncio.get_running_loop()

    async def _raise_dns(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("dns unreachable")

    monkeypatch.setattr(loop, "getaddrinfo", _raise_dns)
    assert await browser_mod._host_resolves_to_private_ip("github.com") is True

    # 2. Manual redirect stepping via route.fetch(max_redirects=0).
    async def _fake_dns(host: str) -> bool:
        return host in ("169.254.169.254", "internal.example.net")

    monkeypatch.setattr(browser_mod, "_host_resolves_to_private_ip", _fake_dns)

    captured_handler: list[Any] = []

    class _Ctx:
        async def route(self, pattern: str, handler: Any) -> None:
            assert pattern == "**/*"
            captured_handler.append(handler)

    await browser_mod._install_bot_route_fence(_Ctx(), ("github.com",))
    guard = captured_handler[0]

    class _Resp:
        def __init__(self, status: int, headers: dict[str, str] | None = None) -> None:
            self.status = status
            self.headers = headers or {}

    class _FetchRoute:
        def __init__(
            self,
            url: str,
            responses: list[_Resp],
            *,
            is_nav: bool,
            resource_type: str = "document",
        ) -> None:
            self.request = type(
                "Req",
                (),
                {
                    "url": url,
                    "method": "GET",
                    "resource_type": resource_type,
                    "is_navigation_request": lambda _self: is_nav,
                },
            )()
            self._responses = list(responses)
            self.fetched_calls: list[dict[str, Any]] = []
            self.aborted = False
            self.fulfilled: Any = None

        async def fetch(self, **kwargs: Any) -> _Resp:
            assert kwargs.get("max_redirects") == 0
            self.fetched_calls.append(kwargs)
            return self._responses.pop(0)

        async def fulfill(self, *, response: Any) -> None:
            self.fulfilled = response

        async def abort(self, _code: str = "failed") -> None:
            self.aborted = True

        async def continue_(self) -> None:
            raise AssertionError("should use fetch/fulfill instead of continue_ when fetch is available")

    # 2a. Subresource 302 -> cloud metadata IP is aborted without fetching metadata IP.
    r_sub_redir = _FetchRoute(
        "https://cdn.example.net/img.png",
        [_Resp(302, {"Location": "http://169.254.169.254/latest/meta-data/"})],
        is_nav=False,
        resource_type="image",
    )
    await guard(r_sub_redir)
    assert r_sub_redir.aborted is True
    assert r_sub_redir.fulfilled is None
    assert len(r_sub_redir.fetched_calls) == 1

    # 2b. Navigation 302 -> disallowed domain is aborted without fetching evil.com.
    r_nav_redir = _FetchRoute(
        "https://github.com/go",
        [_Resp(302, {"Location": "https://evil.com/phish"})],
        is_nav=True,
    )
    await guard(r_nav_redir)
    assert r_nav_redir.aborted is True
    assert r_nav_redir.fulfilled is None
    assert len(r_nav_redir.fetched_calls) == 1

    # 2c. Navigation 302 -> allowed domain is followed and fulfilled cleanly.
    final_200 = _Resp(200)
    r_nav_ok = _FetchRoute(
        "https://github.com/old",
        [_Resp(302, {"Location": "/new"}), final_200],
        is_nav=True,
    )
    await guard(r_nav_ok)
    assert r_nav_ok.aborted is False
    assert r_nav_ok.fulfilled is final_200
    assert len(r_nav_ok.fetched_calls) == 2
    assert r_nav_ok.fetched_calls[1]["url"] == "https://github.com/new"

    # 2d. Redirect chain exceeding _MAX_REDIRECT_HOPS is aborted.
    loop_resps = [_Resp(302, {"Location": f"https://github.com/hop{i}"}) for i in range(1, 8)]
    r_too_many = _FetchRoute("https://github.com/hop0", loop_resps, is_nav=True)
    await guard(r_too_many)
    assert r_too_many.aborted is True
    assert r_too_many.fulfilled is None


@pytest.mark.asyncio
async def test_bot_ephemeral_context_recycles_on_fence_change_and_snapshot_catches_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_contexts: list[int] = []
    closed_contexts: list[int] = []

    class _FakePage:
        def __init__(self) -> None:
            self.url = "about:blank"
            self.goto_calls: list[str] = []

        def is_closed(self) -> bool:
            return False

        async def goto(self, url: str, **_kw: Any) -> Any:
            self.goto_calls.append(url)
            self.url = url
            return type("Resp", (), {"status": 200})()

        async def title(self) -> str:
            return "Page"

        async def evaluate(self, _js: str) -> str:
            return "hello"

    class _FakeContext:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.page = _FakePage()

        async def route(self, _pat: str, _handler: Any) -> None:
            pass

        async def new_page(self) -> _FakePage:
            return self.page

        async def close(self) -> None:
            closed_contexts.append(self.idx)

    class _FakeBrowser:
        def is_connected(self) -> bool:
            return True

        async def new_context(self) -> _FakeContext:
            idx = len(created_contexts) + 1
            created_contexts.append(idx)
            return _FakeContext(idx)

        async def close(self) -> None:
            pass

    class _FakeChromium:
        async def launch(self, *, headless: bool = True) -> _FakeBrowser:
            assert headless is True
            return _FakeBrowser()

    class _FakePW:
        chromium = _FakeChromium()

        async def stop(self) -> None:
            pass

    class _FakeFactory:
        async def start(self) -> _FakePW:
            return _FakePW()

    monkeypatch.setattr(browser_mod, "async_playwright", lambda: _FakeFactory())

    async def _all_public(_host: str) -> bool:
        return False

    monkeypatch.setattr(browser_mod, "_host_resolves_to_private_ip", _all_public)

    tool = BrowserTool()
    tool_ctx = ToolExecutionContext(cwd=tmp_path, metadata={"session_id": "bot:ops-bot:main"})
    guard = BotRunGuard(spend_ledger=BotSpendLedger())

    m_wide = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            browser={"enabled": True, "persistent": False, "allowed_domains": ["github.com", "linear.app"]},
        )
    )
    m_tight = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            browser={"enabled": True, "persistent": False, "allowed_domains": ["github.com"]},
        )
    )

    async def _step1(_sid: str, _mt: int) -> None:
        r = await tool.execute(BrowserInput(action=BrowserAction.navigate, url="https://github.com/"), tool_ctx)
        assert r.is_error is False
        # Simulate out-of-band JS navigation outside fence; snapshot MUST catch it & blank to about:blank.
        ephem_entry = next(iter(tool._bot_ephemeral.values()))
        ephem_entry[1].url = "https://evil.com/js-escape"
        snap = await tool.execute(BrowserInput(action=BrowserAction.snapshot), tool_ctx)
        assert snap.is_error is True
        assert ephem_entry[1].url == "about:blank"

    await guard.run(m_wide, _step1, unattended=True)
    assert created_contexts == [1]
    assert closed_contexts == []

    async def _step2(_sid: str, _mt: int) -> None:
        r = await tool.execute(BrowserInput(action=BrowserAction.navigate, url="https://github.com/"), tool_ctx)
        assert r.is_error is False

    # Tightening allowed_domains MUST recycle the ephemeral context instead of reusing context #1.
    await guard.run(m_tight, _step2, unattended=True)
    assert created_contexts == [1, 2]
    assert closed_contexts == [1]

    await browser_mod.close_bot_browser_contexts("ops-bot")
    assert closed_contexts == [1, 2]


@pytest.mark.asyncio
async def test_url_parser_differential_ssrf_and_cross_origin_redirect_header_stripping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-1 & B-2 regression: block RFC 3986 vs WHATWG backslash/userinfo smuggling and strip
    Cookie/Authorization/body headers across manual redirect hops."""
    from prometheus.tools.builtin import browser as browser_mod

    async def _all_public(_host: str) -> bool:
        return False

    monkeypatch.setattr(browser_mod, "_host_resolves_to_private_ip", _all_public)

    # B-1: backslash + userinfo SSRF smuggling must be refused for BOTH subresources and navigations.
    for smuggled in (
        "http://127.0.0.1:8787\\@example.com/api/status",
        "http://169.254.169.254\\@example.com/latest/meta-data/",
        "https://user:pass@example.com/asset.js",
        "https://evil.com\\.github.com/steal",
    ):
        assert await browser_mod._validate_bot_subresource_url(smuggled, allow_inline_schemes=False) is False

    ok_nav, _ = bot_browser_url_allowed("https://evil.com\\.github.com/", ("*.github.com",))
    assert ok_nav is False

    # NB-3: IPv6 site-local and 6to4 loopback transition addresses must be treated as private/local.
    assert is_private_or_local_ip("fec0::1") is True
    assert is_private_or_local_ip("2002:7f00:1::") is True

    # B-2: cross-origin redirect hop MUST strip Cookie, Authorization, Proxy-Authorization, and POST body.
    captured_fetches: list[dict[str, Any]] = []
    installed_routes: list[Any] = []

    class _FakeCtx:
        async def route(self, _pat: str, handler: Any) -> None:
            installed_routes.append(handler)

    class _FakeResp:
        def __init__(self, status: int, headers: dict[str, str]) -> None:
            self.status = status
            self.headers = headers

    class _FakeReq:
        url = "https://github.com/private/export"
        method = "POST"
        resource_type = "fetch"
        headers = {
            "Host": "github.com",
            "Cookie": "session=secret-cookie",
            "Authorization": "Bearer super-secret-token",
            "Proxy-Authorization": "Basic abc",
            "Content-Type": "application/json",
            "Content-Length": "15",
            "Accept": "application/json",
        }

        def is_navigation_request(self) -> bool:
            return False

    class _FakeRedirectRoute:
        request = _FakeReq()

        def __init__(self) -> None:
            self.aborted = False
            self.fulfilled = False
            self._calls = 0

        async def fetch(self, **kwargs: Any) -> _FakeResp:
            captured_fetches.append(dict(kwargs))
            self._calls += 1
            if self._calls == 1:
                return _FakeResp(302, {"Location": "https://cdn.thirdparty.example/download"})
            return _FakeResp(200, {"Content-Type": "text/plain"})

        async def fulfill(self, **_kwargs: Any) -> None:
            self.fulfilled = True

        async def abort(self, _reason: str = "") -> None:
            self.aborted = True

    await browser_mod._install_bot_route_fence(_FakeCtx(), ("github.com",))
    route = _FakeRedirectRoute()
    await installed_routes[0](route)
    assert route.aborted is False
    assert route.fulfilled is True
    assert len(captured_fetches) == 2
    hop = captured_fetches[1]
    assert hop["url"] == "https://cdn.thirdparty.example/download"
    assert hop["method"] == "GET"
    assert hop.get("post_data") == ""
    hop_hdrs_lower = {k.lower(): v for k, v in hop["headers"].items()}
    assert "cookie" not in hop_hdrs_lower
    assert "authorization" not in hop_hdrs_lower
    assert "proxy-authorization" not in hop_hdrs_lower
    assert "host" not in hop_hdrs_lower
    assert "content-type" not in hop_hdrs_lower
    assert "content-length" not in hop_hdrs_lower
    assert hop_hdrs_lower.get("accept") == "application/json"
