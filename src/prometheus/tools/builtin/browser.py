# Provenance: NousResearch/hermes-agent (https://github.com/NousResearch/hermes-agent)
# Original: tools/browser_tool.py
# License: MIT
# Modified: Rewritten as Prometheus BaseTool; uses playwright directly, core actions only;
#           added Phase 4 per-bot isolated persistent browser profiles & domain fencing.

"""Headless browser automation via Playwright."""

from __future__ import annotations

import asyncio
import os
import socket
import weakref
from collections import OrderedDict
from enum import Enum
from typing import Any
from urllib.parse import urljoin, urlparse, urlsplit

from pydantic import BaseModel, Field

from prometheus.engine.tool_context import (
    BotBrowserScope,
    active_bot_browser_scope,
    bot_browser_url_allowed,
    is_bot_run_context,
    is_private_or_local_host,
    is_private_or_local_ip,
)
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

try:
    from playwright.async_api import (
        async_playwright,
        Browser,
        BrowserContext,
        Page,
        Playwright,
    )
except ImportError:
    async_playwright = None  # type: ignore[assignment,misc]

#: What ``navigate`` may open. A browser resolves far more than a fetcher does:
#: ``file://`` renders any readable path as a page, and ``data:``/``javascript:``
#: execute content the model composed itself. There is no legitimate case for
#: rendering a system file as a web page when ``read_file`` already exists for
#: reading files, so this is unconditional rather than config-gated.
#:
#: NOT an address-class check for interactive owner runs. For bot runs (Phase 4),
#: strict HTTPS-only domain fencing, DNS private-IP refusal, and Playwright
#: ``context.route`` interception ARE enforced on every navigation and subresource.
ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})

#: Isolated contexts kept alive at once. Each is a separate cookie jar, so this
#: bounds how much state a long-lived daemon accumulates; the least recently
#: used is closed when a new session needs one.
MAX_CONTEXTS = 4

_NOT_INSTALLED = (
    "playwright is not installed. Run: pip install playwright && "
    "playwright install chromium"
)

#: The session key used when a caller builds a ToolExecutionContext with no
#: metadata (jobs, cron). Those callers share one context with each other, and
#: nothing else — they are all daemon-internal.
_NO_SESSION = "__no_session__"

#: Live BrowserTool instances so owner browser-session routes (sign-in / clear)
#: can cleanly release a bot's persistent Chromium context lock.
_LIVE_BROWSER_TOOLS: weakref.WeakSet[BrowserTool] = weakref.WeakSet()


async def close_bot_browser_contexts(bot_id: str) -> None:
    """Close any open persistent or ephemeral Playwright context belonging to *bot_id*."""
    for tool in list(_LIVE_BROWSER_TOOLS):
        try:
            await tool.close_bot_context(bot_id)
        except Exception:  # noqa: BLE001 - best-effort release
            pass


#: Maximum HTTP redirect hops followed manually inside the bot route fence.
_MAX_REDIRECT_HOPS = 5
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})


async def _host_resolves_to_private_ip(host: str) -> bool:
    """Return True iff DNS resolves *host* to any loopback/private/link-local/CGNAT address, or fails closed."""
    clean = (host or "").strip().strip("[]").rstrip(".").lower()
    if not clean:
        return True
    if is_private_or_local_host(clean):
        return True
    try:
        loop = asyncio.get_running_loop()
        infos = await asyncio.wait_for(
            loop.getaddrinfo(clean, None, type=socket.SOCK_STREAM),
            timeout=3.0,
        )
    except Exception:  # noqa: BLE001 - fail closed on DNS timeout/error for fenced bot browsers
        return True
    if not infos:
        return True
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            if is_private_or_local_ip(sockaddr[0]):
                return True
    return False


async def _validate_bot_navigation_url(
    url: str,
    allowed_domains: tuple[str, ...],
) -> str | None:
    """Return a refusal message if *url* is forbidden for a domain-fenced bot browser, else None."""
    ok, reason = bot_browser_url_allowed(url, allowed_domains)
    if not ok:
        return reason or "Blocked: URL is not allowed by this bot's browser policy."
    host = (urlsplit(url.strip()).hostname or "").rstrip(".").lower()
    if await _host_resolves_to_private_ip(host):
        return (
            f"Blocked: {host!r} resolves to a loopback, private, or internal IP address "
            "(or failed DNS validation)."
        )
    return None


def _url_origin(url: str) -> tuple[str, str, int] | None:
    """Return canonical ``(scheme, host, port)`` origin tuple, or ``None`` if malformed."""
    try:
        p = urlsplit(url)
        scheme = (p.scheme or "").lower()
        host = (p.hostname or "").rstrip(".").lower()
        port = p.port
    except ValueError:
        return None
    if not scheme or not host:
        return None
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else 0)
    return (scheme, host, port)


def _sanitize_redirect_headers(
    raw_headers: Any,
    *,
    cross_origin: bool,
    drop_body_headers: bool,
) -> dict[str, str]:
    """Build sanitized headers for a manual redirect hop.

    Always strips ``host``, ``content-length``, and ``cookie`` (so Playwright's own
    origin-scoped cookie jar supplies cookies per hop). Strips ``authorization`` and
    ``proxy-authorization`` whenever the redirect crosses an origin boundary, and strips
    ``content-type`` on ``POST -> GET`` downgrades.
    """
    drop = {"host", "content-length", "cookie"}
    if cross_origin:
        drop.update({"authorization", "proxy-authorization"})
    if drop_body_headers:
        drop.add("content-type")
    out: dict[str, str] = {}
    if isinstance(raw_headers, dict):
        for k, v in raw_headers.items():
            if isinstance(k, str) and isinstance(v, str) and k.lower() not in drop:
                out[k] = v
    return out


async def _validate_bot_subresource_url(url: str, *, allow_inline_schemes: bool) -> bool:
    """Return True iff a subresource URL is safe for a fenced bot browser.

    Rejects RFC 3986 vs WHATWG parser-differential smuggling (control chars,
    backslashes ``\\``, userinfo ``@``, invalid ports, or malformed hostnames).
    """
    if not isinstance(url, str):
        return False
    clean = url.strip()
    if not clean or any(ord(ch) < 32 for ch in clean):
        return False
    try:
        parsed = urlsplit(clean)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    if allow_inline_schemes and scheme in ("data", "blob"):
        return True
    if scheme not in ("http", "https"):
        return False
    if "\\" in clean or "\\" in parsed.netloc:
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    try:
        _ = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or ".." in host or host.startswith("."):
        return False
    if any(ch in host for ch in ("\\", "@", "/", " ", "\t")):
        return False
    if is_private_or_local_host(host):
        return False
    if await _host_resolves_to_private_ip(host):
        return False
    return True


def _header_ci(headers: Any, name: str) -> str | None:
    """Case-insensitive lookup in a response headers mapping."""
    if not isinstance(headers, dict):
        return None
    target = name.lower()
    for k, v in headers.items():
        if isinstance(k, str) and k.lower() == target and isinstance(v, str):
            return v
    return None


async def _assert_bot_page_in_fence(page: Any, bot_scope: BotBrowserScope | None) -> str | None:
    """Verify the current page URL stays inside *bot_scope*; blank to about:blank and return refusal if not."""
    if bot_scope is None:
        return None
    cur_url = str(getattr(page, "url", "") or "")
    if not cur_url or cur_url == "about:blank":
        return None
    refusal = await _validate_bot_navigation_url(cur_url, bot_scope.allowed_domains)
    if refusal is not None:
        try:
            await page.goto("about:blank", timeout=5000)
        except Exception:  # noqa: BLE001
            pass
        return refusal
    return None


async def _install_bot_route_fence(
    context: Any,
    allowed_domains: tuple[str, ...],
) -> None:
    """Install a Playwright route interceptor enforcing domain fencing, SSRF blocks, and redirect-hop validation."""
    route_fn = getattr(context, "route", None)
    if not callable(route_fn):
        return

    async def _guard(route: Any) -> None:
        req = getattr(route, "request", None)
        req_url = str(getattr(req, "url", "") or "")
        is_nav = False
        try:
            nav_callable = getattr(req, "is_navigation_request", None)
            if callable(nav_callable):
                is_nav = bool(nav_callable())
        except Exception:  # noqa: BLE001
            is_nav = False
        resource_type = str(getattr(req, "resource_type", "") or "").lower()
        if resource_type == "document":
            is_nav = True

        if is_nav:
            if req_url == "about:blank":
                await route.continue_()
                return
            refusal = await _validate_bot_navigation_url(req_url, allowed_domains)
            if refusal is not None:
                await route.abort("blockedbyclient")
                return
        else:
            try:
                scheme = (urlsplit(req_url).scheme or "").lower()
            except ValueError:
                await route.abort("blockedbyclient")
                return
            if scheme in ("data", "blob"):
                await route.continue_()
                return
            if not await _validate_bot_subresource_url(req_url, allow_inline_schemes=False):
                await route.abort("blockedbyclient")
                return

        # Step HTTP redirects manually via route.fetch(max_redirects=0) so Chromium cannot
        # follow a 3xx redirect internally to a disallowed domain or private/metadata IP.
        fetch_fn = getattr(route, "fetch", None)
        fulfill_fn = getattr(route, "fulfill", None)
        if not callable(fetch_fn) or not callable(fulfill_fn):
            await route.continue_()
            return

        cur_url = req_url
        cur_method = str(getattr(req, "method", "GET") or "GET").upper()
        req_headers = getattr(req, "headers", None)
        if not isinstance(req_headers, dict):
            req_headers = {}
        try:
            resp = await fetch_fn(max_redirects=0)
            hops = 0
            while int(getattr(resp, "status", 0) or 0) in _REDIRECT_STATUSES:
                location = _header_ci(getattr(resp, "headers", None), "location")
                if not location or not location.strip():
                    break
                hops += 1
                if hops > _MAX_REDIRECT_HOPS:
                    await route.abort("blockedbyclient")
                    return
                next_url = urljoin(cur_url, location.strip())
                if is_nav:
                    if await _validate_bot_navigation_url(next_url, allowed_domains) is not None:
                        await route.abort("blockedbyclient")
                        return
                else:
                    if not await _validate_bot_subresource_url(next_url, allow_inline_schemes=False):
                        await route.abort("blockedbyclient")
                        return
                status_code = int(getattr(resp, "status", 0) or 0)
                downgrade_to_get = status_code == 303 or (status_code in (301, 302) and cur_method == "POST")
                if downgrade_to_get:
                    cur_method = "GET"
                cross_origin = _url_origin(cur_url) != _url_origin(next_url)
                hop_headers = _sanitize_redirect_headers(
                    req_headers,
                    cross_origin=cross_origin,
                    drop_body_headers=downgrade_to_get,
                )
                req_headers = hop_headers
                cur_url = next_url
                fetch_kwargs: dict[str, Any] = {
                    "url": cur_url,
                    "method": cur_method,
                    "headers": hop_headers,
                    "max_redirects": 0,
                }
                if downgrade_to_get:
                    fetch_kwargs["post_data"] = ""
                resp = await fetch_fn(**fetch_kwargs)
            await fulfill_fn(response=resp)
        except Exception:  # noqa: BLE001 - fail closed if manual fetch/fulfill errors
            await route.abort("failed")

    await route_fn("**/*", _guard)

    # Defense-in-depth (NB-1): also fence WebSocket connections when Playwright exposes route_web_socket.
    ws_route_fn = getattr(context, "route_web_socket", None)
    if callable(ws_route_fn):
        async def _ws_guard(ws_route: Any) -> None:
            ws_url = str(getattr(ws_route, "url", "") or "")
            close_fn = getattr(ws_route, "close", None)
            connect_fn = getattr(ws_route, "connect_to_server", None)
            try:
                p = urlsplit(ws_url.strip())
                ws_scheme = (p.scheme or "").lower()
            except ValueError:
                ws_scheme = ""
            if ws_scheme != "wss" or "\\" in ws_url or p.username is not None or p.password is not None:
                if callable(close_fn):
                    await close_fn(code=1008, reason="blockedbyclient")
                return
            https_equiv = "https://" + ws_url.strip()[len("wss://") :]
            if await _validate_bot_navigation_url(https_equiv, allowed_domains) is not None:
                if callable(close_fn):
                    await close_fn(code=1008, reason="blockedbyclient")
                return
            if callable(connect_fn):
                connect_fn()

        try:
            await ws_route_fn("**/*", _ws_guard)
        except Exception:  # noqa: BLE001
            pass


class BrowserAction(str, Enum):
    navigate = "navigate"
    snapshot = "snapshot"
    click = "click"
    type = "type"
    scroll = "scroll"
    close = "close"


class BrowserInput(BaseModel):
    """Arguments for browser automation."""

    action: BrowserAction = Field(description="Browser action to perform")
    url: str | None = Field(default=None, description="URL for navigate action")
    selector: str | None = Field(
        default=None, description="CSS selector for click/type actions"
    )
    text: str | None = Field(default=None, description="Text for type action")
    direction: str | None = Field(
        default=None, description="Scroll direction: 'up' or 'down'"
    )


class BrowserTool(BaseTool):
    """Headless browser automation with navigate, snapshot, click, type, scroll, close."""

    name = "browser"
    # The tool stays REGISTERED when playwright is absent, and says so here.
    description = (
        "Headless browser automation for pages that require JavaScript "
        "rendering, login flows, or interactive elements. Use web_fetch "
        "instead for simple URL fetching — only use browser when the page "
        "won't work without JavaScript."
    ) + ("" if async_playwright is not None else (
        " UNAVAILABLE on this install: playwright is not installed, so every "
        "call returns an error. Use web_fetch instead."
    ))
    input_model = BrowserInput
    find_me = ("open a JavaScript page in a headless browser", "click and screenshot a web page")

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        # session id -> (context, page) for interactive owner sessions only.
        self._contexts: "OrderedDict[str, tuple[BrowserContext, Page]]" = OrderedDict()
        # bot_id -> (persistent_context, page, allowed_domains_snapshot)
        self._bot_persistent: dict[str, tuple[BrowserContext, Page, tuple[str, ...]]] = {}
        # "bot_id:session_id" -> (ephemeral_context, page, allowed_domains_snapshot)
        self._bot_ephemeral: "OrderedDict[str, tuple[BrowserContext, Page, tuple[str, ...]]]" = OrderedDict()
        _LIVE_BROWSER_TOOLS.add(self)

    @staticmethod
    def _page_usable(page: Any) -> bool:
        is_closed = getattr(page, "is_closed", None)
        if callable(is_closed):
            try:
                return not bool(is_closed())
            except Exception:  # noqa: BLE001
                return False
        return True

    # -- lifecycle ---------------------------------------------------------

    async def _ensure_playwright(self) -> Any:
        if async_playwright is None:
            raise RuntimeError(_NOT_INSTALLED)
        if self._playwright is None:
            self._playwright = await async_playwright().start()
        return self._playwright

    async def _ensure_page(
        self,
        session_id: str,
        *,
        bot_scope: BotBrowserScope | None = None,
    ) -> Page:
        """The page for THIS session (or isolated persistent/ephemeral bot profile), never shared across principals."""
        if async_playwright is None:
            raise RuntimeError(_NOT_INSTALLED)

        # Persistent per-bot Chromium profile (Phase 4): isolated strictly per bot_id.
        if bot_scope is not None and bot_scope.persistent:
            profile_dir = bot_scope.safe_profile_dir()
            if profile_dir is None:
                raise RuntimeError(
                    "Blocked: persistent browser profile path failed confinement validation."
                )
            existing = self._bot_persistent.get(bot_scope.bot_id)
            if existing is not None:
                ctx, page, cached_domains = existing
                if cached_domains == bot_scope.allowed_domains and self._page_usable(page):
                    return page
                # Domain fence changed or page closed — recycle context so route fence matches live manifest.
                self._bot_persistent.pop(bot_scope.bot_id, None)
                try:
                    await ctx.close()
                except Exception:  # noqa: BLE001
                    pass

            pw = await self._ensure_playwright()
            profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                os.chmod(profile_dir, 0o700)
            except OSError:
                pass
            try:
                context = await pw.chromium.launch_persistent_context(
                    str(profile_dir),
                    headless=True,
                    service_workers="block",
                )
            except TypeError:
                context = await pw.chromium.launch_persistent_context(
                    str(profile_dir),
                    headless=True,
                )
            await _install_bot_route_fence(context, bot_scope.allowed_domains)
            pages = getattr(context, "pages", None) or []
            page = pages[0] if pages else await context.new_page()
            self._bot_persistent[bot_scope.bot_id] = (context, page, bot_scope.allowed_domains)
            return page

        if self._browser is None or not self._browser.is_connected():
            pw = await self._ensure_playwright()
            self._browser = await pw.chromium.launch(headless=True)
            self._contexts.clear()
            self._bot_ephemeral.clear()

        # Ephemeral bot browser context: dedicated map tracking allowed_domains snapshot so
        # fence tightenings recycle the context immediately rather than reusing a stale route fence.
        if bot_scope is not None:
            ephem_key = f"{bot_scope.bot_id}:{session_id}"
            existing_ephem = self._bot_ephemeral.get(ephem_key)
            if existing_ephem is not None:
                ctx, page, cached_domains = existing_ephem
                if cached_domains == bot_scope.allowed_domains and self._page_usable(page):
                    self._bot_ephemeral.move_to_end(ephem_key)
                    return page
                self._bot_ephemeral.pop(ephem_key, None)
                try:
                    await ctx.close()
                except Exception:  # noqa: BLE001
                    pass

            while len(self._bot_ephemeral) >= MAX_CONTEXTS:
                _evicted, (old_ctx, _old_page, _old_doms) = self._bot_ephemeral.popitem(last=False)
                await old_ctx.close()

            try:
                context = await self._browser.new_context(service_workers="block")
            except TypeError:
                context = await self._browser.new_context()
            await _install_bot_route_fence(context, bot_scope.allowed_domains)
            page = await context.new_page()
            self._bot_ephemeral[ephem_key] = (context, page, bot_scope.allowed_domains)
            return page

        # Interactive owner ephemeral context.
        entry = self._contexts.get(session_id)
        if entry is not None:
            if self._page_usable(entry[1]):
                self._contexts.move_to_end(session_id)
                return entry[1]
            self._contexts.pop(session_id, None)
            try:
                await entry[0].close()
            except Exception:  # noqa: BLE001
                pass

        while len(self._contexts) >= MAX_CONTEXTS:
            _evicted, (old_context, _old_page) = self._contexts.popitem(last=False)
            await old_context.close()

        context = await self._browser.new_context()
        page = await context.new_page()
        self._contexts[session_id] = (context, page)
        return page

    async def close_bot_context(self, bot_id: str) -> None:
        """Close any persistent or ephemeral contexts belonging to *bot_id*."""
        pers = self._bot_persistent.pop(bot_id, None)
        if pers is not None:
            await pers[0].close()
        prefix = f"{bot_id}:"
        for key in [k for k in self._bot_ephemeral if k.startswith(prefix)]:
            ctx, _page, _doms = self._bot_ephemeral.pop(key)
            await ctx.close()

    @staticmethod
    def _session_of(context: ToolExecutionContext) -> str:
        """The isolation key, from the loop's trusted metadata."""
        session_id = (context.metadata or {}).get("session_id")
        return str(session_id) if session_id else _NO_SESSION

    async def execute(
        self, arguments: BrowserInput, context: ToolExecutionContext
    ) -> ToolResult:
        from prometheus.memory.session_kind import is_bot_session

        session = self._session_of(context)
        bot_scope: BotBrowserScope | None = None
        if is_bot_run_context() or is_bot_session(session):
            bot_scope = active_bot_browser_scope()
            if (
                bot_scope is None
                or not bot_scope.enabled
                or not bot_scope.allowed_domains
            ):
                return ToolResult(
                    output="Blocked: browser automation is not enabled for this bot.",
                    is_error=True,
                )

        if async_playwright is None:
            return ToolResult(output=_NOT_INSTALLED, is_error=True)

        action = arguments.action
        try:
            if action == BrowserAction.navigate:
                return await self._navigate(arguments, session, bot_scope=bot_scope)
            elif action == BrowserAction.snapshot:
                return await self._snapshot(session, bot_scope=bot_scope)
            elif action == BrowserAction.click:
                return await self._click(arguments, session, bot_scope=bot_scope)
            elif action == BrowserAction.type:
                return await self._type(arguments, session, bot_scope=bot_scope)
            elif action == BrowserAction.scroll:
                return await self._scroll(arguments, session, bot_scope=bot_scope)
            elif action == BrowserAction.close:
                return await self._close(session, bot_scope=bot_scope)
            else:
                return ToolResult(output=f"Unknown action: {action}", is_error=True)
        except Exception as exc:
            return ToolResult(output=f"browser error: {exc}", is_error=True)

    async def _navigate(
        self,
        args: BrowserInput,
        session: str,
        *,
        bot_scope: BotBrowserScope | None = None,
    ) -> ToolResult:
        if not args.url:
            return ToolResult(output="navigate requires a url", is_error=True)

        if bot_scope is not None:
            refusal = await _validate_bot_navigation_url(args.url, bot_scope.allowed_domains)
            if refusal:
                return ToolResult(output=refusal, is_error=True)
        else:
            refusal = _refuse_scheme(args.url)
            if refusal:
                # Refused BEFORE the browser is touched, so a refused navigate
                # cannot be the thing that launches Chromium.
                return ToolResult(output=refusal, is_error=True)

        page = await self._ensure_page(session, bot_scope=bot_scope)
        resp = await page.goto(args.url, wait_until="networkidle", timeout=30000)

        # Post-navigation defense-in-depth for bot runs: if a redirect escaped the fence,
        # blank the page and refuse.
        if bot_scope is not None:
            post_refusal = await _assert_bot_page_in_fence(page, bot_scope)
            if post_refusal is not None:
                return ToolResult(output=post_refusal, is_error=True)

        status = resp.status if resp else "unknown"
        title = await page.title()
        return ToolResult(output=f"Navigated to {args.url} (status={status}, title={title})")

    async def _snapshot(
        self, session: str, *, bot_scope: BotBrowserScope | None = None
    ) -> ToolResult:
        page = await self._ensure_page(session, bot_scope=bot_scope)
        fence_err = await _assert_bot_page_in_fence(page, bot_scope)
        if fence_err is not None:
            return ToolResult(output=fence_err, is_error=True)
        # Get accessibility tree as text representation
        text = await page.evaluate("""() => {
            function walk(node, depth) {
                let result = '';
                const indent = '  '.repeat(depth);
                if (node.nodeType === Node.TEXT_NODE) {
                    const t = node.textContent.trim();
                    if (t) result += indent + t + '\\n';
                } else if (node.nodeType === Node.ELEMENT_NODE) {
                    const tag = node.tagName.toLowerCase();
                    const role = node.getAttribute('role') || '';
                    const label = node.getAttribute('aria-label') || '';
                    const href = node.getAttribute('href') || '';
                    let meta = [tag];
                    if (role) meta.push('role=' + role);
                    if (label) meta.push('label=' + label);
                    if (href) meta.push('href=' + href);
                    if (['script','style','noscript','svg'].includes(tag)) return '';
                    result += indent + '[' + meta.join(' ') + ']\\n';
                    for (const child of node.childNodes) {
                        result += walk(child, depth + 1);
                    }
                }
                return result;
            }
            return walk(document.body, 0);
        }""")
        if len(text) > 15000:
            text = text[:15000] + "\n...[truncated]"
        title = await page.title()
        url = page.url
        return ToolResult(output=f"Page: {title} ({url})\n\n{text}")

    async def _click(
        self,
        args: BrowserInput,
        session: str,
        *,
        bot_scope: BotBrowserScope | None = None,
    ) -> ToolResult:
        if not args.selector:
            return ToolResult(output="click requires a selector", is_error=True)
        page = await self._ensure_page(session, bot_scope=bot_scope)
        fence_err = await _assert_bot_page_in_fence(page, bot_scope)
        if fence_err is not None:
            return ToolResult(output=fence_err, is_error=True)
        await page.click(args.selector, timeout=5000)
        post_err = await _assert_bot_page_in_fence(page, bot_scope)
        if post_err is not None:
            return ToolResult(output=post_err, is_error=True)
        return ToolResult(output=f"Clicked: {args.selector}")

    async def _type(
        self,
        args: BrowserInput,
        session: str,
        *,
        bot_scope: BotBrowserScope | None = None,
    ) -> ToolResult:
        if not args.selector or not args.text:
            return ToolResult(output="type requires selector and text", is_error=True)
        page = await self._ensure_page(session, bot_scope=bot_scope)
        fence_err = await _assert_bot_page_in_fence(page, bot_scope)
        if fence_err is not None:
            return ToolResult(output=fence_err, is_error=True)
        await page.fill(args.selector, args.text, timeout=5000)
        return ToolResult(output=f"Typed into {args.selector}: {args.text[:100]}")

    async def _scroll(
        self,
        args: BrowserInput,
        session: str,
        *,
        bot_scope: BotBrowserScope | None = None,
    ) -> ToolResult:
        page = await self._ensure_page(session, bot_scope=bot_scope)
        fence_err = await _assert_bot_page_in_fence(page, bot_scope)
        if fence_err is not None:
            return ToolResult(output=fence_err, is_error=True)
        direction = (args.direction or "down").lower()
        delta = -500 if direction == "up" else 500
        await page.mouse.wheel(0, delta)
        return ToolResult(output=f"Scrolled {direction}")

    async def _close(
        self, session: str, *, bot_scope: BotBrowserScope | None = None
    ) -> ToolResult:
        """Close THIS session's (or bot's) context; stop Playwright only when none are left."""
        if bot_scope is not None:
            if bot_scope.persistent:
                pers = self._bot_persistent.pop(bot_scope.bot_id, None)
                if pers is not None:
                    await pers[0].close()
            else:
                key = f"{bot_scope.bot_id}:{session}"
                entry = self._bot_ephemeral.pop(key, None)
                if entry is not None:
                    await entry[0].close()
        else:
            entry = self._contexts.pop(session, None)
            if entry is not None:
                await entry[0].close()

        remaining = len(self._contexts) + len(self._bot_persistent) + len(self._bot_ephemeral)
        if remaining:
            return ToolResult(
                output=f"Browser context closed for this session "
                       f"({remaining} other session(s) still open)."
            )

        if self._browser is not None and self._browser.is_connected():
            await self._browser.close()
        self._browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        return ToolResult(output="Browser closed.")


def _refuse_scheme(url: str) -> str | None:
    """Why *url* may not be opened, or None when it may.

    Returns a reason the model can act on rather than a bare denial, because a
    refusal it cannot interpret is a refusal it retries.
    """
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return "Blocked: that URL is malformed."

    scheme = (parsed.scheme or "").lower()
    if not scheme:
        return (
            "Blocked: navigate needs an absolute http:// or https:// URL "
            f"({url!r} has no scheme)."
        )
    if scheme not in ALLOWED_SCHEMES:
        if scheme == "file":
            return (
                "Blocked: the browser does not open file:// URLs. Use "
                "read_file to read a local file."
            )
        return (
            f"Blocked: {scheme}: URLs are not navigable "
            f"(http and https only)."
        )
    return None
