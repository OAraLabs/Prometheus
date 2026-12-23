# Provenance: HKUDS/OpenHarness (https://github.com/HKUDS/OpenHarness)
# Original: src/openharness/tools/web_fetch_tool.py
# License: MIT
# Modified: Rewritten as Prometheus BaseTool; added SSRF protection;
#           replaced regex-based stripper with html.parser-based extractor
#           that preserves dotted names (e.g. asyncio.gather) and applies
#           a content-priority order (article > main > div[role=main] > body
#           > whole doc) — keeps signal, drops nav/footer noise.

"""Fetch a web page and return compact readable text."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from html.parser import HTMLParser

import httpx
from pydantic import BaseModel, Field

from prometheus.security.url_guard import (
    SsrfBlocked,
    check_url,
    display_url,
    guard_request_hop,
    is_safe_url,
)
from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

#: Re-exported: the SSRF guard's home is security/url_guard, and these names are
#: part of this tool's surface for callers that fetch through it.
__all__ = ["SsrfBlocked", "WebFetchTool", "fetch_url_text", "is_safe_url"]


class WebFetchInput(BaseModel):
    """Arguments for fetching one web page."""

    url: str = Field(description="HTTP or HTTPS URL to fetch")
    max_chars: int = Field(
        default=30000, ge=500, le=80000, description="Maximum characters to return"
    )


class WebFetchTool(BaseTool):
    """Fetch one web page and return compact readable text."""

    name = "web_fetch"
    description = (
        "Fetch any URL (web page, GitHub repo, API endpoint, raw file) and "
        "return its text content. Use this for: fetching GitHub repos, reading "
        "documentation, calling JSON APIs, reading any public URL. Handles "
        "404/403/private URLs gracefully without crashing."
    )
    input_model = WebFetchInput
    find_me = ("fetch a web page", "get the text of a URL")

    def is_read_only(self, arguments: WebFetchInput) -> bool:
        return True

    async def execute(
        self, arguments: WebFetchInput, context: ToolExecutionContext
    ) -> ToolResult:
        # Pre-flight SSRF check — refuses the obvious case before a connection is
        # opened. Run off the event loop because check_url resolves DNS via
        # synchronous socket.getaddrinfo; the per-hop guard inside fetch_url_text
        # is what actually closes the redirect hole.
        ok, reason = await asyncio.to_thread(check_url, arguments.url)
        if not ok:
            return ToolResult(
                output=f"Blocked: {reason}.",
                is_error=True,
            )

        try:
            page = await fetch_url_text(arguments.url, max_chars=arguments.max_chars)
        except SsrfBlocked as exc:
            # A REDIRECT hop landed somewhere non-public. Reported as a refusal,
            # not as a transport failure — the distinction matters because the
            # model retries transport failures and should not retry this.
            return ToolResult(
                output=(
                    f"Blocked: a redirect from that URL went to a non-public "
                    f"address ({exc}). Only the final destination was refused; "
                    f"the original URL looked public."
                ),
                is_error=True,
            )
        except httpx.HTTPError as exc:
            return ToolResult(output=f"web_fetch failed: {exc}", is_error=True)

        return ToolResult(
            output=(
                f"URL: {page.url}\n"
                f"Status: {page.status}\n"
                f"Content-Type: {page.content_type or '(unknown)'}\n\n"
                f"{page.body}"
            )
        )


# ---------------------------------------------------------------------------
# Fetch — shared with web/references.py (@url references), so the composer's
# @-reference and the agent's web_fetch tool read a page the same way.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FetchedText:
    url: str
    status: int
    content_type: str
    body: str
    truncated: bool
    total_chars: int = 0
    kept_chars: int = 0


def _extract_response_body(
    response: httpx.Response,
    content_type: str,
    max_chars: int,
) -> tuple[str, bool, int, int]:
    """Decode, optionally strip HTML, and apply truncation off the event loop."""
    body = response.text
    if "html" in content_type.lower():
        body = _html_to_text(body)
    body = body.strip()
    total_chars = len(body)
    truncated = total_chars > max_chars
    if truncated:
        kept_body = body[:max_chars].rstrip()
        kept_chars = len(kept_body)
        omitted_chars = total_chars - kept_chars
        body = (
            f"{kept_body}\n\n"
            f"...[truncated] Showing {kept_chars:,} of {total_chars:,} chars "
            f"({omitted_chars:,} chars omitted; max_chars={max_chars:,}). "
            f"Omitted fields and content beyond this cutoff were NOT fetched — "
            f"do NOT infer, guess, or assume missing values."
        )
    else:
        kept_chars = total_chars
    return body, truncated, total_chars, kept_chars


async def fetch_url_text(url: str, *, max_chars: int, timeout: float = 20.0) -> FetchedText:
    """GET ``url`` and return compact text (HTML → readable text).

    Raises ``httpx.HTTPError`` (transport errors and non-2xx alike) and
    ``SsrfBlocked`` — callers decide how to say it.

    Applies the SSRF guard to EVERY hop, not just the URL the caller supplied.
    The guard used to run once on the original URL and then httpx followed the
    whole 30x chain unchecked, so a public URL that 302s to
    ``http://127.0.0.1:8005/api/…`` — the daemon's own REST surface, which
    includes bash — was fetched and its body returned to the model. The request
    hook below runs inside httpx's redirect loop, so it sees each hop and raises
    before the request leaves; verified against httpx 0.28 with a MockTransport
    that the secret body never arrives. The hook MUST be async: ``AsyncClient``
    raises TypeError on a sync one (also verified).
    """
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        event_hooks={"request": [guard_request_hop]},
    ) as client:
        response = await client.get(url, headers={"User-Agent": "Prometheus/0.1"})
        response.raise_for_status()

    content_type = response.headers.get("content-type", "")
    # Offload response decoding + multi-pass HTMLParser extraction so concurrent
    # web_fetch bursts cannot stall the asyncio event loop.
    body, truncated, total_chars, kept_chars = await asyncio.to_thread(
        _extract_response_body, response, content_type, max_chars
    )
    return FetchedText(
        # NOT str(response.url): the SSRF guard pins the connection to the
        # validated IP, so that would report an address where the caller asked
        # for a name. display_url puts the name back.
        url=display_url(response), status=response.status_code,
        content_type=content_type, body=body, truncated=truncated,
        total_chars=total_chars, kept_chars=kept_chars,
    )


# ---------------------------------------------------------------------------
# HTML → text  (html.parser-based, no beautifulsoup)
# ---------------------------------------------------------------------------

# Inline tags emit NO separator when stripped — preserves "asyncio.gather"
# rather than splitting it into "asyncio . gather" the way a regex
# tag-to-space pass would.
_INLINE_TAGS = frozenset({
    "a", "abbr", "b", "cite", "code", "em", "i", "kbd", "mark", "q",
    "s", "samp", "small", "span", "strong", "sub", "sup", "tt", "u",
    "var", "wbr",
})

# Block tags emit a newline separator — keeps paragraph and list structure.
_BLOCK_TAGS = frozenset({
    "address", "blockquote", "br", "div", "dd", "dl", "dt", "figcaption",
    "figure", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "li", "ol", "p",
    "pre", "section", "table", "tbody", "td", "tfoot", "th", "thead",
    "tr", "ul",
})

# These tags and their entire subtree are pruned before extraction.
_SKIP_TAGS = frozenset({
    "aside", "footer", "header", "nav", "noscript", "script", "style",
    "template",
})


class _TextExtractor(HTMLParser):
    """Extract readable text from an HTML stream.

    If ``target_tag`` is set, text is captured only while inside an element
    matching ``target_tag`` (and any required ``target_attrs``). When
    ``target_tag`` is None, text is captured throughout the document.
    Skip-listed tags (script, style, nav, header, footer, aside, noscript,
    template) and their subtrees are pruned regardless of target.
    """

    def __init__(
        self,
        target_tag: str | None = None,
        target_attrs: dict[str, str] | None = None,
    ) -> None:
        super().__init__(convert_charrefs=True)
        self._target_tag = target_tag
        self._target_attrs = target_attrs or {}
        self._target_depth = 0
        self._skip_depth = 0
        self._parts: list[str] = []
        # Per-open stack of "did this target_tag open match the attrs?".
        # Without this we'd decrement target_depth on every </div> instead
        # of only on the matching one, dropping out of capture early on
        # pages with many same-tag siblings.
        self._target_match_stack: list[bool] = []

    @property
    def _capturing(self) -> bool:
        if self._skip_depth > 0:
            return False
        if self._target_tag is None:
            return True
        return self._target_depth > 0

    def _push_block_separator(self) -> None:
        if self._parts and not self._parts[-1].endswith("\n"):
            self._parts.append("\n")

    def _attrs_match(
        self, attrs: list[tuple[str, str | None]]
    ) -> bool:
        if not self._target_attrs:
            return True
        attr_dict = {k: v for k, v in attrs if v is not None}
        return all(
            attr_dict.get(k) == v for k, v in self._target_attrs.items()
        )

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return

        if self._target_tag and tag == self._target_tag:
            matched = self._attrs_match(attrs)
            self._target_match_stack.append(matched)
            if matched:
                self._target_depth += 1

        if self._capturing and tag in _BLOCK_TAGS:
            self._push_block_separator()

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        # Void / self-closing tags like <br/>, <hr/>. A self-closing target
        # tag has no body to capture, so it doesn't change target_depth.
        if tag in _SKIP_TAGS:
            return
        if self._capturing and tag in _BLOCK_TAGS:
            self._push_block_separator()

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return

        if self._capturing and tag in _BLOCK_TAGS:
            self._push_block_separator()

        if self._target_tag and tag == self._target_tag and self._target_match_stack:
            was_match = self._target_match_stack.pop()
            if was_match and self._target_depth > 0:
                self._target_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._capturing:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        # Per-line whitespace collapse, dedup blank lines.
        lines: list[str] = []
        prev_blank = True
        for line in raw.splitlines():
            stripped = " ".join(line.split())
            if not stripped:
                if not prev_blank:
                    lines.append("")
                prev_blank = True
            else:
                lines.append(stripped)
                prev_blank = False
        return "\n".join(lines).strip()


# Priority order: article > main > div[role=main] > body > whole doc.
# First target that yields > _MIN_USEFUL_CHARS of text wins.
_TARGET_PRIORITY: tuple[tuple[str | None, dict[str, str] | None], ...] = (
    ("article", None),
    ("main", None),
    ("div", {"role": "main"}),
    ("body", None),
    (None, None),
)
_MIN_USEFUL_CHARS = 50


def _html_to_text(raw: str) -> str:
    """Extract readable text from HTML.

    Tries content-priority targets in order: <article> first, then <main>,
    <div role="main">, <body>, whole document. Returns the text from the
    first target that produces a non-trivial amount of content (>50 chars).
    Inline tags (code/span/a/etc.) emit no separator — dotted names like
    ``asyncio.gather`` stay glued. Block tags (p/div/h1/li/etc.) emit a
    newline separator. Script/style/nav/header/footer/aside subtrees are
    dropped before extraction.
    """
    if not raw:
        return ""
    last_text = ""
    for target_tag, target_attrs in _TARGET_PRIORITY:
        extractor = _TextExtractor(
            target_tag=target_tag, target_attrs=target_attrs
        )
        try:
            extractor.feed(raw)
            extractor.close()
        except Exception:
            continue
        text = extractor.text()
        if len(text) >= _MIN_USEFUL_CHARS:
            return text
        # Remember the last non-empty fallback in case nothing crosses the
        # threshold (e.g. very short page with just a sentence).
        if text and len(text) > len(last_text):
            last_text = text
    return last_text
