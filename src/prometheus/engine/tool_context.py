"""Is this code running inside a tool call? One flag, set by the agent loop.

WHY THIS EXISTS (computer-use v1.1, the door — W3)
---------------------------------------------------
Only a PERSON may start a desktop task. Credentials answer that question for
every route a request can arrive by, but not for code already inside the
process: a tool a model called can reach any module-level object, and the
task runner is one. So the agent loop marks the span of every
``tool.execute`` with this flag, and the door refuses to start while it is
set (``computer.door.InToolContext``).

It is a ``ContextVar``, so it follows the call and nothing else: tasks a tool
spawns inherit it (``asyncio`` copies the context at task creation), while a
Telegram update or a REST request handled concurrently — a different context
— does not see it.
"""

from __future__ import annotations

import contextlib
import contextvars
import ipaddress
import re
import socket
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal
from urllib.parse import urlsplit

#: The name of the tool whose ``execute`` is running, or None.
TOOL_EXECUTION: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "prometheus_tool_execution", default=None)

#: The conversation the agent run in progress is recorded under: set by the agent loop around a run, None on an
#: ephemeral turn and outside any run. It lives here, not in ``agent_loop``, so the approval queue can read it
#: without importing the loop. Two readers: the loop's telemetry rows (descriptive), and the approval queue,
#: which stamps every pending request with the session that raised it so a SCOPED device is shown, and may answer,
#: only the tool calls of its own sessions (``web/route_access.py``). The read-only calls of a round run under
#: ``gather`` in tasks that copy the context, so they see it too.
RUN_SESSION: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "prometheus_run_session", default=None)


#: Gateway trust (0.9.17): who asked for the turn in progress. (teaches, author): ``teaches`` is False when a group
#: member who is not the owner wrote the turn's request, so nothing in it may teach (memory, skills, GEPA, training
#: data); ``author`` names them. Set by the agent loop around a run; (True, None) outside one.
TURN_TRUST: contextvars.ContextVar[tuple[bool, str | None]] = contextvars.ContextVar(
    "prometheus_turn_trust", default=(True, None))


#: True only while the agent loop runs a call the owner approved because the tool asked for it
#: (``BaseTool.requires_owner_approval``). A ContextVar the loop sets around that one ``execute``, so nothing a
#: caller passes in metadata can claim it.
OWNER_APPROVED: contextvars.ContextVar[bool] = contextvars.ContextVar("prometheus_owner_approved", default=False)

#: The exact reason the owner approved, beside OWNER_APPROVED: the card they read. A tool that shows the state it
#: will change (the memory tool) rebuilds its card at the write and refuses if it differs, so a card that went
#: stale between the ask and the answer changes nothing. None outside such a call.
APPROVED_CARD: contextvars.ContextVar[str | None] = contextvars.ContextVar("prometheus_approved_card", default=None)


#: Headers a chat request handed named MCP servers for this turn only: {server: {Header: value}}. Set by the route
#: around the turn (``turn_mcp_headers``), read by the MCP adapter at each call; None outside such a turn. A
#: ContextVar so it follows the turn and its tool tasks and nothing else: a concurrent turn never sees it. The
#: values are credentials: nothing logs, stores or shows them.
TURN_MCP_HEADERS: contextvars.ContextVar[dict[str, dict[str, str]] | None] = contextvars.ContextVar(
    "prometheus_turn_mcp_headers", default=None)

#: ``(tool name, request id)`` of the approval the owner just gave. ApprovalQueue.request_approval sets it when
#: a request is APPROVED; agent_loop._execute_tool_call takes it straight back (clearing it) and sets it again only
#: while THAT call's tool runs, so a nested or later call never sees another call's approval (each call sets its
#: own value, None when it was not approved). McpToolAdapter forwards it as ``X-Prometheus-Request-Id`` on an HTTP
#: MCP call only when the name matches its own tool.
APPROVAL_REQUEST_ID: contextvars.ContextVar[tuple[str, str] | None] = contextvars.ContextVar(
    "prometheus_approval_request_id", default=None)

#: The header an approved call carries to its MCP server. Prometheus alone sets it: a chat request's
#: ``mcp_headers`` may not name it (or anything else starting ``X-Prometheus-``).
APPROVAL_REQUEST_ID_HEADER = "X-Prometheus-Request-Id"

#: Delegation chain (blackboard protocol §10, experimental, off by default):
#: the acting agent's identity for the run in progress, and who granted it.
#: Set by the loop around a run ONLY when blackboard.delegation_chain.enabled
#: is true; None otherwise and outside any run. Read by the telemetry writer
#: at record time, so every tool_calls row carries who acted and who granted
#: it — "who decided what, with whose authority" becomes a telemetry query.
#: ContextVars like RUN_SESSION: they follow the run and its tool tasks, and
#: a concurrent turn never sees them. The values are identities, not secrets.
RUN_ACTING: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "prometheus_run_acting", default=None)
RUN_DELEGATED: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "prometheus_run_delegated", default=None)


#: True in interactive ``oara`` with its owner at the terminal (cli/terminal_approval.py), where approvals are answered
#: on the keyboard. Follows that chat and everything it starts.
OWNER_TERMINAL: contextvars.ContextVar[bool] = contextvars.ContextVar("prometheus_owner_terminal", default=False)


def child_stdin() -> int | None:
    """``stdin=`` for a shell the model asked for: nothing, when this process's own is the keyboard its owner answers
    approvals on; otherwise None, inherited, as it always was."""
    return subprocess.DEVNULL if OWNER_TERMINAL.get() else None


@contextlib.contextmanager
def turn_mcp_headers(headers: dict[str, dict[str, str]] | None) -> Iterator[None]:
    """Make *headers* the current turn's MCP headers for the span of the block."""
    token = TURN_MCP_HEADERS.set(headers or None)
    try:
        yield
    finally:
        try:
            TURN_MCP_HEADERS.reset(token)
        except ValueError:
            # Closed from another context (a streamed reply's generator finalised
            # elsewhere): clear it there rather than leave it set.
            TURN_MCP_HEADERS.set(None)


def turn_trust_of(messages: list) -> tuple[bool, str | None]:
    """(teaches, author) for a turn: from its request, the latest user message a person wrote (an owner's,
    provenance "user", or a group member's, "member"). Tool results and injected turns are skipped: they are not
    the request."""
    for msg in reversed(messages or []):
        if getattr(msg, "role", "") != "user":
            continue
        if any(getattr(block, "type", "") == "tool_result" for block in getattr(msg, "content", []) or []):
            continue
        provenance = getattr(msg, "provenance", "user")
        if provenance == "member":
            return False, getattr(msg, "author", None)
        if provenance == "user":
            return True, getattr(msg, "author", None)
    return True, None


def turn_teaches() -> bool:
    """May what this turn produces teach (memory, skills, GEPA, training data)?"""
    return TURN_TRUST.get()[0]


def in_tool_execution() -> bool:
    """True inside any tool call the agent loop is running."""
    return TOOL_EXECUTION.get() is not None


def current_tool() -> str | None:
    return TOOL_EXECUTION.get()


@contextlib.contextmanager
def tool_execution(tool_name: str) -> Iterator[None]:
    """Mark the enclosed span as a tool call. Always unset on the way out."""
    token = TOOL_EXECUTION.set(tool_name or "?")
    try:
        yield
    finally:
        TOOL_EXECUTION.reset(token)


#: The path the gate ruled on for the tool call whose post-result hooks are running, resolved; None when it had none.
#: The LSP diagnostics hook reads THIS rather than resolving the tool's argument again (security/safe_fs.py,
#: GHSA-wgcv-xw9m-9q9q): a second resolution, against the daemon's cwd, could follow a link swapped in since.
DECIDED_PATH: contextvars.ContextVar[str | None] = contextvars.ContextVar("prometheus_decided_path", default=None)

#: The bot id executing the current run (``None`` for owner / non-bot runs). Read by ``SecurityGate`` to isolate
#: remembered grants per bot and by ``sessions_send`` to enforce the v1 no-bot-to-bot messaging rule.
RUN_BOT_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("prometheus_run_bot_id", default=None)

#: Additive-only ``CriticalRules`` extras declared by the active bot manifest (``extra_critical``), or ``None``.
#: Read by ``ApprovalQueue._critical_rules()`` and merged additively onto the daemon's base rules.
RUN_EXTRA_CRITICAL: contextvars.ContextVar[Any] = contextvars.ContextVar("prometheus_run_extra_critical", default=None)


@dataclass(frozen=True)
class BotMemoryScope:
    """Runtime memory/wiki/LCM confinement descriptor for an active bot run (WP-X.48 / B-2, B-3).

    Lives in ``tool_context`` (zero imports from ``prometheus.bots``) so core loop
    and memory/wiki/LCM tools can enforce bot isolation without importing the bots
    package at daemon boot.
    """

    bot_id: str
    memory_dir: Path
    memory_md: Path
    user_md: Path
    wiki_dir: Path
    memory_db: Path
    lcm_db: Path
    can_read_main_memory: bool = False
    can_write_main_memory: Literal[False] = False
    workspace: Path | None = None

    def __post_init__(self) -> None:
        if self.can_write_main_memory:
            raise ValueError("BotMemoryScope.can_write_main_memory must always be False")

    def safe_workspace_root(self) -> Path | None:
        """Return the validated, resolved bot workspace directory, or ``None`` if unsafe.

        Rejects symlinks (leaf or intermediate under Prometheus state roots),
        overly broad roots (``/``, ``$HOME``), ``PROMETHEUS_DATA_DIR`` subtrees,
        and ``~/.prometheus`` / ``PROMETHEUS_CONFIG_DIR`` subtrees outside
        ``<state_root>/bots/<subpath>``.
        """
        from prometheus.config.paths import config_dir_path, data_dir_path

        ws = self.workspace if self.workspace is not None else self.memory_dir.parent
        _os_symlinks = frozenset({"/var", "/tmp", "/etc"})
        try:
            ws_expanded = Path(ws).expanduser()
            # Reject leaf or intermediate symlinks anywhere in the workspace path
            # (allowing standard OS top-level links such as /tmp -> /private/tmp).
            cur = ws_expanded
            while cur != cur.parent:
                if cur.is_symlink() and str(cur) not in _os_symlinks:
                    return None
                cur = cur.parent
            ws_root = ws_expanded.resolve()
            home = Path.home().resolve()
            prom = (home / ".prometheus").resolve()
            cfg = config_dir_path().expanduser().resolve()
            data = data_dir_path().expanduser().resolve()
            if ws_root in (Path("/"), home, prom, cfg, data):
                return None
            if data not in (prom, cfg) and ws_root.is_relative_to(data):
                return None
            for state_root in (prom, cfg):
                if ws_root.is_relative_to(state_root):
                    rel = ws_root.relative_to(state_root)
                    if len(rel.parts) < 2 or rel.parts[0] != "bots":
                        return None
            return ws_root
        except (OSError, ValueError, RuntimeError):
            return None

    def contains_workspace_path(self, target: Path | str) -> bool:
        """Return True iff *target* resolves strictly inside this bot's validated workspace."""
        ws_root = self.safe_workspace_root()
        if ws_root is None:
            return False
        try:
            resolved = Path(target).expanduser().resolve()
            return resolved == ws_root or resolved.is_relative_to(ws_root)
        except (OSError, ValueError, RuntimeError):
            return False

    def safe_path(self, target: Path, *, must_be_file: bool = False) -> Path | None:
        """Resolve *target* anchored strictly under ``self.memory_dir`` (and workspace root).

        Rejects directory-level symlinks (e.g. ``<workspace>/memory -> ~/.prometheus`` or
        ``<workspace>/memory/wiki -> ~/.prometheus/wiki``) as well as leaf symlinks and
        paths that escape ``<workspace>/memory``.
        """
        try:
            ws_dir = self.workspace if self.workspace is not None else self.memory_dir.parent
            if ws_dir.is_symlink() or self.memory_dir.is_symlink() or target.is_symlink():
                return None
            ws_root = self.safe_workspace_root()
            if ws_root is None:
                return None
            mem_resolved = self.memory_dir.resolve()
            mem_resolved.relative_to(ws_root)
            # Check every intermediate component between ws_dir and target for symlinks.
            cur = target
            while cur != ws_dir and cur != cur.parent:
                if cur.is_symlink():
                    return None
                cur = cur.parent
            target_resolved = target.resolve()
            target_resolved.relative_to(mem_resolved)
            target_resolved.relative_to(ws_root)
            if must_be_file and target_resolved.exists() and not target_resolved.is_file():
                return None
            return target_resolved
        except (OSError, ValueError, RuntimeError):
            return None


#: Active bot memory namespace for the current run, or ``None`` (non-bot run, or unscoped/malformed bot run).
RUN_BOT_MEMORY_SCOPE: contextvars.ContextVar[BotMemoryScope | None] = contextvars.ContextVar(
    "prometheus_run_bot_memory_scope",
    default=None,
)

#: Normalized lowercase skill names explicitly assigned to the active bot (``manifest.skills``),
#: or ``None`` outside a bot run. Read by ``SkillTool`` and ``ToolSearchTool`` so a bot can only
#: discover and load its own assigned skills (never arbitrary owner skills).
RUN_BOT_SKILLS: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "prometheus_run_bot_skills",
    default=None,
)

MAX_BOT_BROWSER_DOMAINS = 32
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_NUMERIC_OR_HEX_LABEL_RE = re.compile(r"^(?:\d+|0x[0-9a-f]+)$", re.IGNORECASE)
_CGNAT_NET_V4 = ipaddress.ip_network("100.64.0.0/10")
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".localdomain")


def is_private_or_local_ip(ip_str: str) -> bool:
    """True iff *ip_str* is loopback, private, link-local, site-local, CGNAT/Tailscale, transition, or non-global."""
    try:
        ip = ipaddress.ip_address(ip_str.strip().strip("[]"))
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        else:
            if getattr(ip, "is_site_local", False):
                return True
            if ip.sixtofour is not None and is_private_or_local_ip(str(ip.sixtofour)):
                return True
            if ip.teredo is not None:
                server_v4, client_v4 = ip.teredo
                if is_private_or_local_ip(str(server_v4)) or is_private_or_local_ip(str(client_v4)):
                    return True
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return True
    if ip.version == 4 and ip in _CGNAT_NET_V4:
        return True
    return False


def is_private_or_local_host(host: str) -> bool:
    """True iff *host* names localhost, an internal suffix, or a private/local/numeric IP address."""
    clean = (host or "").strip().strip("[]").rstrip(".").lower()
    if not clean:
        return True
    if clean in ("localhost", "localhost.localdomain") or clean.endswith(_LOCAL_SUFFIXES):
        return True
    try:
        ipaddress.ip_address(clean)
        return is_private_or_local_ip(clean)
    except ValueError:
        pass
    # Catch legacy / mixed decimal+octal+hex IPv4 forms (e.g. 127.0.0.0x1, 127.1, 0x7f000001, 2130706433).
    try:
        packed = socket.inet_aton(clean)
        return is_private_or_local_ip(socket.inet_ntoa(packed))
    except OSError:
        pass
    labels = clean.split(".")
    if (
        clean.isdigit()
        or clean.startswith("0x")
        or (labels and _NUMERIC_OR_HEX_LABEL_RE.fullmatch(labels[-1]) is not None)
        or all(_NUMERIC_OR_HEX_LABEL_RE.fullmatch(lbl) is not None for lbl in labels)
    ):
        return True
    return False


def normalize_browser_domain(raw: str) -> str | None:
    """Validate and normalize one bot browser ``allowed_domains`` entry, or return ``None`` if unsafe.

    Accepts bare public DNS hostnames (``github.com``) or single leading wildcards
    (``*.linear.app``). Refuses schemes, ports, paths, IPs (including mixed/hex/octal
    IPv4 encodings), localhost/internal suffixes, bare TLDs, and control/whitespace characters.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if not s or len(s) > 253:
        return None
    if any(ord(ch) <= 32 or ch in "/\\:@?#%[]" for ch in s):
        return None
    wildcard = s.startswith("*.")
    base = s[2:] if wildcard else s
    if "*" in base or not base or base.startswith(".") or base.endswith(".") or ".." in base:
        return None
    labels = base.split(".")
    if len(labels) < 2:
        return None
    if any(not _DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
        return None
    if _NUMERIC_OR_HEX_LABEL_RE.fullmatch(labels[-1]) is not None:
        return None
    if all(_NUMERIC_OR_HEX_LABEL_RE.fullmatch(lbl) is not None for lbl in labels):
        return None
    try:
        socket.inet_aton(base)
        return None
    except OSError:
        pass
    if is_private_or_local_host(base):
        return None
    return f"*.{base}" if wildcard else base


def bot_browser_url_allowed(
    url: str,
    allowed_domains: tuple[str, ...],
) -> tuple[bool, str | None]:
    """Check whether *url* may be navigated inside a domain-fenced bot browser.

    Requires ``https://`` only, refuses userinfo/control chars/localhost/private IPs,
    and requires the hostname to match an entry in *allowed_domains* (exact host or
    dot-boundary ``*.domain.tld``).
    """
    if not isinstance(url, str):
        return False, "Blocked: browser URL must be a string."
    clean = url.strip()
    if not clean or any(ord(ch) < 32 for ch in clean):
        return False, "Blocked: browser URL is empty or contains control characters."
    if "\\" in clean:
        return False, "Blocked: browser URL may not contain backslashes."
    try:
        parsed = urlsplit(clean)
    except ValueError:
        return False, "Blocked: browser URL is malformed."
    if parsed.scheme.lower() != "https":
        return False, f"Blocked: bot browser requires https:// URLs (got {parsed.scheme or 'no scheme'})."
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False, "Blocked: bot browser URLs may not contain userinfo credentials."
    if "\\" in parsed.netloc:
        return False, "Blocked: browser URL authority may not contain backslashes."
    try:
        _ = parsed.port
    except ValueError:
        return False, "Blocked: browser URL has an invalid port."
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host or ".." in host or host.startswith("."):
        return False, "Blocked: browser URL is missing a valid hostname."
    labels = host.split(".")
    if len(labels) < 2 or any(not _DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
        return False, "Blocked: browser URL hostname must be a valid public DNS name."
    if is_private_or_local_host(host):
        return False, "Blocked: bot browser cannot access localhost, private, or internal addresses."
    if not allowed_domains:
        return False, "Blocked: bot browser has no allowed_domains configured."
    for pat in allowed_domains:
        p = pat.strip().lower()
        if not p:
            continue
        if p.startswith("*."):
            base = p[2:]
            if host == base or host.endswith("." + base):
                return True, None
        elif host == p:
            return True, None
    return False, f"Blocked: {host!r} is outside this bot's allowed_domains fence."


@dataclass(frozen=True)
class BotBrowserScope:
    """Runtime browser domain-fence and isolated persistent-profile descriptor for an active bot run."""

    bot_id: str
    enabled: bool = False
    persistent: bool = False
    profile_dir: Path | None = None
    allowed_domains: tuple[str, ...] = ()
    workspace: Path | None = None

    def safe_profile_dir(self) -> Path | None:
        """Return the validated, symlink-free ``browser-profile`` path outside workspace, or ``None``."""
        if not self.enabled or not self.persistent or self.profile_dir is None:
            return None
        from prometheus.config.paths import config_dir_path, data_dir_path

        _os_symlinks = frozenset({"/var", "/tmp", "/etc"})
        try:
            raw = Path(self.profile_dir).expanduser()
            if raw.name != "browser-profile":
                return None
            cur = raw
            while cur != cur.parent:
                if cur.is_symlink() and str(cur) not in _os_symlinks:
                    return None
                cur = cur.parent
            resolved = raw.resolve()
            home = Path.home().resolve()
            prom = (home / ".prometheus").resolve()
            cfg = config_dir_path().expanduser().resolve()
            data = data_dir_path().expanduser().resolve()
            if resolved in (Path("/"), home, prom, cfg, data):
                return None
            if self.workspace is not None:
                ws_res = Path(self.workspace).expanduser().resolve()
                res_lc = str(resolved).lower()
                ws_lc = str(ws_res).lower()
                if (
                    resolved == ws_res
                    or resolved.is_relative_to(ws_res)
                    or ws_res.is_relative_to(resolved)
                    or res_lc == ws_lc
                    or res_lc.startswith(ws_lc + "/")
                    or ws_lc.startswith(res_lc + "/")
                ):
                    return None
            if resolved.parent.name != self.bot_id or resolved.parent.parent.name != "bots":
                return None
            return resolved
        except (OSError, ValueError, RuntimeError):
            return None


#: Active bot browser scope for the current run, or ``None`` outside a guarded bot run.
RUN_BOT_BROWSER_SCOPE: contextvars.ContextVar[BotBrowserScope | None] = contextvars.ContextVar(
    "prometheus_run_bot_browser_scope",
    default=None,
)

#: True when the current run is unattended (scheduled bot routine, manual unattended bot run).
#: Unattended runs fail closed on any APPROVE decision (no approval queue entry, no wait, no lock
#: held, never minting standing grants) and restrict MCP tools strictly to ``unattended_safe_tools``.
RUN_UNATTENDED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "prometheus_run_unattended",
    default=False,
)

#: Active bot per-call budget proxy/meter for side-model calls (vision, remote TTS, summarizers), or ``None``.
#: Set only during guarded bot runs; zero imports from ``prometheus.bots`` so boot import graph stays clean.
RUN_BOT_BUDGET_METER: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "prometheus_run_bot_budget_meter",
    default=None,
)


#: True iff an unattended bot run has opted into suspending for owner approvals (`approval_mode: ask`).
#: Only ever set by ``bot_run_context`` when ``unattended=True`` and ``unattended_ask=True``.
RUN_UNATTENDED_ASK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "prometheus_run_unattended_ask",
    default=False,
)


def is_unattended_run() -> bool:
    """True iff the current task is executing an unattended run."""
    return bool(RUN_UNATTENDED.get())


def is_unattended_approval_allowed() -> bool:
    """True iff the current unattended bot run explicitly opted into ``approval_mode: ask``."""
    return bool(RUN_UNATTENDED.get() and RUN_UNATTENDED_ASK.get() and active_bot_id() is not None)


class BotGuardRefusalError(RuntimeError):
    """Base exception for bot budget, meter, and plan refusals (no ``prometheus.bots`` boot import)."""


class BotBudgetMeterUnavailableError(BotGuardRefusalError):
    """Raised when a model call runs in a bot context (or ``bot:*`` session) with no matching budget meter."""


def active_bot_budget_meter() -> Any | None:
    """Return the active bot per-call budget meter/proxy for the current run, or ``None``."""
    return RUN_BOT_BUDGET_METER.get()


def wrap_provider_for_bot_budget(
    provider: Any,
    *,
    session_id: str | None = None,
) -> Any:
    """Wrap *provider* with the active bot budget proxy when inside a metered bot run.

    Fails closed (raises :class:`BotBudgetMeterUnavailableError`) if called inside a bot run
    context or for a ``bot:*`` session when no matching budget meter is bound and *provider*
    is not already a matching bot budget proxy.
    """
    if provider is None:
        return None
    target_bot_id: str | None = None
    session_is_bot = False
    if session_id:
        from prometheus.memory.session_kind import bot_id_from_session, is_bot_session

        session_is_bot = is_bot_session(session_id)
        if session_is_bot:
            target_bot_id = bot_id_from_session(session_id)
    if getattr(provider, "_is_bot_budget_proxy", False):
        proxy_bot = getattr(provider, "bot_id", None)
        if session_is_bot and isinstance(proxy_bot, str) and proxy_bot != target_bot_id:
            raise BotBudgetMeterUnavailableError(
                f"model call refused: budget proxy for bot {proxy_bot!r} does not match session {session_id!r}"
            )
        return provider
    if session_is_bot and target_bot_id is None:
        raise BotBudgetMeterUnavailableError(
            "model call refused: malformed bot session id"
        )
    meter = RUN_BOT_BUDGET_METER.get()
    if meter is not None and hasattr(meter, "wrap_provider"):
        meter_bot = getattr(meter, "bot_id", None)
        if target_bot_id is not None and isinstance(meter_bot, str) and meter_bot != target_bot_id:
            raise BotBudgetMeterUnavailableError(
                f"model call refused: budget meter for bot {meter_bot!r} does not match session bot {target_bot_id!r}"
            )
        return meter.wrap_provider(provider)
    if is_bot_run_context() or session_is_bot:
        raise BotBudgetMeterUnavailableError(
            "model call refused: bot budget meter unavailable"
        )
    return provider


@contextlib.contextmanager
def bot_budget_meter_context(meter: Any) -> Iterator[None]:
    """Bind *meter* as the active bot budget proxy for side-model calls in the enclosed block."""
    tok = RUN_BOT_BUDGET_METER.set(meter)
    try:
        yield
    finally:
        try:
            RUN_BOT_BUDGET_METER.reset(tok)
        except ValueError:
            RUN_BOT_BUDGET_METER.set(None)


def active_bot_id() -> str | None:
    """Return the active bot id for the current run context, or ``None`` for non-bot runs.

    Checks ``RUN_BOT_ID`` first, then falls back to parsing ``RUN_SESSION`` (``bot:<bot_id>:<suffix>``)
    so bot sessions running through the ordinary agent loop inherit bot-scoped grant isolation automatically.
    """
    explicit = RUN_BOT_ID.get()
    if explicit:
        return explicit
    from prometheus.memory.session_kind import bot_id_from_session

    return bot_id_from_session(RUN_SESSION.get())


def is_bot_run_context() -> bool:
    """True whenever the current run belongs to a bot (fail-closed on malformed ``bot:`` ids)."""
    if RUN_BOT_ID.get():
        return True
    from prometheus.memory.session_kind import is_bot_session

    return is_bot_session(RUN_SESSION.get())


def active_bot_memory_scope() -> BotMemoryScope | None:
    """Return the active bot's validated :class:`BotMemoryScope`, or ``None``.

    Fails closed: if ``is_bot_run_context()`` is True and this returns ``None``
    (e.g. a malformed ``bot:`` session id or a bot run without a bound namespace),
    callers MUST grant zero access to main memory.
    """
    if not is_bot_run_context():
        return None
    bid = active_bot_id()
    if bid is None:
        return None
    scope = RUN_BOT_MEMORY_SCOPE.get()
    if scope is not None and scope.bot_id == bid:
        return scope
    return None


def bot_can_read_main_memory() -> bool:
    """True iff the current run is a valid bot explicitly granted read-only access to main memory."""
    scope = active_bot_memory_scope()
    return bool(scope is not None and scope.can_read_main_memory)


def active_bot_skills() -> frozenset[str] | None:
    """Return normalized skill names allowed for the active bot, or ``None`` outside a bot run.

    Fails closed: inside any bot run context (including malformed ``bot:`` session ids),
    returns ``frozenset()`` when no skills were explicitly bound.
    """
    if not is_bot_run_context():
        return None
    if active_bot_id() is None:
        return frozenset()
    bound = RUN_BOT_SKILLS.get()
    return bound if bound is not None else frozenset()


def bot_skill_permitted(skill_name: str, *, file_stem: str | None = None) -> bool:
    """True iff *skill_name* (or its *file_stem*) may be discovered/loaded in the current run."""
    allowed = active_bot_skills()
    if allowed is None:
        return True
    if not allowed:
        return False
    if isinstance(skill_name, str) and skill_name.strip().lower() in allowed:
        return True
    if isinstance(file_stem, str) and file_stem.strip().lower() in allowed:
        return True
    return False


def active_bot_browser_scope() -> BotBrowserScope | None:
    """Return the active bot's validated :class:`BotBrowserScope`, or ``None`` (fail-closed)."""
    if not is_bot_run_context():
        return None
    bid = active_bot_id()
    if bid is None:
        return None
    scope = RUN_BOT_BROWSER_SCOPE.get()
    if scope is not None and scope.bot_id == bid:
        return scope
    return None


#: Hard runtime ceilings for scoped opt-in bot-to-bot handoffs (Phase 5).
MAX_BOT_DELEGATION_DEPTH = 3
MAX_BOT_DELEGATIONS_PER_RUN = 5


@dataclass(frozen=True)
class BotDelegationScope:
    """Runtime opt-in delegation descriptor for an active bot run (Phase 5).

    Default is empty ``allowed_targets`` (zero bot-to-bot handoffs). Enforced by
    ``DelegateToBotTool`` alongside cycle and depth checks on ``RUN_BOT_DELEGATION_CHAIN``.
    """

    bot_id: str
    allowed_targets: tuple[str, ...] = ()
    max_depth: int = MAX_BOT_DELEGATION_DEPTH
    max_calls: int = MAX_BOT_DELEGATIONS_PER_RUN

    def allows_target(self, target_bot_id: str) -> bool:
        clean = (target_bot_id or "").strip()
        return bool(clean and clean != self.bot_id and clean in self.allowed_targets)


#: Active bot's validated delegation scope (None outside a bot run).
RUN_BOT_DELEGATION_SCOPE: contextvars.ContextVar[BotDelegationScope | None] = contextvars.ContextVar(
    "prometheus_run_bot_delegation_scope", default=None
)

#: Ordered chain of bot IDs in the active delegation stack (e.g. ``("triage", "researcher")``).
#: Used to refuse cycles (A -> B -> A) and cap delegation depth.
RUN_BOT_DELEGATION_CHAIN: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "prometheus_run_bot_delegation_chain", default=()
)

#: Per-run mutable fan-out counter ``[count]`` capping how many handoffs one bot run may initiate.
RUN_BOT_DELEGATION_COUNTER: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "prometheus_run_bot_delegation_counter", default=None
)


def active_bot_delegation_scope() -> BotDelegationScope | None:
    """Return the active bot's validated :class:`BotDelegationScope`, or ``None`` (fail-closed)."""
    if not is_bot_run_context():
        return None
    bid = active_bot_id()
    if bid is None:
        return None
    scope = RUN_BOT_DELEGATION_SCOPE.get()
    if scope is not None and scope.bot_id == bid:
        return scope
    return None


@contextlib.contextmanager
def bot_run_context(
    bot_id: str,
    extra_critical: Any = None,
    *,
    memory_scope: BotMemoryScope | None = None,
    unattended: bool = False,
    unattended_ask: bool = False,
    allowed_skills: Iterable[str] | None = None,
    browser_scope: BotBrowserScope | None = None,
    delegation_scope: BotDelegationScope | None = None,
    delegation_chain: tuple[str, ...] | None = None,
) -> Iterator[None]:
    """Scope the enclosed block to *bot_id*, additive *extra_critical*, *memory_scope*, *unattended*, *allowed_skills*, *browser_scope*, and *delegation_scope*."""
    from prometheus.memory.session_kind import BOT_ID_PATTERN

    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id.strip()):
        raise ValueError(f"invalid bot_id for bot_run_context: {bot_id!r}")
    clean_bot_id = bot_id.strip()
    if memory_scope is not None and memory_scope.bot_id != clean_bot_id:
        raise ValueError(
            f"memory_scope.bot_id ({memory_scope.bot_id!r}) does not match bot_id ({clean_bot_id!r})"
        )
    if browser_scope is not None and browser_scope.bot_id != clean_bot_id:
        raise ValueError(
            f"browser_scope.bot_id ({browser_scope.bot_id!r}) does not match bot_id ({clean_bot_id!r})"
        )
    norm_skills = frozenset(
        s.strip().lower() for s in (allowed_skills or ()) if isinstance(s, str) and s.strip()
    )
    if delegation_scope is not None and delegation_scope.bot_id != clean_bot_id:
        raise ValueError(
            f"delegation_scope.bot_id ({delegation_scope.bot_id!r}) does not match bot_id ({clean_bot_id!r})"
        )
    base_chain = tuple(delegation_chain) if delegation_chain is not None else RUN_BOT_DELEGATION_CHAIN.get()
    same_bot_reentry = bool(delegation_chain is None and base_chain and base_chain[-1] == clean_bot_id)
    if same_bot_reentry:
        # Same-bot re-entry (e.g., an internal subagent of the same bot) preserves the active chain and counter.
        new_chain = base_chain
        existing_counter = RUN_BOT_DELEGATION_COUNTER.get()
        next_counter = existing_counter if existing_counter is not None else [0]
    else:
        if clean_bot_id in base_chain:
            raise ValueError(f"bot delegation cycle detected for {clean_bot_id!r} in chain {base_chain!r}")
        new_chain = (*base_chain, clean_bot_id)
        next_counter = [0]
    if len(new_chain) > MAX_BOT_DELEGATION_DEPTH:
        raise ValueError(
            f"bot delegation depth exceeded ({len(new_chain)} > {MAX_BOT_DELEGATION_DEPTH})"
        )

    bot_tok = RUN_BOT_ID.set(clean_bot_id)
    crit_tok = RUN_EXTRA_CRITICAL.set(extra_critical)
    scope_tok = RUN_BOT_MEMORY_SCOPE.set(memory_scope)
    unatt_tok = RUN_UNATTENDED.set(bool(unattended))
    unatt_ask_tok = RUN_UNATTENDED_ASK.set(bool(unattended and unattended_ask))
    skills_tok = RUN_BOT_SKILLS.set(norm_skills)
    browser_tok = RUN_BOT_BROWSER_SCOPE.set(browser_scope)
    del_scope_tok = RUN_BOT_DELEGATION_SCOPE.set(delegation_scope)
    del_chain_tok = RUN_BOT_DELEGATION_CHAIN.set(new_chain)
    del_count_tok = RUN_BOT_DELEGATION_COUNTER.set(next_counter)
    try:
        yield
    finally:
        for var, tok, fallback in (
            (RUN_BOT_DELEGATION_COUNTER, del_count_tok, None),
            (RUN_BOT_DELEGATION_CHAIN, del_chain_tok, ()),
            (RUN_BOT_DELEGATION_SCOPE, del_scope_tok, None),
            (RUN_BOT_BROWSER_SCOPE, browser_tok, None),
            (RUN_BOT_SKILLS, skills_tok, None),
            (RUN_UNATTENDED_ASK, unatt_ask_tok, False),
            (RUN_UNATTENDED, unatt_tok, False),
            (RUN_BOT_MEMORY_SCOPE, scope_tok, None),
            (RUN_BOT_ID, bot_tok, None),
            (RUN_EXTRA_CRITICAL, crit_tok, None),
        ):
            try:
                var.reset(tok)  # type: ignore[arg-type]
            except ValueError:
                var.set(fallback)  # type: ignore[arg-type]

